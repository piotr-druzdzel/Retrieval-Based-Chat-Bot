"""Measure an assistant that may answer, ask back or decline."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from kadry.index import Index
from kadry.policy import OPTIONS, Policy

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Question:
    """A test question: who asks, what was typed, and which entries answer it, if any."""

    id: str
    company: str
    topic: str
    kind: str
    accept: tuple[str, ...]
    text: str
    clean: str
    voice: str
    sure: bool


@dataclass(frozen=True)
class Ranked:
    """The best entries a method found for one question, with their scores."""

    entries: tuple[str, ...]
    scores: tuple[float, ...]

    @property
    def best(self) -> float:
        """The highest score."""
        return self.scores[0]

    @property
    def second(self) -> float:
        """The second highest score."""
        return self.scores[1]


class Outcome(StrEnum):
    """What a decision means for the employee."""

    RIGHT = "right"  # the right entry, given as the answer
    OFFERED = "offered"  # asked back, and the right entry is among the options
    MISSED = "missed"  # asked back, but the right entry is not among the options
    DECLINED = "declined"  # "I don't know", although the base has the answer
    WRONG = "wrong"  # a wrong entry, given as the answer
    VAIN = "vain"  # asked back, although the base has no answer
    HONEST = "honest"  # "I don't know", and the base really has no answer


# One look at three options costs 1, a needless message to the HR department 3, a wrong answer 10.
COSTS = {
    Outcome.RIGHT: 0,
    Outcome.HONEST: 0,
    Outcome.OFFERED: 1,
    Outcome.VAIN: 1,
    Outcome.DECLINED: 3,
    Outcome.MISSED: 4,
    Outcome.WRONG: 10,
}


def load_questions(path: Path) -> list[Question]:
    """Read one JSON object per line."""
    with path.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines]
    return [Question(**(row | {"accept": tuple(row["accept"])})) for row in rows]


def rank_questions(
    index: Index, questions: Sequence[Question], texts: Sequence[str] | None = None
) -> list[Ranked]:
    """Rank the entries for every question, each asked by an employee of its company."""
    texts = [question.text for question in questions] if texts is None else texts
    result: list[Ranked] = [Ranked((), ())] * len(questions)
    for company in index.base.companies:
        asked = [i for i, question in enumerate(questions) if question.company == company]
        ranked = index.rank_all([texts[i] for i in asked], company, top=OPTIONS) if asked else []
        for i, hits in zip(asked, ranked, strict=True):
            names, scores = tuple(hit.entry.id for hit in hits), tuple(hit.score for hit in hits)
            result[i] = Ranked(names, scores)
    return result


def auroc(answerable: Floats, unanswerable: Floats) -> float:
    """The chance that a question with an answer scores higher than one without."""
    if len(answerable) == 0 or len(unanswerable) == 0:
        return float("nan")
    ordered = np.sort(unanswerable)
    below = np.searchsorted(ordered, answerable, side="left")
    equal = np.searchsorted(ordered, answerable, side="right") - below
    return float((below + equal / 2).mean() / len(ordered))


class Table:
    """The ranked questions of one method as arrays, so that thresholds can be tried quickly."""

    def __init__(self, questions: Sequence[Question], ranked: Sequence[Ranked]) -> None:
        pairs = list(zip(questions, ranked, strict=True))
        self.best = np.array([r.best for _, r in pairs])
        self.lead = np.array([r.best - r.second for _, r in pairs])
        self.kind = np.array([q.kind for q, _ in pairs])
        self.has_answer = np.array([bool(q.accept) for q, _ in pairs])
        self.first = np.array([r.entries[0] in q.accept for q, r in pairs])
        self.among = np.array([any(e in q.accept for e in r.entries[:OPTIONS]) for q, r in pairs])

    def outcomes(self, policy: Policy) -> NDArray[np.str_]:
        """The outcome of every question under a policy."""
        answer = (self.best >= policy.answer_at) & (self.lead >= policy.lead)
        ask = ~answer & (self.best >= policy.ask_at)
        decline = ~answer & ~ask
        return np.select(
            [
                answer & self.first,
                answer & ~self.first,
                ask & self.among,
                ask & self.has_answer,
                ask,
                decline & self.has_answer,
            ],
            [
                Outcome.RIGHT.value,
                Outcome.WRONG.value,
                Outcome.OFFERED.value,
                Outcome.MISSED.value,
                Outcome.VAIN.value,
                Outcome.DECLINED.value,
            ],
            default=Outcome.HONEST.value,
        )

    def cost(self, policy: Policy, costs: Mapping[Outcome, float] = COSTS) -> float:
        """The mean cost of a question under a policy."""
        counts = Counter(self.outcomes(policy).tolist())
        return sum(costs[Outcome(name)] * count for name, count in counts.items()) / len(self.best)


def tune(
    table: Table,
    costs: Mapping[Outcome, float] = COSTS,
    ask: bool = True,
    steps: int = 60,
) -> Policy:
    """The thresholds with the lowest mean cost. `ask=False` forbids asking back."""
    levels = np.unique(np.round(np.quantile(table.best, np.linspace(0, 1, steps + 1)), 3))
    leads = np.unique(np.round(np.quantile(table.lead, np.linspace(0, 0.8, 25)), 3))
    leads = np.union1d(leads, [0.0])
    cheapest, chosen = float("inf"), Policy(float("inf"), 0.0, float("inf"))
    price = {name: costs[name] for name in Outcome}
    for lead in leads:
        clear = table.lead >= lead
        # The cost of a question if it is answered, asked back or declined.
        answered = np.where(table.first, price[Outcome.RIGHT], price[Outcome.WRONG])
        asked = np.where(
            table.among,
            price[Outcome.OFFERED],
            np.where(table.has_answer, price[Outcome.MISSED], price[Outcome.VAIN]),
        )
        declined = np.where(table.has_answer, price[Outcome.DECLINED], price[Outcome.HONEST])
        for answer_at in levels:
            direct = clear & (table.best >= answer_at)
            for ask_at in levels[levels <= answer_at] if ask else [answer_at]:
                back = ~direct & (table.best >= ask_at) & ask
                total = np.where(direct, answered, np.where(back, asked, declined)).mean()
                if total < cheapest - 1e-12:
                    cheapest = float(total)
                    chosen = Policy(
                        float(answer_at), float(lead), float(ask_at) if ask else float("inf")
                    )
    return chosen


def curve(table: Table) -> list[tuple[float, float]]:
    """What happens if every question above some score is answered: one point for every threshold.

    A point is the share of all questions that get an answer and the share of wrong ones among
    these answers.
    """
    order = np.argsort(-table.best, kind="stable")
    wrong = np.cumsum(~table.first[order])
    given = np.arange(1, len(order) + 1)
    return [(float(n / len(order)), float(w / n)) for n, w in zip(given, wrong, strict=True)]


def bootstrap(
    clusters: Sequence[str],
    strata: Sequence[str],
    statistic: Callable[[NDArray[np.intp]], Floats],
    samples: int = 2000,
    seed: int = 0,
) -> Floats:
    """Draw whole topics again and again and compute the statistic for each draw.

    Questions about one topic resemble each other, so topics are drawn and not questions. The
    number of topics with an answer, near ones and far ones stays as it is.
    """
    members: dict[tuple[str, str], list[int]] = {}
    for i, key in enumerate(zip(strata, clusters, strict=True)):
        members.setdefault(key, []).append(i)
    groups: dict[str, list[NDArray[np.intp]]] = {}
    for (stratum, _), rows in members.items():
        groups.setdefault(stratum, []).append(np.array(rows))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        parts = []
        for topics in groups.values():
            parts += [topics[i] for i in rng.integers(len(topics), size=len(topics))]
        draws.append(statistic(np.concatenate(parts)))
    return np.array(draws)


def interval(draws: Floats) -> list[float]:
    """The middle 95% of the draws."""
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return [float(low), float(high)]
