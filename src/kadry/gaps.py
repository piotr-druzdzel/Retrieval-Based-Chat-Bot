"""Questions that got no answer, kept and grouped so that an editor sees what is missing."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from kadry.methods import Method, Scores
from kadry.text import fold

# How alike the questions of a group must be on average, for the two methods that can group them.
# Tuned on the development questions, see scripts/experiments.py.
ALIKE = {"mmlw-roberta-base+ngrams": 0.66, "ngrams": 0.32}

ADDRESS = re.compile(r"\S+@\S+")
NUMBER = re.compile(r"\d(?:[ -]?\d){4,}")


@dataclass(frozen=True)
class Unanswered:
    """A question without an answer. Who asked is not known, and the hour is not kept."""

    day: str
    company: str
    question: str
    closest: str  # the entry that came nearest


class GapLog:
    """A file with one unanswered question per line."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def add(self, company: str, question: str, closest: str) -> None:
        """Append a question, without e-mail addresses and long numbers."""
        row = Unanswered(date.today().isoformat(), company, scrub(question), closest)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as lines:
            lines.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")

    def read(self) -> list[Unanswered]:
        """All questions, the oldest first."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [Unanswered(**json.loads(line)) for line in lines]


def scrub(text: str) -> str:
    """Hide what looks like an e-mail address, a phone number or another long number."""
    return NUMBER.sub("[numer]", ADDRESS.sub("[e-mail]", text))


def group(texts: Sequence[str], method: Method, alike: float) -> list[list[int]]:
    """Put questions about the same thing together, the largest group first.

    Two groups are joined as long as their questions are on average at least `alike`. Within a
    group the most typical question comes first.
    """
    if len(texts) < 2:
        return [[i] for i in range(len(texts))]
    likeness = similarity(texts, method)
    clusters = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="average", distance_threshold=1 - alike
    )
    labels = clusters.fit_predict(1 - likeness)
    groups: list[list[int]] = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        typical = likeness[np.ix_(rows, rows)].sum(axis=1)
        groups.append(rows[np.argsort(-typical, kind="stable")].tolist())
    return sorted(groups, key=lambda rows: (-len(rows), min(rows)))


def report(rows: Sequence[Unanswered], method: Method, alike: float) -> str:
    """The unanswered questions by subject, as an editor reads them."""
    groups = group([row.question for row in rows], method, alike)
    lines = [f"{_many(len(rows), 'question')} without an answer, {_many(len(groups), 'subject')}"]
    for members in groups:
        typical = rows[members[0]]
        companies = ", ".join(sorted({rows[i].company for i in members}))
        lines += ["", f"{len(members)} x {typical.question}  [{companies}; near {typical.closest}]"]
        others = {fold(rows[i].question): rows[i].question for i in members}
        lines += [f"    {text}" for text in list(others.values())[1:5]]
    return "\n".join(lines)


def _many(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def similarity(texts: Sequence[str], method: Method) -> Scores:
    """How alike each two texts are, between 0 and 1."""
    method.fit(texts, texts)
    scores = method.scores(texts)
    likeness: Scores = np.clip((scores + scores.T) / 2, 0, 1)
    np.fill_diagonal(likeness, 1)
    return likeness


def b_cubed(groups: Iterable[Sequence[int]], topics: Sequence[str]) -> tuple[float, float]:
    """How pure and how complete the groups are, averaged over questions.

    Purity: how many questions of my group share my topic. Completeness: how many questions of my
    topic are in my group.
    """
    pure, complete = [], []
    for rows in groups:
        for i in rows:
            same = sum(topics[i] == topics[j] for j in rows)
            pure.append(same / len(rows))
            complete.append(same / sum(topic == topics[i] for topic in topics))
    return float(np.mean(pure)), float(np.mean(complete))
