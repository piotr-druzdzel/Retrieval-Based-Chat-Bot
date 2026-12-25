"""The decision and the numbers that judge it."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray

from conftest import entry
from kadry.evaluation import (
    COSTS,
    Floats,
    Outcome,
    Question,
    Ranked,
    Table,
    auroc,
    bootstrap,
    curve,
    interval,
    tune,
)
from kadry.index import Hit
from kadry.policy import OPTIONS, Action, Policy

POLICY = Policy(answer_at=0.8, lead=0.1, ask_at=0.5)


def asked(*accept: str) -> Question:
    kind = "entry" if accept else "near"
    return Question("q", "alfa", "urlop", kind, accept, "urlop?", "Urlop?", "short", True)


def ranked(*scores: float) -> Ranked:
    return Ranked(tuple("abcd"[: len(scores)]), scores)


@pytest.mark.parametrize(
    ("scores", "action", "shown"),
    [
        ((0.9, 0.7, 0.6, 0.1), Action.ANSWER, 1),
        ((0.8, 0.7, 0.6, 0.1), Action.ANSWER, 1),  # both limits are included
        ((0.9, 0.85, 0.6, 0.1), Action.ASK, 3),  # too close to the second
        ((0.7, 0.2, 0.1, 0.1), Action.ASK, 3),  # clear, but not good enough
        ((0.5, 0.4, 0.3, 0.1), Action.ASK, 3),
        ((0.4, 0.1, 0.1, 0.1), Action.DECLINE, 0),
    ],
)
def test_the_policy(scores: tuple[float, ...], action: Action, shown: int) -> None:
    hits = [Hit(entry(f"e{i}", "Pytanie?"), score, "Pytanie?") for i, score in enumerate(scores)]
    decision = POLICY.decide(hits)
    assert decision.action is action
    assert list(decision.hits) == hits[:shown]


def test_the_policy_with_one_entry_or_none() -> None:
    hit = Hit(entry("e", "Pytanie?"), 0.9, "Pytanie?")
    assert POLICY.decide([hit]).action is Action.ANSWER
    assert POLICY.decide([]).action is Action.DECLINE


def plain_outcome(question: Question, row: Ranked, policy: Policy) -> Outcome:
    """The rules read aloud, to check the fast version in `Table`."""
    action = policy.action(row.best, row.second)
    if action is Action.ANSWER:
        return Outcome.RIGHT if row.entries[0] in question.accept else Outcome.WRONG
    if action is Action.ASK and question.accept:
        found = set(row.entries[:OPTIONS]) & set(question.accept)
        return Outcome.OFFERED if found else Outcome.MISSED
    if action is Action.ASK:
        return Outcome.VAIN
    return Outcome.DECLINED if question.accept else Outcome.HONEST


def test_the_table_follows_the_rules() -> None:
    levels = (0.9, 0.7, 0.3)
    rows = [ranked(best, best - gap, 0.1, 0.1) for best in levels for gap in (0.05, 0.2)]
    pairs = list(itertools.product((asked("a"), asked("c"), asked("d"), asked()), rows))
    table = Table([question for question, _ in pairs], [row for _, row in pairs])
    expected = [plain_outcome(question, row, POLICY) for question, row in pairs]
    assert table.outcomes(POLICY).tolist() == expected
    assert set(expected) == set(Outcome)
    assert table.cost(POLICY) == pytest.approx(np.mean([COSTS[name] for name in expected]))


def test_tuning_finds_the_cheapest_thresholds() -> None:
    questions = [asked("a")] * 4 + [asked("b")] * 3 + [asked()] * 3
    rows = [ranked(0.9, 0.5, 0.1)] * 4 + [ranked(0.7, 0.65, 0.1)] * 3 + [ranked(0.3, 0.1, 0.0)] * 3
    table = Table(questions, rows)
    policy = tune(table)
    counts = dict(zip(*np.unique(table.outcomes(policy), return_counts=True), strict=True))
    assert counts == {"right": 4, "offered": 3, "honest": 3}
    never = tune(table, ask=False)
    counts = dict(zip(*np.unique(table.outcomes(never), return_counts=True), strict=True))
    assert counts == {"right": 4, "declined": 3, "honest": 3}


def test_a_dearer_mistake_makes_the_assistant_more_careful() -> None:
    questions = [asked("a"), asked("a"), asked("a"), asked("b")]
    rows = [ranked(0.9, 0.1, 0.1), ranked(0.8, 0.1, 0.1), ranked(0.7, 0.1, 0.1)]
    table = Table(questions, [*rows, ranked(0.75, 0.1, 0.1)])
    cheap, dear = (tune(table, COSTS | {Outcome.WRONG: price}) for price in (0.5, 100))
    assert cheap.answer_at <= 0.7
    assert dear.answer_at > 0.75


def test_auroc() -> None:
    assert auroc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1
    assert auroc(np.array([0.5, 0.5]), np.array([0.5])) == 0.5
    assert auroc(np.array([0.1, 0.9]), np.array([0.5])) == 0.5
    assert np.isnan(auroc(np.array([]), np.array([0.5])))


def test_the_curve_starts_with_the_best_scores() -> None:
    rows = [ranked(0.5, 0.1), ranked(0.9, 0.1), ranked(0.7, 0.1), ranked(0.6, 0.1)]
    table = Table([asked(), asked("a"), asked("a"), asked("b")], rows)
    points = [(0.25, 0.0), (0.5, 0.0), (0.75, 1 / 3), (1.0, 0.5)]
    assert curve(table) == [pytest.approx(point) for point in points]


def test_the_bootstrap_draws_whole_topics() -> None:
    topics = ["a", "a", "a", "b", "c", "c"]
    kinds = ["entry"] * 4 + ["near"] * 2

    def sizes(rows: NDArray[np.intp]) -> Floats:
        return np.array([np.sum(rows <= 2), np.sum(rows == 3), np.sum(rows >= 4)], dtype=float)

    draws = bootstrap(topics, kinds, sizes, samples=200)
    assert set(draws[:, 0]) == {0, 3, 6}  # topic a: never, once or twice, but always whole
    assert set(draws[:, 0] / 3 + draws[:, 1]) == {2}  # two topics with an answer in every draw
    assert set(draws[:, 2]) == {2}  # one topic without an answer in every draw
    assert interval(np.arange(1001.0)) == [25, 975]
