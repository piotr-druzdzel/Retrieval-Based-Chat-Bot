"""The log of questions without an answer and the groups an editor sees."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from kadry.gaps import GapLog, Unanswered, b_cubed, group, report, scrub, similarity
from kadry.methods import CharNgrams

TEXTS = [
    "czy dostane trzynastke",
    "zaswiadczenie o zarobkach",
    "kiedy trzynastka",
    "czy trzynastka jest dla wszystkich",
    "potrzebuje zaswiadczenia o zarobkach",
]


def test_the_log_keeps_the_question_but_no_addresses_and_long_numbers(tmp_path: Path) -> None:
    log = GapLog(tmp_path / "new folder" / "gaps.jsonl")
    assert log.read() == []
    log.add("alfa", "piszcie na jan@example.com albo 000 000 000, chodzi o żłobek", "urlop")
    log.add("beta", "czy 13 pensja będzie 24 grudnia 2026?", "wyplata")
    today = date.today().isoformat()
    assert log.read() == [
        Unanswered(today, "alfa", "piszcie na [e-mail] albo [numer], chodzi o żłobek", "urlop"),
        Unanswered(today, "beta", "czy 13 pensja będzie 24 grudnia 2026?", "wyplata"),
    ]


@pytest.mark.parametrize(
    "number", ["12345678901", "000-000-000", "+48 000 000 000", "07700 900123", "12 345 67"]
)
def test_long_numbers_are_hidden(number: str) -> None:
    assert not set("0123456789") & set(scrub(f"mój numer to {number}, proszę o telefon"))


def test_questions_about_the_same_thing_end_up_together() -> None:
    groups = group(TEXTS, CharNgrams(), alike=0.2)
    assert [sorted(rows) for rows in groups] == [[0, 2, 3], [1, 4]]  # the largest group first


def test_the_most_typical_question_stands_for_its_group() -> None:
    texts = ["zaswiadczenie", "zaswiadczenie o zarobkach", "zaswiadczenie o zarobkach do banku"]
    assert group(texts, CharNgrams(), alike=0)[0][0] == 1


def test_the_limit_decides_how_many_groups_there_are() -> None:
    assert len(group(TEXTS, CharNgrams(), alike=1.0)) == len(TEXTS)
    assert len(group(TEXTS, CharNgrams(), alike=0.0)) == 1
    assert group(TEXTS[:1], CharNgrams(), alike=0.5) == [[0]]
    assert group([], CharNgrams(), alike=0.5) == []


def test_similarity_is_symmetric_and_between_zero_and_one() -> None:
    likeness = similarity(TEXTS, CharNgrams())
    assert (likeness == likeness.T).all()
    assert (likeness.diagonal() == 1).all()
    assert likeness.min() >= 0


def test_b_cubed() -> None:
    topics = ["a", "a", "b", "b"]
    assert b_cubed([[0, 1], [2, 3]], topics) == (1, 1)
    assert b_cubed([[0, 1, 2, 3]], topics) == (0.5, 1)  # everything in one group
    assert b_cubed([[0], [1], [2], [3]], topics) == (1, 0.5)  # everybody alone


def test_the_report_shows_each_question_once() -> None:
    texts = [*TEXTS, "Kiedy trzynastka?"]
    rows = [Unanswered("2026-01-02", "alfa", text, "wyplata") for text in texts]
    rows[1] = Unanswered("2026-01-02", "beta", TEXTS[1], "pit-11")
    lines = report(rows, CharNgrams(), alike=0.2).splitlines()
    assert lines[0] == "6 questions without an answer, 2 subjects"
    assert lines[2].startswith("4 x ")
    assert lines[2].endswith("[alfa; near wyplata]")
    assert sum("kiedy trzynastka" in line.lower() for line in lines) == 1
    assert any("[alfa, beta; near" in line for line in lines)
    alone = report(rows[:1], CharNgrams(), alike=0.2)
    assert alone.startswith("1 question without an answer, 1 subject\n")
