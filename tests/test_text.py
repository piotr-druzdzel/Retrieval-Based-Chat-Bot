"""Plain forms of words, spelling repair and artificial typing mistakes."""

from __future__ import annotations

import random

import pytest

from kadry.noise import slip, slips
from kadry.spelling import Speller, one_slip_away
from kadry.text import fold, without_diacritics, words

SPELLER = Speller(
    ["Zaległy urlop z poprzedniego roku", "Czy zaległy urlop przepada?", "Kiedy jest wypłata?"]
)


def test_fold_keeps_letters_and_digits_only() -> None:
    assert fold("  Zaległy URLOP, 20-26 dni?! ") == "zalegly urlop 20 26 dni"
    assert words("Święto w sobotę") == ["swieto", "w", "sobote"]
    assert fold("?!") == ""


def test_without_diacritics_keeps_everything_else() -> None:
    assert without_diacritics("Zażółć gęślą JAŹŃ, Łódź!") == "Zazolc gesla JAZN, Lodz!"


@pytest.mark.parametrize(
    ("typed", "meant"),
    [
        ("zalegly urlop", "zaległy urlop"),  # diacritics
        ("zaelgly urlop", "zaległy urlop"),  # swapped letters
        ("zalegy urlop", "zaległy urlop"),  # a missing letter
        ("zaleggly urlop", "zaległy urlop"),  # an extra letter
        ("Zalwgly urlop?", "Zaległy urlop?"),  # a wrong letter; the capital and the mark stay
        ("kiedy wyplata", "kiedy wypłata"),
    ],
)
def test_repair(typed: str, meant: str) -> None:
    assert SPELLER.repair(typed) == meant


@pytest.mark.parametrize("text", ["kiey", "samochód służbowy", "2026", "", "???"])
def test_repair_leaves_short_and_unknown_words_alone(text: str) -> None:
    assert SPELLER.repair(text) == text


def test_the_more_frequent_word_wins() -> None:
    speller = Speller(["umowa umowa umowa", "umowy"])
    assert speller.repair("umowq") == "umowa"


def test_one_slip_away_does_not_contain_the_word() -> None:
    near = one_slip_away("rok")
    assert {"ro", "roki", "tok", "rko"} <= near
    assert "rok" not in near


def test_slips_repeat_with_the_same_seed_and_spare_short_words() -> None:
    text = "czy na tej umowie mam prawo do dodatku"
    damaged = slips(text, 1.0, random.Random(1))
    assert damaged == slips(text, 1.0, random.Random(1))
    changed = [a != b for a, b in zip(text.split(), damaged.split(), strict=True)]
    assert changed == [len(word) > 3 for word in text.split()]
    assert slips(text, 0.0, random.Random(1)) == text


def test_a_slip_keeps_the_first_letter() -> None:
    for seed in range(200):
        damaged = slip("wypłata", random.Random(seed))
        assert damaged != "wypłata"
        assert damaged[0] == "w"
        assert abs(len(damaged) - len("wypłata")) <= 1
