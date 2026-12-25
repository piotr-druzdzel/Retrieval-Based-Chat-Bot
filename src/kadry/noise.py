"""Damage a question the way fast typing on a phone does."""

from __future__ import annotations

import random

from kadry.spelling import WORD

ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
NEIGHBOURS = {
    letter: row[max(0, i - 1) : i] + row[i + 1 : i + 2]
    for row in ROWS
    for i, letter in enumerate(row)
}


def slips(text: str, share: float, rng: random.Random) -> str:
    """Give each word of four letters or more one slip with the chance `share`."""

    def damage(word: str) -> str:
        return slip(word, rng) if len(word) > 3 and rng.random() < share else word

    return WORD.sub(lambda match: damage(match[0]), text)


def slip(word: str, rng: random.Random) -> str:
    """One missing, doubled, swapped or neighbouring letter. The first letter stays."""
    i = rng.randrange(1, len(word))
    kind = rng.choice(("missing", "doubled", "swapped", "neighbour"))
    if kind == "missing":
        return word[:i] + word[i + 1 :]
    if kind == "doubled":
        return word[:i] + word[i] + word[i:]
    if kind == "swapped" and i + 1 < len(word) and word[i] != word[i + 1]:
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    near = NEIGHBOURS.get(word[i].lower())
    return word[:i] + rng.choice(near) + word[i + 1 :] if near else word[:i] + word[i + 1 :]
