"""Bring text to one plain form, so that `Zaległy urlop?` and `zalegly urlop` look the same."""

from __future__ import annotations

import re
import unicodedata

_NOT_WORD = re.compile(r"[^0-9a-z]+")


def without_diacritics(text: str) -> str:
    """Replace Polish letters by their plain forms and keep everything else, upper case included."""
    plain = text.replace("ł", "l").replace("Ł", "L")
    decomposed = unicodedata.normalize("NFKD", plain)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def fold(text: str) -> str:
    """Lower case, no diacritics, and only letters and digits separated by single spaces."""
    return _NOT_WORD.sub(" ", without_diacritics(text).lower()).strip()


def words(text: str) -> list[str]:
    """The folded words of a text."""
    return fold(text).split()
