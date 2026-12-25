"""Repair a question with the words of the knowledge base itself.

Employees type `zalegly urlpo` and mean `zaległy urlop`. Embedding models were trained on correctly
spelt text and lose their way, so every word that is unknown but only one slip away from a word of
the knowledge base is replaced by it, and missing diacritics are put back.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from string import ascii_lowercase

from kadry.text import fold

WORD = re.compile(r"[^\W\d_]+")
SHORTEST = 5  # shorter words have too many neighbours


class Speller:
    """Knows how the words of some correct texts are spelt."""

    def __init__(self, texts: Iterable[str]) -> None:
        spellings: defaultdict[str, Counter[str]] = defaultdict(Counter)
        for text in texts:
            for word in WORD.findall(text):
                spellings[fold(word)][word.lower()] += 1
        self._frequency = {plain: found.total() for plain, found in spellings.items()}
        self._usual = {plain: found.most_common(1)[0][0] for plain, found in spellings.items()}

    def repair(self, text: str) -> str:
        """Replace missing diacritics and single slips; leave unknown words as they are."""
        return WORD.sub(lambda match: self._word(match[0]), text)

    def _word(self, word: str) -> str:
        plain = fold(word)
        if plain not in self._usual:
            close = [other for other in one_slip_away(plain) if other in self._usual]
            if len(plain) < SHORTEST or not close:
                return word
            plain = max(close, key=lambda other: (self._frequency[other], other))
        usual = self._usual[plain]
        return usual.capitalize() if word[0].isupper() else usual


def one_slip_away(word: str) -> set[str]:
    """Every string that differs by one missing, extra, wrong or swapped letter."""
    cuts = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    missing = {a + letter + b for a, b in cuts for letter in ascii_lowercase}
    extra = {a + b[1:] for a, b in cuts if b}
    wrong = {a + letter + b[1:] for a, b in cuts if b for letter in ascii_lowercase}
    swapped = {a + b[1] + b[0] + b[2:] for a, b in cuts if len(b) > 1}
    return (missing | extra | wrong | swapped) - {word}
