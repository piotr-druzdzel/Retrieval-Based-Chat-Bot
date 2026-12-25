"""One index for all companies: it finds the closest example questions that a company may see."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from kadry.knowledge import Entry, KnowledgeBase
from kadry.methods import Method, Scores
from kadry.spelling import Speller

CLOSEST = 2


@dataclass(frozen=True)
class Row:
    """An example question, the topic it leads to and the company it belongs to, if any."""

    text: str
    topic: str
    company: str | None


@dataclass(frozen=True)
class Hit:
    """An entry, how well it fits, and the example question that was closest."""

    entry: Entry
    score: float
    example: str


def rows_of(entry: Entry) -> list[Row]:
    """The example questions of an entry.

    A company's entry that replaces a shared one belongs to the topic of the shared one, so it is
    also found by the shared example questions.
    """
    topic = entry.overrides or entry.id
    return [Row(text, topic, entry.company) for text in entry.questions]


class Index:
    """All example questions of the knowledge base, scored by one method.

    An entry scores the mean of its `closest` best example questions: a single lucky match counts
    less than two that agree.
    """

    def __init__(
        self,
        base: KnowledgeBase,
        method: Method,
        closest: int = CLOSEST,
        repair: bool = True,
        rows: Sequence[Row] | None = None,
    ) -> None:
        self.method = method
        self.closest = closest
        self.repair = repair
        every = [row for entry in base.entries() for row in rows_of(entry)]
        self._build(base, every if rows is None else list(rows))

    def add(self, entry: Entry) -> None:
        """Make a new entry findable at once. No model is trained; only its own texts are read."""
        self._build(self.base.with_entry(entry), [*self.rows, *rows_of(entry)])

    def rank(self, question: str, company: str, top: int = 3) -> list[Hit]:
        """The best entries for one question of an employee of this company."""
        return self.rank_all([question], company, top)[0]

    def rank_all(self, questions: Sequence[str], company: str, top: int = 3) -> list[list[Hit]]:
        """The best entries for each question. Entries of other companies are never scored."""
        self.base.company(company)
        best, example = self.by_topic(self.scores(questions), company)
        entries = self._entries[company]
        result = []
        for row, scores in enumerate(best):
            hits = []
            for topic in np.argsort(-scores, kind="stable")[:top]:
                entry = entries[topic]
                if entry is not None:
                    text = self.rows[example[row, topic]].text
                    hits.append(Hit(entry, float(scores[topic]), text))
            result.append(hits)
        return result

    def scores(self, questions: Sequence[str]) -> Scores:
        """How alike each question and each example question are."""
        texts = [self.speller.repair(text) for text in questions] if self.repair else questions
        return self.method.scores(texts)

    def by_topic(self, scores: Scores, company: str) -> tuple[Scores, NDArray[np.intp]]:
        """The score of every topic for this company, and its closest example question."""
        best = np.full((len(scores), len(self.topics)), -np.inf)
        example = np.zeros((len(scores), len(self.topics)), dtype=np.intp)
        for topic, columns in self._columns[company].items():
            block = scores[:, columns]
            example[:, topic] = columns[block.argmax(axis=1)]
            size = min(self.closest, len(columns))
            best[:, topic] = np.partition(block, -size, axis=1)[:, -size:].mean(axis=1)
        return best, example

    def _build(self, base: KnowledgeBase, rows: list[Row]) -> None:
        self.base = base
        self.rows = rows
        self.topics = list(dict.fromkeys(row.topic for row in rows))
        self._columns: dict[str, dict[int, NDArray[np.intp]]] = {}
        self._entries: dict[str, list[Entry | None]] = {}
        for company in base.companies:
            view, replaced = base.view(company), base.replaced(company)
            self._entries[company] = [view.get(replaced.get(t, t)) for t in self.topics]
            columns: dict[str, list[int]] = {}
            for i, row in enumerate(rows):
                if row.company in (None, company):
                    columns.setdefault(row.topic, []).append(i)
            self._columns[company] = {
                i: np.array(columns[topic])
                for i, topic in enumerate(self.topics)
                if topic in columns
            }
        self.method.fit([row.text for row in rows], [row.topic for row in rows])
        self.speller = Speller(
            [*(row.text for row in rows), *(entry.answer for entry in base.entries())]
        )
