"""The questions are frozen, fit the knowledge base, and do not repeat each other."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from benchmark import SPLITS, questions
from conftest import ROOT
from kadry.knowledge import KnowledgeBase
from kadry.text import fold

# Written before the first method was tuned. A changed file is a new benchmark.
FROZEN = {
    "dev.jsonl": "89a9e005f6bdf043ca1e36ccc85ae1aec6e4de19550cb38326c67dd4625ef553",
    "test.jsonl": "cddeb19fa8ab350e1405a85341297018b2aa99e706b1d2e6cf9eaa6a3dd44826",
    "labels.jsonl": "f18d0990fe4db145a8f92d47075dafc0de9621e6f9b530886eb0a46f8ab4405e",
}


@pytest.mark.parametrize("name", FROZEN)
def test_the_questions_are_frozen(name: str) -> None:
    content = (ROOT / "evaluation" / name).read_bytes()
    assert hashlib.sha256(content).hexdigest() == FROZEN[name]


@pytest.mark.parametrize("split", SPLITS)
def test_every_right_answer_can_be_seen_by_the_person_who_asks(
    base: KnowledgeBase, split: str
) -> None:
    for question in questions(split):
        assert set(question.accept) <= set(base.view(question.company)), question.id
        assert bool(question.accept) == (question.kind == "entry"), question.id


@pytest.mark.parametrize("split", SPLITS)
def test_questions_for_the_other_company_have_an_answer_only_there(
    base: KnowledgeBase, split: str
) -> None:
    for question in questions(split):
        if question.kind == "other":
            assert question.topic not in base.view(question.company)
            assert question.topic in {entry.id for entry in base.entries()}


def test_no_question_is_in_both_sets_or_twice_in_one() -> None:
    seen = Counter((q.company, fold(q.text)) for split in SPLITS for q in questions(split))
    assert [text for text, times in seen.items() if times > 1] == []
    ids = Counter(question.id for split in SPLITS for question in questions(split))
    assert set(ids.values()) == {1}


def test_every_question_was_labelled_by_its_writer_and_by_a_reader() -> None:
    lines = (ROOT / "evaluation" / "labels.jsonl").read_text(encoding="utf-8").splitlines()
    labelled = [json.loads(line) for line in lines]
    assert [row["id"] for row in labelled] == [q.id for split in SPLITS for q in questions(split)]
    for row in labelled:
        assert set(row) == {"id", "writer", "reader", "third"}


def test_every_entry_is_asked_about(base: KnowledgeBase) -> None:
    asked = {entry for question in questions("test") for entry in question.accept}
    replaced = {entry.overrides for entry in base.entries() if entry.overrides}
    assert {entry.id for entry in base.entries()} - asked <= replaced
