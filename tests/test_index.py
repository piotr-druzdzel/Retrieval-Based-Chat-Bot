"""The index: company isolation, replaced entries, the mean of two examples, and new entries."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from benchmark import questions
from conftest import FakeEncoder, entry
from kadry.index import Index
from kadry.knowledge import KnowledgeBase
from kadry.methods import Bm25, CharNgrams, Classifier, Embeddings, Hybrid, Method


def like_the_default() -> Method:
    return Hybrid(Embeddings(FakeEncoder()), CharNgrams(), 0.8)


def test_every_company_gets_its_own_answer_to_the_same_question(small: KnowledgeBase) -> None:
    index = Index(small, CharNgrams())
    assert index.rank("kiedy jest wyplata?", "alfa")[0].entry.id == "alfa-wyplata"
    assert index.rank("kiedy jest wyplata?", "beta")[0].entry.id == "wyplata"


def test_a_question_only_the_other_company_answers_finds_nothing_of_it(
    small: KnowledgeBase,
) -> None:
    index = Index(small, CharNgrams())
    assert index.rank("gdzie staje autobus?", "beta")[0].entry.id == "beta-autobus"
    for hit in index.rank("gdzie staje autobus?", "alfa", top=99):
        assert hit.entry.company in (None, "alfa")
        assert "autobus" not in hit.example


@pytest.mark.parametrize("method", [CharNgrams, Bm25, like_the_default])
def test_no_test_question_ever_reaches_an_entry_of_the_other_company(
    base: KnowledgeBase, method: Callable[[], Method]
) -> None:
    """All test questions, asked by employees of both companies, with every entry in the list."""
    index = Index(base, method())
    texts = [question.text for question in questions("test")]
    own = {
        question
        for company in base.companies.values()
        for e in company.entries.values()
        for question in e.questions
    }
    for company in base.companies:
        view = base.view(company)
        allowed = {question for e in view.values() for question in e.questions}
        allowed |= {question for e in base.shared.values() for question in e.questions}
        for hits in index.rank_all(texts, company, top=len(view)):
            assert {hit.entry.id for hit in hits} == set(view)
            assert not {hit.example for hit in hits} & (own - allowed)


def test_a_company_entry_is_also_found_by_the_shared_examples(small: KnowledgeBase) -> None:
    index = Index(small, CharNgrams())
    best = index.rank("którego dnia przychodzi pensja", "alfa")[0]
    assert best.entry.id == "alfa-wyplata"
    assert best.example == "Którego dnia przychodzi pensja?"


def test_an_entry_scores_the_mean_of_its_two_best_examples(small: KnowledgeBase) -> None:
    index = Index(small, CharNgrams(), closest=2, repair=False)
    scores = index.scores(["ile dni urlopu"])[0]
    own = [score for row, score in zip(index.rows, scores, strict=True) if row.topic == "urlop"]
    assert index.rank("ile dni urlopu", "beta")[0].score == pytest.approx(np.mean(own))
    single = Index(small, CharNgrams(), closest=1, repair=False)
    assert single.rank("ile dni urlopu", "beta")[0].score == pytest.approx(max(own))


def test_the_index_repairs_the_spelling(small: KnowledgeBase) -> None:
    index = Index(small, CharNgrams())
    raw = Index(small, CharNgrams(), repair=False)
    assert (index.scores(["kiedy wyplta"]) == raw.scores(["kiedy wypłata"])).all()


@pytest.mark.parametrize("method", [like_the_default, CharNgrams, lambda: Classifier(CharNgrams())])
def test_adding_an_entry_equals_building_the_index_with_it(
    small: KnowledgeBase, method: Callable[[], Method]
) -> None:
    new = entry("parking", "Gdzie mogę zaparkować?", "Czy jest parking?")
    grown = Index(small, method())
    assert "parking" not in {hit.entry.id for hit in grown.rank("jest parking?", "beta", top=99)}
    grown.add(new)
    built = Index(small.with_entry(new), method())
    assert grown.rank("jest parking?", "beta")[0].entry == new
    # The rows stand in another order, but every entry has the same score.
    for company in small.companies:
        first, second = (
            {h.entry.id: h.score for h in index.rank("jest parking?", company, top=99)}
            for index in (grown, built)
        )
        assert first == pytest.approx(second)


def test_an_entry_added_for_one_company_stays_with_it(small: KnowledgeBase) -> None:
    index = Index(small, CharNgrams())
    index.add(entry("alfa-basen", "Czy firma ma basen?", company="alfa"))
    assert index.rank("czy jest basen?", "alfa")[0].entry.id == "alfa-basen"
    assert "alfa-basen" not in {h.entry.id for h in index.rank("czy jest basen?", "beta", top=99)}
