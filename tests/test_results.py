"""The published numbers follow from the published rankings."""

from __future__ import annotations

import pytest

from benchmark import SPLITS, load_predictions, load_result, questions, scored
from kadry.encoder import MODELS
from kadry.evaluation import rank_questions
from kadry.gaps import ALIKE
from kadry.index import CLOSEST, Index
from kadry.knowledge import KnowledgeBase
from kadry.settings import DEFAULT, METHODS, WITHOUT_MODEL, create, load_settings


def test_the_scores_can_be_recomputed(base: KnowledgeBase) -> None:
    assert scored(base) == load_result("benchmark.json")


def test_the_settings_are_the_tuned_ones() -> None:
    tuning = load_result("tuning.json")
    best = {row["method"]: row for row in tuning["best"]}
    assert set(best) == set(METHODS) == set(load_settings())
    for name, setting in load_settings().items():
        assert setting.parameters == best[name]["parameters"]
        assert vars(setting.policy) == best[name]["policy"]
    assert min(best.values(), key=lambda row: float(row["cost"]))["method"] == DEFAULT
    reading = min(tuning["readings"], key=lambda row: float(row["cost"]))
    assert (reading["repair"], reading["closest"]) == (True, CLOSEST)


@pytest.mark.parametrize("split", SPLITS)
def test_no_method_ranked_an_entry_of_the_other_company(base: KnowledgeBase, split: str) -> None:
    asked = questions(split)
    for rows in load_predictions()[split].values():
        for question, row in zip(asked, rows, strict=True):
            assert set(row.entries) <= set(base.view(question.company))
            assert list(row.scores) == sorted(row.scores, reverse=True)


@pytest.mark.parametrize("name", WITHOUT_MODEL)
def test_the_rankings_without_a_model_can_be_reproduced(base: KnowledgeBase, name: str) -> None:
    asked, published = questions("test"), load_predictions()["test"][name]
    again = rank_questions(Index(base, create(name, load_settings()[name].parameters)), asked)
    for new, old in zip(again, published, strict=True):
        assert new.scores == pytest.approx(old.scores, abs=1e-3)
    same = [new.entries[0] == old.entries[0] for new, old in zip(again, published, strict=True)]
    assert sum(same) >= 0.99 * len(asked)  # another processor may round differently


def test_the_groups_of_unanswered_questions_use_the_tuned_limit() -> None:
    gaps = load_result("experiments.json")["gaps"]
    assert {name: gaps[name]["alike"] for name in ALIKE} == ALIKE


def test_every_model_is_pinned_to_a_commit() -> None:
    for spec in MODELS.values():
        assert len(spec.revision) == 40
        assert spec.licence in ("MIT", "Apache-2.0")
