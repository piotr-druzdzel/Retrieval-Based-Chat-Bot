"""The ways to score a question, each on its own."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import FakeEncoder
from kadry.methods import Bm25, CharNgrams, Classifier, Embeddings, Hybrid, Method
from kadry.settings import METHODS, create, load_settings

TEXTS = [
    "Ile mam dni urlopu?",
    "Kiedy przepada zaległy urlop?",
    "Kiedy jest wypłata?",
    "Kto płaci za zwolnienie lekarskie?",
]
TOPICS = ["urlop", "zalegly", "wyplata", "choroba"]


def every_method() -> list[Method]:
    return [
        Bm25(),
        CharNgrams(),
        Classifier(CharNgrams()),
        Embeddings(FakeEncoder()),
        Hybrid(Embeddings(FakeEncoder()), CharNgrams(), 0.8),
    ]


@pytest.mark.parametrize("method", every_method(), ids=lambda method: type(method).__name__)
def test_every_method_finds_a_question_without_diacritics(method: Method) -> None:
    method.fit(TEXTS, TOPICS)
    scores = method.scores(["kiedy bedzie wyplata", "przepada mi zalegly urlop?"])
    assert scores.shape == (2, 4)
    assert scores.argmax(axis=1).tolist() == [2, 1]


@pytest.mark.parametrize("method", every_method(), ids=lambda method: type(method).__name__)
def test_a_question_with_no_known_word_does_not_fail(method: Method) -> None:
    method.fit(TEXTS, TOPICS)
    assert np.isfinite(method.scores(["xyz"])).all()


def test_bm25_prefers_the_rare_word_and_compares_beginnings() -> None:
    method = Bm25()
    method.fit(TEXTS, TOPICS)
    scores = method.scores(["kiedy zaległego urlopu"])[0]
    assert scores.argmax() == 1
    assert scores[1] > scores[2] > scores[3] == 0  # all three words, one frequent word, none


def test_bm25_scores_do_not_grow_with_the_length_of_the_question() -> None:
    method = Bm25()
    method.fit(TEXTS, TOPICS)
    short, long = method.scores(["wypłata", "wypłata samochód autobus lodówka"])[:, 2]
    assert short > long


def test_ngrams_survive_a_typing_mistake_that_breaks_the_word() -> None:
    words, pieces = Bm25(), CharNgrams()
    for method in (words, pieces):
        method.fit(TEXTS, TOPICS)
    assert words.scores(["wylpata"])[0].max() == 0
    assert pieces.scores(["wylpata"])[0].argmax() == 2


def test_the_classifier_gives_a_chance_to_every_topic() -> None:
    method = Classifier(CharNgrams())
    method.fit([*TEXTS, "Którego przychodzi pensja?"], [*TOPICS, "wyplata"])
    scores = method.scores(["kiedy wypłata"])[0]
    assert scores[2] == scores[4] == scores.max()  # two examples of one topic share its chance
    assert scores[:4].sum() == pytest.approx(1)


def test_embeddings_encode_only_what_is_new() -> None:
    encoder = FakeEncoder()
    method = Embeddings(encoder)
    method.fit(TEXTS, TOPICS)
    method.fit([*TEXTS, "Gdzie jest parking?"], [*TOPICS, "parking"])
    assert encoder.encoded == [*TEXTS, "Gdzie jest parking?"]


def test_the_hybrid_is_a_weighted_mean() -> None:
    model, ngrams = Embeddings(FakeEncoder()), CharNgrams()
    both = Hybrid(model, ngrams, 0.75)
    both.fit(TEXTS, TOPICS)
    question = ["ile urlopu"]
    expected = 0.75 * model.scores(question) + 0.25 * ngrams.scores(question)
    assert np.allclose(both.scores(question), expected)


@pytest.mark.parametrize("name", METHODS)
def test_every_method_of_the_benchmark_has_a_setting_and_can_be_built(name: str) -> None:
    setting = load_settings()[name]
    method = create(name, setting.parameters, FakeEncoder())
    method.fit(TEXTS, TOPICS)
    assert method.scores(["ile dni urlopu"])[0].argmax() == 0
    assert setting.policy.answer_at >= setting.policy.ask_at


def test_an_unknown_method_is_an_error() -> None:
    with pytest.raises(ValueError, match="choose one of"):
        create("magic", {})
