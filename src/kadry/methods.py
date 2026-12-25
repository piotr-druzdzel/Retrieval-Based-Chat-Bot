"""Ways to score a question against the texts of the index, from word counts to embeddings.

Every method gets the texts with the topic each of them belongs to, and returns one score per
question and text. What happens with the scores is the same for all of them, see `kadry.index`.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from kadry.encoder import Encoder, Matrix
from kadry.text import fold, words

Scores = NDArray[np.float64]


class Method(Protocol):
    """Anything that can score questions against known texts."""

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        """Learn the texts. Called again, with all texts, when an entry is added."""
        ...

    def scores(self, questions: Sequence[str]) -> Scores:
        """One row per question, one column per text; higher means more alike."""
        ...


class Bm25:
    """The classic of keyword search: rare words in common count more than frequent ones.

    Polish words change their endings, so they are compared by their first letters. The sum is
    divided by the best sum the question could reach, which makes scores of short and long
    questions comparable.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.3, stem: int = 5) -> None:
        self.k1, self.b, self.stem = k1, b, stem

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        documents = [Counter(self._tokens(text)) for text in texts]
        lengths = np.array([sum(document.values()) for document in documents], dtype=float)
        frequency = Counter(token for document in documents for token in document)
        self._rarity = {
            token: math.log(1 + (len(texts) - count + 0.5) / (count + 0.5))
            for token, count in frequency.items()
        }
        self._unseen = math.log(1 + (len(texts) + 0.5) / 0.5)
        damping = self.k1 * (1 - self.b + self.b * lengths / max(lengths.mean(), 1.0))
        self._weights: dict[str, NDArray[np.float64]] = {}
        for token in frequency:
            counts = np.array([document[token] for document in documents], dtype=float)
            self._weights[token] = counts * (self.k1 + 1) / (counts + damping)
        self._size = len(texts)

    def scores(self, questions: Sequence[str]) -> Scores:
        result = np.zeros((len(questions), self._size))
        for row, question in enumerate(questions):
            tokens = set(self._tokens(question))
            best = sum(self._rarity.get(token, self._unseen) for token in tokens)
            for token in tokens & self._rarity.keys():
                result[row] += self._rarity[token] * self._weights[token] / best
        return result

    def _tokens(self, text: str) -> list[str]:
        return [word[: self.stem] for word in words(text)]


class CharNgrams:
    """Compares short pieces of words, which survive typing mistakes and grammatical endings."""

    def __init__(self, shortest: int = 3, longest: int = 4) -> None:
        self.vectorizer: Any = TfidfVectorizer(
            analyzer="char_wb",
            preprocessor=fold,
            ngram_range=(shortest, longest),
            sublinear_tf=True,
        )

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        self._matrix: Any = self.vectorizer.fit_transform(texts)

    def scores(self, questions: Sequence[str]) -> Scores:
        product: Any = self.vectorizer.transform(questions) @ self._matrix.T
        return np.asarray(product.toarray(), dtype=np.float64)


class Classifier:
    """Logistic regression on the same pieces of words: one class per topic, trained in advance."""

    def __init__(self, ngrams: CharNgrams, penalty: float = 0.01) -> None:
        self._vectorizer = ngrams.vectorizer
        self._model: Any = LogisticRegression(alpha=penalty, max_iter=2000)

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        features = self._vectorizer.fit_transform(texts)
        self._model.fit(features, list(topics))
        column = {topic: i for i, topic in enumerate(self._model.classes_)}
        self._columns = [column[topic] for topic in topics]

    def scores(self, questions: Sequence[str]) -> Scores:
        chances = self._model.predict_proba(self._vectorizer.transform(questions))
        return np.asarray(chances[:, self._columns], dtype=np.float64)


class Embeddings:
    """Compares meanings: the cosine between the vectors of a sentence-embedding model."""

    def __init__(self, encoder: Encoder) -> None:
        self._encoder = encoder
        self._known: dict[str, Matrix] = {}

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        """Encode only the texts that are new, so that adding an entry takes milliseconds."""
        new = [text for text in dict.fromkeys(texts) if text not in self._known]
        if new:
            self._known.update(zip(new, self._encoder.encode(new), strict=True))
        self._matrix = np.stack([self._known[text] for text in texts])

    def scores(self, questions: Sequence[str]) -> Scores:
        return np.asarray(self._encoder.encode(questions) @ self._matrix.T, dtype=np.float64)


class Hybrid:
    """A weighted mean of two methods."""

    def __init__(self, first: Method, second: Method, weight: float) -> None:
        self._first, self._second, self._weight = first, second, weight

    def fit(self, texts: Sequence[str], topics: Sequence[str]) -> None:
        self._first.fit(texts, topics)
        self._second.fit(texts, topics)

    def scores(self, questions: Sequence[str]) -> Scores:
        first, second = self._first.scores(questions), self._second.scores(questions)
        return self._weight * first + (1 - self._weight) * second
