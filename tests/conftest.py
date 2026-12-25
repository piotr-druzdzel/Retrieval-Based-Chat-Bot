"""Shared pieces of the tests: the real knowledge base, a tiny one, and a stand-in for the model."""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from kadry.encoder import Matrix
from kadry.knowledge import Act, Company, Entry, KnowledgeBase, load
from kadry.law import LockedAct, load_lock
from kadry.text import fold

ROOT = Path(__file__).resolve().parents[1]


class FakeEncoder:
    """Turns a text into counts of its letter triples, so that no model has to be downloaded."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def encode(self, texts: Sequence[str]) -> Matrix:
        self.encoded += texts
        rows = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            padded = f"  {fold(text)}  "
            for i in range(len(padded) - 2):
                row[zlib.crc32(padded[i : i + 3].encode()) % 512] += 1
        return np.asarray(rows / np.linalg.norm(rows, axis=1, keepdims=True), dtype=np.float32)


def entry(
    entry_id: str,
    *questions: str,
    company: str | None = None,
    overrides: str | None = None,
    basis: tuple[str, ...] = ("KP art. 1",),
) -> Entry:
    """An entry with as little as the tests need."""
    return Entry(
        id=entry_id,
        title=f"Tytuł {entry_id}",
        scope=f"Zakres {entry_id}",
        answer=f"Zatwierdzona odpowiedź na temat {entry_id}.",
        questions=questions,
        basis=() if company else basis,
        overrides=overrides,
        category="Test",
        company=company,
    )


@pytest.fixture(scope="session")
def base() -> KnowledgeBase:
    return load(ROOT / "knowledge")


@pytest.fixture(scope="session")
def locked() -> dict[str, LockedAct]:
    return load_lock(ROOT / "knowledge")


@pytest.fixture
def small() -> KnowledgeBase:
    """Two companies: one has its own pay day, the other its own bus."""
    shared = [
        entry("wyplata", "Kiedy jest wypłata?", "Którego dnia przychodzi pensja?"),
        entry("urlop", "Ile mam dni urlopu?", "Ile urlopu przysługuje w roku?"),
        entry("choroba", "Kto płaci za zwolnienie lekarskie?", "Ile płacą na zwolnieniu?"),
    ]
    alfa = entry(
        "alfa-wyplata", "Czy pensja jest dziesiątego?", company="alfa", overrides="wyplata"
    )
    beta = entry(
        "beta-autobus", "O której odjeżdża autobus?", "Gdzie staje autobus?", company="beta"
    )
    return KnowledgeBase(
        shared={e.id: e for e in shared},
        companies={
            "alfa": Company("alfa", "Alfa", "firma do testów", "pokój 1", {alfa.id: alfa}),
            "beta": Company("beta", "Beta", "firma do testów", "pokój 2", {beta.id: beta}),
        },
        acts={
            "KP": Act(name="Kodeks", act="DU/1974/141", text="DU/1974/141/text/U/D19740141Lj.pdf")
        },
    )
