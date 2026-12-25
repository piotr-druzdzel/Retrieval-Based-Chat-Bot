"""Experiments around the benchmark, written to results/experiments.json.

    python scripts/experiments.py                 all of them, a few minutes
    python scripts/experiments.py typing speed    only these

Every threshold is tuned on the development questions, every number comes from the test questions.
The embedding models are needed (`make models`).
"""

from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchmark import (
    RESULTS,
    ROOT,
    encoders,
    load_result,
    middle,
    prices,
    questions,
    rounded,
    save,
)
from kadry.encoder import MODELS, Encoder, TransformerEncoder
from kadry.evaluation import (
    Floats,
    Outcome,
    Table,
    bootstrap,
    rank_questions,
    tune,
)
from kadry.gaps import ALIKE, Unanswered, b_cubed, group, report, similarity
from kadry.index import CLOSEST, Index, Row, rows_of
from kadry.knowledge import KnowledgeBase, load
from kadry.methods import Method
from kadry.noise import slips
from kadry.policy import Policy
from kadry.settings import DEFAULT, METHODS, WITHOUT_MODEL, create, load_settings
from kadry.text import without_diacritics

MODEL = DEFAULT.partition("+")[0]
Models = Mapping[str, Encoder]


def method(name: str, models: Models) -> Method:
    return create(name, load_settings()[name].parameters, models.get(name.partition("+")[0]))


def tuned(index: Index, split: str) -> tuple[Table, Policy]:
    """The questions of a split, ranked, and the thresholds that the development questions give."""
    dev = questions("dev")
    policy = tune(Table(dev, rank_questions(index, dev)))
    asked = questions(split)
    return Table(asked, rank_questions(index, asked)), policy


def first(table: Table) -> float:
    return float(table.first[table.has_answer].mean())


def among(table: Table) -> float:
    return float(table.among[table.has_answer].mean())


def wrong(table: Table, policy: Policy) -> float:
    return float((table.outcomes(policy) == Outcome.WRONG.value).mean())


# What each step of the default adds


def steps(base: KnowledgeBase, models: Models, split: str) -> list[dict[str, Any]]:
    plan = (
        ("model", MODEL, False, 1),
        ("repair", MODEL, True, 1),
        ("two examples", MODEL, True, CLOSEST),
        ("n-grams", DEFAULT, True, CLOSEST),
    )
    asked = questions(split)
    topics, kinds = [q.topic for q in asked], [q.kind for q in asked]
    result: list[dict[str, Any]] = []
    before = None
    for step, name, repair, closest in plan:
        table, policy = tuned(
            Index(base, method(name, models), closest=closest, repair=repair), split
        )
        price = prices(table, policy)
        row = {
            "step": step,
            "first": rounded(first(table)),
            "among": rounded(among(table)),
            "wrong": rounded(wrong(table, policy)),
            "cost": rounded(price.mean()),
        }
        if before is not None:
            saved = before - price

            def mean(rows: NDArray[np.intp], saved: Floats = saved) -> Floats:
                return np.array(saved[rows].mean())

            draws = bootstrap(topics, kinds, mean)
            row["saved"] = rounded(saved.mean())
            row["saved_interval"] = middle(draws)
        before = price
        result.append(row)
    return result


# Typing mistakes and missing diacritics


def typing(base: KnowledgeBase, models: Models, split: str) -> dict[str, Any]:
    asked = [question for question in questions(split) if question.accept]
    levels: dict[str, list[list[str]]] = {
        "as typed": [[question.text for question in asked]],
        "correct": [[question.clean for question in asked]],
        "no diacritics": [[without_diacritics(question.clean) for question in asked]],
    }
    for share in (0.2, 0.4):
        levels[f"no diacritics, slips in {share:.0%} of the words"] = [
            [slips(text, share, rng) for text in levels["no diacritics"][0]]
            for rng in map(random.Random, range(3))
        ]
    result: dict[str, Any] = {"questions": len(asked), "first": {}}
    for name in ("bm25", "ngrams", "classifier", MODEL, DEFAULT):
        for repair in (False, True):
            index = Index(base, method(name, models), repair=repair)
            result["first"][f"{name}, {'repaired' if repair else 'raw'}"] = {
                level: rounded(
                    np.mean([first(Table(asked, rank_questions(index, asked, t))) for t in texts])
                )
                for level, texts in levels.items()
            }
    return result


# How many example questions an entry needs


def examples(base: KnowledgeBase, models: Models, split: str) -> dict[str, Any]:
    warnings.filterwarnings("ignore", message="The number of unique classes")  # one example each
    result: dict[str, Any] = {}
    for name in ("ngrams", "classifier", MODEL, DEFAULT):
        result[name] = {}
        for size in (1, 2, 3, 4, 6, 8):
            runs = []
            for seed in range(5 if size < 8 else 1):
                rng = random.Random(seed)
                rows: list[Row] = []
                for entry in base.entries():
                    every = rows_of(entry)
                    rows += rng.sample(every, min(size, len(every)))
                table, policy = tuned(Index(base, method(name, models), rows=rows), split)
                runs.append((first(table), among(table), table.cost(policy)))
            means = np.mean(runs, axis=0)
            result[name][str(size)] = {
                "first": rounded(means[0]),
                "among": rounded(means[1]),
                "cost": rounded(means[2]),
                "runs": len(runs),
            }
    return result


# A missing entry, and the same questions after it was added


def additions(base: KnowledgeBase, models: Models, split: str) -> dict[str, Any]:
    policy = load_settings()[DEFAULT].policy
    asked = questions(split)
    before: list[str] = []
    after: list[str] = []
    entries = 0
    for entry in base.entries():
        if entry.overrides:
            continue  # it goes together with the shared entry it replaces
        own = [e for e in base.entries() if e.overrides == entry.id]
        gone = {entry.id, *(e.id for e in own)}
        rows = [q for q in asked if q.accept and set(q.accept) <= gone]
        if not rows:
            continue
        entries += 1
        index = Index(base.without([entry.id]), method(DEFAULT, models))
        without = [replace(q, accept=()) for q in rows]  # nothing in the base answers them now
        before += Table(without, rank_questions(index, without)).outcomes(policy).tolist()
        for added in (entry, *own):
            index.add(added)
        after += Table(rows, rank_questions(index, rows)).outcomes(policy).tolist()

    def share(names: Sequence[str]) -> dict[str, float]:
        return {name: rounded(count / len(names)) for name, count in Counter(names).items()}

    return {
        "entries": entries,
        "questions": len(before),
        "before": share(before),
        "after": share(after),
        "milliseconds_to_add": {
            name: adding_time(base, name) for name in ("ngrams", "classifier", DEFAULT)
        },
    }


def adding_time(base: KnowledgeBase, name: str) -> float:
    """Median time to add an entry, with a model that has not seen its questions yet."""
    new = [entry for entry in base.shared.values() if not overridden(base, entry.id)][:20]
    index = Index(base.without([entry.id for entry in new]), method(name, {}))
    times = []
    for entry in new:
        start = time.perf_counter()
        index.add(entry)
        times.append(time.perf_counter() - start)
    return round(1000 * float(np.median(times)), 1)


def overridden(base: KnowledgeBase, entry_id: str) -> bool:
    return any(entry.overrides == entry_id for entry in base.entries())


# Grouping the questions without an answer

UNCOVERED = (
    ("zawias", "czy dostane trzynastke?"),
    ("latarnia", "kiedy wyplacaja trzynastke?"),
    ("zawias", "trzynasta pensja, komu przysluguje?"),
    ("latarnia", "potrzebuje zaswiadczenia o zarobkach do kredytu"),
    ("zawias", "kto wystawi mi zaswiadczenie o zarobkach dla banku?"),
    ("latarnia", "zaswiadczenie do kredytu hipotecznego, jak dostac?"),
    ("latarnia", "czy moge przyjsc do biura z psem?"),
    ("latarnia", "pies w biurze, mozna?"),
    ("zawias", "zaliczka na poczet pensji, da sie?"),
    ("zawias", "chce wziac zaliczke z wyplaty"),
)


def gaps(base: KnowledgeBase, models: Models, split: str) -> dict[str, Any]:
    speller = Index(base, method("ngrams", {})).speller

    def unanswered(name: str) -> tuple[list[str], list[str]]:
        rows = [question for question in questions(name) if not question.accept]
        return [speller.repair(q.text) for q in rows], [q.topic for q in rows]

    def quality(name: str, chosen: Method, alike: float) -> tuple[float, float, int]:
        texts, topics = unanswered(name)
        groups = group(texts, chosen, alike)
        return *b_cubed(groups, topics), len(groups)

    def harmonic(pair: tuple[float, float, int]) -> float:
        return 2 * pair[0] * pair[1] / (pair[0] + pair[1])

    result: dict[str, Any] = {}
    for name in ("ngrams", MODEL, DEFAULT):
        chosen = method(name, models)
        tried = {a / 100: harmonic(quality("dev", chosen, a / 100)) for a in range(10, 96, 2)}
        alike = max(tried, key=lambda a: tried[a])
        texts, topics = unanswered(split)
        purity, completeness, groups = quality(split, chosen, alike)
        result[name] = {
            "alike": alike,
            "purity": rounded(purity),
            "completeness": rounded(completeness),
            "groups": groups,
            "questions": len(texts),
            "topics": len(set(topics)),
        }
        if name in ALIKE and ALIKE[name] != alike:
            raise SystemExit(f"ALIKE[{name!r}] in kadry.gaps has to be {alike}")
    index = Index(base, method(DEFAULT, models))
    rows = [
        Unanswered("", company, text, index.rank(text, company, top=1)[0].entry.id)
        for company, text in UNCOVERED
    ]
    result["example"] = report(rows, method(DEFAULT, models), ALIKE[DEFAULT])
    texts, topics = unanswered("dev")
    likeness = similarity(texts, method(DEFAULT, models))
    same = np.array([[a == b for b in topics] for a in topics])
    np.fill_diagonal(same, False)
    result["mean_likeness_on_dev"] = {
        "same topic": rounded(likeness[same].mean()),
        "other topics": rounded(likeness[~same & ~np.eye(len(texts), dtype=bool)].mean()),
    }
    return result


# Time


def speed(base: KnowledgeBase, models: Models, split: str) -> dict[str, Any]:
    asked = questions(split)[:220]
    result: dict[str, Any] = {"machine": machine(), "threads": 4, "questions": 200, "methods": {}}
    for name in METHODS:
        start = time.perf_counter()
        real = {} if name in WITHOUT_MODEL else {name.partition("+")[0]: load_model(name)}
        loaded = time.perf_counter()
        index = Index(base, method(name, real))
        built = time.perf_counter()
        times = []
        for question in asked:
            begin = time.perf_counter()
            index.rank(question.text, question.company)
            times.append(1000 * (time.perf_counter() - begin))
        times = times[20:]  # the first questions warm the caches up
        result["methods"][name] = {
            "load_seconds": round(loaded - start, 2),
            "index_seconds": round(built - loaded, 2),
            "median_ms": round(float(np.median(times)), 1),
            "p95_ms": round(float(np.percentile(times, 95)), 1),
            "download_mb": 0 if name in WITHOUT_MODEL else MODELS[name.partition("+")[0]].megabytes,
        }
    return result


def load_model(name: str) -> Encoder:
    return TransformerEncoder(name.partition("+")[0])


def machine() -> str:
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    return platform.processor() or platform.machine()


EXPERIMENTS: dict[str, Callable[[KnowledgeBase, Models, str], Any]] = {
    "steps": steps,
    "typing": typing,
    "examples": examples,
    "additions": additions,
    "gaps": gaps,
    "speed": speed,
}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(EXPERIMENTS)
    if unknown := [name for name in wanted if name not in EXPERIMENTS]:
        raise SystemExit(f"unknown: {', '.join(unknown)}\n{__doc__}")
    path = RESULTS / "experiments.json"
    results = load_result(path.name) if path.exists() else {}
    knowledge, shared_models = load(ROOT / "knowledge"), encoders()
    for experiment in wanted:
        began = time.perf_counter()
        results[experiment] = EXPERIMENTS[experiment](knowledge, shared_models, "test")
        save(path.name, {name: results[name] for name in EXPERIMENTS if name in results})
        print(f"{experiment}: {time.perf_counter() - began:.0f} s", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=1)[:2000])
