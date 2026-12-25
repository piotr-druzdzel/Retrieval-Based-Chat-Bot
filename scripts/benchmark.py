"""Tune every method on the development questions, run it on the test questions and score it.

    python scripts/benchmark.py tune      development questions only, writes results/tuning.json
                                          and the settings of the package
    python scripts/benchmark.py predict   ranks all questions, writes results/predictions.json
    python scripts/benchmark.py score     needs no model, writes results/benchmark.json

`tune` and `predict` need the embedding models (`make models`).
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kadry.encoder import MODELS, Encoder, Matrix, TransformerEncoder
from kadry.evaluation import (
    COSTS,
    Floats,
    Outcome,
    Question,
    Ranked,
    Table,
    auroc,
    bootstrap,
    curve,
    interval,
    load_questions,
    rank_questions,
    tune,
)
from kadry.index import CLOSEST, Index
from kadry.knowledge import KnowledgeBase, load
from kadry.policy import Policy
from kadry.settings import DEFAULT, METHODS, Parameters, create, load_settings
from kadry.text import fold, without_diacritics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SETTINGS = ROOT / "src" / "kadry" / "settings.json"
SPLITS = ("dev", "test")
WITHOUT_ANSWER = ("near", "far", "other")

GRID: dict[str, list[Parameters]] = {
    "bm25": [
        {"k1": 1.2, "b": b, "stem": stem}
        for stem, b in itertools.product((4, 5, 6, 99), (0.3, 0.75))
    ],
    "ngrams": [
        {"shortest": shortest, "longest": longest}
        for shortest, longest in ((2, 3), (2, 4), (3, 4), (2, 5), (3, 5))
    ],
}
# What the methods built on n-grams add to the best n-grams.
ON_NGRAMS: dict[str, list[Parameters]] = {
    "classifier": [{"penalty": penalty} for penalty in (0.1, 0.03, 0.01, 0.003, 0.001)],
    "hybrid": [{"weight": weight} for weight in (0.5, 0.6, 0.7, 0.8, 0.9)],
}
# Whether to repair the spelling, and how many of the closest examples count.
READINGS = tuple(itertools.product((False, True), (1, 2, 3)))


class Remembering:
    """An encoder that never encodes the same text twice, because the grid asks again and again."""

    def __init__(self, name: str) -> None:
        self._encoder: Encoder = TransformerEncoder(name)
        self._known: dict[str, NDArray[np.float32]] = {}

    def encode(self, texts: Sequence[str]) -> Matrix:
        new = [text for text in dict.fromkeys(texts) if text not in self._known]
        if new:
            self._known.update(zip(new, self._encoder.encode(new), strict=True))
        return np.stack([self._known[text] for text in texts])


def questions(split: str) -> list[Question]:
    return load_questions(ROOT / "evaluation" / f"{split}.jsonl")


def encoders() -> dict[str, Encoder]:
    return {name: Remembering(name) for name in MODELS}


def save(name: str, document: Any, indent: int | None = 1) -> None:
    text = json.dumps(document, ensure_ascii=False, indent=indent)
    (RESULTS / name).write_text(text + "\n", encoding="utf-8")


def load_result(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rounded(value: float) -> float:
    return round(float(value), 4)


# Tuning


def tune_all(base: KnowledgeBase) -> None:
    dev, models = questions("dev"), encoders()
    rows: list[dict[str, Any]] = []

    def attempt(name: str, parameters: Parameters, repair: bool, closest: int) -> None:
        method = create(name, parameters, models.get(name.partition("+")[0]))
        index = Index(base, method, closest=closest, repair=repair)
        table = Table(dev, rank_questions(index, dev))
        policy = tune(table)
        rows.append(
            {
                "method": name,
                "parameters": dict(parameters),
                "repair": repair,
                "closest": closest,
                "cost": rounded(table.cost(policy)),
                "first": rounded(table.first[table.has_answer].mean()),
                "policy": vars(policy),
            }
        )

    def best(name: str) -> dict[str, Any]:
        """The best parameters, with the repair and the two closest examples that Index uses."""
        usual = [r for r in rows if r["method"] == name and r["repair"] and r["closest"] == CLOSEST]
        return min(usual, key=lambda row: row["cost"])

    for name in METHODS:
        if name == "classifier" or "+" in name:
            ngrams = best("ngrams")["parameters"]
            added = ON_NGRAMS["hybrid" if "+" in name else name]
            choices = [{**extra, **ngrams} for extra in added]
        else:
            choices = [dict(parameters) for parameters in GRID.get(name, [{}])]
        for parameters in choices:
            for repair, closest in READINGS:
                attempt(name, parameters, repair, closest)
        print(name, best(name)["cost"], flush=True)

    def mean_cost(repair: bool, closest: int) -> float:
        costs = [r["cost"] for r in rows if (r["repair"], r["closest"]) == (repair, closest)]
        return rounded(np.mean(costs))

    # One rule for all methods: the reading with the lowest cost on average over all settings.
    means = [{"repair": r, "closest": c, "cost": mean_cost(r, c)} for r, c in READINGS]
    reading = min(means, key=lambda row: row["cost"])
    if (reading["repair"], reading["closest"]) != (True, CLOSEST):
        raise SystemExit(f"{reading} is best now, so the defaults of Index have to change")
    cheapest = min(METHODS, key=lambda name: best(name)["cost"])
    if cheapest != DEFAULT:
        raise SystemExit(f"{cheapest} is best now, so the default of the package has to change")

    chosen = [best(name) for name in METHODS]
    save("tuning.json", {"readings": means, "best": chosen, "tried": rows})
    settings = {
        row["method"]: {"parameters": row["parameters"], "policy": row["policy"]} for row in chosen
    }
    SETTINGS.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")


# Predictions


def predict_all(base: KnowledgeBase) -> None:
    models, settings = encoders(), load_settings()
    ids = [entry.id for entry in base.entries()]
    number = {name: i for i, name in enumerate(ids)}
    ranked: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
    for name in METHODS:
        method = create(name, settings[name].parameters, models.get(name.partition("+")[0]))
        index = Index(base, method)
        for split in SPLITS:
            ranked[split][name] = [
                [[number[entry] for entry in row.entries], [round(s, 5) for s in row.scores]]
                for row in rank_questions(index, questions(split))
            ]
        print(name, "ranked", flush=True)
    save("predictions.json", {"entries": ids, **ranked}, indent=None)


def load_predictions() -> dict[str, dict[str, list[Ranked]]]:
    document = load_result("predictions.json")
    ids = document["entries"]
    return {
        split: {
            name: [Ranked(tuple(ids[i] for i in best), tuple(scores)) for best, scores in rows]
            for name, rows in document[split].items()
        }
        for split in SPLITS
    }


# Scores


def shares(names: NDArray[np.str_]) -> dict[str, float]:
    """How often each outcome occurs."""
    counts = Counter(names.tolist())
    return {outcome.value: rounded(counts[outcome.value] / len(names)) for outcome in Outcome}


def by_kind(table: Table, policy: Policy) -> dict[str, dict[str, float]]:
    outcomes = table.outcomes(policy)
    groups = {"all": np.ones(len(outcomes), bool), "entry": table.has_answer}
    groups |= {kind: table.kind == kind for kind in WITHOUT_ANSWER}
    return {name: shares(outcomes[rows]) for name, rows in groups.items()}


def prices(table: Table, policy: Policy, costs: Mapping[Outcome, float] = COSTS) -> Floats:
    return np.array([costs[Outcome(name)] for name in table.outcomes(policy)])


def thinned(points: list[tuple[float, float]], size: int = 80) -> list[list[float]]:
    """Enough points of a curve to draw it."""
    rows = np.unique(np.linspace(0, len(points) - 1, size).astype(int))
    return [[rounded(x), rounded(y)] for x, y in (points[i] for i in rows)]


def middle(draws: Floats) -> list[float]:
    """The 95% interval, rounded."""
    return [rounded(end) for end in interval(draws)]


def score_all(base: KnowledgeBase) -> None:
    save("benchmark.json", scored(base))


def scored(base: KnowledgeBase) -> dict[str, Any]:
    """Every number of the benchmark, computed from the rankings alone."""
    asked = {split: questions(split) for split in SPLITS}
    ranked, settings = load_predictions(), load_settings()
    tables = {name: Table(asked["test"], ranked["test"][name]) for name in METHODS}
    first_table = next(iter(tables.values()))
    has_answer, kind = first_table.has_answer, first_table.kind
    names = list(METHODS)

    first = np.stack([tables[name].first for name in names])
    among = np.stack([tables[name].among for name in names])
    best = np.stack([tables[name].best for name in names])
    outcomes = np.stack([tables[name].outcomes(settings[name].policy) for name in names])
    answered = np.isin(outcomes, [Outcome.RIGHT.value, Outcome.WRONG.value])
    wrong = outcomes == Outcome.WRONG.value
    price = np.stack([prices(tables[name], settings[name].policy) for name in names])

    def measure(rows: NDArray[np.intp]) -> Floats:
        """All numbers of all methods for one draw of questions, one row per number."""
        known = rows[has_answer[rows]]
        numbers = [
            first[:, known].mean(axis=1),
            among[:, known].mean(axis=1),
            answered[:, rows].mean(axis=1),
            wrong[:, rows].sum(axis=1) / answered[:, rows].sum(axis=1),
            price[:, rows].mean(axis=1),
        ]
        for group in WITHOUT_ANSWER:
            unknown = rows[kind[rows] == group]
            numbers.append(np.array([auroc(scores[known], scores[unknown]) for scores in best]))
        return np.stack(numbers)

    keys = ["first", "among", "answered", "wrong_of_answered", "cost"]
    keys += [f"auroc_{group}" for group in WITHOUT_ANSWER]
    values = measure(np.arange(len(kind)))
    topics = [question.topic for question in asked["test"]]
    draws = bootstrap(topics, kind.tolist(), measure)

    methods: dict[str, Any] = {}
    for column, name in enumerate(names):
        numbers: dict[str, Any] = {}
        for row, key in enumerate(keys):
            numbers[key] = rounded(values[row, column])
            numbers[f"{key}_interval"] = middle(draws[:, row, column])
        numbers["outcomes"] = by_kind(tables[name], settings[name].policy)
        points = curve(tables[name])
        numbers["direct_answers"] = int(answered[column].sum())
        numbers["wrong_answers"] = int(wrong[column].sum())
        # As many answers as the policy gives, chosen by the best score and not by the lead.
        alone = points[numbers["direct_answers"] - 1][1]
        numbers["wrong_answers_by_score_alone"] = round(alone * numbers["direct_answers"])
        numbers["curve"] = thinned(points)
        methods[name] = numbers

    default = names.index(DEFAULT)
    versus: dict[str, Any] = {name: {} for name in names if name != DEFAULT}
    for column, name in enumerate(names):
        for row, key in enumerate(keys):
            if name in versus and key in ("first", "cost"):
                versus[name][key] = {
                    "difference": rounded(values[row, column] - values[row, default]),
                    "interval": middle(draws[:, row, column] - draws[:, row, default]),
                }

    return {
        "questions": describe(base, asked),
        "labels": agreement(),
        "methods": methods,
        "against_the_default": versus,
        "asking_back": asking_back(asked, ranked),
        "robustness": robustness(asked, ranked),
        "development": {
            name: on_development(Table(asked["dev"], ranked["dev"][name]), name) for name in METHODS
        },
        "mistakes": mistakes(asked["test"], ranked["test"][DEFAULT]),
    }


def describe(base: KnowledgeBase, asked: Mapping[str, list[Question]]) -> dict[str, Any]:
    entries = list(base.entries())
    examples = {fold(question) for entry in entries for question in entry.questions}
    return {
        "shared_entries": len(base.shared),
        "company_entries": {name: len(c.entries) for name, c in base.companies.items()},
        "overrides": sum(entry.overrides is not None for entry in entries),
        "example_questions": sum(len(entry.questions) for entry in entries),
        "splits": {
            split: {
                "questions": len(rows),
                "topics": len({question.topic for question in rows}),
                "kinds": dict(Counter(question.kind for question in rows)),
                "voices": dict(Counter(question.voice for question in rows)),
                "typed_unlike_correct": sum(q.text != q.clean for q in rows),
                "without_their_polish_letters": sum(
                    without_diacritics(q.text) == q.text and without_diacritics(q.clean) != q.clean
                    for q in rows
                ),
                "misspelt": sum(fold(q.text) != fold(q.clean) for q in rows),
                "several_right_answers": sum(len(q.accept) > 1 for q in rows),
                "not_sure": sum(not q.sure for q in rows),
                "same_as_an_example": sum(fold(q.text) in examples for q in rows),
            }
            for split, rows in asked.items()
        },
    }


def agreement() -> dict[str, Any]:
    """How often the writer of a question and an independent reader chose the same entry."""
    path = ROOT / "evaluation" / "labels.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    same = sum((row["reader"] or [None])[0] == row["writer"] for row in rows)
    return {
        "questions": len(rows),
        "same_first_choice": same,
        "share": rounded(same / len(rows)),
        "third_reader": sum(row["third"] is not None for row in rows),
    }


def asking_back(
    asked: Mapping[str, list[Question]], ranked: Mapping[str, Mapping[str, list[Ranked]]]
) -> dict[str, Any]:
    """The default with and without the right to ask back, each with thresholds of its own."""
    dev = Table(asked["dev"], ranked["dev"][DEFAULT])
    test = Table(asked["test"], ranked["test"][DEFAULT])
    result: dict[str, Any] = {}
    draws = {}
    topics, kinds = [q.topic for q in asked["test"]], test.kind.tolist()
    for name, ask in (("with", True), ("without", False)):
        policy = load_settings()[DEFAULT].policy if ask else tune(dev, ask=False)
        price = prices(test, policy)
        wrong = test.outcomes(policy) == Outcome.WRONG.value

        def measure(rows: NDArray[np.intp], price: Floats = price, wrong: Any = wrong) -> Floats:
            return np.array([price[rows].mean(), wrong[rows].mean()])

        draws[name] = bootstrap(topics, kinds, measure)
        result[name] = {
            "policy": {
                key: value if np.isfinite(value) else None for key, value in vars(policy).items()
            },
            "cost": rounded(price.mean()),
            "wrong": rounded(wrong.mean()),
            "outcomes": by_kind(test, policy),
        }
    difference = draws["without"] - draws["with"]
    result["without_minus_with"] = {
        "cost": rounded(result["without"]["cost"] - result["with"]["cost"]),
        "cost_interval": middle(difference[:, 0]),
        "wrong": rounded(result["without"]["wrong"] - result["with"]["wrong"]),
        "wrong_interval": middle(difference[:, 1]),
    }
    return result


def robustness(
    asked: Mapping[str, list[Question]], ranked: Mapping[str, Mapping[str, list[Ranked]]]
) -> dict[str, Any]:
    """Do the conclusions hold for other prices, for each writer and without doubtful labels?"""
    result: dict[str, Any] = {"cost_of_a_wrong_answer": {}, "first": {}}
    for wrong in (5, 10, 20):
        costs = COSTS | {Outcome.WRONG: wrong}
        result["cost_of_a_wrong_answer"][str(wrong)] = {}
        for name in METHODS:
            dev, test = (Table(asked[split], ranked[split][name]) for split in SPLITS)
            cost = test.cost(tune(dev, costs), costs)
            result["cost_of_a_wrong_answer"][str(wrong)][name] = rounded(cost)

    def right(name: str, i: int) -> bool:
        return ranked["test"][name][i].entries[0] in asked["test"][i].accept

    groups: dict[str, Callable[[Question], bool]] = {
        "short": lambda question: question.voice == "short",
        "story": lambda question: question.voice == "story",
        "sure": lambda question: question.sure,
    }
    for group, belongs in groups.items():
        rows = [i for i, q in enumerate(asked["test"]) if q.accept and belongs(q)]
        result["first"][group] = {"questions": len(rows)} | {
            name: rounded(np.mean([right(name, i) for i in rows])) for name in METHODS
        }
    return result


def on_development(table: Table, name: str) -> dict[str, float]:
    """The questions the thresholds were chosen on, to see how much changes with other voices."""
    names = table.outcomes(load_settings()[name].policy)
    direct = np.isin(names, [Outcome.RIGHT.value, Outcome.WRONG.value])
    return {
        "first": rounded(table.first[table.has_answer].mean()),
        "answered": rounded(direct.mean()),
        "wrong_of_answered": rounded((names == Outcome.WRONG.value).sum() / direct.sum()),
        "cost": rounded(prices(table, load_settings()[name].policy).mean()),
    }


def mistakes(asked: Sequence[Question], ranked: Sequence[Ranked]) -> list[dict[str, Any]]:
    """Every wrong answer of the default: the question, the entry it got and those it should get."""
    names = Table(asked, ranked).outcomes(load_settings()[DEFAULT].policy)
    return [
        {
            "question": question.id,
            "text": question.text,
            "given": row.entries[0],
            "right": list(question.accept),
            "written_for": question.topic,
        }
        for question, row, name in zip(asked, ranked, names, strict=True)
        if name == Outcome.WRONG.value
    ]


STEPS = {"tune": tune_all, "predict": predict_all, "score": score_all}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]](load(ROOT / "knowledge"))
