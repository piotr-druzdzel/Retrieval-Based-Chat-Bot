"""The methods of the benchmark by name, with the parameters and thresholds tuned for each.

`settings.json` is written by `scripts/benchmark.py tune`, which looks at the development questions
only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files

from kadry.encoder import MODELS, Encoder, TransformerEncoder
from kadry.methods import Bm25, CharNgrams, Classifier, Embeddings, Hybrid, Method
from kadry.policy import Policy

WITHOUT_MODEL = ("bm25", "ngrams", "classifier")
METHODS = (*WITHOUT_MODEL, *MODELS, *(f"{model}+ngrams" for model in MODELS))
DEFAULT = "mmlw-roberta-base+ngrams"

Parameters = Mapping[str, float]


@dataclass(frozen=True)
class Setting:
    """How a method is run and when it answers, asks back or declines."""

    parameters: Parameters
    policy: Policy


def load_settings() -> dict[str, Setting]:
    """The tuned setting of every method."""
    text = (files("kadry") / "settings.json").read_text(encoding="utf-8")
    return {
        name: Setting(row["parameters"], Policy(**row["policy"]))
        for name, row in json.loads(text).items()
    }


def create(name: str, parameters: Parameters, encoder: Encoder | None = None) -> Method:
    """Build a method by its name. `encoder` takes the place of the model, for example in tests."""
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}, choose one of: {', '.join(METHODS)}")
    if name == "bm25":
        return Bm25(k1=parameters["k1"], b=parameters["b"], stem=int(parameters["stem"]))
    if name in MODELS:
        return Embeddings(encoder or TransformerEncoder(name))
    ngrams = CharNgrams(int(parameters["shortest"]), int(parameters["longest"]))
    if name == "ngrams":
        return ngrams
    if name == "classifier":
        return Classifier(ngrams, parameters["penalty"])
    model = name.removesuffix("+ngrams")
    return Hybrid(create(model, {}, encoder), ngrams, parameters["weight"])
