"""Sentence-embedding models that run on the processor of a laptop, each pinned to one commit.

The model libraries are an optional extra (`uv sync --extra models`), so everything else in this
package works without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


class Encoder(Protocol):
    """Turns texts into vectors of length one, so that a dot product is a cosine."""

    def encode(self, texts: Sequence[str]) -> Matrix:
        """One row per text."""
        ...


@dataclass(frozen=True)
class ModelSpec:
    """Where a model comes from and how its authors say it must be fed."""

    repository: str
    revision: str
    prefix: str
    pooling: str
    licence: str
    megabytes: int
    max_tokens: int = 128


MODELS = {
    "e5-small": ModelSpec(
        repository="intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        prefix="query: ",
        pooling="mean",
        licence="MIT",
        megabytes=493,
    ),
    "mmlw-e5-small": ModelSpec(
        repository="sdadas/mmlw-retrieval-e5-small",
        revision="4899a3121c6efe1b01c7a16f8c242dce1da77e87",
        prefix="query: ",
        pooling="first",
        licence="Apache-2.0",
        megabytes=258,
    ),
    "mmlw-roberta-base": ModelSpec(
        repository="sdadas/mmlw-retrieval-roberta-base",
        revision="89ee2a6f4fc45ed2f16d8bd5d72397a8161d31e9",
        prefix="zapytanie: ",
        pooling="first",
        licence="Apache-2.0",
        megabytes=255,
    ),
    "minilm": ModelSpec(
        repository="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        revision="e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        prefix="",
        pooling="mean",
        licence="Apache-2.0",
        megabytes=500,
    ),
}


class MissingModels(RuntimeError):
    """The optional model libraries, or the model itself, cannot be loaded."""


class TransformerEncoder:
    """A sentence-embedding model from Hugging Face, run on the processor."""

    def __init__(self, name: str, threads: int = 4) -> None:
        try:
            import torch
            from huggingface_hub.utils import enable_progress_bars
            from transformers import AutoModel, AutoTokenizer
            from transformers.utils.logging import disable_progress_bar
        except ImportError as error:
            raise MissingModels(
                "The embedding models are not installed. Run `make models`, "
                "or use `--method ngrams`, which needs no model."
            ) from error
        self.name = name
        self.spec = MODELS[name]
        disable_progress_bar()  # for loading the weights, which takes a moment
        enable_progress_bars()  # for downloading them
        self._torch: Any = torch
        torch.set_num_threads(threads)
        source = {"revision": self.spec.revision}
        address = self.spec.repository
        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(address, **source)
            model: Any = AutoModel.from_pretrained(address, dtype=torch.float32, **source)
        except OSError as error:  # for example without a connection
            raise MissingModels(f"The model {address} cannot be loaded. {error}") from error
        self._model: Any = model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> Matrix:
        """Embed texts in batches of similar length and return them in the given order."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        rows: list[Matrix] = [np.zeros(0, dtype=np.float32)] * len(texts)
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            vectors = self._encode_batch([self.spec.prefix + texts[i] for i in chosen])
            for i, vector in zip(chosen, vectors, strict=True):
                rows[i] = vector
        return np.stack(rows) if rows else np.zeros((0, 1), dtype=np.float32)

    def _encode_batch(self, texts: list[str]) -> Matrix:
        torch = self._torch
        batch = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.spec.max_tokens,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state
        if self.spec.pooling == "first":
            pooled = hidden[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        unit = torch.nn.functional.normalize(pooled, dim=1)
        vectors: Matrix = unit.numpy().astype(np.float32)
        return vectors
