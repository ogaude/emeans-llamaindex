from __future__ import annotations

import hashlib
from typing import Any

import emeans_core
import numpy as np
import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.schema import TextNode


class KeyedEmbedding(BaseEmbedding):
    """Deterministic fake embeddings: a lookup table by text, else a hash-seeded random vector."""

    table: dict[str, list[float]] = Field(default_factory=dict)
    dim: int = 16
    _texts: list[str] = PrivateAttr(default_factory=list)
    _async_calls: int = PrivateAttr(default=0)

    @classmethod
    def class_name(cls) -> str:
        return "KeyedEmbedding"

    def _vector(self, text: str) -> list[float]:
        self._texts.append(text)
        if text in self.table:
            return list(self.table[text])
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32).tolist()

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        self._async_calls += 1
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        self._async_calls += 1
        return self._vector(query)

    @property
    def texts(self) -> list[str]:
        return self._texts

    @property
    def async_calls(self) -> int:
        return self._async_calls


def blobs(n_clusters: int, per: int, dim: int = 16, spread: float = 0.05, seed: int = 0) -> np.ndarray:
    """Well-separated unit-norm clusters, rows grouped by cluster."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = np.repeat(centers, per, axis=0) + spread * rng.standard_normal((n_clusters * per, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_nodes(x: np.ndarray | None, n: int | None = None, prefix: str = "node", **kwargs: Any) -> list[TextNode]:
    """One ``TextNode`` per row of ``x`` (with that embedding), or ``n`` nodes without embeddings."""
    count = len(x) if x is not None else int(n or 0)
    return [
        TextNode(
            id_=f"{prefix}-{i}",
            text=f"{prefix} text {i}",
            metadata={"source": f"s{i}"},
            embedding=None if x is None else x[i].tolist(),
            **kwargs,
        )
        for i in range(count)
    ]


@pytest.fixture(autouse=True)
def _fresh_backend() -> None:
    emeans_core.reset_backend_cache()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked ``gpu`` skip themselves when no GPU is visible to torch (or torch is missing)."""
    if not any("gpu" in item.keywords for item in items) or emeans_core.backend_info()["gpu_available"]:
        return
    skip = pytest.mark.skip(reason="no GPU visible to torch")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
