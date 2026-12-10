"""Query-time diversity: cluster the retrieved nodes, keep the best-scored ones from different clusters."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from emeans_core import DEFAULT_GPU_THRESHOLD, EmbeddingCache, FitOutput, as_matrix, clamp_k, fit, l2_normalize
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr, field_validator
from llama_index.core.callbacks import CBEventType, EventPayload
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.settings import Settings

from emeans_llamaindex._nodes import annotated, check_count, embed_text

__all__ = ["CLUSTER_KEY", "EMeansDiversityPostprocessor"]

CLUSTER_KEY = "emeans_cluster_id"
"""int: the node's cluster among the retrieved nodes (with ``add_metadata=True``)."""

_OWNER = "EMeansDiversityPostprocessor"


class EMeansDiversityPostprocessor(BaseNodePostprocessor):
    """Cluster the retrieved nodes and keep the best-scored ones from different clusters.

    The nodes are grouped into ``num_clusters`` clusters (default ``top_n``) by their embeddings; each
    cluster contributes at most ``nodes_per_cluster`` nodes, its best-scored ones, and the result holds
    at most ``top_n`` nodes. Relevance is the retriever's ``NodeWithScore.score``: the result is sorted
    by it, highest first, and scores are returned unchanged. If any node has no score, retrieval order
    stands for relevance instead (earlier is better) and is kept in the result.

    Embeddings come from ``node.embedding`` when the retriever returned them, else from
    ``embedding_cache``, else from ``embed_model`` (``Settings.embed_model`` when not given), which
    embeds each node's embed text. The query is not embedded.

    Example:
        .. code-block:: python

            from emeans_llamaindex import EMeansDiversityPostprocessor

            query_engine = index.as_query_engine(
                similarity_top_k=20,
                node_postprocessors=[EMeansDiversityPostprocessor(top_n=4)],
            )
    """

    embed_model: BaseEmbedding | None = Field(
        default=None,
        exclude=True,
        description="Embeds nodes returned without an embedding. None: Settings.embed_model, resolved when needed.",
    )
    embedding_cache: EmbeddingCache | None = Field(
        default=None,
        exclude=True,
        description="Optional cache of node embeddings by embed text, so that nodes seen in earlier queries are "
        "not embedded again. Use one cache per embedding model.",
    )
    top_n: int = Field(default=3, description="Maximum number of nodes returned.")
    num_clusters: int | None = Field(
        default=None,
        description="Number of clusters; None uses top_n. Clamped (with a warning) to the number of nodes.",
    )
    nodes_per_cluster: int = Field(default=1, description="Maximum nodes kept from one cluster.")
    normalize: bool = Field(
        default=True, description="L2-normalise embeddings before clustering (cosine geometry); False: Euclidean."
    )
    add_metadata: bool = Field(
        default=False,
        description="Return copies of the kept nodes with emeans_cluster_id in their metadata, excluded from "
        "embeddings and LLM prompts (existing keys kept).",
    )
    seed: int = Field(default=1234, description="e-means seed.")
    device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = Field(
        default="auto",
        description='"auto" stays on the CPU for retrieval-sized inputs (see gpu_threshold). Also "cpu", "gpu" '
        '(any GPU torch sees), "rocm" (AMD only) or "cuda" (any GPU for now; deprecated on AMD GPUs, use "gpu").',
    )
    precision: Literal["fp32", "bf16", "fp16"] = Field(
        default="fp32", description="Training precision on a GPU; the CPU is always FP32."
    )
    nepochs: float | None = Field(
        default=None, description="e-means passes over the data; None: 20 when n * k <= 1e7, else 5."
    )
    init: Literal["auto", "k-means++", "sample"] = Field(
        default="auto",
        description='Seeding: k-means++, e-means\' sampled rows, or "auto" (k-means++ when n * k <= 1e7).',
    )
    gpu_threshold: float = Field(
        default=DEFAULT_GPU_THRESHOLD, description='With device="auto", use a GPU only when n * k reaches this value.'
    )

    _last_fit: FitOutput | None = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "EMeansDiversityPostprocessor"

    @field_validator("top_n", "nodes_per_cluster")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            msg = f"must be >= 1, got {value}"
            raise ValueError(msg)
        return value

    @field_validator("num_clusters")
    @classmethod
    def _positive_or_none(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            msg = f"must be >= 1 or None, got {value}"
            raise ValueError(msg)
        return value

    @property
    def last_fit(self) -> FitOutput | None:
        """The clustering run of the last call that clustered (backend in ``backend`` and ``info``)."""
        return self._last_fit

    # ------------------------------------------------------------------ embeddings

    def _model(self) -> BaseEmbedding:
        return self.embed_model if self.embed_model is not None else Settings.embed_model

    def _plan(self, nodes: Sequence[NodeWithScore]) -> tuple[list[Any], list[int], list[str]]:
        """Known vectors (from the nodes, then the cache), the indexes still missing, and their embed texts."""
        vectors: list[Any] = [n.node.embedding for n in nodes]
        missing = [i for i, v in enumerate(vectors) if v is None]
        texts = [embed_text(nodes[i].node) for i in missing]
        if missing and self.embedding_cache is not None:
            cached = self.embedding_cache.get_many(texts)
            for i, vector in zip(missing, cached, strict=True):
                vectors[i] = vector
            texts = [t for i, t in zip(missing, texts, strict=True) if vectors[i] is None]
            missing = [i for i in missing if vectors[i] is None]
        return vectors, missing, texts

    def _fill(self, vectors: list[Any], missing: list[int], texts: list[str], computed: Sequence[Any]) -> None:
        check_count(computed, len(missing))
        for i, vector in zip(missing, computed, strict=True):
            vectors[i] = vector
        if self.embedding_cache is not None and missing:
            self.embedding_cache.put_many(texts, computed)

    def _vectors(self, nodes: Sequence[NodeWithScore]) -> list[Any]:
        vectors, missing, texts = self._plan(nodes)
        if missing:
            self._fill(vectors, missing, texts, self._model().get_text_embedding_batch(texts))
        return vectors

    async def _avectors(self, nodes: Sequence[NodeWithScore]) -> list[Any]:
        vectors, missing, texts = self._plan(nodes)
        if missing:
            self._fill(vectors, missing, texts, await self._model().aget_text_embedding_batch(texts))
        return vectors

    # ------------------------------------------------------------------ selection

    def _labels(self, rows: list[Any], nodes: Sequence[NodeWithScore]) -> np.ndarray:
        n = len(nodes)
        k = min(self.top_n, n) if self.num_clusters is None else clamp_k(self.num_clusters, n, what=_OWNER)
        x = as_matrix(rows, ids=[nws.node.node_id for nws in nodes])  # checks dimensions and finiteness
        if k == n:
            return np.arange(n)  # every node is its own cluster: no clustering needed
        if k == 1:
            return np.zeros(n, dtype=np.int64)
        data = l2_normalize(x) if self.normalize else x
        result = fit(
            data,
            k,
            spherical=self.normalize,
            seed=self.seed,
            device=self.device,
            precision=self.precision,
            nepochs=self.nepochs,
            gpu_threshold=self.gpu_threshold,
            init=self.init,
        )
        self._last_fit = result
        return np.asarray(result.labels)

    def _select(self, nodes: Sequence[NodeWithScore], rows: list[Any]) -> list[NodeWithScore]:
        labels = self._labels(rows, nodes)
        by_score = all(nws.score is not None for nws in nodes)
        # Best first: by score (ties in retrieval order), or retrieval order when a score is missing.
        order = (
            sorted(range(len(nodes)), key=lambda i: -float(nodes[i].score or 0.0)) if by_score else range(len(nodes))
        )
        taken: dict[int, int] = {}
        keep: list[int] = []
        for i in order:
            cluster = int(labels[i])
            if taken.get(cluster, 0) < self.nodes_per_cluster:
                taken[cluster] = taken.get(cluster, 0) + 1
                keep.append(i)
                if len(keep) == self.top_n:
                    break
        if not self.add_metadata:
            return [nodes[i] for i in keep]
        return [
            NodeWithScore(
                node=annotated(nodes[i].node, {CLUSTER_KEY: int(labels[i])}, owner=_OWNER), score=nodes[i].score
            )
            for i in keep
        ]

    # ------------------------------------------------------------------ BaseNodePostprocessor

    def _event_payload(self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None) -> dict[str, Any]:
        payload: dict[str, Any] = {EventPayload.NODES: nodes, EventPayload.TOP_K: self.top_n}
        if query_bundle is not None:
            payload[EventPayload.QUERY_STR] = query_bundle.query_str
        return payload

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Return up to ``top_n`` best-scored nodes drawn from different clusters."""
        if not nodes:
            return []
        with self.callback_manager.event(
            CBEventType.RERANKING, payload=self._event_payload(nodes, query_bundle)
        ) as event:
            result = self._select(nodes, self._vectors(nodes))
            event.on_end(payload={EventPayload.NODES: result})
        return result

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Async version: embeds with the async method, clusters in a worker thread."""
        if not nodes:
            return []
        with self.callback_manager.event(
            CBEventType.RERANKING, payload=self._event_payload(nodes, query_bundle)
        ) as event:
            rows = await self._avectors(nodes)
            result = await asyncio.to_thread(self._select, nodes, rows)
            event.on_end(payload={EventPayload.NODES: result})
        return result
