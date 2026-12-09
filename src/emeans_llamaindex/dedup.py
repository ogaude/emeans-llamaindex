"""Ingest-time near-duplicate removal: e-means blocking, then a cosine check inside clusters."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from emeans_core import (
    DEFAULT_GPU_THRESHOLD,
    DedupReport,
    DuplicateDrop,
    ExternalMatches,
    ReferenceVectors,
    as_matrix,
    dedup,
    match_external,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr, field_validator
from llama_index.core.schema import BaseNode, TransformComponent
from llama_index.core.vector_stores.simple import SimpleVectorStore
from llama_index.core.vector_stores.types import BasePydanticVectorStore, VectorStoreQuery, VectorStoreQueryResult

from emeans_llamaindex._nodes import annotated, check_count, embed_text, plan_vectors, text_lengths

__all__ = [
    "CLUSTER_KEY",
    "DUPLICATE_COUNT_KEY",
    "DUPLICATE_IDS_KEY",
    "DUPLICATE_OF_KEY",
    "DUPLICATE_SCORE_KEY",
    "DedupReport",
    "DuplicateDrop",
    "EMeansDedupTransformation",
    "ReferenceVectors",
]

# Metadata values are flat (str, int or float), as LlamaIndex vector stores with flat metadata require.
CLUSTER_KEY = "emeans_cluster_id"
"""int: the node's blocking cluster, when clustering ran."""
DUPLICATE_COUNT_KEY = "emeans_duplicate_count"
"""int, on a kept node: how many nodes of the batch it absorbed."""
DUPLICATE_IDS_KEY = "emeans_duplicate_ids"
"""str, on a kept node: the absorbed nodes' ids, as a JSON list."""
DUPLICATE_OF_KEY = "emeans_duplicate_of"
"""str, on a node marked as a duplicate (report mode): the id of the node or reference entry that absorbs it."""
DUPLICATE_SCORE_KEY = "emeans_duplicate_score"
"""float, with ``emeans_duplicate_of``: the cosine similarity to that node or entry."""
RUN_KEY = "emeans_run"
"""Key ``to_dict`` adds with a new value on every call, so that ``IngestionCache`` never serves a stale dedup."""

_OWNER = "EMeansDedupTransformation"
_PIPELINE_FILE = "llama_index/core/ingestion/pipeline.py"
_POOL_DIRS = ("/multiprocessing/", "/concurrent/futures/")
_STORE_CONCURRENCY = 8


class EMeansDedupTransformation(TransformComponent):
    """Remove near-duplicate nodes in an ``IngestionPipeline``, after the embedding step.

    e-means splits the batch into clusters (blocking); inside each cluster, and in the
    ``neighbor_clusters`` nearest other clusters, a node is dropped when its cosine similarity to an
    earlier kept node is at least ``threshold``. Every drop is a verified pair above the threshold; a
    duplicate whose partner lands in an unprobed cluster is kept (missed), never the reverse. Batches
    of at most ``max_cluster_size`` nodes (with ``num_clusters=None``) skip clustering and are compared
    exactly. The algorithm is ``emeans_core.dedup``; this component maps nodes to it and back.

    LlamaIndex's docstore strategies only catch nodes with identical hashes; this step catches
    near-duplicates, and the two can be combined.

    What it changes: the input nodes are never modified. Returned nodes that get metadata (or an
    embedding computed here) are copies, with their own ``metadata`` dict and ``excluded_*`` lists;
    other returned nodes are the input objects.

    Example:
        .. code-block:: python

            from llama_index.core.ingestion import IngestionPipeline
            from llama_index.core.node_parser import SentenceSplitter
            from emeans_llamaindex import EMeansDedupTransformation

            pipeline = IngestionPipeline(
                transformations=[SentenceSplitter(), embed_model, EMeansDedupTransformation(threshold=0.92)]
            )
            nodes = pipeline.run(documents=documents)
    """

    embed_model: BaseEmbedding | None = Field(
        default=None,
        exclude=True,
        description="Embeds nodes that have no embedding. None: such nodes are an error (place the step after "
        "the embedding step).",
    )
    threshold: float = Field(
        default=0.92,
        description="Cosine similarity at or above which two nodes are duplicates. Depends on the embedding model.",
    )
    keep: Literal["first", "longest"] = Field(
        default="first",
        description='Which node of a duplicate group survives: the first seen, or the longest text ("longest").',
    )
    mode: Literal["drop", "report"] = Field(
        default="drop",
        description='"drop" removes duplicates. "report" returns every node, marking proposed drops in metadata.',
    )
    num_clusters: int | None = Field(
        default=None,
        description="Blocking clusters; None uses round(sqrt(n)), and no clustering at all when n <= max_cluster_size.",
    )
    max_cluster_size: int = Field(
        default=4096, description="Clusters larger than this are split again with e-means (up to 4 rounds)."
    )
    neighbor_clusters: int = Field(
        default=2, description="Extra nearest clusters searched for each node (0: own cluster only, lowest recall)."
    )
    reference: Any = Field(
        default=None,
        exclude=True,
        description="Already-indexed content to check against: emeans_core.ReferenceVectors or a LlamaIndex "
        "vector store. A node similar to a reference entry is dropped.",
    )
    reference_top_k: int = Field(default=4, description="Neighbours fetched from a vector-store reference per node.")
    normalize: bool = Field(
        default=True, description="L2-normalise before clustering. Duplicate scores always use normalised copies."
    )
    add_metadata: bool = Field(
        default=True,
        description="Record emeans_duplicate_count / emeans_duplicate_ids / emeans_duplicate_of / "
        "emeans_duplicate_score / emeans_cluster_id as flat values (existing keys kept), excluded from embeddings "
        "and LLM prompts.",
    )
    device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = Field(
        default="auto",
        description='Where e-means trains: "auto", "cpu", "gpu" (any GPU torch sees), "rocm" (AMD only) or '
        '"cuda" (any GPU for now; deprecated on AMD GPUs, use "gpu").',
    )
    precision: Literal["fp32", "bf16", "fp16"] = Field(
        default="fp32",
        description="Training precision on a GPU (the CPU is always FP32). Duplicate decisions are always FP32.",
    )
    nepochs: float | None = Field(
        default=None, description="e-means passes over the data; None: 20 when n * k <= 1e7, else 5."
    )
    init: Literal["auto", "k-means++", "sample"] = Field(
        default="auto",
        description='Seeding: k-means++, e-means\' sampled rows, or "auto" (k-means++ when n * k <= 1e7).',
    )
    seed: int = Field(default=1234, description="e-means seed.")
    deterministic: bool = Field(
        default=False, description="On a GPU, request PyTorch deterministic algorithms while training."
    )
    gpu_threshold: float = Field(
        default=DEFAULT_GPU_THRESHOLD, description='With device="auto", use a GPU only when n * k reaches this value.'
    )
    block_size: int = Field(
        default=1024, description="Rows compared per matrix product; bounds peak memory, not results."
    )

    _last_report: DedupReport | None = PrivateAttr(default=None)

    @classmethod
    def class_name(cls) -> str:
        return "EMeansDedupTransformation"

    @field_validator("threshold")
    @classmethod
    def _check_threshold(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            msg = f"threshold must be in [-1, 1], got {value}"
            raise ValueError(msg)
        return value

    @field_validator("max_cluster_size", "reference_top_k", "block_size")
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

    @field_validator("neighbor_clusters")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            msg = f"must be >= 0, got {value}"
            raise ValueError(msg)
        return value

    @field_validator("reference")
    @classmethod
    def _check_reference(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, (ReferenceVectors, BasePydanticVectorStore)):
            msg = f"reference must be ReferenceVectors, a vector store or None, got {type(value).__name__}"
            raise ValueError(msg)
        return value

    # ------------------------------------------------------------------ serialisation

    def to_dict(self, **kwargs: Any) -> dict[str, Any]:
        """The settings, without ``embed_model`` and ``reference``, plus a value that changes on every call.

        ``IngestionCache`` keys a step by its input's text and metadata and by ``to_dict()``, not by the
        embeddings this step reads: a cached result could belong to other vectors, or to a reference
        that has changed since. The changing value makes every run a cache miss, so dedup always runs.
        ``from_dict`` ignores it.
        """
        data = super().to_dict(**kwargs)
        data[RUN_KEY] = uuid.uuid4().hex
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], **kwargs: Any) -> EMeansDedupTransformation:
        data = {key: value for key, value in data.items() if key != RUN_KEY}
        return super().from_dict(data, **kwargs)

    # ------------------------------------------------------------------ report

    @property
    def last_report(self) -> DedupReport | None:
        """The ``DedupReport`` of the last call that finished on this instance (backend in ``backend`` and ``info``)."""
        return self._last_report

    # ------------------------------------------------------------------ core

    def _settings(self) -> dict[str, Any]:
        """Arguments for ``emeans_core.dedup`` (a vector-store reference is matched separately)."""
        return {
            "threshold": self.threshold,
            "keep": self.keep,
            "num_clusters": self.num_clusters,
            "max_cluster_size": self.max_cluster_size,
            "neighbor_clusters": self.neighbor_clusters,
            "reference": self.reference if isinstance(self.reference, ReferenceVectors) else None,
            "normalize": self.normalize,
            "device": self.device,
            "precision": self.precision,
            "nepochs": self.nepochs,
            "init": self.init,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "gpu_threshold": self.gpu_threshold,
            "block_size": self.block_size,
        }

    def _analyse(self, nodes: Sequence[BaseNode], raw: np.ndarray, external: ExternalMatches | None) -> DedupReport:
        lengths = text_lengths(nodes) if self.keep == "longest" else None
        report = dedup(raw, lengths=lengths, external=external, ids=[n.node_id for n in nodes], **self._settings())
        self._last_report = report
        return report

    def _materialize(
        self, nodes: Sequence[BaseNode], report: DedupReport, computed: dict[int, list[float]]
    ) -> list[BaseNode]:
        absorbed: dict[int, list[str]] = {}
        drop_of: dict[int, DuplicateDrop] = {}
        for drop in report.drops:
            drop_of[drop.index] = drop
            if drop.kept_index is not None:
                absorbed.setdefault(drop.kept_index, []).append(nodes[drop.index].node_id)
        indexes = report.kept if self.mode == "drop" else list(range(len(nodes)))
        out = []
        for i in indexes:
            updates: dict[str, Any] = {}
            if self.add_metadata:
                if report.backend != "none":
                    updates[CLUSTER_KEY] = int(report.cluster_ids[i])
                if i in absorbed:
                    updates[DUPLICATE_COUNT_KEY] = len(absorbed[i])
                    updates[DUPLICATE_IDS_KEY] = json.dumps(absorbed[i])
                proposed = drop_of.get(i)
                if proposed is not None:
                    updates[DUPLICATE_OF_KEY] = (
                        nodes[proposed.kept_index].node_id
                        if proposed.kept_index is not None
                        else str(proposed.reference_id)
                    )
                    updates[DUPLICATE_SCORE_KEY] = float(proposed.score)
            embedding = computed.get(i)
            if updates or embedding is not None:
                out.append(annotated(nodes[i], updates, owner=_OWNER, embedding=embedding))
            else:
                out.append(nodes[i])
        return out

    # ------------------------------------------------------------------ embeddings

    def _embed(self, nodes: Sequence[BaseNode]) -> tuple[list[Any], dict[int, list[float]]]:
        missing = plan_vectors(nodes, self.embed_model)
        computed: dict[int, list[float]] = {}
        if missing:
            assert self.embed_model is not None
            vectors = self.embed_model.get_text_embedding_batch([embed_text(nodes[i]) for i in missing])
            check_count(vectors, len(missing))
            computed = dict(zip(missing, vectors, strict=True))
        return [computed.get(i, node.embedding) for i, node in enumerate(nodes)], computed

    async def _aembed(self, nodes: Sequence[BaseNode]) -> tuple[list[Any], dict[int, list[float]]]:
        missing = plan_vectors(nodes, self.embed_model)
        computed: dict[int, list[float]] = {}
        if missing:
            assert self.embed_model is not None
            vectors = await self.embed_model.aget_text_embedding_batch([embed_text(nodes[i]) for i in missing])
            check_count(vectors, len(missing))
            computed = dict(zip(missing, vectors, strict=True))
        return [computed.get(i, node.embedding) for i, node in enumerate(nodes)], computed

    # ------------------------------------------------------------------ vector-store reference

    def _query(self, row: np.ndarray) -> VectorStoreQuery:
        return VectorStoreQuery(query_embedding=row.tolist(), similarity_top_k=self.reference_top_k)

    def _hits(self, results: list[VectorStoreQueryResult]) -> tuple[list[list[str]], list[list[Any]], list[BaseNode]]:
        """Each row's hit ids and vectors, and the nodes still to embed (once per hit id).

        A vector still to embed is a ``_Pending`` holding its position in the third value. Vectors come
        from the returned nodes, else from ``SimpleVectorStore.get``, else by embedding the returned
        node's text with ``embed_model``; a hit with none of these is an error.
        """
        store = self.reference
        ids: list[list[str]] = []
        vectors: list[list[Any]] = []
        to_embed: list[BaseNode] = []
        pending: dict[str, _Pending] = {}
        for result in results:
            nodes = list(result.nodes or [])
            row_ids = list(result.ids) if result.ids is not None else [node.node_id for node in nodes]
            if nodes and len(nodes) != len(row_ids):
                msg = f"the vector store returned {len(nodes)} nodes for {len(row_ids)} ids"
                raise ValueError(msg)
            row_vectors: list[Any] = []
            for j, hit_id in enumerate(row_ids):
                node = nodes[j] if nodes else None
                if node is not None and node.embedding is not None:
                    row_vectors.append(node.embedding)
                elif isinstance(store, SimpleVectorStore):
                    row_vectors.append(store.get(hit_id))
                elif node is not None and self.embed_model is not None:
                    if hit_id not in pending:
                        pending[hit_id] = _Pending(len(to_embed))
                        to_embed.append(node)
                    row_vectors.append(pending[hit_id])
                else:
                    msg = (
                        f"the vector store returned entry {hit_id!r} without its vector"
                        + ("" if node is not None else " or its node")
                        + "; give `embed_model` to embed returned nodes again, or use ReferenceVectors"
                    )
                    raise ValueError(msg)
            ids.append([str(i) for i in row_ids])
            vectors.append(row_vectors)
        return ids, vectors, to_embed

    @staticmethod
    def _fill(vectors: list[list[Any]], embedded: Sequence[Any]) -> None:
        for row in vectors:
            for j, vector in enumerate(row):
                if isinstance(vector, _Pending):
                    row[j] = embedded[vector.position]

    def _match(self, raw: np.ndarray, ids: list[list[str]], vectors: list[list[Any]]) -> ExternalMatches:
        d = raw.shape[1]
        candidates = [as_matrix(row) if row else np.zeros((0, d), dtype=np.float32) for row in vectors]
        return match_external(raw, candidates, ids, self.threshold)

    def _match_store(self, raw: np.ndarray) -> ExternalMatches:
        store: BasePydanticVectorStore = self.reference
        results = [store.query(self._query(row)) for row in raw]
        ids, vectors, to_embed = self._hits(results)
        if to_embed:
            assert self.embed_model is not None
            embedded = self.embed_model.get_text_embedding_batch([embed_text(node) for node in to_embed])
            check_count(embedded, len(to_embed))
            self._fill(vectors, embedded)
        return self._match(raw, ids, vectors)

    async def _amatch_store(self, raw: np.ndarray) -> tuple[list[list[str]], list[list[Any]]]:
        store: BasePydanticVectorStore = self.reference
        limit = asyncio.Semaphore(_STORE_CONCURRENCY)

        async def one(row: np.ndarray) -> VectorStoreQueryResult:
            async with limit:
                return await store.aquery(self._query(row))

        results = list(await asyncio.gather(*(one(row) for row in raw)))
        ids, vectors, to_embed = self._hits(results)
        if to_embed:
            assert self.embed_model is not None
            embedded = await self.embed_model.aget_text_embedding_batch([embed_text(node) for node in to_embed])
            check_count(embedded, len(to_embed))
            self._fill(vectors, embedded)
        return ids, vectors

    # ------------------------------------------------------------------ public API

    def _run(self, nodes: Sequence[BaseNode]) -> tuple[DedupReport, dict[int, list[float]]]:
        rows, computed = self._embed(nodes)
        raw = as_matrix(rows, ids=[n.node_id for n in nodes])
        external = self._match_store(raw) if isinstance(self.reference, BasePydanticVectorStore) else None
        return self._analyse(nodes, raw, external), computed

    async def _arun(self, nodes: Sequence[BaseNode]) -> tuple[DedupReport, dict[int, list[float]]]:
        rows, computed = await self._aembed(nodes)
        node_ids = [n.node_id for n in nodes]
        raw = await asyncio.to_thread(as_matrix, rows, ids=node_ids)
        external = None
        if isinstance(self.reference, BasePydanticVectorStore):
            ids, vectors = await self._amatch_store(raw)
            external = await asyncio.to_thread(self._match, raw, ids, vectors)
        return await asyncio.to_thread(self._analyse, nodes, raw, external), computed

    def find_duplicates(self, nodes: Sequence[BaseNode]) -> DedupReport:
        """Return the proposed drops with their scores, without changing anything."""
        if not nodes:
            return DedupReport([], [], [], 0, "none")
        return self._run(nodes)[0]

    async def afind_duplicates(self, nodes: Sequence[BaseNode]) -> DedupReport:
        """Async ``find_duplicates``: async embedding and store calls, computation in a worker thread."""
        if not nodes:
            return DedupReport([], [], [], 0, "none")
        return (await self._arun(nodes))[0]

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Drop near-duplicates (or, with ``mode="report"``, mark them)."""
        _refuse_pipeline_worker()
        if not nodes:
            return []
        report, computed = self._run(nodes)
        return self._materialize(nodes, report, computed)

    async def acall(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[BaseNode]:
        """Async ``__call__``: async embedding and store calls; matrix work runs in a worker thread."""
        _refuse_pipeline_worker()
        if not nodes:
            return []
        report, computed = await self._arun(nodes)
        return self._materialize(nodes, report, computed)


@dataclass(frozen=True)
class _Pending:
    """A store hit's vector still to embed: its position in the batch sent to ``embed_model``."""

    position: int


def _refuse_pipeline_worker() -> None:
    """Raise when called inside an ``IngestionPipeline`` worker process (``num_workers > 1``).

    Each worker gets a slice of the nodes, so dedup there would miss every duplicate pair split
    across slices, and the pipeline would silently keep them. Walking out from this call, once in
    LlamaIndex's ``ingestion/pipeline.py``, the first of these decides: ``IngestionPipeline.run`` or
    ``arun`` (a call in this process, even one inside the user's own process pool) or a process-pool
    frame (a pipeline worker: the pool called the pipeline's code directly). A forked worker still
    holds the parent's frames further out, so the first one found counts, not the outermost.
    """
    if multiprocessing.parent_process() is None:
        return
    in_pipeline = False
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename.replace("\\", "/")
        if filename.endswith(_PIPELINE_FILE):
            in_pipeline = True
            if frame.f_code.co_name in ("run", "arun"):
                return
        elif in_pipeline and any(part in filename for part in _POOL_DIRS):
            msg = (
                "EMeansDedupTransformation cannot run in an IngestionPipeline with num_workers > 1: each worker "
                "process sees only a slice of the nodes and would miss duplicates across slices. Run the pipeline "
                "with num_workers=1, or run the dedup step on its own after a parallel pipeline."
            )
            raise RuntimeError(msg)
        frame = frame.f_back  # type: ignore[assignment]
