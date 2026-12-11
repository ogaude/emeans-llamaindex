"""Query-time diversity: cluster the retrieved nodes, keep the best-scored ones from different clusters."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from emeans_core import (
    DEFAULT_GPU_THRESHOLD,
    EmbeddingCache,
    FitOutput,
    as_matrix,
    clamp_k,
    fit,
    l2_normalize,
    warn_once,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import ConfigDict, Field, PrivateAttr, field_validator
from llama_index.core.callbacks import CBEventType, EventPayload
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.settings import Settings

from emeans_llamaindex._nodes import annotated, check_count, embed_text, named

__all__ = ["QUERY_CLUSTER_KEY", "EMeansDiversityPostprocessor"]

QUERY_CLUSTER_KEY = "emeans_query_cluster_id"
"""int: the node's cluster among this query's retrieved nodes (with ``add_metadata=True``).

Distinct from ``emeans_cluster_id``, which ``EMeansDedupTransformation`` records at ingestion: both can
be present on a node and mean different things."""

_OWNER = "EMeansDiversityPostprocessor"

MAX_ZERO_NAMED = 100
"""At most this many nodes with an all-zero embedding are named in warnings, per process."""

_zero_named: set[str] = set()


class EMeansDiversityPostprocessor(BaseNodePostprocessor):
    """Cluster the retrieved nodes and keep the best-scored ones from different clusters.

    The nodes are grouped into ``num_clusters`` clusters (default ``top_n``) by their embeddings. Each
    cluster first contributes up to ``nodes_per_cluster`` nodes, its best-scored ones; if that gives fewer
    than ``top_n`` nodes (some clusters were empty or small), the result is filled up to ``top_n`` in
    rounds: each round takes the best remaining node of every cluster that has one, best-scored first. So
    the result holds ``min(top_n, len(nodes))`` nodes. When the first contributions already exceed
    ``top_n``, the best-scored of them are kept: with ``nodes_per_cluster`` above 1, a few clusters can
    then take every place. With ``fill=False`` a cluster never contributes more than
    ``nodes_per_cluster`` nodes, and the result can hold fewer.

    Relevance is the retriever's ``NodeWithScore.score``: the result is sorted by it, highest first, and
    scores are returned unchanged (infinite scores sort as such). If any node has no score, or a NaN
    score, retrieval order stands for relevance instead (earlier is better) and is kept in the result.

    Embeddings come from ``node.embedding`` when the retriever returned them, else from
    ``embedding_cache``, else from ``embed_model`` (``Settings.embed_model`` when not given), which
    embeds each node's embed text; give the model the index was built with. Nodes are never embedded
    when there are no more nodes than clusters, or a single cluster. Otherwise they are embedded when
    ``add_metadata`` is on (it needs the labels) or when clusters can change the result: not when
    ``fill`` returns every node anyway, nor when no cluster can exceed ``nodes_per_cluster`` before
    ``top_n`` is met. The query is not embedded.

    With ``normalize=True`` an all-zero embedding has no direction: such nodes are left out of the
    clustering and together form one extra cluster, which competes for a place by score like the others
    (a warning names them, once each, up to 100 per process); zero vectors from the model are not cached,
    so they are asked for again next time. With ``normalize=False`` zero is a point like any other.

    A call reads its settings once, at its start (``Settings.embed_model`` when it is needed).
    ``last_fit`` describes the last call on this instance (None when it did not cluster or failed);
    its labels and scores cover the clustered nodes only, in retrieval order, so nodes left out for an
    all-zero embedding have no entry. Concurrent calls overwrite it.

    Example:
        .. code-block:: python

            from emeans_llamaindex import EMeansDiversityPostprocessor

            query_engine = index.as_query_engine(
                similarity_top_k=20,
                node_postprocessors=[EMeansDiversityPostprocessor(top_n=4)],
            )
    """

    model_config = ConfigDict(validate_assignment=True)

    embed_model: BaseEmbedding | None = Field(
        default=None,
        exclude=True,
        description="Embeds nodes returned without an embedding; use the index's model. None: "
        "Settings.embed_model, resolved when needed.",
    )
    embedding_cache: EmbeddingCache | None = Field(
        default=None,
        exclude=True,
        description="Optional cache of node embeddings by embed text, so that nodes seen in earlier queries are "
        "not embedded again. Use one cache per embedding model.",
    )
    top_n: int = Field(
        default=3, description="Number of nodes returned (fewer when fewer were retrieved, or with fill=False)."
    )
    num_clusters: int | None = Field(
        default=None,
        description="Number of clusters; None uses top_n. Clamped (with a warning) to the number of nodes: "
        "with as many clusters as nodes, every node is its own cluster and the result is the plain top_n.",
    )
    nodes_per_cluster: int = Field(
        default=1,
        description="Nodes a cluster contributes before the result is filled up to top_n (with fill=False: the "
        "most a cluster contributes).",
    )
    fill: bool = Field(
        default=True,
        description="Fill the result up to top_n, one more node per cluster at a time, when the clusters give fewer. "
        "False: never more than nodes_per_cluster nodes per cluster, so the result can hold fewer than top_n.",
    )
    normalize: bool = Field(
        default=True, description="L2-normalise embeddings before clustering (cosine geometry); False: Euclidean."
    )
    add_metadata: bool = Field(
        default=False,
        description="Return copies of the kept nodes with emeans_query_cluster_id in their metadata, excluded "
        "from embeddings and LLM prompts (existing keys kept).",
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

    @field_validator("nepochs")
    @classmethod
    def _positive_finite_or_none(cls, value: float | None) -> float | None:
        if value is not None and not (math.isfinite(value) and value > 0):
            msg = f"must be a positive finite number or None, got {value}"
            raise ValueError(msg)
        return value

    @field_validator("seed")
    @classmethod
    def _seed_range(cls, value: int) -> int:
        if not 0 <= value < 2**32:
            msg = f"must be in [0, 2**32 - 1], got {value}"
            raise ValueError(msg)
        return value

    @field_validator("gpu_threshold")
    @classmethod
    def _non_negative(cls, value: float) -> float:
        if math.isnan(value) or value < 0:
            msg = f"must be >= 0, got {value}"
            raise ValueError(msg)
        return value

    @property
    def last_fit(self) -> FitOutput | None:
        """The clustering run of the last call (backend in ``backend`` and ``info``); None when that call did
        not cluster or failed. Its labels and scores skip nodes left out for an all-zero embedding (cosine).
        Concurrent calls on one instance overwrite it."""
        return self._last_fit

    # ------------------------------------------------------------------ embeddings

    @staticmethod
    def _plan(nodes: Sequence[NodeWithScore], call: _Call) -> _Pending:
        """Known vectors (from the nodes, then the cache), and what is still to embed, with which model."""
        vectors: list[Any] = [n.node.embedding for n in nodes]
        missing = [i for i, v in enumerate(vectors) if v is None]
        carried = len(nodes) - len(missing)
        texts = [embed_text(nodes[i].node) for i in missing]
        if missing and call.embedding_cache is not None:
            cached = call.embedding_cache.get_many(texts)
            for i, vector in zip(missing, cached, strict=True):
                vectors[i] = vector
            texts = [t for i, t in zip(missing, texts, strict=True) if vectors[i] is None]
            missing = [i for i in missing if vectors[i] is None]
        if not missing:
            return _Pending(vectors, missing, texts, None)
        model = call.embed_model if call.embed_model is not None else Settings.embed_model
        if carried and call.embed_model is None:
            name = f"{type(model).__name__}({model.model_name})"
            warn_once(
                f"diversity:mixed-embeddings:{name}",
                "%s: some retrieved nodes carry embeddings and others are embedded here with Settings.embed_model, "
                "%s; if that is not the model the index was built with, give embed_model= (vectors from two models "
                "are not comparable)",
                _OWNER,
                name,
            )
        return _Pending(vectors, missing, texts, model)

    @staticmethod
    def _matrix(nodes: Sequence[NodeWithScore], pending: _Pending, computed: Sequence[Any], call: _Call) -> np.ndarray:
        """Every node's vector as one checked matrix; ``computed`` fills the missing rows.

        All rows are checked together (dimensions and finiteness, naming the node) before the computed ones
        are cached: a bad answer from the model must fail this call, not every later one. In cosine geometry
        an all-zero vector is not cached either: it carries no direction and may be a passing model fault."""
        check_count(computed, len(pending.missing))
        vectors = list(pending.vectors)
        for i, vector in zip(pending.missing, computed, strict=True):
            vectors[i] = vector
        x = _checked_matrix(vectors, [nws.node.node_id for nws in nodes])
        if pending.missing and call.embedding_cache is not None:
            usable = [j for j, i in enumerate(pending.missing) if not call.normalize or bool(x[i].any())]
            call.embedding_cache.put_many([pending.texts[j] for j in usable], [computed[j] for j in usable])
        return x

    # ------------------------------------------------------------------ selection

    def _plan_call(self, n: int) -> _Call:
        """The settings of one call, read once, so that a reassignment during the call cannot change it."""
        k = min(self.top_n, n) if self.num_clusters is None else clamp_k(self.num_clusters, n, what=_OWNER)
        target = min(self.top_n, n)
        # Clusters change the result only with 1 < k < n, when a cluster can reach its cap before the target
        # is met, and not when filling returns every node anyway. Labels wanted as metadata need them too.
        matters = self.nodes_per_cluster < target and not (self.fill and target == n)
        cluster = 1 < k < n and (self.add_metadata or matters)
        return _Call(
            k=k,
            target=target,
            top_n=self.top_n,
            nodes_per_cluster=self.nodes_per_cluster,
            fill=self.fill,
            add_metadata=self.add_metadata,
            cluster=cluster,
            embed_model=self.embed_model,
            embedding_cache=self.embedding_cache,
            normalize=self.normalize,
            fit_options={
                "seed": self.seed,
                "device": self.device,
                "precision": self.precision,
                "nepochs": self.nepochs,
                "gpu_threshold": self.gpu_threshold,
                "init": self.init,
            },
        )

    @staticmethod
    def _check_given(nodes: Sequence[NodeWithScore]) -> None:
        """Check the embeddings the nodes carry (dimensions, finiteness) when no clustering runs, so a bad
        stored vector fails the same way whatever the number of retrieved nodes. No model call."""
        given = [(nws.node.node_id, nws.node.embedding) for nws in nodes if nws.node.embedding is not None]
        if given:
            _checked_matrix([vector for _, vector in given], [node_id for node_id, _ in given])

    @staticmethod
    def _labels(
        x: np.ndarray | None, nodes: Sequence[NodeWithScore], call: _Call
    ) -> tuple[np.ndarray, FitOutput | None]:
        """Cluster labels, and the clustering run if there was one. In cosine geometry, nodes with an
        all-zero embedding share one label beyond the clusters, and only the other rows are clustered."""
        n = len(nodes)
        if not call.cluster:
            # One cluster, one node per cluster, a cap no cluster can reach, or every node returned: the
            # labels do not matter.
            return (np.zeros(n, dtype=np.int64) if call.k == 1 else np.arange(n)), None
        if x is None:
            msg = "internal error: clustering needs the node embeddings"
            raise RuntimeError(msg)
        labels = np.full(n, call.k, dtype=np.int64)
        keep = np.arange(n)
        if call.normalize:
            zero = ~np.any(x, axis=1)
            _warn_zero([nodes[int(i)].node.node_id for i in np.flatnonzero(zero)])
            keep = np.flatnonzero(~zero)
        k = min(call.k, len(keep))
        if k <= 1 or k == len(keep):
            labels[keep] = 0 if k <= 1 else np.arange(len(keep))
            return labels, None
        data = l2_normalize(x[keep]) if call.normalize else x
        result = fit(data, k, spherical=call.normalize, **call.fit_options)
        labels[keep] = np.asarray(result.labels)
        return labels, result

    @staticmethod
    def _order(nodes: Sequence[NodeWithScore]) -> list[int]:
        """Best first: by score (ties in retrieval order; infinite scores sort as such), or retrieval order
        when a score is missing or NaN."""
        scores = [nws.score for nws in nodes]
        if all(s is not None and not math.isnan(s) for s in scores):
            return sorted(range(len(nodes)), key=lambda i: -float(scores[i]))  # type: ignore[arg-type]
        return list(range(len(nodes)))

    def _select(
        self, nodes: Sequence[NodeWithScore], x: np.ndarray | None, call: _Call
    ) -> tuple[list[NodeWithScore], FitOutput | None]:
        """The kept nodes, best first, and the clustering run if there was one."""
        labels, fitted = self._labels(x, nodes, call)
        order = self._order(nodes)
        # Round 0 holds each cluster's nodes_per_cluster best nodes, every later round one more per cluster.
        seen: dict[int, int] = {}
        rounds: dict[int, int] = {}
        for i in order:
            cluster = int(labels[i])
            rank = seen.get(cluster, 0)
            seen[cluster] = rank + 1
            rounds[i] = max(0, rank - call.nodes_per_cluster + 1)
        allowed = order if call.fill else [i for i in order if rounds[i] == 0]
        chosen = set(sorted(allowed, key=rounds.__getitem__)[: call.target])  # stable: best first in a round
        keep = [i for i in order if i in chosen]
        if not call.add_metadata:
            return [nodes[i] for i in keep], fitted
        marked = [
            NodeWithScore(
                node=annotated(nodes[i].node, {QUERY_CLUSTER_KEY: int(labels[i])}, owner=_OWNER),
                score=nodes[i].score,
            )
            for i in keep
        ]
        return marked, fitted

    def _finish(
        self, nodes: Sequence[NodeWithScore], pending: _Pending | None, computed: Sequence[Any], call: _Call
    ) -> tuple[list[NodeWithScore], FitOutput | None]:
        """Everything after the embedding calls: check, cache, cluster and select (CPU-bound)."""
        if pending is None:
            self._check_given(nodes)
            return self._select(nodes, None, call)
        return self._select(nodes, self._matrix(nodes, pending, computed, call), call)

    # ------------------------------------------------------------------ BaseNodePostprocessor

    @staticmethod
    def _event_payload(nodes: list[NodeWithScore], query_bundle: QueryBundle | None, call: _Call) -> dict[str, Any]:
        payload: dict[str, Any] = {EventPayload.NODES: nodes, EventPayload.TOP_K: call.top_n}
        if query_bundle is not None:
            payload[EventPayload.QUERY_STR] = query_bundle.query_str
        return payload

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Return up to ``top_n`` best-scored nodes, drawn from different clusters first."""
        self._last_fit = None
        if not nodes:
            return []
        call = self._plan_call(len(nodes))
        with self.callback_manager.event(
            CBEventType.RERANKING, payload=self._event_payload(nodes, query_bundle, call)
        ) as event:
            pending = self._plan(nodes, call) if call.cluster else None
            computed: Sequence[Any] = []
            if pending is not None and pending.model is not None:
                computed = pending.model.get_text_embedding_batch(pending.texts)
            result, fitted = self._finish(nodes, pending, computed, call)
            event.on_end(payload={EventPayload.NODES: result})
        self._last_fit = fitted
        return result

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        """Async version: embeds with the async method, checks and clusters in a worker thread."""
        self._last_fit = None
        if not nodes:
            return []
        call = self._plan_call(len(nodes))
        with self.callback_manager.event(
            CBEventType.RERANKING, payload=self._event_payload(nodes, query_bundle, call)
        ) as event:
            pending = self._plan(nodes, call) if call.cluster else None
            computed: Sequence[Any] = []
            if pending is not None and pending.model is not None:
                computed = await pending.model.aget_text_embedding_batch(pending.texts)
            result, fitted = await asyncio.to_thread(self._finish, nodes, pending, computed, call)
            event.on_end(payload={EventPayload.NODES: result})
        self._last_fit = fitted
        return result


def _checked_matrix(vectors: Sequence[Any], ids: Sequence[str]) -> np.ndarray:
    """``as_matrix``, with the nodes of each dimension named when dimensions are mixed."""
    by_dim: dict[int, list[str]] = {}
    for node_id, vector in zip(ids, vectors, strict=True):
        by_dim.setdefault(len(vector), []).append(node_id)
    if len(by_dim) > 1:
        groups = sorted(by_dim.items(), key=lambda item: len(item[1]))  # the odd ones first
        msg = (
            f"mixed embedding dimensions: {'; '.join(f'{dim} for node(s) {named(who)}' for dim, who in groups)}. "
            "Every node must be embedded with the same model."
        )
        raise ValueError(msg)
    return as_matrix(vectors, ids=ids)


def _warn_zero(ids: Sequence[str]) -> None:
    """Name each node with an all-zero embedding once, up to ``MAX_ZERO_NAMED`` nodes per process."""
    for node_id in ids:
        if node_id not in _zero_named:
            if len(_zero_named) >= MAX_ZERO_NAMED:
                warn_once(
                    "diversity:zero-embedding-more",
                    "%s: more than %d nodes have an all-zero embedding; further ones are not named",
                    _OWNER,
                    MAX_ZERO_NAMED,
                )
                return
            _zero_named.add(node_id)
        warn_once(
            f"diversity:zero-embedding:{node_id}",
            "%s: node %r has an all-zero embedding, which has no direction; such nodes are not clustered and "
            "form one group of their own",
            _OWNER,
            node_id,
        )


@dataclass(frozen=True)
class _Pending:
    """The vectors known before embedding, and what to embed: ``model`` is None when nothing is missing."""

    vectors: list[Any]
    missing: list[int]
    texts: list[str]
    model: BaseEmbedding | None


@dataclass(frozen=True)
class _Call:
    """One call's settings, read once at its start."""

    k: int
    target: int
    top_n: int
    nodes_per_cluster: int
    fill: bool
    add_metadata: bool
    cluster: bool
    embed_model: BaseEmbedding | None
    embedding_cache: EmbeddingCache | None
    normalize: bool
    fit_options: dict[str, Any]
