from __future__ import annotations

import copy
import json
import multiprocessing
import threading
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import emeans_core
import numpy as np
import pytest
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.ingestion import IngestionCache, IngestionPipeline
from llama_index.core.schema import BaseNode, MetadataMode, TextNode, TransformComponent
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.vector_stores.types import BasePydanticVectorStore, VectorStoreQuery, VectorStoreQueryResult
from llama_index.core.vector_stores.utils import node_to_metadata_dict

from emeans_llamaindex import EMeansDedupTransformation, ReferenceVectors
from emeans_llamaindex import dedup as dedup_module
from emeans_llamaindex.dedup import (
    CLUSTER_KEY,
    DUPLICATE_COUNT_KEY,
    DUPLICATE_IDS_KEY,
    DUPLICATE_OF_KEY,
    DUPLICATE_SCORE_KEY,
    RUN_KEY,
)
from tests.conftest import KeyedEmbedding, blobs, make_nodes

OUR_KEYS = (CLUSTER_KEY, DUPLICATE_COUNT_KEY, DUPLICATE_IDS_KEY, DUPLICATE_OF_KEY, DUPLICATE_SCORE_KEY)


def pairs(dim: int = 8) -> np.ndarray:
    """Rows 0-3 distinct; row 4 copies row 1, row 5 copies row 3."""
    x = np.eye(dim, dtype=np.float32)[:4]
    return np.vstack([x, x[1], x[3]])


class NodeStore(BasePydanticVectorStore):
    """A minimal vector store that returns nodes, with or without their embeddings."""

    stores_text: bool = True
    with_embeddings: bool = True
    _nodes: list[BaseNode] = PrivateAttr(default_factory=list)

    @property
    def client(self) -> Any:
        return None

    def add(self, nodes: Sequence[BaseNode], **kwargs: Any) -> list[str]:
        self._nodes.extend(nodes)
        return [n.node_id for n in nodes]

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        raise NotImplementedError

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        q = np.asarray(query.query_embedding, dtype=np.float64)
        sims = [
            float(q @ np.asarray(n.embedding) / np.linalg.norm(q) / np.linalg.norm(n.embedding)) for n in self._nodes
        ]
        order = np.argsort(sims)[::-1][: query.similarity_top_k]
        hits = [
            self._nodes[i] if self.with_embeddings else self._nodes[i].model_copy(update={"embedding": None})
            for i in order
        ]
        return VectorStoreQueryResult(nodes=hits, similarities=[sims[i] for i in order], ids=[h.node_id for h in hits])


# ---------------------------------------------------------------------- basic behaviour


def test_exact_duplicates_keep_first_with_provenance() -> None:
    nodes = make_nodes(pairs())
    out = EMeansDedupTransformation()(nodes)
    assert [n.node_id for n in out] == ["node-0", "node-1", "node-2", "node-3"]
    by_id = {n.node_id: n for n in out}
    assert by_id["node-1"].metadata[DUPLICATE_COUNT_KEY] == 1
    assert json.loads(by_id["node-1"].metadata[DUPLICATE_IDS_KEY]) == ["node-4"]
    assert json.loads(by_id["node-3"].metadata[DUPLICATE_IDS_KEY]) == ["node-5"]
    assert DUPLICATE_IDS_KEY not in by_id["node-0"].metadata
    assert CLUSTER_KEY not in by_id["node-0"].metadata  # no clustering ran on 6 nodes


def test_keep_longest() -> None:
    nodes = make_nodes(pairs())
    nodes[4].text = "a much longer text than node 1 has"
    out = EMeansDedupTransformation(keep="longest")(nodes)
    assert "node-4" in [n.node_id for n in out] and "node-1" not in [n.node_id for n in out]


def test_threshold_boundary() -> None:
    x = np.array([[1.0, 0.0], [0.9, np.sqrt(1 - 0.81)]], dtype=np.float32)  # cosine 0.9
    assert len(EMeansDedupTransformation(threshold=0.9)(make_nodes(x))) == 1
    assert len(EMeansDedupTransformation(threshold=0.91)(make_nodes(x))) == 2


def test_report_mode_and_find_duplicates() -> None:
    nodes = make_nodes(pairs())
    step = EMeansDedupTransformation(mode="report")
    out = step(nodes)
    assert [n.node_id for n in out] == [n.node_id for n in nodes]
    assert out[4].metadata[DUPLICATE_OF_KEY] == "node-1"
    assert out[4].metadata[DUPLICATE_SCORE_KEY] == pytest.approx(1.0)
    report = step.find_duplicates(nodes)
    assert report.kept == [0, 1, 2, 3]
    assert [(d.index, d.kept_index) for d in report.drops] == [(4, 1), (5, 3)]
    assert step.last_report is report


def test_edge_cases() -> None:
    step = EMeansDedupTransformation()
    assert step([]) == []
    assert step.find_duplicates([]).kept == []
    single = make_nodes(np.ones((1, 4), dtype=np.float32))
    assert step(single) == single
    with pytest.raises(ValueError, match=r"mixed|dimension"):
        step(
            [*make_nodes(np.ones((1, 4), dtype=np.float32)), *make_nodes(np.ones((1, 3), dtype=np.float32), prefix="b")]
        )
    nan = make_nodes(np.array([[np.nan, 1.0], [1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="node-0"):
        step(nan)
    zero = make_nodes(np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="node-0"):
        step(zero)


def test_num_clusters_larger_than_input_is_clamped() -> None:
    x = blobs(3, 4)
    out = EMeansDedupTransformation(num_clusters=50, device="cpu")(make_nodes(x))
    assert 1 <= len(out) <= len(x)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"threshold": 1.5}, "threshold"),
        ({"max_cluster_size": 0}, ">= 1"),
        ({"reference_top_k": 0}, ">= 1"),
        ({"num_clusters": 0}, ">= 1"),
        ({"neighbor_clusters": -1}, ">= 0"),
        ({"reference": object()}, "reference"),
    ],
)
def test_invalid_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EMeansDedupTransformation(**kwargs)


# ---------------------------------------------------------------------- equality with emeans_core


def test_pipeline_result_equals_a_direct_emeans_core_call() -> None:
    x = blobs(20, 30, spread=0.02, seed=3)
    settings = {"threshold": 0.99, "max_cluster_size": 64, "device": "cpu"}
    step = EMeansDedupTransformation(**settings)
    out = IngestionPipeline(transformations=[step]).run(nodes=make_nodes(x))
    direct = emeans_core.dedup(x, **settings)
    assert direct.backend == "cpu" and direct.drops  # clustering ran and found drops
    assert [n.node_id for n in out] == [f"node-{i}" for i in direct.kept]
    assert [n.metadata[CLUSTER_KEY] for n in out] == [int(direct.cluster_ids[i]) for i in direct.kept]


def test_deterministic_on_cpu() -> None:
    x = blobs(20, 30, spread=0.05, seed=4)
    runs = [
        EMeansDedupTransformation(threshold=0.98, max_cluster_size=64, device="cpu")(make_nodes(x)) for _ in range(2)
    ]
    assert [n.node_id for n in runs[0]] == [n.node_id for n in runs[1]]
    assert [n.metadata for n in runs[0]] == [n.metadata for n in runs[1]]


# ---------------------------------------------------------------------- metadata and mutation contract


def test_added_keys_do_not_reach_embeddings_or_prompts() -> None:
    x = blobs(20, 30, spread=0.02, seed=3)
    out = EMeansDedupTransformation(threshold=0.99, max_cluster_size=64, device="cpu", mode="report")(make_nodes(x))
    marked = [n for n in out if DUPLICATE_IDS_KEY in n.metadata or DUPLICATE_OF_KEY in n.metadata]
    assert marked and all(CLUSTER_KEY in n.metadata for n in out)
    for node in out:
        for mode in (MetadataMode.EMBED, MetadataMode.LLM):
            content = node.get_content(metadata_mode=mode)
            assert not any(key in content for key in OUR_KEYS)
            assert "source" in content  # user metadata still there
        assert node.get_content(metadata_mode=MetadataMode.ALL).count("emeans_") >= 1


def test_metadata_is_flat_for_vector_stores() -> None:
    x = blobs(20, 30, spread=0.02, seed=3)
    settings = {"threshold": 0.99, "max_cluster_size": 64, "device": "cpu"}
    for mode in ("drop", "report"):
        out = EMeansDedupTransformation(mode=mode, **settings)(make_nodes(x))
        assert any(DUPLICATE_IDS_KEY in n.metadata for n in out)
        for node in out:
            node_to_metadata_dict(node, flat_metadata=True)  # raises on nested values


def test_inputs_are_never_modified() -> None:
    nodes = make_nodes(pairs(), excluded_embed_metadata_keys=["source"])
    nodes[0].embedding = None
    before = copy.deepcopy([n.model_dump() for n in nodes])
    model = KeyedEmbedding(table={"node text 0": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]})
    out = EMeansDedupTransformation(embed_model=model, mode="report")(nodes)
    assert [n.model_dump() for n in nodes] == before
    for original, returned in zip(nodes, out):
        changed = returned is not original
        assert changed == (returned.metadata != original.metadata or returned.embedding != original.embedding)
        if changed:
            assert returned.metadata is not original.metadata
            assert returned.excluded_embed_metadata_keys is not original.excluded_embed_metadata_keys
            assert returned.excluded_llm_metadata_keys is not original.excluded_llm_metadata_keys
    assert out[0].embedding == model.table["node text 0"]  # computed here, set on the copy
    assert out[0].excluded_embed_metadata_keys == ["source"]


def test_unchanged_nodes_are_returned_as_is() -> None:
    nodes = make_nodes(pairs())
    out = EMeansDedupTransformation(add_metadata=False)(nodes)
    assert all(any(o is n for n in nodes) for o in out)


def test_existing_user_keys_are_kept(caplog: pytest.LogCaptureFixture) -> None:
    nodes = make_nodes(pairs())
    nodes[1].metadata[DUPLICATE_IDS_KEY] = "mine"
    out = EMeansDedupTransformation()(nodes)
    assert out[1].metadata[DUPLICATE_IDS_KEY] == "mine"
    assert DUPLICATE_IDS_KEY not in out[1].excluded_embed_metadata_keys  # the user's key stays visible
    assert "already present" in caplog.text


# ---------------------------------------------------------------------- embeddings


def test_missing_embedding_without_model_is_an_error() -> None:
    nodes = make_nodes(None, n=12)
    with pytest.raises(
        ValueError, match=r"12 node\(s\) have no embedding .*node-0.*and 2 more.*after the embedding step"
    ):
        EMeansDedupTransformation()(nodes)


def test_missing_embeddings_are_computed_from_the_embed_text() -> None:
    nodes = make_nodes(None, n=3, excluded_embed_metadata_keys=["source"])
    model = KeyedEmbedding()
    out = EMeansDedupTransformation(embed_model=model)(nodes)
    assert model.texts == [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
    assert all(n.embedding is not None for n in out) and all(n.embedding is None for n in nodes)


# ---------------------------------------------------------------------- references


def test_reference_vectors() -> None:
    x = pairs()
    ref = ReferenceVectors(x[:1], ["old-0"])
    out = EMeansDedupTransformation(reference=ref, mode="report")(make_nodes(x))
    assert out[0].metadata[DUPLICATE_OF_KEY] == "old-0"
    assert out[0].metadata[DUPLICATE_SCORE_KEY] == pytest.approx(1.0)


def test_simple_vector_store_reference_uses_stored_vectors() -> None:
    x = pairs()
    store = SimpleVectorStore()
    store.add(make_nodes(x[:2], prefix="old"))
    out = EMeansDedupTransformation(reference=store)(make_nodes(x))
    assert [n.node_id for n in out] == ["node-2", "node-3"]  # 0, 1 and 4 are in the store, 5 copies 3


def test_store_nodes_with_embeddings() -> None:
    x = pairs()
    store = NodeStore()
    store.add(make_nodes(x[:1], prefix="old"))
    out = EMeansDedupTransformation(reference=store, mode="report")(make_nodes(x))
    assert out[0].metadata[DUPLICATE_OF_KEY] == "old-0"
    assert out[0].metadata[DUPLICATE_SCORE_KEY] == pytest.approx(1.0)


def test_store_hits_without_vectors_need_embed_model() -> None:
    x = pairs()
    old = make_nodes(x[:1], prefix="old")
    store = NodeStore(with_embeddings=False)
    store.add(old)
    with pytest.raises(ValueError, match=r"old-0.*without its vector"):
        EMeansDedupTransformation(reference=store)(make_nodes(x))
    model = KeyedEmbedding(table={old[0].get_content(metadata_mode=MetadataMode.EMBED): x[0].tolist()})
    out = EMeansDedupTransformation(reference=store, embed_model=model)(make_nodes(x))
    assert "node-0" not in [n.node_id for n in out]


async def test_async_matches_sync_and_computes_off_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    x = pairs()
    store = NodeStore(with_embeddings=False)
    old = make_nodes(x[:1], prefix="old")
    store.add(old)
    nodes = make_nodes(x)
    nodes[2].embedding = None
    texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in (old[0], nodes[2])]
    model = KeyedEmbedding(table={texts[0]: x[0].tolist(), texts[1]: x[2].tolist()})
    step = EMeansDedupTransformation(reference=store, embed_model=model, mode="report")
    expected = step(nodes)

    threads: set[int] = set()
    real = dedup_module.dedup

    def spy(*args: Any, **kwargs: Any) -> Any:
        threads.add(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(dedup_module, "dedup", spy)
    got = await step.acall(nodes)
    assert [n.model_dump() for n in got] == [n.model_dump() for n in expected]
    assert threading.get_ident() not in threads
    assert model.async_calls == 2  # the stored node once (returned for 6 rows), node-2 once


# One value dominates these rows: their normalised copies have an inner product more than 1e-6 below 1,
# which emeans-core before 0.2.6 did not match at threshold=1.0.
def rows_off_unit_norm(dim: int = 127, count: int = 5) -> np.ndarray:
    x = np.repeat(np.linspace(2e-4, 3e-4, 400, dtype=np.float32)[:, None], dim, axis=1)
    x[:, 0] = 1
    unit = emeans_core.l2_normalize(x)
    x = x[np.einsum("ij,ij->i", unit, unit, dtype=np.float64) < 1 - 1.02e-6]
    assert len(x) >= count
    return x[:count]


@pytest.mark.parametrize("against", ["batch", "vectors", "store"])
def test_exact_copies_match_at_threshold_one(against: str) -> None:
    for row in rows_off_unit_norm():
        reference: Any = None
        if against == "vectors":
            reference = ReferenceVectors(vectors=row[None], ids=["indexed"])
        elif against == "store":
            reference = SimpleVectorStore()
            reference.add([TextNode(id_="indexed", text="t", embedding=row.tolist())])
        x = np.stack([row, row]) if against == "batch" else row[None]
        step = EMeansDedupTransformation(threshold=1.0, device="cpu", reference=reference)
        kept = [n.node_id for n in step(make_nodes(x))]
        assert kept == (["node-0"] if against == "batch" else [])


# ---------------------------------------------------------------------- IngestionCache and workers


class SetEmbedding(TransformComponent):
    """Stands for an embedding step whose model changed between runs."""

    vectors: list[list[float]]

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        for node, vector in zip(nodes, self.vectors):
            node.embedding = vector
        return nodes


def test_ingestion_cache_never_serves_a_stale_dedup() -> None:
    x = pairs()
    cache = IngestionCache()
    first = IngestionPipeline(
        transformations=[SetEmbedding(vectors=x.tolist()), EMeansDedupTransformation()], cache=cache
    )
    assert len(first.run(nodes=make_nodes(None, n=6))) == 4
    distinct = np.eye(8, dtype=np.float32)[:6]
    second = IngestionPipeline(
        transformations=[SetEmbedding(vectors=distinct.tolist()), EMeansDedupTransformation()], cache=cache
    )
    assert len(second.run(nodes=make_nodes(None, n=6))) == 6  # same text and settings, new vectors


def test_to_dict_changes_every_call_and_round_trips() -> None:
    step = EMeansDedupTransformation(
        threshold=0.9, reference=ReferenceVectors(np.ones((1, 2)), ["r"]), embed_model=KeyedEmbedding()
    )
    a, b = step.to_dict(), step.to_dict()
    assert a[RUN_KEY] != b[RUN_KEY]
    assert "reference" not in a and "embed_model" not in a
    assert a["class_name"] == "EMeansDedupTransformation"
    back = EMeansDedupTransformation.from_dict(a)
    assert back.threshold == 0.9 and back.reference is None
    assert {k: v for k, v in back.to_dict().items() if k != RUN_KEY} == {k: v for k, v in a.items() if k != RUN_KEY}


def test_pipeline_workers_are_refused() -> None:
    pipeline = IngestionPipeline(transformations=[EMeansDedupTransformation()])
    with pytest.raises(RuntimeError, match="num_workers"):
        pipeline.run(nodes=make_nodes(pairs()), num_workers=2)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded, use of fork:DeprecationWarning")
async def test_pipeline_workers_are_refused_async() -> None:
    pipeline = IngestionPipeline(transformations=[EMeansDedupTransformation()])
    with pytest.raises(RuntimeError, match="num_workers"):
        await pipeline.arun(nodes=make_nodes(pairs()), num_workers=2)


def _pipeline_in_child() -> int:
    return len(IngestionPipeline(transformations=[EMeansDedupTransformation()]).run(nodes=make_nodes(pairs())))


def test_single_process_pipeline_inside_a_user_process_pool_runs() -> None:
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert pool.submit(_pipeline_in_child).result() == 4


def test_single_process_pipeline_runs() -> None:
    out = IngestionPipeline(transformations=[EMeansDedupTransformation()]).run(nodes=make_nodes(pairs()), num_workers=1)
    assert len(out) == 4


def test_text_node_type_is_kept() -> None:
    out = EMeansDedupTransformation()(make_nodes(pairs()))
    assert all(type(n) is TextNode for n in out)
