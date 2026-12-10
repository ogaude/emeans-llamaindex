from __future__ import annotations

import copy
import threading
from typing import Any

import numpy as np
import pytest
from emeans_core import EmbeddingCache
from llama_index.core.callbacks import CallbackManager, CBEventType
from llama_index.core.callbacks.base_handler import BaseCallbackHandler
from llama_index.core.schema import MetadataMode, NodeWithScore

from emeans_llamaindex import EMeansDiversityPostprocessor
from emeans_llamaindex import diversity as diversity_module
from emeans_llamaindex.diversity import CLUSTER_KEY
from tests.conftest import KeyedEmbedding, blobs, make_nodes


def scored(x: np.ndarray | None, scores: list[float | None] | None = None, n: int | None = None) -> list[NodeWithScore]:
    nodes = make_nodes(x, n=n)
    scores = scores if scores is not None else [1.0 - 0.01 * i for i in range(len(nodes))]
    return [NodeWithScore(node=node, score=score) for node, score in zip(nodes, scores)]


def three_topics() -> np.ndarray:
    """Three well-separated topics, 4 nodes each, grouped by topic."""
    return blobs(3, 4, spread=0.01, seed=7)


def test_one_node_per_topic_by_score() -> None:
    x = three_topics()
    # Topic 0 holds the 4 best scores: a plain top-3 would take only topic 0.
    nodes = scored(x, [0.99, 0.98, 0.97, 0.96, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.55, 0.05])
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert [n.node.node_id for n in out] == ["node-0", "node-5", "node-10"]
    assert [n.score for n in out] == [0.99, 0.6, 0.55]  # scores unchanged, sorted highest first


def test_nodes_per_cluster() -> None:
    x = three_topics()
    nodes = scored(x, [0.99, 0.98, 0.97, 0.96, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.55, 0.05])
    out = EMeansDiversityPostprocessor(top_n=4, num_clusters=3, nodes_per_cluster=2, device="cpu").postprocess_nodes(
        nodes
    )
    assert [n.node.node_id for n in out] == ["node-0", "node-1", "node-5", "node-10"]


def test_missing_score_falls_back_to_retrieval_order() -> None:
    x = three_topics()
    nodes = scored(x, [0.1, 0.2, 0.3, 0.4, 0.9, 0.9, 0.9, 0.9, None, 0.8, 0.8, 0.8])
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert [n.node.node_id for n in out] == ["node-0", "node-4", "node-8"]  # first of each topic


def test_equal_scores_keep_retrieval_order() -> None:
    x = three_topics()
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(scored(x, [0.5] * 12))
    assert [n.node.node_id for n in out] == ["node-0", "node-4", "node-8"]


def test_edge_cases() -> None:
    post = EMeansDiversityPostprocessor(top_n=3)
    assert post.postprocess_nodes([]) == []
    one = scored(np.ones((1, 4), dtype=np.float32))
    assert post.postprocess_nodes(one) == one
    two = scored(np.eye(4, dtype=np.float32)[:2])
    assert [n.node.node_id for n in post.postprocess_nodes(two)] == ["node-0", "node-1"]  # k == n: no clustering
    assert post.last_fit is None
    mixed = [*scored(np.ones((1, 4), dtype=np.float32)), *scored(np.ones((1, 3), dtype=np.float32))]
    mixed[1].node.id_ = "other"
    with pytest.raises(ValueError, match=r"mixed|dimension"):
        post.postprocess_nodes(mixed)


def test_num_clusters_larger_than_input_is_clamped() -> None:
    out = EMeansDiversityPostprocessor(top_n=2, num_clusters=50).postprocess_nodes(scored(three_topics()))
    assert len(out) == 2


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"top_n": 0}, ">= 1"), ({"nodes_per_cluster": 0}, ">= 1"), ({"num_clusters": 0}, ">= 1")],
)
def test_invalid_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EMeansDiversityPostprocessor(**kwargs)


def test_inputs_unchanged_and_metadata_only_on_copies() -> None:
    nodes = scored(three_topics())
    before = copy.deepcopy([(n.node.model_dump(), n.score) for n in nodes])
    plain = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert all(any(p is n for n in nodes) for p in plain)  # default: the input objects, no metadata
    marked = EMeansDiversityPostprocessor(top_n=3, device="cpu", add_metadata=True).postprocess_nodes(nodes)
    assert [(n.node.model_dump(), n.score) for n in nodes] == before
    for out in marked:
        assert isinstance(out.metadata[CLUSTER_KEY], int)
        for mode in (MetadataMode.EMBED, MetadataMode.LLM):
            assert CLUSTER_KEY not in out.node.get_content(metadata_mode=mode)


def test_embeddings_from_model_then_cache() -> None:
    x = three_topics()
    texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in make_nodes(x)]
    model = KeyedEmbedding(table={t: v.tolist() for t, v in zip(texts, x)})
    cache = EmbeddingCache()
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", embed_model=model, embedding_cache=cache)
    first = post.postprocess_nodes(scored(None, n=12))
    assert model.texts == texts
    second = post.postprocess_nodes(scored(None, n=12))
    assert len(model.texts) == 12  # all from the cache the second time
    assert [n.node.node_id for n in first] == [n.node.node_id for n in second]
    with_vectors = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(scored(x))
    assert [n.node.node_id for n in first] == [n.node.node_id for n in with_vectors]


def test_settings_embed_model_is_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    model = KeyedEmbedding()
    monkeypatch.setattr(diversity_module.Settings, "_embed_model", model)
    EMeansDiversityPostprocessor(top_n=2).postprocess_nodes(scored(None, n=5))
    assert len(model.texts) == 5


def test_reranking_event() -> None:
    class Recorder(BaseCallbackHandler):
        def __init__(self) -> None:
            super().__init__([], [])
            self.events: list[tuple[CBEventType, dict[str, Any] | None]] = []

        def on_event_start(self, event_type: CBEventType, payload: dict[str, Any] | None = None, **kw: Any) -> str:
            self.events.append((event_type, payload))
            return kw.get("event_id", "")

        def on_event_end(self, event_type: CBEventType, payload: dict[str, Any] | None = None, **kw: Any) -> None:
            self.events.append((event_type, payload))

        def start_trace(self, trace_id: str | None = None) -> None: ...

        def end_trace(self, trace_id: str | None = None, trace_map: Any = None) -> None: ...

    recorder = Recorder()
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", callback_manager=CallbackManager([recorder]))
    out = post.postprocess_nodes(scored(three_topics()), query_str="q")
    assert [e for e, _ in recorder.events] == [CBEventType.RERANKING, CBEventType.RERANKING]
    assert recorder.events[1][1] is not None and recorder.events[1][1]["nodes"] == out


async def test_async_matches_sync_and_clusters_off_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    x = three_topics()
    texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in make_nodes(x)]
    model = KeyedEmbedding(table={t: v.tolist() for t, v in zip(texts, x)})
    post = EMeansDiversityPostprocessor(top_n=3, num_clusters=3, device="cpu", embed_model=model)
    expected = post.postprocess_nodes(scored(None, n=12))

    threads: set[int] = set()
    real = diversity_module.fit

    def spy(*args: Any, **kwargs: Any) -> Any:
        threads.add(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(diversity_module, "fit", spy)
    got = await post.apostprocess_nodes(scored(None, n=12))
    assert [n.node.node_id for n in got] == [n.node.node_id for n in expected]
    assert threads and threading.get_ident() not in threads
    assert model.async_calls == 12


def test_to_dict_round_trip() -> None:
    post = EMeansDiversityPostprocessor(top_n=5, embed_model=KeyedEmbedding(), embedding_cache=EmbeddingCache())
    data = post.to_dict()
    assert data["class_name"] == "EMeansDiversityPostprocessor"
    assert "embed_model" not in data and "embedding_cache" not in data
    assert EMeansDiversityPostprocessor.from_dict(data).top_n == 5
