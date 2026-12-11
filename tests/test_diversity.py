from __future__ import annotations

import copy
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from emeans_core import EmbeddingCache
from llama_index.core.callbacks import CallbackManager, CBEventType
from llama_index.core.callbacks.base_handler import BaseCallbackHandler
from llama_index.core.schema import MetadataMode, NodeWithScore

from emeans_llamaindex import EMeansDiversityPostprocessor
from emeans_llamaindex import diversity as diversity_module
from emeans_llamaindex.diversity import QUERY_CLUSTER_KEY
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
        assert isinstance(out.metadata[QUERY_CLUSTER_KEY], int)
        for mode in (MetadataMode.EMBED, MetadataMode.LLM):
            assert QUERY_CLUSTER_KEY not in out.node.get_content(metadata_mode=mode)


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


# ---------------------------------------------------------------------- review regressions


def test_query_cluster_key_does_not_clash_with_ingestion_cluster_id() -> None:
    nodes = scored(three_topics())
    for nws in nodes:
        nws.node.metadata["emeans_cluster_id"] = 99  # written by EMeansDedupTransformation at ingestion
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu", add_metadata=True).postprocess_nodes(nodes)
    assert [n.metadata["emeans_cluster_id"] for n in out] == [99, 99, 99]  # ingestion id kept
    assert len({n.metadata[QUERY_CLUSTER_KEY] for n in out}) == 3  # one query cluster each


def test_bad_model_vector_is_not_cached() -> None:
    x = three_topics()
    texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in make_nodes(x)]
    good = {t: v.tolist() for t, v in zip(texts, x)}
    bad = {**good, texts[3]: [float("nan")] * x.shape[1]}
    cache = EmbeddingCache()
    broken = EMeansDiversityPostprocessor(top_n=3, embed_model=KeyedEmbedding(table=bad), embedding_cache=cache)
    with pytest.raises(ValueError, match="node-3"):
        broken.postprocess_nodes(scored(None, n=12))
    healthy = KeyedEmbedding(table=good)
    out = EMeansDiversityPostprocessor(top_n=3, embed_model=healthy, embedding_cache=cache).postprocess_nodes(
        scored(None, n=12)
    )
    assert len(out) == 3
    assert len(healthy.texts) == 12  # nothing from the failed call was cached


def test_nan_score_falls_back_to_retrieval_order() -> None:
    x = three_topics()
    scores = [0.9, float("nan"), 0.8, 0.95, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.55, 0.05]
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(scored(x, scores))
    assert [n.node.node_id for n in out] == ["node-0", "node-4", "node-8"]  # first of each topic


def topic_of(node_id: str) -> int:
    return int(node_id.split("-")[1]) // 4  # three_topics(): 4 nodes per topic, grouped


def fit_by_topic(x: np.ndarray, k: int, **kwargs: Any) -> Any:
    """Stands in for ``fit``: labels rows of ``three_topics()`` by topic, so that a test of the selection does
    not depend on the optimum k-means finds."""
    return SimpleNamespace(labels=np.argmax(x @ three_topics()[[0, 4, 8]].T, axis=1))


@pytest.mark.parametrize("zero_at", [0, 4])
def test_zero_embedding_is_a_group_beyond_the_clusters(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, zero_at: int
) -> None:
    monkeypatch.setattr(diversity_module, "fit", fit_by_topic)
    x = three_topics()
    x[zero_at] = 0.0
    zero_id = f"node-{zero_at}"

    def kept(top_n: int, zero_score: float) -> list[str]:
        nodes = scored(x)
        nodes[zero_at].score = zero_score
        post = EMeansDiversityPostprocessor(top_n=top_n, num_clusters=3, device="cpu", fill=False)
        return [n.node.node_id for n in post.postprocess_nodes(nodes)]

    for score in (2.0, 0.0):  # 4 places: the 3 topics and the zero group
        ids = kept(4, score)
        assert zero_id in ids
        assert {topic_of(i) for i in ids if i != zero_id} == {0, 1, 2}
    ids = kept(3, 2.0)  # 3 places: it competes by score, and the best score wins one
    assert ids[0] == zero_id and {topic_of(i) for i in ids[1:]} == {0, 1}
    assert {topic_of(i) for i in kept(3, 0.0)} == {0, 1, 2} and zero_id not in kept(3, 0.0)
    assert zero_id in caplog.text


def test_zero_embedding_warning_names_each_node(caplog: pytest.LogCaptureFixture) -> None:
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu")
    for zero_at in (5, 9):
        x = three_topics()
        x[zero_at] = 0.0
        post.postprocess_nodes(scored(x))
    assert "node-5" in caplog.text and "node-9" in caplog.text


def test_no_embedding_calls_when_nothing_is_clustered() -> None:
    model = KeyedEmbedding()
    out = EMeansDiversityPostprocessor(top_n=3, embed_model=model).postprocess_nodes(scored(None, n=2))  # k == n
    assert len(out) == 2
    out = EMeansDiversityPostprocessor(top_n=1, embed_model=model).postprocess_nodes(scored(None, n=10))  # k == 1
    assert [n.node.node_id for n in out] == ["node-0"]  # best score
    assert model.texts == []


def test_last_fit_describes_the_last_call() -> None:
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu")
    post.postprocess_nodes(scored(three_topics()))
    assert post.last_fit is not None
    post.postprocess_nodes(scored(three_topics()[:3]))  # no clustering
    assert post.last_fit is None


def test_settings_validated_on_assignment_and_construction() -> None:
    post = EMeansDiversityPostprocessor()
    for name in ("top_n", "nodes_per_cluster"):
        with pytest.raises(ValueError, match=">= 1"):
            setattr(post, name, 0)
    with pytest.raises(ValueError, match="positive finite"):
        EMeansDiversityPostprocessor(nepochs=0)
    with pytest.raises(ValueError, match=">= 0"):
        EMeansDiversityPostprocessor(gpu_threshold=-1)
    for seed in (-1, 2**32):
        with pytest.raises(ValueError, match="2\\*\\*32"):
            EMeansDiversityPostprocessor(seed=seed)


def test_mixed_embedding_sources_warn(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diversity_module.Settings, "_embed_model", KeyedEmbedding(dim=16))
    nodes = scored(three_topics())
    for nws in nodes[6:]:
        nws.node.embedding = None
    EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert "not comparable" in caplog.text


def test_result_is_filled_up_to_top_n() -> None:
    a, b = blobs(2, 1, seed=3)
    x = np.stack([a if i % 2 == 0 else b for i in range(20)])  # only 2 distinct embeddings
    out = EMeansDiversityPostprocessor(top_n=4, device="cpu").postprocess_nodes(scored(x))
    ids = [n.node.node_id for n in out]
    assert len(ids) == 4
    assert ids[:2] == ["node-0", "node-1"]  # the best of each cluster lead (scores fall with the index)
    assert [n.score for n in out] == sorted((n.score for n in out), reverse=True)


def test_fill_false_caps_each_cluster() -> None:
    nodes = scored(three_topics())
    filled = EMeansDiversityPostprocessor(top_n=5, num_clusters=2, device="cpu").postprocess_nodes(nodes)
    capped = EMeansDiversityPostprocessor(top_n=5, num_clusters=2, device="cpu", fill=False).postprocess_nodes(nodes)
    assert len(filled) == 5
    assert len(capped) == 2  # one node per cluster, never more


def test_last_fit_reset_when_a_call_fails() -> None:
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu")
    post.postprocess_nodes(scored(three_topics()))
    assert post.last_fit is not None
    broken = scored(three_topics())
    broken[2].node.embedding = [float("nan")] * len(broken[2].node.embedding)
    with pytest.raises(ValueError, match="node-2"):
        post.postprocess_nodes(broken)
    assert post.last_fit is None


def test_mixed_warning_not_raised_when_the_cache_supplies_vectors(caplog: pytest.LogCaptureFixture) -> None:
    x = three_topics()
    nodes = scored(x)
    cache = EmbeddingCache()
    cache.put_many([nws.node.get_content(metadata_mode=MetadataMode.EMBED) for nws in nodes[6:]], x[6:].tolist())
    for nws in nodes[6:]:
        nws.node.embedding = None
    EMeansDiversityPostprocessor(top_n=3, device="cpu", embedding_cache=cache).postprocess_nodes(nodes)
    assert "not comparable" not in caplog.text


def test_no_embedding_when_no_cluster_can_reach_its_cap() -> None:
    model = KeyedEmbedding()
    post = EMeansDiversityPostprocessor(top_n=3, nodes_per_cluster=3, embed_model=model)
    out = post.postprocess_nodes(scored(None, n=20))
    assert [n.node.node_id for n in out] == ["node-0", "node-1", "node-2"]  # the plain top-3
    assert model.texts == []


async def test_reassignment_during_a_call_does_not_change_it(monkeypatch: pytest.MonkeyPatch) -> None:
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu")
    nodes = scored(three_topics()[:3])  # n == top_n: no clustering planned
    original = diversity_module.EMeansDiversityPostprocessor._select

    def select_after_change(self: Any, *args: Any) -> Any:
        post.top_n = 2  # changed while the call runs
        return original(self, *args)

    monkeypatch.setattr(diversity_module.EMeansDiversityPostprocessor, "_select", select_after_change)
    out = await post.apostprocess_nodes(nodes)
    assert len(out) == 3  # the call keeps the settings it started with


def test_infinite_scores_sort_normally() -> None:
    x = three_topics()
    scores = [float("-inf"), 0.98, 0.97, 0.96, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.55, float("inf")]
    out = EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(scored(x, scores))
    assert [n.node.node_id for n in out] == ["node-11", "node-1", "node-5"]


def test_identical_zero_nodes_do_not_fill_the_result() -> None:
    x = np.concatenate([np.zeros((4, 16), dtype=np.float32), three_topics()])  # the zero nodes score best
    # Cosine: the zero nodes are a group beyond the 3 clusters. Euclidean: they are one of 4 clusters.
    for normalize, k in ((True, 3), (False, 4)):
        post = EMeansDiversityPostprocessor(top_n=4, num_clusters=k, device="cpu", normalize=normalize)
        ids = [int(n.node.node_id.split("-")[1]) for n in post.postprocess_nodes(scored(x))]
        assert sorted(i // 4 for i in ids) == [0, 1, 2, 3]  # one zero node and one node per topic


def test_euclidean_clusters_zero_vectors(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    rows: list[int] = []
    real = diversity_module.fit

    def spy(x: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        rows.append(len(x))
        return real(x, *args, **kwargs)

    monkeypatch.setattr(diversity_module, "fit", spy)
    x = three_topics()
    x[7] = 0.0
    EMeansDiversityPostprocessor(top_n=3, device="cpu", normalize=False).postprocess_nodes(scored(x))
    assert "all-zero" not in caplog.text  # an ordinary point: no warning
    EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(scored(x))
    assert rows == [12, 11]


def test_zero_warnings_are_bounded(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diversity_module, "MAX_ZERO_NAMED", 2)
    monkeypatch.setattr(diversity_module, "_zero_named", set())
    x = three_topics()
    x[:4] = 0.0
    nodes = scored(x)
    for i, nws in enumerate(nodes):
        nws.node.id_ = f"bounded-{i}"
    EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert "bounded-0" in caplog.text and "bounded-1" in caplog.text
    assert "bounded-2" not in caplog.text and "further ones are not named" in caplog.text


@pytest.mark.parametrize("known", ["carried", "cached"])
def test_wrong_dimension_model_vectors_are_not_cached(known: str) -> None:
    x = three_topics()
    nodes = scored(x)
    texts = [n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
    cache = EmbeddingCache()
    if known == "cached":
        cache.put_many(texts[:6], x[:6].tolist())
    for nws in nodes if known == "cached" else nodes[6:]:
        nws.node.embedding = None
    before = len(cache)
    # The model's vectors agree with each other (8 dimensions), not with the known ones (16).
    post = EMeansDiversityPostprocessor(top_n=3, embed_model=KeyedEmbedding(dim=8), embedding_cache=cache)
    with pytest.raises(ValueError, match="dimension"):
        post.postprocess_nodes(nodes)
    assert len(cache) == before


async def test_settings_changed_while_embedding_do_not_change_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    real = diversity_module.fit

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(diversity_module, "fit", spy)
    first, second = EmbeddingCache(), EmbeddingCache()

    class Changing(KeyedEmbedding):
        async def _aget_text_embedding(self, text: str) -> list[float]:
            post.seed, post.nepochs, post.init = 7, 1.0, "sample"
            post.normalize, post.embedding_cache, post.embed_model = False, second, None
            return await super()._aget_text_embedding(text)

    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", embed_model=Changing(), embedding_cache=first)
    await post.apostprocess_nodes(scored(None, n=12))
    assert post.seed == 7  # the change did happen during the call
    (used,) = seen
    assert (used["seed"], used["nepochs"], used["init"], used["spherical"]) == (1234, None, "auto", True)
    assert (len(first), len(second)) == (12, 0)


def test_last_fit_none_when_the_call_fails_after_clustering(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        msg = "after clustering"
        raise RuntimeError(msg)

    monkeypatch.setattr(diversity_module, "annotated", fail)
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", add_metadata=True)
    with pytest.raises(RuntimeError, match="after clustering"):
        post.postprocess_nodes(scored(three_topics()))
    assert post.last_fit is None


def test_fill_takes_one_more_node_per_cluster_at_a_time() -> None:
    # Topic 0 holds the best scores: filling by score alone would return its 4 nodes.
    nodes = scored(three_topics(), [0.99, 0.98, 0.97, 0.96, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1, 0.55, 0.05])
    out = EMeansDiversityPostprocessor(top_n=6, num_clusters=3, device="cpu").postprocess_nodes(nodes)
    assert [n.node.node_id for n in out] == ["node-0", "node-1", "node-5", "node-10", "node-4", "node-8"]
    out = EMeansDiversityPostprocessor(top_n=5, num_clusters=3, device="cpu").postprocess_nodes(nodes)
    assert [n.node.node_id for n in out] == ["node-0", "node-1", "node-5", "node-10", "node-4"]


def test_single_cluster_without_fill_gives_nodes_per_cluster() -> None:
    post = EMeansDiversityPostprocessor(top_n=5, num_clusters=1, nodes_per_cluster=2, fill=False)
    assert [n.node.node_id for n in post.postprocess_nodes(scored(None, n=10))] == ["node-0", "node-1"]


def test_mixed_warning_is_raised_for_each_model(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("model-a", "model-b", "model-a"):
        monkeypatch.setattr(diversity_module.Settings, "_embed_model", KeyedEmbedding(model_name=name))
        nodes = scored(three_topics())
        nodes[-1].node.embedding = None
        EMeansDiversityPostprocessor(top_n=3, device="cpu").postprocess_nodes(nodes)
    assert caplog.text.count("model-a") == 1 and caplog.text.count("model-b") == 1


async def test_async_checks_vectors_off_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    threads: list[int] = []
    real = diversity_module.as_matrix

    def spy(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(diversity_module, "as_matrix", spy)
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", embed_model=KeyedEmbedding())
    await post.apostprocess_nodes(scored(None, n=12))
    assert threads and threading.get_ident() not in threads


def test_no_embedding_when_every_node_is_returned() -> None:
    model = KeyedEmbedding()
    nodes = scored(None, n=5)
    post = EMeansDiversityPostprocessor(top_n=6, num_clusters=3, device="cpu", embed_model=model)
    assert len(post.postprocess_nodes(nodes)) == 5
    assert model.texts == [] and post.last_fit is None
    post.fill = False  # now a cluster's cap can drop nodes
    assert len(post.postprocess_nodes(nodes)) <= 3
    assert len(model.texts) == 5


@pytest.mark.parametrize("normalize", [True, False])
def test_cached_zero_vector_is_asked_for_again_only_in_cosine(normalize: bool) -> None:
    x = three_topics()
    nodes = scored(None, n=12)
    texts = [n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
    table = {t: v.tolist() for t, v in zip(texts, x)}
    cache = EmbeddingCache()
    faulty = KeyedEmbedding(table={**table, texts[4]: [0.0] * x.shape[1]})
    EMeansDiversityPostprocessor(
        device="cpu", normalize=normalize, embed_model=faulty, embedding_cache=cache
    ).postprocess_nodes(nodes)
    recovered = KeyedEmbedding(table=table)
    EMeansDiversityPostprocessor(
        device="cpu", normalize=normalize, embed_model=recovered, embedding_cache=cache
    ).postprocess_nodes(nodes)
    assert recovered.texts == ([texts[4]] if normalize else [])
    assert len(cache) == 12


def test_mixed_dimensions_name_the_nodes() -> None:
    for top_n in (3, 12):  # with and without clustering
        nodes = scored(three_topics())
        nodes[7].node.embedding = [1.0] * 8
        with pytest.raises(ValueError, match=r"mixed embedding dimensions: 8 for node\(s\) 'node-7'; 16 for"):
            EMeansDiversityPostprocessor(top_n=top_n, device="cpu").postprocess_nodes(nodes)


def test_last_fit_covers_the_clustered_nodes_only() -> None:
    x = three_topics()
    x[4] = 0.0
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu")
    post.postprocess_nodes(scored(x))
    assert post.last_fit is not None and len(post.last_fit.labels) == 11


def test_first_contributions_beyond_top_n_are_cut_by_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diversity_module, "fit", fit_by_topic)
    nodes = scored(three_topics(), [0.99, 0.98, 0.1, 0.1, 0.97, 0.96, 0.1, 0.1, 0.5, 0.4, 0.1, 0.1])
    post = EMeansDiversityPostprocessor(top_n=4, num_clusters=3, nodes_per_cluster=2, device="cpu")
    assert [n.node.node_id for n in post.postprocess_nodes(nodes)] == ["node-0", "node-1", "node-4", "node-5"]


def test_add_metadata_embeds_even_when_clusters_cannot_change_the_result() -> None:
    for add_metadata, embedded in ((False, 0), (True, 20)):
        model = KeyedEmbedding()
        EMeansDiversityPostprocessor(
            top_n=3, nodes_per_cluster=3, add_metadata=add_metadata, device="cpu", embed_model=model
        ).postprocess_nodes(scored(None, n=20))
        assert len(model.texts) == embedded


@pytest.mark.parametrize("cached_by", ["cosine", "euclidean"])
def test_cached_zero_vector_is_asked_for_again_once(cached_by: str) -> None:
    x = three_topics()
    texts = [n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in scored(x)]
    model = KeyedEmbedding(table={**{t: v.tolist() for t, v in zip(texts, x)}, texts[4]: [0.0] * x.shape[1]})
    cache = EmbeddingCache()
    EMeansDiversityPostprocessor(
        device="cpu", normalize=cached_by == "cosine", embed_model=model, embedding_cache=cache
    ).postprocess_nodes(scored(None, n=12))
    post = EMeansDiversityPostprocessor(device="cpu", embed_model=model, embedding_cache=cache)
    asked = []
    for _ in range(3):
        before = len(model.texts)
        post.postprocess_nodes(scored(None, n=12))
        asked.append(model.texts[before:])
    assert asked == [[texts[4]], [], []]  # a permanent zero costs one more call, not one per query


@pytest.mark.parametrize("use_async", [False, True])
async def test_failed_retry_of_a_cached_zero_uses_the_cache(use_async: bool) -> None:
    class Down(KeyedEmbedding):
        def _vector(self, text: str) -> list[float]:
            msg = "model down"
            raise RuntimeError(msg)

    x = three_topics()
    x[4] = 0.0
    texts = [n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in scored(x)]

    async def run(cache: EmbeddingCache) -> list[NodeWithScore]:
        post = EMeansDiversityPostprocessor(top_n=3, device="cpu", embed_model=Down(), embedding_cache=cache)
        nodes = scored(None, n=12)
        return await post.apostprocess_nodes(nodes) if use_async else post.postprocess_nodes(nodes)

    cache = EmbeddingCache()
    cache.put_many(texts, x.tolist())
    assert len(await run(cache)) == 3
    partial = EmbeddingCache()
    partial.put_many(texts[:11], x[:11].tolist())
    with pytest.raises(RuntimeError, match="model down"):  # node-11 has no vector at all
        await run(partial)


def test_zero_nodes_are_one_group_without_clustering(caplog: pytest.LogCaptureFixture) -> None:
    x = three_topics()[[0, 4, 8, 1]]
    x[:2] = 0.0

    def kept(**kwargs: Any) -> list[str]:
        post = EMeansDiversityPostprocessor(top_n=4, device="cpu", **kwargs)
        out = post.postprocess_nodes(scored(x))
        assert post.last_fit is None
        return [n.node.node_id for n in out]

    assert kept(fill=False, normalize=False) == ["node-0", "node-1", "node-2", "node-3"]
    assert "all-zero" not in caplog.text
    assert kept(fill=False) == ["node-0", "node-2", "node-3"]
    assert "node-0" in caplog.text and "node-1" in caplog.text
    assert len(kept()) == 4


def test_zero_warning_when_every_node_is_returned(caplog: pytest.LogCaptureFixture) -> None:
    x = three_topics()[:8]
    x[3] = 0.0
    out = EMeansDiversityPostprocessor(top_n=10, num_clusters=3, device="cpu").postprocess_nodes(scored(x))
    assert len(out) == 8 and "'node-3' has an all-zero embedding" in caplog.text


def test_cached_zero_without_a_usable_default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoModel:
        @property
        def embed_model(self) -> Any:
            msg = "no default model"
            raise ValueError(msg)

    monkeypatch.setattr(diversity_module, "Settings", NoModel())
    x = three_topics()
    x[4] = 0.0
    cache = EmbeddingCache()
    cache.put_many([n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in scored(x)], x.tolist())
    post = EMeansDiversityPostprocessor(top_n=3, device="cpu", embedding_cache=cache)
    assert len(post.postprocess_nodes(scored(None, n=12))) == 3  # everything needed is in the cache
    with pytest.raises(ValueError, match="no default model"):
        post.postprocess_nodes(scored(None, n=13))
