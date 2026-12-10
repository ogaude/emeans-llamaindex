"""Every Python block of README.md runs, with stand-ins for the names it leaves to the reader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM

from emeans_llamaindex import EMeansDiversityPostprocessor
from tests.conftest import KeyedEmbedding

README = Path(__file__).resolve().parents[1] / "README.md"
DISTINCT_NOTES = 5
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_readme_has_python_blocks() -> None:
    assert len(BLOCKS) >= 2


@pytest.fixture
def namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the README's blocks assume: an embedding model, documents, an index (with a mock LLM)."""
    embed_model = KeyedEmbedding(dim=16)
    monkeypatch.setattr(Settings, "_embed_model", embed_model)
    monkeypatch.setattr(Settings, "_llm", MockLLM())
    # One exact duplicate pair plus distinct notes: more than top_n=4 nodes, so the postprocessor clusters.
    text = "The same paragraph about e-means clustering, repeated across a re-ingested corpus."
    others = [Document(text=f"Note {i} about a different retrieval topic.") for i in range(DISTINCT_NOTES)]
    documents = [Document(text=text), Document(text=text), *others]
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    return {"embed_model": embed_model, "documents": documents, "index": index}


@pytest.mark.parametrize("block", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_block_runs(block: str, namespace: dict[str, Any]) -> None:
    exec(compile(block, str(README), "exec"), namespace)
    if "nodes" in namespace:  # the dedup block: exactly one of the two identical documents is dropped
        texts = [node.get_content() for node in namespace["nodes"]]
        assert len(texts) == 1 + DISTINCT_NOTES
        assert len(set(texts)) == len(texts)
    if "query_engine" in namespace:  # the postprocessor block: all 7 nodes are retrieved, at most top_n=4 kept
        engine = namespace["query_engine"]
        kept = engine.query("What is e-means?").source_nodes
        # At most one node per cluster: 4 when every cluster is non-empty, fewer if e-means leaves one empty.
        assert 1 < len(kept) <= 4
        (post,) = [p for p in engine._node_postprocessors if isinstance(p, EMeansDiversityPostprocessor)]
        assert post.last_fit is not None  # clustering ran (7 nodes, 4 clusters)
