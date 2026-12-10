"""Every Python block of README.md runs, with stand-ins for the names it leaves to the reader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM

from tests.conftest import KeyedEmbedding

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_readme_has_python_blocks() -> None:
    assert len(BLOCKS) >= 2


@pytest.fixture
def namespace(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What the README's blocks assume: an embedding model, documents, an index (with a mock LLM)."""
    embed_model = KeyedEmbedding(dim=16)
    monkeypatch.setattr(Settings, "_embed_model", embed_model)
    monkeypatch.setattr(Settings, "_llm", MockLLM())
    text = "The same paragraph about e-means clustering, repeated across a re-ingested corpus."
    documents = [Document(text=text), Document(text=text), Document(text="A different note about retrieval.")]
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    return {"embed_model": embed_model, "documents": documents, "index": index}


@pytest.mark.parametrize("block", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_block_runs(block: str, namespace: dict[str, Any]) -> None:
    exec(compile(block, str(README), "exec"), namespace)
    if "nodes" in namespace:  # the dedup block: one of the two identical documents is dropped
        texts = [node.get_content() for node in namespace["nodes"]]
        assert len(texts) == len(set(texts))
    if "query_engine" in namespace:  # the postprocessor block: a query goes through it
        assert namespace["query_engine"].query("What is e-means?").source_nodes
