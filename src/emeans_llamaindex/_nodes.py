"""Node helpers shared by the components: embeddings in, metadata out.

Matrix conversion and its checks come from emeans-core (``as_matrix``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from emeans_core import warn_once
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import BaseNode, MetadataMode

MAX_NAMED = 10
"""Error messages name at most this many nodes."""


def embed_text(node: BaseNode) -> str:
    """The text an embedding step embeds: content with the metadata not excluded from embeddings."""
    return node.get_content(metadata_mode=MetadataMode.EMBED)


def _named(ids: Sequence[str]) -> str:
    shown = ", ".join(repr(i) for i in ids[:MAX_NAMED])
    return shown + (f" and {len(ids) - MAX_NAMED} more" if len(ids) > MAX_NAMED else "")


def plan_vectors(nodes: Sequence[BaseNode], embed_model: BaseEmbedding | None) -> list[int]:
    """Indexes of the nodes without an embedding; raises when there are some and no model to embed them."""
    missing = [i for i, node in enumerate(nodes) if node.embedding is None]
    if missing and embed_model is None:
        msg = (
            f"{len(missing)} node(s) have no embedding ({_named([nodes[i].node_id for i in missing])}). "
            "Place the dedup step after the embedding step, or give `embed_model`."
        )
        raise ValueError(msg)
    return missing


def check_count(computed: Sequence[Any], expected: int) -> None:
    if len(computed) != expected:
        msg = f"the embedding model returned {len(computed)} vectors for {expected} texts"
        raise ValueError(msg)


def text_lengths(nodes: Sequence[BaseNode]) -> list[int]:
    """Length of each node's content without metadata, for ``keep="longest"``."""
    return [len(node.get_content(metadata_mode=MetadataMode.NONE)) for node in nodes]


def node_ref(node: BaseNode, index: int) -> dict[str, Any]:
    """Identify a node in provenance metadata: its id and its index in the batch."""
    return {"id": node.node_id, "index": index}


def annotated(
    node: BaseNode,
    updates: dict[str, Any],
    *,
    owner: str,
    embedding: list[float] | None = None,
) -> BaseNode:
    """A copy of ``node`` with ``updates`` added to its metadata and excluded from embeddings and LLM prompts.

    Existing metadata keys are never overwritten (a warning, once per process, names them). The copy
    has its own ``metadata`` dict and ``excluded_*`` lists; other fields are shared with ``node``.
    ``embedding``, when given, is set on the copy.
    """
    clash = [key for key in updates if key in node.metadata]
    if clash:
        warn_once(
            f"clash:{owner}:{','.join(clash)}",
            "%s: metadata key(s) %s already present on a node; existing values are kept",
            owner,
            clash,
        )
    added = [key for key in updates if key not in node.metadata]
    change: dict[str, Any] = {
        "metadata": {**node.metadata, **{key: updates[key] for key in added}},
        "excluded_embed_metadata_keys": _extend(node.excluded_embed_metadata_keys, added),
        "excluded_llm_metadata_keys": _extend(node.excluded_llm_metadata_keys, added),
    }
    if embedding is not None:
        change["embedding"] = embedding
    return node.model_copy(update=change)


def _extend(keys: list[str], added: list[str]) -> list[str]:
    return [*keys, *(key for key in added if key not in keys)]
