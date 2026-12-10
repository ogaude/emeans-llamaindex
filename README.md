# emeans-llamaindex

Near-duplicate removal and diversity reranking for [LlamaIndex](https://github.com/run-llama/llama_index),
built on e-means k-means through [emeans-core](https://github.com/ogaude/emeans-core).

**Status: in development, not released.**

## Install (from source)

```bash
pip install -e .
```

The CPU path needs nothing else: emeans-core brings faiss-cpu. For AMD GPUs, install a ROCm build of
torch first, then the `[rocm]` extra (`pip install -e ".[rocm]"`). There is no torch extra on purpose:
pip would take the PyPI (CUDA) wheel.

## Near-duplicate removal at ingestion: `EMeansDedupTransformation`

A `TransformComponent` for an `IngestionPipeline`. Place it **after the embedding step**: it reads
`node.embedding`.

```python
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from emeans_llamaindex import EMeansDedupTransformation

pipeline = IngestionPipeline(
    transformations=[SentenceSplitter(), embed_model, EMeansDedupTransformation(threshold=0.92)],
)
nodes = pipeline.run(documents=documents)
```

A node is dropped when its cosine similarity to an earlier kept node is at least `threshold`. e-means
splits large batches into clusters and compares each node within its own cluster and the
`neighbor_clusters` nearest others, so a duplicate can be missed but a drop is always a real pair.
With the default `num_clusters=None`, batches of at most `max_cluster_size` nodes skip clustering
and are compared exactly. The check itself is
`emeans_core.dedup`; its parameters keep their names here.

LlamaIndex's docstore strategies (`DUPLICATES_ONLY`, `UPSERTS`) skip nodes whose hash is identical;
this step catches near-duplicates. The two can be combined.

- **Nodes without an embedding** raise an error naming them, unless you give `embed_model=`: those
  nodes are then embedded here (their embed text, as an embedding step would), and the returned
  copies carry the embedding.
- **`mode="report"`** returns every node and marks proposed drops; `find_duplicates(nodes)` returns
  the `DedupReport` alone, and `last_report` holds the last run's (with the backend that ran).
- **`keep="longest"`** keeps the node with the longest text of each duplicate group.
- **Metadata** (`add_metadata=True`), flat values only, so vector stores that require flat metadata
  accept them:

  | Key | Type | On |
  |---|---|---|
  | `emeans_duplicate_count` | int | a kept node that absorbed others: how many |
  | `emeans_duplicate_ids` | str | the same node: the absorbed nodes' ids, as a JSON list |
  | `emeans_duplicate_of` | str | a node marked as a duplicate (report mode): the id of the node or reference entry that absorbs it |
  | `emeans_duplicate_score` | float | the same node: its cosine similarity to that node or entry |
  | `emeans_cluster_id` | int | every returned node, when clustering ran |

  These keys are added to `excluded_embed_metadata_keys` and `excluded_llm_metadata_keys`, so they
  reach neither embeddings nor prompts. A key already present on a node is left as it is.
- **What changes:** the input nodes are never modified. A returned node that gets metadata or an
  embedding is a copy, with its own `metadata` dict and `excluded_*` lists; the others are the input
  objects.

### Checking against what is already indexed

`reference=` takes `ReferenceVectors(vectors, ids)` (from `emeans_core`, re-exported here) or a
LlamaIndex vector store. A store is queried with each node's vector (`reference_top_k` neighbours); the
vectors of the hits come from the returned nodes, else from `SimpleVectorStore.get`, else from
embedding the returned nodes' text with `embed_model`. A hit with none of these is an error, never a
silent miss.

### `IngestionCache` and `num_workers`

- `IngestionCache` keys a step by its input text and metadata and by its settings, not by the
  embeddings it reads, so a cached dedup result could belong to other vectors or to a reference that
  has changed. This step therefore never reuses a cached result: it runs on every call (the cache
  still stores an unused entry per run). Steps before and after it keep their cache. Storing that
  entry copies the batch, which costs time on large batches (see BENCHMARKS.md): if you do not use
  the cache, build the pipeline with `disable_cache=True`, or run this step on the pipeline's
  result.
- `num_workers > 1` splits the nodes across processes, and dedup in each would miss duplicates
  across them. The step raises in a pipeline worker instead. Run the pipeline with one worker, or a
  parallel pipeline without this step and then this step on its result.

## Diversity at query time: `EMeansDiversityPostprocessor`

A node postprocessor for a query engine or retriever. Retrieve more nodes than you need; it clusters
them by embedding and keeps the best-scored ones from different clusters, so the answer is not built
from near-identical passages.

```python
from emeans_llamaindex import EMeansDiversityPostprocessor

query_engine = index.as_query_engine(
    similarity_top_k=20,
    node_postprocessors=[EMeansDiversityPostprocessor(top_n=4)],
)
```

The nodes are grouped into `num_clusters` clusters (default `top_n`, clamped with a warning to the
number of nodes); each cluster gives at most `nodes_per_cluster` nodes, its best-scored ones, and the
result holds at most `top_n` nodes.

- **Relevance** is the retriever's `NodeWithScore.score`, as for LlamaIndex rerankers: the result is
  sorted by it, highest first, and scores are returned unchanged. If any node has no score, retrieval
  order stands for relevance (earlier is better) and is kept.
- **Embeddings** come from `node.embedding` when the retriever returned them, else from
  `embedding_cache=` (an `emeans_core.EmbeddingCache`, one per embedding model), else from
  `embed_model=` (`Settings.embed_model` when not given), which embeds each node's embed text. The
  query is not embedded.
- **Clustering** is cosine by default (`normalize=False` for Euclidean). `device="auto"` stays on the
  CPU for retrieval-sized inputs; `last_fit` holds the last clustering run, with the backend that ran.
  When there are no more nodes than clusters, no clustering runs.
- **Metadata** (`add_metadata=True`, off by default): the kept nodes are returned as copies carrying
  `emeans_cluster_id` (int), excluded from embeddings and LLM prompts; a key already present is left
  as it is. Otherwise the input nodes are returned as they are.
- **Async:** `apostprocess_nodes` embeds with the model's async method and clusters in a worker thread.
  Both paths emit a `RERANKING` callback event.

## Bug reports

Include the output of `python -m emeans_llamaindex.env --alias <any-name>`: a sanitised platform
manifest (no hostname, username, home directory, or environment variables outside a short allowlist).

## License

MIT.
