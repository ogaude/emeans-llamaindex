# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); while in 0.x, a breaking change bumps
the minor version.

## [Unreleased]

### Added

- Packaging (`llama-index-core>=0.14.0,<0.15`, `emeans-core>=0.2.5,<0.3`, `[rocm]` extra through
  `emeans-core[rocm]`), CI on the CPU, and a manual release workflow with trusted publishing.
- `python -m emeans_llamaindex.env`: a sanitised platform manifest for bug reports and benchmarks.
- `EMeansDedupTransformation`: near-duplicate removal in an `IngestionPipeline` through
  `emeans_core.dedup`, with report mode, `keep="longest"`, `ReferenceVectors` or a vector store as
  reference, and sync and async paths. It never reuses an `IngestionCache` result and raises in a
  pipeline worker process (`num_workers > 1`).
- `EMeansDiversityPostprocessor`: query-time diversity. It clusters the retrieved nodes and keeps up
  to `top_n` best-scored nodes, at most `nodes_per_cluster` per cluster. Relevance is
  `NodeWithScore.score`, or retrieval order when a score is missing. Embeddings come from the nodes,
  an `EmbeddingCache` or an embedding model. Optional `emeans_cluster_id` metadata, sync and async
  paths.
- CPU benchmarks (`benchmarks/`, `BENCHMARKS.md`): the dedup step's overhead over `emeans_core.dedup`,
  alone and in an `IngestionPipeline`, and the postprocessor's latency and topic coverage. A test runs
  every Python block of the README, which now notes that `IngestionPipeline`'s default cache stores an
  unused copy of each dedup batch (`disable_cache=True` avoids it).
