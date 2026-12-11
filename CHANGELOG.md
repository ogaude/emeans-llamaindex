# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); while in 0.x, a breaking change bumps
the minor version.

## [Unreleased]

## [0.1.1] - 2026-12-11

### Changed

- Requires `emeans-core>=0.2.6,<0.3` (was `>=0.2.5,<0.3`), also for `[rocm]`.
- Docs: the README summarises the benchmarks and says what e-means is; the package description does too.

### Fixed

- `EMeansDedupTransformation` could keep exact copies at `threshold=1.0` (or within about 1e-6 of it) when
  one value dominates the vector, within a batch and against a reference (`ReferenceVectors` or a vector
  store): normalising such a vector leaves its norm slightly below 1. Fixed by emeans-core 0.2.6. The score
  reported for such a copy can be below the threshold, by up to about 2e-6.

## [0.1.0] - 2026-12-11

First release.

### Added

- Packaging (`llama-index-core>=0.14.0,<0.15`, `emeans-core>=0.2.5,<0.3`, `[rocm]` extra through
  `emeans-core[rocm]`), CI on the CPU, and a manual release workflow with trusted publishing.
- `python -m emeans_llamaindex.env`: a sanitised platform manifest for bug reports and benchmarks.
- `EMeansDedupTransformation`: near-duplicate removal in an `IngestionPipeline` through
  `emeans_core.dedup`, with report mode, `keep="longest"`, `ReferenceVectors` or a vector store as
  reference, and sync and async paths. It never reuses an `IngestionCache` result and raises in a
  pipeline worker process (`num_workers > 1`).
- `EMeansDiversityPostprocessor`: query-time diversity. It clusters the retrieved nodes and keeps
  `top_n` nodes: first up to `nodes_per_cluster` best-scored nodes from each cluster, then one more
  per cluster at a time (`fill=False`: never more than `nodes_per_cluster` per cluster). Relevance is
  `NodeWithScore.score`, or retrieval order when a score is missing or NaN. Embeddings come from the
  nodes, an `EmbeddingCache` or an embedding model, and only when clustering can change the result
  or its labels are wanted as metadata; model vectors are checked before caching. With cosine, all-zero
  vectors are not clustered but form one group of their own. Optional `emeans_query_cluster_id` metadata (separate from dedup's `emeans_cluster_id`), settings
  validated on assignment, sync and async paths.
- CPU benchmarks (`benchmarks/`, `BENCHMARKS.md`): the dedup step's overhead over `emeans_core.dedup`,
  alone and in an `IngestionPipeline`, and the postprocessor's latency and topic coverage. A test runs
  every Python block of the README, which now notes that `IngestionPipeline`'s default cache stores an
  unused copy of each dedup batch (`disable_cache=True` avoids it).
