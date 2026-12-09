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
