# emeans-llamaindex

Near-duplicate removal and diversity reranking for [LlamaIndex](https://github.com/run-llama/llama_index),
built on e-means k-means through [emeans-core](https://github.com/ogaude/emeans-core).

**Status: in development, not released.** The package has no components yet.

## Install (from source)

```bash
pip install -e .
```

The CPU path needs nothing else: emeans-core brings faiss-cpu. For AMD GPUs, install a ROCm build of
torch first, then the `[rocm]` extra (`pip install -e ".[rocm]"`). There is no torch extra on purpose:
pip would take the PyPI (CUDA) wheel.

## Bug reports

Include the output of `python -m emeans_llamaindex.env --alias <any-name>`: a sanitised platform
manifest (no hostname, username, home directory, or environment variables outside a short allowlist).

## License

MIT.
