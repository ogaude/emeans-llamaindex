"""Run emeans-llamaindex benchmarks and append self-describing JSON lines.

Workloads that run through this package's components; the engine itself (``emeans_core.dedup`` and
the e-means backend at large sizes, GPU precisions) is benchmarked in emeans-core.

- ``dedup``: ``EMeansDedupTransformation`` on ``TextNode`` objects that carry their embeddings,
  called directly and inside an ``IngestionPipeline``, next to ``emeans_core.dedup`` on the same
  matrix. The difference is this package's overhead (reading ``node.embedding`` lists, building
  the result). Quality: precision / recall against the injected duplicates.
- ``diversity``: ``EMeansDiversityPostprocessor`` latency per query at retrieval sizes, and how many
  distinct topics its ``top_n`` nodes cover next to the plain ``top_n`` best-scored nodes.

Examples::

    python benchmarks/run.py --alias my-laptop all
    python benchmarks/run.py --alias my-laptop --sizes 10000 dedup

Each line holds the sanitised platform manifest, the run parameters, timing statistics, peak memory
and quality metrics. ``python benchmarks/report.py`` turns the files into BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as bench_data
import harness

WORKLOADS = ("dedup", "diversity")


def _err(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)[:500], "trace": traceback.format_exc()[-2000:]}


def _record(args: argparse.Namespace, manifest: dict[str, Any], workload: str, **fields: Any) -> None:
    harness.write_record(args.out, {"workload": workload, "manifest": manifest, **fields})
    status = fields.get("status", "ok")
    params = fields.get("params", {})
    timing = fields.get("timing", {}).get("end_to_end_ms") or {}
    print(
        f"[{workload}] {status} path={params.get('path')} n={params.get('n')} d={params.get('d')} "
        f"median={timing.get('median', float('nan')):.1f} ms",
        flush=True,
    )


def _quality(report: Any, group: np.ndarray) -> dict[str, Any]:
    drops = report.drops
    tp = sum(1 for drop in drops if group[drop.index] == group[drop.kept_index])
    ideal = len(group) - len(np.unique(group))
    return {
        "drops": len(drops),
        "true_drops": tp,
        "ideal_drops": int(ideal),
        "precision": tp / len(drops) if drops else 1.0,
        "recall": tp / ideal if ideal else 1.0,
        "num_clusters": report.num_clusters,
        "backend_used": report.backend,
    }


def run_dedup(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    from emeans_core import dedup
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.schema import TextNode

    from emeans_llamaindex import EMeansDedupTransformation

    for n in args.sizes:
        for d in args.dims:
            gc.collect()
            data = bench_data.synthetic(n, d, dup_rate=args.dup_rate, seed=args.seed)
            nodes = [TextNode(id_=f"n{i}", text=f"chunk {i}", embedding=row.tolist()) for i, row in enumerate(data.x)]
            step = EMeansDedupTransformation(device="cpu", seed=args.seed)
            pipeline = IngestionPipeline(transformations=[step])
            paths = {
                "emeans_core.dedup (matrix)": lambda x=data.x: dedup(x, device="cpu", seed=args.seed),
                "EMeansDedupTransformation (nodes)": lambda step=step, nodes=nodes: step(nodes),
                "IngestionPipeline.run": lambda pipeline=pipeline, nodes=nodes: pipeline.run(nodes=nodes),
            }
            for path, fn in paths.items():
                params = {
                    "path": path,
                    "n": n,
                    "d": d,
                    "device": "cpu",
                    "precision": "fp32",
                    "threshold": step.threshold,
                    "k_rule": "round(sqrt(n))",
                    "neighbor_clusters": step.neighbor_clusters,
                    "max_cluster_size": step.max_cluster_size,
                    "keep": step.keep,
                    "seed": args.seed,
                    "dup_rate": args.dup_rate,
                    "noise_scale": list(data.noise),
                    "generator": "synthetic-v1: gaussian unit rows + noisy copies",
                    "note": "nodes built once outside the timer; embeddings precomputed",
                }
                try:
                    result, measured = harness.measure(fn, device="cpu", warmup=args.warmup, repeats=args.repeats)
                    report = result if path.startswith("emeans_core") else step.last_report
                    quality = _quality(report, data.group)
                    if not path.startswith("emeans_core"):
                        quality["nodes_returned"] = len(result)
                    _record(args, manifest, "dedup", params=params, quality=quality, status="ok", **measured)
                except Exception as error:  # record failures instead of hiding them
                    _record(args, manifest, "dedup", params=params, status="error", error=_err(error))
            del data, nodes, step, pipeline
            gc.collect()


def _topics_batch(rng: np.random.Generator, n: int, d: int, topics: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n`` retrieved vectors around ``topics`` unit centres, their topic, and their cosine to a query.

    The query leans towards one topic, so plain top-n by score tends to return that topic only."""
    centers = rng.standard_normal((topics, d)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    topic = rng.integers(0, topics, n)
    x = centers[topic] + (0.8 / np.sqrt(d)) * rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = centers[0] + 0.5 * centers[1:].mean(axis=0) + (0.5 / np.sqrt(d)) * rng.standard_normal(d).astype(np.float32)
    q /= np.linalg.norm(q)
    return x, topic, x @ q


def run_diversity(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    from llama_index.core.schema import NodeWithScore, TextNode

    from emeans_llamaindex import EMeansDiversityPostprocessor

    rng = np.random.default_rng(args.seed)
    topics = 5
    for d in args.dims:
        for n in (20, 50, 100):
            batches = []
            for _ in range(args.queries):
                x, topic, scores = _topics_batch(rng, n, d, topics)
                nodes = [
                    NodeWithScore(node=TextNode(id_=f"t{t}-{i}", text=f"d{i}", embedding=v.tolist()), score=float(s))
                    for i, (v, t, s) in enumerate(zip(x, topic, scores, strict=True))
                ]
                batches.append((nodes, topic, scores))
            for top_n in (4,):
                post = EMeansDiversityPostprocessor(top_n=top_n, device="cpu")
                state = {"i": 0}

                def one(
                    post: EMeansDiversityPostprocessor = post,
                    state: dict[str, int] = state,
                    batches: list[Any] = batches,
                ) -> Any:
                    nodes, _, _ = batches[state["i"] % len(batches)]
                    state["i"] += 1
                    return post.postprocess_nodes(nodes)

                params = {
                    "path": "EMeansDiversityPostprocessor.postprocess_nodes",
                    "device": "cpu",
                    "precision": "fp32",
                    "n": n,
                    "d": d,
                    "top_n": top_n,
                    "num_clusters": top_n,
                    "nodes_per_cluster": post.nodes_per_cluster,
                    "normalize": post.normalize,
                    "seed": post.seed,
                    "queries": args.queries,
                    "topics": topics,
                    "note": "per-query latency; embeddings on the nodes (no embedding time)",
                }
                try:
                    _, measured = harness.measure(one, device="cpu", warmup=5, repeats=max(args.repeats, args.queries))
                    ours: list[int] = []
                    plain: list[int] = []
                    kept_score: list[float] = []
                    for nodes, topic, scores in batches:
                        result = post.postprocess_nodes(nodes)
                        index = {nws.node.node_id: i for i, nws in enumerate(nodes)}
                        picked = [index[r.node.node_id] for r in result]
                        best = np.argsort(-scores, kind="stable")[:top_n]
                        ours.append(len(set(topic[picked].tolist())))
                        plain.append(len(set(topic[best].tolist())))
                        kept_score.append(float(scores[picked].mean() / scores[best].mean()))
                    quality = {
                        "topics_covered_mean": float(np.mean(ours)),
                        "topics_covered_plain_top_n_mean": float(np.mean(plain)),
                        "mean_score_vs_plain_top_n": float(np.mean(kept_score)),
                    }
                    _record(args, manifest, "diversity", params=params, quality=quality, status="ok", **measured)
                except Exception as error:
                    _record(args, manifest, "diversity", params=params, status="error", error=_err(error))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workloads", nargs="+", choices=(*WORKLOADS, "all"))
    parser.add_argument("--alias", required=True, help="host alias recorded instead of the hostname")
    parser.add_argument("--sizes", default="10000,100000", help="dedup node counts")
    parser.add_argument("--dims", default="384,768", help="embedding dimensions")
    parser.add_argument("--dup-rate", type=float, default=0.1)
    parser.add_argument("--queries", type=int, default=50, help="diversity: distinct queries")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeats < 5:
        parser.error("--repeats must be >= 5 (methodology)")
    args.sizes = [int(v) for v in args.sizes.split(",")]
    args.dims = [int(v) for v in args.dims.split(",")]
    args.out = args.out or harness.default_output(args.alias)

    from emeans_llamaindex.env import collect_env

    manifest = collect_env(args.alias, include_gpu=False)
    manifest["run_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    runners = {"dedup": run_dedup, "diversity": run_diversity}
    failed = 0
    for workload in WORKLOADS if "all" in args.workloads else tuple(args.workloads):
        try:
            runners[workload](args, manifest)
        except Exception as error:  # keep going: one broken workload must not hide the others
            failed += 1
            _record(args, manifest, workload, params={}, status="error", error=_err(error))
    print(f"results appended to {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
