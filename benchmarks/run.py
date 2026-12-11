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
import os
import subprocess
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


def _loadavg() -> list[float] | None:
    """1, 5 and 15-minute load averages. Coarse: they include this benchmark's own threads and the kernel
    updates them every 5 s, so they flag heavy competing work only, not small interference."""
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _wait_for_idle(args: argparse.Namespace) -> dict[str, Any] | None:
    """With ``--max-load``, wait until the 1-minute load average is below it (at most ``--max-wait`` s).

    Returns what happened, recorded with the measurement: seconds waited and whether the wait timed out."""
    if args.max_load is None:
        return None
    start = time.monotonic()
    while True:
        load = _loadavg()
        if load is None or load[0] < args.max_load:
            return {"max_load": args.max_load, "waited_s": round(time.monotonic() - start, 1), "timed_out": False}
        if time.monotonic() - start >= args.max_wait:
            print(f"load {load[0]} still >= {args.max_load} after {args.max_wait} s; measuring anyway", flush=True)
            return {"max_load": args.max_load, "waited_s": round(time.monotonic() - start, 1), "timed_out": True}
        time.sleep(5)


def _record(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    workload: str,
    *,
    loadavg_before: list[float] | None = None,
    load_wait: dict[str, Any] | None = None,
    **fields: Any,
) -> None:
    fields["load_wait"] = load_wait
    fields["loadavg_before"] = loadavg_before
    fields["loadavg_after"] = _loadavg()
    harness.write_record(args.out, {"workload": workload, "manifest": manifest, **fields})
    status = fields.get("status", "ok")
    if status != "ok":
        args.errors += 1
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


DEDUP_PATHS = ("emeans_core.dedup (matrix)", "EMeansDedupTransformation (nodes)", "IngestionPipeline.run")


def _dedup_params(args: argparse.Namespace, n: int, d: int, path: str) -> dict[str, Any]:
    from emeans_llamaindex import EMeansDedupTransformation

    defaults = {name: field.default for name, field in EMeansDedupTransformation.model_fields.items()}
    return {
        "path": path,
        "n": n,
        "d": d,
        "device": "cpu",
        "precision": "fp32",
        "threshold": defaults["threshold"],
        "k_rule": "round(sqrt(n))",
        "neighbor_clusters": defaults["neighbor_clusters"],
        "max_cluster_size": defaults["max_cluster_size"],
        "keep": defaults["keep"],
        "seed": args.seed,
        "data_seed": args.seed,
        "dup_rate": args.dup_rate,
        "generator": "synthetic-v1: gaussian unit rows + noisy copies",
        "note": "nodes built once outside the timer; embeddings precomputed; pipeline cache cleared before "
        "each call, outside the timer",
    }


def _dedup_one(args: argparse.Namespace, manifest: dict[str, Any], n: int, d: int) -> None:
    """One (n, d) configuration; everything it builds goes out of scope when it returns.

    A failure while building the inputs is recorded for every path, with its n and d, so the report shows
    the row as failed instead of losing it."""
    from emeans_core import dedup
    from llama_index.core.ingestion import IngestionPipeline
    from llama_index.core.schema import TextNode

    from emeans_llamaindex import EMeansDedupTransformation

    before = _loadavg()
    try:
        data = bench_data.synthetic(n, d, dup_rate=args.dup_rate, seed=args.seed)
        nodes = [TextNode(id_=f"n{i}", text=f"chunk {i}", embedding=row.tolist()) for i, row in enumerate(data.x)]
        step = EMeansDedupTransformation(device="cpu", seed=args.seed)
        pipeline = IngestionPipeline(transformations=[step])
    except Exception as error:
        for path in DEDUP_PATHS:
            params = {**_dedup_params(args, n, d, path), "failed_in": "input construction"}
            _record(args, manifest, "dedup", params=params, status="error", error=_err(error), loadavg_before=before)
        return
    # (call, setup before each call): the pipeline's cache gets a new unused entry per run (the step
    # never reuses one); clearing it outside the timer keeps one run's entry out of the next run's memory.
    calls = {
        DEDUP_PATHS[0]: (lambda: dedup(data.x, device="cpu", seed=args.seed), None),
        DEDUP_PATHS[1]: (lambda: step(nodes), None),
        DEDUP_PATHS[2]: (lambda: pipeline.run(nodes=nodes), lambda: pipeline.cache.clear()),
    }
    for path, (fn, setup) in calls.items():
        params = {**_dedup_params(args, n, d, path), "noise_scale": list(data.noise)}
        waited = _wait_for_idle(args)
        before = _loadavg()
        try:
            result, measured = harness.measure(fn, device="cpu", warmup=args.warmup, repeats=args.repeats, setup=setup)
            report = result if path == DEDUP_PATHS[0] else step.last_report
            quality = _quality(report, data.group)
            if path != DEDUP_PATHS[0]:
                quality["nodes_returned"] = len(result)
            del result, report
            _record(
                args,
                manifest,
                "dedup",
                params=params,
                quality=quality,
                status="ok",
                loadavg_before=before,
                load_wait=waited,
                **measured,
            )
        except Exception as error:  # record failures instead of hiding them
            _record(
                args,
                manifest,
                "dedup",
                params=params,
                status="error",
                error=_err(error),
                loadavg_before=before,
                load_wait=waited,
            )


def run_dedup(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    for n in args.sizes:
        for d in args.dims:
            gc.collect()
            _dedup_one(args, manifest, n, d)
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


def _diversity_one(args: argparse.Namespace, manifest: dict[str, Any], n: int, d: int, top_n: int) -> None:
    from llama_index.core.schema import NodeWithScore, TextNode

    from emeans_llamaindex import EMeansDiversityPostprocessor

    topics = 5
    defaults = {name: field.default for name, field in EMeansDiversityPostprocessor.model_fields.items()}
    params = {
        "path": "EMeansDiversityPostprocessor.postprocess_nodes",
        "device": "cpu",
        "precision": "fp32",
        "n": n,
        "d": d,
        "top_n": top_n,
        "num_clusters": top_n,
        "nodes_per_cluster": defaults["nodes_per_cluster"],
        "fill": defaults["fill"],
        "normalize": defaults["normalize"],
        "seed": defaults["seed"],
        "data_seed": [args.seed, n, d],
        "queries": args.queries,
        "topics": topics,
        "note": "per-query latency; embeddings on the nodes (no embedding time)",
    }
    before = _loadavg()
    waited = None
    try:
        # One generator per configuration: its batches do not depend on which configurations ran before.
        rng = np.random.default_rng((args.seed, n, d))
        batches = []
        for _ in range(args.queries):
            x, topic, scores = _topics_batch(rng, n, d, topics)
            nodes = [
                NodeWithScore(node=TextNode(id_=f"t{t}-{i}", text=f"d{i}", embedding=v.tolist()), score=float(s))
                for i, (v, t, s) in enumerate(zip(x, topic, scores, strict=True))
            ]
            batches.append((nodes, topic, scores))
        post = EMeansDiversityPostprocessor(top_n=top_n, device="cpu")
        state = {"i": 0}

        def one() -> Any:
            nodes, _, _ = batches[state["i"] % len(batches)]
            state["i"] += 1
            return post.postprocess_nodes(nodes)

        waited = _wait_for_idle(args)
        before = _loadavg()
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
        _record(
            args,
            manifest,
            "diversity",
            params=params,
            quality=quality,
            status="ok",
            loadavg_before=before,
            load_wait=waited,
            **measured,
        )
    except Exception as error:
        _record(
            args,
            manifest,
            "diversity",
            params=params,
            status="error",
            error=_err(error),
            loadavg_before=before,
            load_wait=waited,
        )


def run_diversity(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    for d in args.dims:
        for n in (20, 50, 100):
            _diversity_one(args, manifest, n, d, top_n=4)


def _git_dirty() -> bool | None:
    """Whether the package or benchmark sources differ from the recorded commit (None: unknown)."""
    root = Path(__file__).resolve().parents[1]
    try:
        out = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "src",
                "benchmarks/run.py",
                "benchmarks/harness.py",
                "benchmarks/data.py",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.strip())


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
    parser.add_argument(
        "--max-load",
        type=float,
        default=None,
        help="before each measurement, wait until the 1-minute load average is below this (e.g. 2.5)",
    )
    parser.add_argument("--max-wait", type=float, default=1800, help="seconds to wait for --max-load at most")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeats < 5:
        parser.error("--repeats must be >= 5 (methodology)")
    args.sizes = [int(v) for v in args.sizes.split(",")]
    args.dims = [int(v) for v in args.dims.split(",")]
    args.out = args.out or harness.default_output(args.alias)
    args.errors = 0

    from emeans_llamaindex.env import collect_env

    manifest = collect_env(args.alias, include_gpu=False)
    manifest["run_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["niceness"] = os.nice(0) if hasattr(os, "nice") else None
    manifest["emeans_llamaindex_git_dirty"] = _git_dirty()
    runners = {"dedup": run_dedup, "diversity": run_diversity}
    for workload in WORKLOADS if "all" in args.workloads else tuple(args.workloads):
        try:
            runners[workload](args, manifest)
        except Exception as error:  # keep going: one broken workload must not hide the others
            _record(args, manifest, workload, params={}, status="error", error=_err(error))
    print(f"results appended to {args.out}" + (f"; {args.errors} failed (status=error)" if args.errors else ""))
    return 1 if args.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
