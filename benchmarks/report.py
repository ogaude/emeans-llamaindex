"""Turn benchmark JSONL files into BENCHMARKS.md.

Run from the repository root:

    python benchmarks/report.py                                # every file in benchmarks/results/
    python benchmarks/report.py benchmarks/results/a.jsonl ... # chosen files

Each run of ``run.py`` (host alias and start time) gets its own tables, so one table never mixes
conditions. Only records run with the settings the text describes (``DEDUP_SETTINGS``,
``DIVERSITY_SETTINGS``, FP32, at least one warm-up) are shown; within a run the latest record of a cell
wins, and a failed one is shown as *failed*. Nothing is estimated: a missing measurement is *not run*.
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "BENCHMARKS.md"
ROOT = HERE.parent
DEDUP_PATHS = ("emeans_core.dedup (matrix)", "EMeansDedupTransformation (nodes)", "IngestionPipeline.run")
DEDUP_SETTINGS = {
    "device": "cpu",
    "dup_rate": 0.1,
    "threshold": 0.92,
    "neighbor_clusters": 2,
    "max_cluster_size": 4096,
    "keep": "first",
}
"""What the dedup text describes; records run otherwise are left out."""
DIVERSITY_SETTINGS = {"device": "cpu", "top_n": 4, "queries": 50, "topics": 5}
"""What the diversity text describes; records run otherwise are left out."""


def load(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    return records


def _ms(value: float | None) -> str:
    if value is None:
        return "*not run*"
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.1f} ms"


def _failed(record: dict[str, Any]) -> str:
    return f"*failed ({(record.get('error') or {}).get('type', 'error')})*"


def _cell(record: dict[str, Any] | None, text: Any) -> str:
    """``text(record)`` for a successful record, else *not run* / *failed (...)*."""
    if record is None:
        return "*not run*"
    if record.get("status") != "ok":
        return _failed(record)
    return str(text(record))


def _median(record: dict[str, Any] | None) -> float | None:
    if record is None:
        return None
    return (record.get("timing", {}).get("end_to_end_ms") or {}).get("median")


def _p95(record: dict[str, Any] | None) -> float | None:
    if record is None:
        return None
    return (record.get("timing", {}).get("end_to_end_ms") or {}).get("p95")


def _latest(records: list[dict[str, Any]], workload: str, **match: Any) -> dict[str, Any] | None:
    """The last record (ok or failed) of ``workload`` whose params equal ``match``."""
    found = None
    for record in records:
        params = record.get("params", {})
        if record.get("workload") == workload and all(params.get(key) == value for key, value in match.items()):
            found = record
    return found


def _platform(manifest: dict[str, Any]) -> str:
    """One line describing the host, from the sanitised manifest (keys absent in it are skipped)."""
    cpu = manifest.get("cpu") or {}
    osinfo = manifest.get("os") or {}
    packages = manifest.get("packages") or {}
    parts = []
    if cpu.get("model"):
        details = [f"{cpu.get('physical_cores', '?')} cores / {cpu.get('logical_cores', '?')} threads"]
        if cpu.get("ram_gib"):
            details.append(f"{cpu['ram_gib']} GiB RAM")
        if cpu.get("governor"):
            details.append(f"governor {cpu['governor']}")
        parts.append(f"{cpu['model']} ({', '.join(details)})")
    parts.append("GPU: none used")
    if osinfo:
        parts.append(", ".join(str(v) for v in (osinfo.get("distro"), f"kernel {osinfo.get('kernel')}") if v))
    version = (manifest.get("python") or {}).get("version")
    if version:
        parts.append(f"Python {version}")
    if packages:
        parts.append(", ".join(f"{name} {v}" for name, v in sorted(packages.items()) if v))
    blas = (manifest.get("blas") or {}).get("blas")
    if blas:
        parts.append(f"BLAS {blas}")
    env = manifest.get("env") or {}
    if env:
        parts.append(", ".join(f"{k}={v}" for k, v in sorted(env.items())))
    if manifest.get("niceness") is not None:
        parts.append(f"niceness {manifest['niceness']}")
    sha = manifest.get("emeans_llamaindex_git_sha")
    if sha:
        dirty = manifest.get("emeans_llamaindex_git_dirty")
        parts.append(f"git {str(sha)[:10]}" + (" with uncommitted changes" if dirty else ""))
    return "; ".join(p for p in parts if p)


def _run_key(record: dict[str, Any]) -> tuple[str, str]:
    """(host alias, run start): one run of ``run.py``, whose records share one manifest."""
    manifest = record.get("manifest") or {}
    return str(manifest.get("host_alias", "unnamed")), str(manifest.get("run_started_utc", "?"))


def _runs(records: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Records by run, newest run first."""
    runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        runs.setdefault(_run_key(record), []).append(record)
    return dict(sorted(runs.items(), key=lambda item: item[0][1], reverse=True))


def _sizes(records: list[dict[str, Any]], workload: str) -> list[tuple[int, int]]:
    return sorted(
        {
            (r["params"]["n"], r["params"]["d"])
            for r in records
            if r.get("workload") == workload and "n" in r.get("params", {})
        }
    )


def _shown(path: Path) -> str:
    """A source path as the reader can find it: relative to the repository when inside it, else its name
    only (a path outside the repository could carry a user name or home directory)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _mib(value: float | None) -> str:
    return "*not measured*" if value is None else f"{value:,.0f}"


def _dedup_table(records: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| n | d | `emeans_core.dedup` on the matrix | `EMeansDedupTransformation` on nodes "
        "| in `IngestionPipeline.run` | precision | recall |",
        "|---|---|---|---|---|---|---|",
    ]
    memory = [
        "| n | d | `emeans_core.dedup` on the matrix | `EMeansDedupTransformation` on nodes "
        "| in `IngestionPipeline.run` |",
        "|---|---|---|---|---|",
    ]
    for n, d in _sizes(records, "dedup"):
        cells = [_latest(records, "dedup", n=n, d=d, path=p, **DEDUP_SETTINGS) for p in DEDUP_PATHS]
        ok = [c for c in cells if c is not None and c.get("status") == "ok"]
        quality = ok[-1]["quality"] if ok else None
        failed = next((c for c in reversed(cells) if c is not None), None)
        missing = _failed(failed) if failed is not None else "*not run*"
        pr = f"{100 * quality['precision']:.1f}%" if quality else missing
        rc = f"{100 * quality['recall']:.1f}%" if quality else missing
        times = [_cell(c, lambda r: _ms(_median(r))) for c in cells]
        lines.append(f"| {n:,} | {d} | " + " | ".join(times) + f" | {pr} | {rc} |")
        traced = [_cell(c, lambda r: _mib(r.get("memory", {}).get("peak_traced_mib"))) for c in cells]
        memory.append(f"| {n:,} | {d} | " + " | ".join(traced) + " |")
    return [
        *lines,
        "",
        "Peak Python and numpy allocations during one call, above those alive before it (MiB, `tracemalloc`,",
        "measured in an extra untimed call; faiss's own native buffers are not counted):",
        "",
        *memory,
    ]


def _diversity_table(records: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| nodes | d | latency | topics covered (of 4 kept) | plain top-4 | mean score vs plain top-4 |",
        "|---|---|---|---|---|---|",
    ]
    for n, d in _sizes(records, "diversity"):
        r = _latest(records, "diversity", n=n, d=d, **DIVERSITY_SETTINGS)
        if r is None or r.get("status") != "ok":
            lines.append(f"| {n} | {d} | {_cell(r, str)} | | | |")
            continue
        q = r["quality"]
        lines.append(
            f"| {n} | {d} | {_ms(_median(r))} ({_ms(_p95(r))}) | {q['topics_covered_mean']:.2f} | "
            f"{q['topics_covered_plain_top_n_mean']:.2f} | {100 * q['mean_score_vs_plain_top_n']:.0f}% |"
        )
    return lines


def _matches(record: dict[str, Any]) -> bool:
    """Whether the record was run with what the text describes (failed records: by their params only)."""
    params = record.get("params", {})
    workload = record.get("workload", "")
    settings = {"dedup": DEDUP_SETTINGS, "diversity": DIVERSITY_SETTINGS}.get(workload)
    if settings is None or not all(params.get(key) == value for key, value in settings.items()):
        return False
    if params.get("precision") != "fp32":
        return False
    if workload == "dedup" and params.get("k_rule") != "round(sqrt(n))":
        return False
    warmup = (record.get("timing") or {}).get("warmup")
    return record.get("status") != "ok" or (warmup is not None and warmup >= 1)


def _workload_failures(records: list[dict[str, Any]]) -> list[str]:
    """Failures that stopped a whole workload (no configuration recorded)."""
    out = []
    for record in records:
        if record.get("status") != "ok" and "n" not in record.get("params", {}):
            alias, started = _run_key(record)
            error = record.get("error") or {}
            out.append(
                f"- **Failed run**: {record.get('workload')} on {alias} (run started {started}): "
                f"{error.get('type', 'error')}; see the JSONL."
            )
    return out


def _origin(sources: list[Path]) -> str:
    """The command that gives this report again, or, with a source outside the repository, the file names."""
    shown = [_shown(p) for p in sources]
    if all(p.resolve().is_relative_to(ROOT) for p in sources):
        return f"`python benchmarks/report.py {shlex.join(shown)}`"
    return "`python benchmarks/report.py` from " + ", ".join(f"`{name}`" for name in shown)


def render(records: list[dict[str, Any]], sources: list[Path]) -> str:
    shown = [r for r in records if _matches(r)]
    left_out = sum(1 for r in records if "n" in r.get("params", {}) and not _matches(r))
    runs = _runs(shown)
    lines = [
        "# Benchmarks",
        "",
        f"Generated by {_origin(sources)}"
        + ". Do not edit by hand. Cells marked *not run* have no measurement; nothing here is estimated.",
        "",
        "These workloads run through this package's components on the CPU. The engine itself",
        "(`emeans_core.dedup` and the e-means backend at up to 1,000,000 rows, GPU precisions) is benchmarked in",
        "emeans-core's BENCHMARKS.md; GPU runs here: *not run*.",
        "",
        "## Methodology",
        "",
        "- **Timing**: `time.perf_counter_ns`; warm-up runs are excluded, then at least 5 timed repeats (50 queries",
        "  for the postprocessor). Tables show the median; p95 / min / stdev are in the raw JSONL.",
        "- **Embeddings are not included**: nodes carry precomputed vectors, built once outside the timer.",
        "- **Memory**: one extra call after the timed ones, traced with `tracemalloc` (tracing slows Python down,",
        "  so no timed call is traced): the peak of Python and numpy allocations above those alive before the",
        "  call. Native buffers that bypass those allocators (faiss's own) are not counted. The JSONL also holds",
        "  the process's peak resident memory during the timed calls, an upper bound for everything it holds.",
        "- **One table per run**: each section comes from one run of `benchmarks/run.py`, whose host line gives",
        "  its thread limits and niceness. With few threads or a high niceness absolute times are pessimistic,",
        "  but the paths of one table ran under the same conditions and compare with each other. Each JSONL",
        "  record also holds the load average before and after it: coarse (it includes the benchmark's own",
        "  threads and updates every 5 s), it flags heavy competing work only. Runs made with `--max-load` wait",
        "  before each measurement until that load is below the limit; the wait is in each record (`load_wait`).",
        "- **Platform**: every JSONL line carries the sanitised manifest from `emeans_llamaindex.env`. Hosts are",
        "  identified by an alias only.",
    ]
    if left_out:
        lines.append(
            f"- **Left out**: {left_out} record{'s' if left_out != 1 else ''} run with other settings than the "
            "ones described below (kept in the JSONL)."
        )
    lines += _workload_failures(records)
    for (alias, started), run_records in runs.items():
        manifest = run_records[-1].get("manifest", {})
        title = f" on {alias}, run started {started}" if len(runs) > 1 else ""
        host = f"- **{alias}** (run started {started}): {_platform(manifest)}"
        if any(r.get("workload") == "dedup" for r in run_records):
            lines += [
                "",
                f"## Dedup: overhead of the LlamaIndex step{title}",
                "",
                host,
                "",
                "Synthetic vectors (`synthetic-v1` from emeans-core: unit Gaussian rows, 10% injected noisy copies",
                "with cosine about 0.94-0.995), default settings (threshold 0.92, `num_clusters=round(sqrt(n))`,",
                '`neighbor_clusters=2`, `max_cluster_size=4096`, keep first), `device="cpu"`. `TextNode`s carry the',
                "vectors as `embedding` lists. The pipeline's cache is cleared before each call, outside the timer.",
                "Median end-to-end time per call:",
                "",
                *_dedup_table(run_records),
                "",
                "The difference between the first two columns is this package's work: reading the `embedding`",
                "lists into a matrix and building the returned node list (with the default `add_metadata=True`, a",
                "copy of each kept node carrying its cluster id and duplicate counts). The pipeline column adds",
                "`IngestionPipeline`'s own work, mostly its default in-memory cache storing one entry per run, which",
                "this step never reuses.",
            ]
        if any(r.get("workload") == "diversity" for r in run_records):
            lines += [
                "",
                f"## Diversity postprocessor{title}",
                "",
                host,
                "",
                "Retrieved nodes around 5 topics; the query leans towards one of them, so the plain `top_n`",
                "best-scored nodes mostly come from that topic. `top_n=4`, CPU, embeddings on the nodes. Latency is",
                "the median per `postprocess_nodes` call over 50 queries (p95 in parentheses); topics covered and the",
                "kept nodes' mean score relative to the plain `top_n` are averaged over the same queries.",
                "",
                *_diversity_table(run_records),
                "",
                "Diversity has a relevance cost on this data: the nodes kept from other topics score lower against",
                "the query than the plain top-4. How much depends on how far the topics are from the query.",
            ]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    sources = args or sorted((HERE / "results").glob("*.jsonl"))
    if not sources:
        print("no result files", file=sys.stderr)
        return 1
    OUT.write_text(render(load(sources), sources), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
