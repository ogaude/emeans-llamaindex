"""emeans_llamaindex.env wraps emeans_core.env (tested there) and adds emeans-llamaindex's own fields."""

from __future__ import annotations

import json
import subprocess
import sys

from emeans_llamaindex import env


def test_manifest_fields() -> None:
    manifest = env.collect_env(include_gpu=False)
    for key in ("os", "cpu", "gpu", "python", "packages", "blas", "timestamp_utc", "env"):
        assert key in manifest
    assert "emeans_llamaindex_git_sha" in manifest and "emeans_core_git_sha" in manifest
    for name in ("emeans-llamaindex", "emeans-core", "llama-index-core", "numpy"):
        assert name in manifest["packages"]


def test_alias() -> None:
    assert env.collect_env("rig-a", include_gpu=False)["host_alias"] == "rig-a"


def test_cli_prints_json() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "emeans_llamaindex.env", "--alias", "ci", "--no-gpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(out.stdout)
    assert manifest["host_alias"] == "ci" and "emeans-llamaindex" in manifest["packages"]
