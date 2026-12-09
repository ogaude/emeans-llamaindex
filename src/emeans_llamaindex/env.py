"""Sanitised platform manifest for benchmark runs and bug reports.

Run ``python -m emeans_llamaindex.env`` and paste the output into an issue. The manifest comes from
``emeans_core.env``, with emeans-llamaindex's version, source commit (``emeans_llamaindex_git_sha``)
and llama-index-core's version added.

Privacy rules: environment variables are read from an explicit allowlist only; usernames,
home directories and the hostname are replaced in every field; the host is identified only by
the alias you choose (``--alias`` or ``EMEANS_HOST_ALIAS``).
"""

from __future__ import annotations

from typing import Any

from emeans_core import env as _core_env
from emeans_core.env import sanitize

__all__ = ["collect_env", "main", "sanitize"]

_PROJECT: dict[str, Any] = {
    "project": "emeans-llamaindex",
    "project_file": __file__,
    "extra_packages": ("llama-index-core",),
}


def collect_env(alias: str | None = None, *, include_gpu: bool = True) -> dict[str, Any]:
    """Return the sanitised platform manifest.

    Args:
        alias: Name that identifies the host in results (default: ``EMEANS_HOST_ALIAS`` or ``"unnamed"``).
        include_gpu: Query torch for GPU facts (imports torch when it is installed).
    """
    return _core_env.collect_env(alias, include_gpu=include_gpu, **_PROJECT)


def main(argv: list[str] | None = None) -> int:
    return _core_env.main(argv, prog="python -m emeans_llamaindex.env", **_PROJECT)


if __name__ == "__main__":
    raise SystemExit(main())
