"""Importing the package must not load the clustering backend or any GPU stack."""

from __future__ import annotations

import subprocess
import sys

HEAVY = ("faiss", "torch", "emeans_rocm", "triton", "sklearn")


def _loaded_after(statement: str) -> list[str]:
    code = (
        f"import sys; {statement};"
        f"bad=sorted({{m.split('.')[0] for m in sys.modules}} & set({HEAVY!r}));"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return [m for m in out.stdout.strip().split(",") if m]


def test_import_does_not_load_faiss_torch_or_emeans_rocm() -> None:
    assert _loaded_after("import emeans_llamaindex") == []


def test_import_with_star_does_not_load_backend() -> None:
    assert _loaded_after("from emeans_llamaindex import *") == []


def test_public_api() -> None:
    import emeans_llamaindex

    assert emeans_llamaindex.__all__ == [
        "DedupReport",
        "DuplicateDrop",
        "EMeansDedupTransformation",
        "EMeansDiversityPostprocessor",
        "ReferenceVectors",
        "__version__",
    ]
    assert isinstance(emeans_llamaindex.__version__, str)
