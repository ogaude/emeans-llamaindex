from __future__ import annotations

import emeans_core
import pytest


@pytest.fixture(autouse=True)
def _fresh_backend() -> None:
    emeans_core.reset_backend_cache()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked ``gpu`` skip themselves when no GPU is visible to torch (or torch is missing)."""
    if not any("gpu" in item.keywords for item in items) or emeans_core.backend_info()["gpu_available"]:
        return
    skip = pytest.mark.skip(reason="no GPU visible to torch")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
