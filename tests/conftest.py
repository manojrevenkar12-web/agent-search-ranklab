from __future__ import annotations

import os

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture(scope="session")
def world():
    from ranklab.web.world import build

    return build()


@pytest.fixture(scope="session")
def split_queries(world):
    from ranklab.web.truth import splits

    return splits()
