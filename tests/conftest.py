from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from fixtures import build_mlp, build_transformer  # noqa: E402


@pytest.fixture(scope="session")
def mlp_paths(tmp_path_factory):
    return build_mlp(tmp_path_factory.mktemp("mlp"))


@pytest.fixture(scope="session")
def tf_paths(tmp_path_factory):
    return build_transformer(tmp_path_factory.mktemp("tf"))


@pytest.fixture
def tf_dir(tf_paths):
    return tf_paths["single"]


@pytest.fixture
def tf_sharded(tf_paths):
    return tf_paths["sharded"]
