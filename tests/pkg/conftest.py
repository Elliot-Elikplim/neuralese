import shutil

import pytest

from pkgsupport import make_env


@pytest.fixture
def env(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    return make_env(tmp_path, monkeypatch)
