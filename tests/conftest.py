"""Shared fixtures.

The instance directory is redirected to a throw-away temp dir BEFORE anything
imports ``sdw.config``, so the test suite can never touch a real vault,
database or secret key.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
_TMP = tempfile.mkdtemp(prefix="sdw_test_instance_")
os.environ["SDW_INSTANCE_DIR"] = _TMP
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402


def pytest_sessionfinish(session, exitstatus):          # noqa: ARG001
    shutil.rmtree(_TMP, ignore_errors=True)


# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def corpus():
    """The synthetic corpus manifest, building a small one if absent."""
    from sdw.config import CORPUS_MANIFEST
    if not CORPUS_MANIFEST.exists():
        from corpus.build_corpus import build
        build(total_scenes=140, quiet=True)
    import json
    return json.loads(CORPUS_MANIFEST.read_text())


@pytest.fixture(scope="session")
def mpirun_available():
    return shutil.which("mpirun") is not None


def png_bytes(color=(120, 90, 200), size=(64, 64), seed=None) -> bytes:
    if seed is None:
        arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    else:
        arr = np.random.default_rng(seed).integers(
            0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def sample_png():
    return png_bytes(seed=11, size=(96, 80))


@pytest.fixture
def app(tmp_path):
    from sdw import create_app
    return create_app({"TESTING": True, "DATABASE": str(tmp_path / "t.db")})


@pytest.fixture
def client(app):
    return app.test_client()


class Web:
    """Tiny helper around the Flask test client that handles CSRF."""

    def __init__(self, client):
        self.c = client

    def token(self, path="/login") -> str:
        html = self.c.get(path).get_data(as_text=True)
        m = re.search(r'name="csrf_token" value="([^"]+)"', html)
        assert m, f"no CSRF token on {path}"
        return m.group(1)

    def post(self, path, data=None, token_from="/login", **kw):
        data = dict(data or {})
        data.setdefault("csrf_token", self.token(token_from))
        return self.c.post(path, data=data, **kw)

    def register(self, user, pw="Str0ng!Passw0rd"):
        return self.post("/register", {"username": user, "password": pw,
                                       "confirm": pw}, "/register")

    def login(self, user, pw="Str0ng!Passw0rd"):
        return self.post("/login", {"username": user, "password": pw})

    def signup(self, user, pw="Str0ng!Passw0rd"):
        self.register(user, pw)
        return self.login(user, pw)

    def upload(self, data: bytes, name="img.png"):
        return self.post("/images/upload",
                         {"image": (io.BytesIO(data), name)},
                         token_from="/dashboard",
                         content_type="multipart/form-data")


@pytest.fixture
def web(client):
    return Web(client)
