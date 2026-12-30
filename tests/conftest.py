"""Shared fixtures: a throwaway data directory and a deterministic embedder.

The fake embedder hashes words into a fixed-size vector, so texts sharing words
are similar and the whole vector layer runs for real, without a download.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from amnis import config as config_module
from amnis import database, embedding, vectors

SYNONYMS = {"feline": "cat", "kitty": "cat", "automobile": "car", "vehicle": "car", "cats": "cat"}


REAL_BUILD, REAL_SPEC = embedding._build, embedding.spec


class FakeEmbedder:
    dimension = 256

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                word = SYNONYMS.get(word, word)
                matrix[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        return matrix


def reset() -> None:
    vectors.backfill.stop()
    vectors.run_in_background = False
    vectors.index.reset()
    vectors.refused.clear()
    embedding.reset()
    database.reset_engine()


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """Every test gets its own data directory; none can reach the real one."""
    for name in list(__import__("os").environ):
        if name.startswith("AMNIS_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)  # a developer's .env must not leak in
    monkeypatch.setenv("AMNIS_DATA_DIR", str(tmp_path / "data"))
    reset()
    settings = config_module.reload()
    fake = FakeEmbedder()
    monkeypatch.setattr(embedding, "_build", lambda: fake)
    monkeypatch.setattr(
        embedding,
        "spec",
        lambda: embedding.ModelSpec(
            "", "", "", "mean", 512, floor=0.2, margin=0.3, similar=0.6, related=0.6, duplicate=0.8
        ),
    )
    yield settings
    reset()


@pytest.fixture()
def fake_embedder():
    return embedding.get_embedder()


@pytest.fixture()
def offline(monkeypatch):
    """Embedding fails, as on a machine that never downloaded the model."""

    def fail():
        raise embedding.EmbeddingError("no network")

    embedding.reset()
    monkeypatch.setattr(embedding, "_build", fail)


@pytest.fixture()
def note(env):
    """Write a file into the notes directory."""

    def write(name: str, text: str):
        path = env.notes_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return write


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from amnis.server.web import app

    with TestClient(app, base_url="http://127.0.0.1:8799") as test_client:
        yield test_client
