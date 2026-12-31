"""The default embedding model itself: right vectors, and thresholds that mean something.

Skipped unless the model is already on this machine. CI sets AMNIS_TEST_MODEL to download it.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from conftest import REAL_BUILD, REAL_SPEC

from amnis import embedding, retrieval
from amnis.memory import store

_loaded: list = []


@pytest.fixture(autouse=True)
def real_model(env, monkeypatch):
    if not _loaded:
        if not os.environ.get("AMNIS_TEST_MODEL"):
            monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        try:
            _loaded.append(REAL_BUILD())
        except Exception as exc:
            if os.environ.get("AMNIS_TEST_MODEL"):
                raise
            _loaded.append(exc)
    if isinstance(_loaded[0], Exception):
        pytest.skip(f"model not available: {_loaded[0]}")
    monkeypatch.setattr(embedding, "_build", lambda: _loaded[0])
    monkeypatch.setattr(embedding, "spec", REAL_SPEC)
    embedding.reset()


def test_vectors_are_those_of_the_published_model():
    """Wrong pooling or a missing query prefix still finds things, only worse."""
    passages = embedding.embed_passages(["The user's cat is called Miso", "The router sits in the hallway"])
    query = embedding.embed_query("what is the pet's name")
    assert np.allclose(passages @ query, [0.621, 0.496], atol=0.01)
    assert abs(float(passages[0] @ passages[1]) - 0.780) < 0.01


# The model is quantised, so a similarity depends a little on the processor. "Capital of Mongolia" comes
# within 0.003 of the limit on x86, and passes it on Apple silicon.
ROUNDING = 0.01

FACTS = [
    "User lives in Hamburg with their partner Mira",
    "User is allergic to peanuts",
    "User prefers dark mode in every editor",
    "User plays the cello on Sunday evenings",
    "The staging database is PostgreSQL 16 on port 5433",
    "User drives a 2014 Skoda Octavia",
    "User's manager is called Priya",
    "The NAS runs restic backups at 02:00",
]


def test_only_what_answers_the_question_counts_as_relevant():
    for fact in FACTS:
        store.store(fact)

    def relevant(query):
        """What counts as relevant, and by more than the rounding of the processor."""
        hits = retrieval.search(query, ("memory",), limit=10)
        spec = embedding.spec()
        least = max(spec.floor, max(h.similarity for h in hits) - spec.margin)
        return [
            (h.body, h.similarity)
            for h in hits
            if h.relevant and not least <= h.similarity < least + ROUNDING
        ]

    for question, answer in {
        "Which car do I have?": 5,
        "Do I have any food allergies?": 1,
        "Which instrument do I play?": 3,
        "When do the backups run?": 7,
        "5433": 4,
        "Priya": 6,
    }.items():
        found = relevant(question)
        assert found[0][0] == FACTS[answer] and len(found) <= 3, (question, found)
    for question in (
        "What is the boiling point of tungsten",
        "Best way to sharpen a chisel",
        "Capital of Mongolia",
    ):
        assert relevant(question) == [], question


def test_an_update_points_at_the_fact_it_outdates():
    for fact in FACTS:
        store.store(fact)
    for update, outdated in {
        "User's new manager is Tomasz": 6,
        "The staging database moved to PostgreSQL 17 on port 5440": 4,
        "NAS backups now run at 04:30": 7,
    }.items():
        assert store.store(update)["similar"][0]["fact"] == FACTS[outdated]
