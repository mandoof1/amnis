"""Recall latency and memory use as the store grows, with synthetic facts.

Vectors are random, so this says nothing about quality (see locomo.py).

    python benchmarks/scale.py 1000 10000 50000
"""

from __future__ import annotations

import random
import resource
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np


def main(sizes: list[int]) -> None:
    from amnis import embedding, vectors
    from amnis.config import config
    from amnis.database import get_engine, reset_engine
    from amnis.memory import store

    rng = np.random.default_rng(0)
    words = [f"word{n}" for n in range(5000)]
    embedding.embed_query("load the model first")
    model = embedding.model_key()
    with tempfile.TemporaryDirectory(prefix="amnis-scale-") as root:
        config.mirror_memories = False
        for size in sizes:
            reset_engine()
            vectors.index.reset()
            config.data_dir = Path(root)
            config.memory_db = Path(root) / f"{size}.db"
            with get_engine().begin() as conn:
                conn.exec_driver_sql(
                    "INSERT INTO memory_facts (id, fact, category, importance, status, tags, confidence, timestamp) "
                    "VALUES (?, ?, 'fact', 5, 'active', '[]', 1.0, '2026-01-01 00:00:00.000000')",
                    [(str(uuid.UUID(int=n)), " ".join(random.choices(words, k=20))) for n in range(size)],
                )
                items = [r[0] for r in conn.exec_driver_sql("SELECT id FROM items")]
                matrix = embedding._unit(rng.standard_normal((size, 384), dtype=np.float32))
                conn.exec_driver_sql(
                    "INSERT INTO vectors (item_id, kind, model, data) VALUES (?, 'memory', ?, ?)",
                    [(i, model, v.tobytes()) for i, v in zip(items, matrix, strict=True)],
                )
                del matrix
            store.recall("warm up")
            times = []
            for _ in range(30):
                query = " ".join(random.choices(words, k=5))
                started = time.perf_counter()
                store.recall(query, touch=False)
                times.append(1000 * (time.perf_counter() - started))
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(
                f"{size:>7} facts: median {statistics.median(times):.0f} ms, worst {max(times):.0f} ms, peak {peak:.0f} MB"
            )


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1000, 10_000])
