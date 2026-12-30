"""Retrieval quality on LoCoMo (Maharana et al., 2024), through the real recall path.

Every dialogue turn is stored as one memory; each question then has to retrieve
the turns annotated as its evidence. Adversarial questions (category 5) have no
evidence and are left out, as is usual. No language model is involved, so
this measures memory retrieval alone, not question answering.

    python benchmarks/locomo.py                       # all ten conversations
    python benchmarks/locomo.py --split dev           # conversations 0-4
    python benchmarks/locomo.py --mode keyword

Fusion weights were chosen on ``dev``; ``test`` (5-9) is the held-out half.
The dataset (CC BY-NC 4.0) is downloaded to the cache directory, not shipped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def dataset() -> list[dict]:
    path = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "amnis-bench" / "locomo10.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    return json.loads(path.read_text(encoding="utf-8"))


def turns_of(conversation: dict) -> list[tuple[str, str]]:
    turns, n = [], 1
    while f"session_{n}_date_time" in conversation or f"session_{n}" in conversation:
        date = conversation.get(f"session_{n}_date_time", "")
        for turn in conversation.get(f"session_{n}") or []:
            text = turn.get("text", "")
            if turn.get("blip_caption"):
                text += f" [shares photo: {turn['blip_caption']}]"
            turns.append((turn["dia_id"], f"[{date}] {turn['speaker']}: {text}"))
        n += 1
    return turns


def evaluate(sample: dict, mode: str) -> tuple[list[dict], float]:
    from amnis import backup, vectors
    from amnis.database import reset_engine
    from amnis.memory import store

    reset_engine()
    vectors.index.reset()
    turns = turns_of(sample["conversation"])
    ids = {dia: str(uuid.uuid5(uuid.NAMESPACE_URL, f"{sample['sample_id']}/{dia}")) for dia, _ in turns}
    header = json.dumps({"type": backup.FORMAT, "version": 1})
    records = (
        json.dumps({"type": "memory", "id": ids[dia], "fact": text, "category": "event"})
        for dia, text in turns
    )
    backup.import_lines(iter([header, *records]))
    if mode != "keyword":
        vectors.embed_pending(("memory",))

    known = set(ids)
    rows, elapsed = [], 0.0
    for qa in sample["qa"]:
        evidence = {m for e in qa.get("evidence", []) for m in re.findall(r"D\d+:\d+", e)} & known
        if qa["category"] == 5 or not evidence:
            continue
        gold = {ids[e] for e in evidence}
        started = time.perf_counter()
        found = [m["id"] for m in store.recall(qa["question"], limit=10, semantic=mode != "keyword")]
        elapsed += time.perf_counter() - started
        rows.append(
            {
                "category": qa["category"],
                "r5": len(gold & set(found[:5])) / len(gold),
                "r10": len(gold & set(found)) / len(gold),
                "mrr": next((1 / (i + 1) for i, f in enumerate(found) if f in gold), 0.0),
            }
        )
    return rows, elapsed


def summarise(rows: list[dict], elapsed: float) -> dict:
    def mean(values) -> float:
        return round(100 * statistics.mean(values), 1)

    return {
        "questions": len(rows),
        "recall@5": mean(r["r5"] for r in rows),
        "recall@10": mean(r["r10"] for r in rows),
        "mrr@10": mean(r["mrr"] for r in rows),
        "recall@10 by type": {
            name: mean(r["r10"] for r in rows if r["category"] == c)
            for c, name in CATEGORIES.items()
            if any(r["category"] == c for r in rows)
        },
        "ms per query": round(1000 * elapsed / len(rows), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--mode", choices=["hybrid", "keyword"], default="hybrid")
    args = parser.parse_args()
    wanted = {"dev": range(5), "test": range(5, 10), "all": range(10)}[args.split]

    samples = dataset()
    rows, elapsed = [], 0.0
    with tempfile.TemporaryDirectory(prefix="amnis-locomo-") as root:
        from amnis.config import config

        config.mirror_memories = False
        for n in wanted:
            config.data_dir = Path(root)
            config.memory_db = Path(root) / f"{n}.db"
            part, seconds = evaluate(samples[n], args.mode)
            rows += part
            elapsed += seconds
    print(json.dumps({"split": args.split, "mode": args.mode, **summarise(rows, elapsed)}, indent=2))


if __name__ == "__main__":
    main()
