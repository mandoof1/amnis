"""Automatic clean-up. Everything here archives; nothing is deleted.

Facts a person wrote (sources ``manual``, ``cli``, ``web-ui``) are never
archived for being old or unimportant. ``dry_run`` changes nothing at all.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import numpy as np
from sqlalchemy import select

from .. import embedding, vectors
from ..config import config
from ..database import MemoryFact, get_engine, read_note, session_scope, write_note
from ..text import normalise
from . import store

MIN_CONFIDENCE = 0.1
_DISTINCT = "distinct_facts"  # note with the pairs someone has said are both worth keeping


def decay_confidence(dry_run: bool = False) -> dict:
    """Lower the confidence of derived facts that nothing has recalled.

    Each day without use costs ``confidence_decay_rate``, counted once: the date
    of the last decay is stored, so running this twice in a row changes nothing.
    """
    now = datetime.now(UTC)
    decayed = 0
    lowest = 1.0
    with session_scope() as session:
        for entry in session.scalars(
            select(MemoryFact).where(
                MemoryFact.status == "active",
                MemoryFact.source.in_(store.DERIVED_SOURCES),
                MemoryFact.confidence > MIN_CONFIDENCE,
            )
        ):
            since = max((t for t in (entry.last_accessed, entry.decayed_at) if t), default=None)
            days = (now - since).days if since else 0
            if days < 1:
                continue
            value = max(MIN_CONFIDENCE, round(entry.confidence * config.confidence_decay_rate**days, 4))
            if value >= entry.confidence:
                continue
            decayed += 1
            lowest = min(lowest, value)
            if not dry_run:
                entry.confidence = value
                entry.decayed_at = now
    return {"decayed_facts": decayed, "lowest_confidence": lowest if decayed else None}


_CONTRACTIONS = [
    (re.compile(r"\bcan't\b|\bcannot\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"\bi'm\b"), "i am"),
]


def _wording(text: str) -> list[str]:
    """A fact's words, without what never changes its meaning.

    That is only case, articles, spelled-out contractions, and punctuation at
    the edges of a word. Symbols inside or attached stay, since "C" and "C++",
    or "5" and "-5", are different things.
    """
    text = normalise(text).replace("’", "'")
    for pattern, full in _CONTRACTIONS:
        text = pattern.sub(full, text)
    found = (re.sub(r"^[\"“”‘'(\[`]+|[\"“”‘',.;:!)\]`]+$", "", w) for w in text.split())
    kept = [w for w in found if w]
    # Nothing follows the "A" of "vitamin A", so it is a name there.
    return [w for i, w in enumerate(kept, 1) if w not in ("a", "an", "the") or i == len(kept)]


def says_the_same(a: str, b: str) -> bool:
    """True if two facts are the same statement, word for word.

    Deliberately narrow, because a merge happens without anyone looking. One
    extra word can be the whole point: "the server runs Debian" and "the backup
    server runs Debian", "every Monday" and "every other Monday". Facts that are
    merely close are listed for the agent or user to judge.
    """
    return _key(a) == _key(b)


def _key(text: str) -> str:
    return " ".join(_wording(text)) or normalise(text)


def find_duplicates() -> list[list[str]]:
    """Groups of ids of active facts that say the same thing."""
    groups: dict[str, list[str]] = {}
    for memory_id, text in _active_facts().items():
        groups.setdefault(_key(text), []).append(memory_id)
    return [group for group in groups.values() if len(group) > 1]


def possible_duplicates(limit: int = 20) -> list[dict]:
    """Pairs of facts close enough that one may be redundant, closest first.

    Never acted on: "listens on 8080" and "listens on 9090" are near-identical
    vectors.
    """
    facts = _active_facts()
    settled = {frozenset(pair) for pair in read_note(_DISTINCT, [])}
    pairs = [
        {
            "ids": [a, b],
            "facts": [facts[a][:200], facts[b][:200]],
            "similarity": round(similarity, 3),
        }
        for a, b, similarity in _close_pairs(facts, limit + len(settled))
        if frozenset((a, b)) not in settled
    ]
    return pairs[:limit]


def keep_both(a: str, b: str) -> dict:
    """Remember that two similar facts are not the same, so that they are not listed again."""
    pair = sorted({store.resolve_id(a) or "", store.resolve_id(b) or ""})
    if len(pair) != 2 or not pair[0]:
        raise ValueError("two different memories are needed")
    facts = _active_facts()
    known = [p for p in read_note(_DISTINCT, []) if p != pair and p[0] in facts and p[1] in facts]
    write_note(_DISTINCT, [*known, pair][-1000:])
    return {"kept": pair}


def _active_facts() -> dict[str, str]:
    with session_scope() as session:
        return dict(
            session.execute(select(MemoryFact.id, MemoryFact.fact).where(MemoryFact.status == "active")).all()
        )


def _close_pairs(facts: dict[str, str], limit: int) -> list[tuple[str, str, float]]:
    """The closest pairs of facts within the model's duplicate range, except true duplicates.

    Only the best are kept along the way. Thousands of notes in the same form
    ("Invoice 1041 was paid in March") make millions of pairs.
    """
    try:
        vectors.catch_up(("memory",))
        item_ids, matrix = vectors.index.matrix("memory")
    except embedding.EmbeddingError:
        return []
    if len(item_ids) < 2:
        return []
    with get_engine().connect() as conn:
        ref_of = dict(conn.exec_driver_sql("SELECT id, ref FROM items WHERE kind = 'memory'").fetchall())
    refs = [ref_of.get(int(i)) for i in item_ids]
    keep = np.array([r in facts for r in refs])
    refs = [r for r in refs if r in facts]
    matrix = matrix[keep]
    numbers: dict[str, int] = {}
    wording = np.array([numbers.setdefault(_key(facts[r]), len(numbers)) for r in refs])
    threshold = embedding.spec().duplicate
    best: list[tuple[float, int, int]] = []
    rows_at_once = max(16, 2_000_000 // max(1, len(refs)))
    for start in range(0, len(refs), rows_at_once):
        block = matrix[start : start + rows_at_once] @ matrix[start:].T
        block[wording[start : start + rows_at_once, None] == wording[None, start:]] = -1.0
        rows, cols = np.nonzero(np.triu(block >= threshold, k=1))
        values = block[rows, cols]
        top = np.argsort(-values, kind="stable")[:limit]
        best += zip(
            values[top].tolist(), (start + rows[top]).tolist(), (start + cols[top]).tolist(), strict=True
        )
        best = sorted(best, key=lambda pair: (-pair[0], pair[1], pair[2]))[:limit]
        if len(best) == limit:
            threshold = max(threshold, best[-1][0])
    return [(refs[a], refs[b], similarity) for similarity, a, b in best]


def merge_duplicates(dry_run: bool = False) -> dict:
    """Fold facts that say the same thing into the most complete one."""
    merged = 0
    details: list[dict] = []
    mirrors: list[str] = []
    keepers: list[dict] = []
    for group in find_duplicates():
        with session_scope() as session:
            entries = session.scalars(
                select(MemoryFact).where(MemoryFact.id.in_(group), MemoryFact.status == "active")
            ).all()
            if len(entries) < 2:
                continue
            entries.sort(
                key=lambda m: (
                    len(m.fact),
                    m.source in store.USER_SOURCES,
                    m.importance or 0,
                    -(m.timestamp.timestamp() if m.timestamp else 0),
                ),
                reverse=True,
            )
            keeper, duplicates = entries[0], entries[1:]
            merged += len(duplicates)
            details += [
                {
                    "kept_id": keeper.id,
                    "kept": keeper.fact[:120],
                    "removed_id": d.id,
                    "removed": d.fact[:120],
                }
                for d in duplicates
            ]
            if dry_run:
                continue
            store.record_revision(session, keeper, "merge", f"absorbed {len(duplicates)} duplicates")
            for d in duplicates:
                keeper.importance = max(keeper.importance or 1, d.importance or 1)
                keeper.confidence = max(keeper.confidence or 0.0, d.confidence or 0.0)
                keeper.access_count = (keeper.access_count or 0) + (d.access_count or 0)
                keeper.tags = store.clean_tags([*(keeper.tags or []), *(d.tags or [])])
                keeper.context = keeper.context or d.context
                # As long as one of them holds, the fact does.
                keeper.expiry = max(keeper.expiry, d.expiry) if keeper.expiry and d.expiry else None
                begins = [t for m in (keeper, d) if (t := m.valid_from or m.timestamp)]
                if d.superseded_by and not keeper.superseded_by:  # a replacement is due
                    keeper.superseded_by, keeper.valid_to = d.superseded_by, d.valid_to
                if d.source in store.USER_SOURCES:
                    keeper.source = d.source
                if d.timestamp and keeper.timestamp:
                    keeper.timestamp = min(keeper.timestamp, d.timestamp)
                # Unset means: since it was recorded.
                begin = min(begins, default=None)
                keeper.valid_from = None if begin == keeper.timestamp else begin
                store.retire(session, d, "archived", "duplicate of another fact", superseded_by=keeper.id)
                mirrors.append(d.id)
            session.flush()
            keepers.append(store._fact_to_dict(keeper))
    store._delete_mirrors(mirrors)
    for keeper in keepers:
        store._write_mirror(keeper)
    return {
        "merged": 0 if dry_run else merged,
        "candidates": merged,
        "details": details[:20],
        "dry_run": dry_run,
    }


def prune_low_importance(
    threshold: int | None = None, unaccessed_days: int | None = None, dry_run: bool = False
) -> dict:
    """Archive low-importance facts that nothing has recalled in a while."""
    threshold = config.prune_low_importance if threshold is None else threshold
    days = config.prune_unaccessed_days if unaccessed_days is None else unaccessed_days
    now = datetime.now(UTC)
    listed: list[dict] = []
    mirrors: list[str] = []
    with session_scope() as session:
        entries = session.scalars(
            select(MemoryFact)
            .where(
                MemoryFact.status == "active",
                MemoryFact.importance < threshold,
                MemoryFact.last_accessed < now - timedelta(days=days),
                # An unknown (NULL) source fails this test too, and so is left alone.
                MemoryFact.source.not_in(store.USER_SOURCES),
            )
            .order_by(MemoryFact.importance, MemoryFact.last_accessed)
        ).all()
        for entry in entries:
            listed.append(
                {
                    "id": entry.id,
                    "fact": entry.fact[:120],
                    "importance": entry.importance,
                    "days_unaccessed": (now - entry.last_accessed).days,
                }
            )
            if not dry_run:
                store.retire(
                    session, entry, "archived", f"unused for {days} days, importance below {threshold}"
                )
                mirrors.append(entry.id)
    store._delete_mirrors(mirrors)
    return {
        "archived": 0 if dry_run else len(listed),
        "candidates": len(listed),
        "details": listed[:20],
        "dry_run": dry_run,
    }


def purge_archived(days: int) -> int:
    """Permanently erase facts archived at least ``days`` ago. Never automatic."""
    if days < 0:
        raise ValueError("days must not be negative")
    cutoff = datetime.now(UTC) - timedelta(days=days)
    with session_scope() as session:
        doomed = session.scalars(
            select(MemoryFact.id).where(MemoryFact.status == "archived", MemoryFact.updated_at <= cutoff)
        ).all()
    return store.erase(doomed, look_elsewhere=False)["erased"]


def run_pipeline(dry_run: bool = False) -> dict:
    """Decay confidence, archive expired and stale facts, merge exact duplicates."""
    decayed = decay_confidence(dry_run=dry_run)
    expired = store.stats()["expired"]
    if not dry_run:
        expired = store.clear_expired()
    duplicates = merge_duplicates(dry_run=dry_run)
    stale = prune_low_importance(dry_run=dry_run)
    return {
        "dry_run": dry_run,
        "confidence_decayed": decayed["decayed_facts"],
        "lowest_confidence": decayed["lowest_confidence"],
        "expired": expired,
        "duplicates": duplicates["candidates"],
        "stale": stale["candidates"],
        "total_archived": 0 if dry_run else expired + duplicates["merged"] + stale["archived"],
        "duplicate_details": duplicates["details"],
        "stale_details": stale["details"],
        "possible_duplicates": possible_duplicates(),
        "note": "Nothing was changed." if dry_run else "Archived facts stay restorable: amnis restore <id>.",
    }
