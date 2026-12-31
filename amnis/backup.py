"""Portable export, import, and full backups."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from sqlalchemy import select

from .config import config
from .database import (
    SCHEMA_VERSION,
    ConversationLog,
    MemoryFact,
    get_engine,
    reset_engine,
    session_scope,
)
from .files import make_private_dir, restrict
from .memory import store
from .memory.store import clean_category, clean_fact, clean_tags, parse_time

FORMAT = "amnis-export"
FORMAT_VERSION = 1
_STATUSES = ("active", "superseded", "archived")


def export_lines(include_episodes: bool = True) -> Iterator[str]:
    """One JSON object per line: a header, then facts, then episodes."""
    yield json.dumps(
        {"type": FORMAT, "version": FORMAT_VERSION, "exported_at": datetime.now(UTC).isoformat()}
    )
    with session_scope() as session:
        for row in session.scalars(select(MemoryFact).order_by(MemoryFact.timestamp, MemoryFact.id)):
            record = store._fact_to_dict(row)
            record.pop("wiki_path")
            record["decayed_at"] = row.decayed_at.isoformat() if row.decayed_at else None
            yield json.dumps({"type": "memory", **record}, ensure_ascii=False)
        if include_episodes:
            for row in session.scalars(select(ConversationLog).order_by(ConversationLog.timestamp)):
                yield json.dumps(
                    {
                        "type": "episode",
                        "id": row.id,
                        "session_id": row.session_id,
                        "role": row.role,
                        "content": row.content,
                        "summary": row.summary,
                        "topics": row.topics or [],
                        "outcome": row.outcome,
                        "results": row.results,
                        "timestamp": row.timestamp.isoformat() if row.timestamp else None,
                        "consolidated_at": row.consolidated_at.isoformat() if row.consolidated_at else None,
                    },
                    ensure_ascii=False,
                )


def import_lines(lines: IO[str] | Iterator[str]) -> dict:
    """Load an export. Existing ids and identical active facts are kept as they are.

    The whole file is one transaction: a malformed line imports nothing.
    """
    counts = {"memories": 0, "episodes": 0, "skipped": 0}
    created: list[dict] = []
    with session_scope() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        known = {
            store.normalise(fact): memory_id
            for memory_id, fact in session.execute(
                select(MemoryFact.id, MemoryFact.fact).where(MemoryFact.status == "active")
            )
        }
        added: list[MemoryFact] = []
        stands_for: dict[str, str] = {}  # skipped id: the fact that was already here
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                kind = record["type"]
                if number == 1 and kind != FORMAT:
                    raise ValueError("this is not an Amnis export (missing header)")
                if kind == FORMAT:
                    if int(record.get("version", 0)) > FORMAT_VERSION:
                        raise ValueError(
                            f"export format {record['version']} is newer than this Amnis supports"
                        )
                elif kind == "memory":
                    row = _memory_row(record)
                    twin = known.get(store.normalise(row.fact)) if row.status == "active" else None
                    if session.get(MemoryFact, row.id) is not None:
                        counts["skipped"] += 1
                        continue
                    if twin:
                        stands_for[row.id] = twin
                        counts["skipped"] += 1
                        continue
                    session.add(row)
                    added.append(row)
                    if row.status == "active":
                        known[store.normalise(row.fact)] = row.id
                        created.append(row)
                    counts["memories"] += 1
                elif kind == "episode":
                    row = _episode_row(record)
                    if session.get(ConversationLog, row.id) is not None:
                        counts["skipped"] += 1
                        continue
                    session.add(row)
                    counts["episodes"] += 1
                else:
                    raise ValueError(f"unknown record type {kind!r}")
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"line {number}: {exc}") from exc
        session.flush()
        for row in added:
            successor = stands_for.get(row.superseded_by, row.superseded_by)
            if successor and session.get(MemoryFact, successor) is None:
                successor = None
            row.superseded_by = successor
        session.flush()
        mirrors = [store._fact_to_dict(row) for row in created]
    for memory in mirrors:
        store._write_mirror(memory, new=True)
    return counts


def _memory_row(record: dict) -> MemoryFact:
    status = record.get("status") or "active"
    if status not in _STATUSES:
        raise ValueError(f"unknown status {status!r}")
    now = datetime.now(UTC)
    return MemoryFact(
        id=str(uuid.UUID(str(record["id"]))) if record.get("id") else str(uuid.uuid4()),
        fact=clean_fact(record["fact"]),
        category=clean_category(record.get("category")),
        importance=max(1, min(10, int(record.get("importance") or 5))),
        source=str(record.get("source") or "import")[:200],
        confidence=max(
            0.0, min(1.0, float(1.0 if record.get("confidence") is None else record["confidence"]))
        ),
        tags=clean_tags(record.get("tags")),
        context=record.get("context"),
        timestamp=parse_time(record.get("timestamp"), "timestamp") or now,
        last_accessed=parse_time(record.get("last_accessed"), "last_accessed") or now,
        access_count=max(0, int(record.get("access_count") or 0)),
        expiry=parse_time(record.get("expiry"), "expiry"),
        status=status,
        superseded_by=record.get("superseded_by"),
        valid_from=parse_time(record.get("valid_from"), "valid_from"),
        valid_to=parse_time(record.get("valid_to"), "valid_to"),
        updated_at=parse_time(record.get("updated_at"), "updated_at"),
        decayed_at=parse_time(record.get("decayed_at"), "decayed_at"),
    )


def _episode_row(record: dict) -> ConversationLog:
    if not str(record["content"]).strip():
        raise ValueError("episode has no content")
    return ConversationLog(
        id=str(uuid.UUID(str(record["id"]))) if record.get("id") else str(uuid.uuid4()),
        session_id=str(record["session_id"]),
        role=str(record["role"]),
        content=str(record["content"]),
        summary=record.get("summary"),
        topics=record.get("topics") or [],
        outcome=record.get("outcome"),
        results=record.get("results"),
        timestamp=parse_time(record.get("timestamp"), "timestamp") or datetime.now(UTC),
        consolidated_at=parse_time(record.get("consolidated_at"), "consolidated_at"),
    )


def restore_backup(source: str | Path) -> dict:
    """Replace the live database with a backup, keeping a copy of what was there.

    Copying the file by hand is not safe: SQLite would apply the write-ahead log
    of the old database to the new one. This goes through SQLite, so programs
    that have the database open simply see the restored data.
    """
    source, live = Path(source).expanduser(), Path(config.memory_db)
    if not source.is_file():
        raise ValueError(f"no such file: {source}")
    if live.exists() and source.samefile(live):
        raise ValueError(f"{source} is the live database")
    wanted = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)
    try:
        try:
            tables = {name for (name,) in wanted.execute("SELECT name FROM sqlite_master")}
            verdict = wanted.execute("PRAGMA integrity_check").fetchone()[0]
            version = wanted.execute("PRAGMA user_version").fetchone()[0]
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"{source} is not a usable backup: {exc}") from exc
        if "memory_facts" not in tables:
            raise ValueError(f"{source} is not an Amnis database")
        if verdict != "ok":
            raise ValueError(f"{source} is damaged: {verdict}")
        if version > SCHEMA_VERSION:
            raise ValueError(f"{source} was written by a newer version of Amnis; upgrade to restore it")

        reset_engine()
        make_private_dir(live.parent)
        previous = _keep_previous(live)
        target = sqlite3.connect(live, timeout=30)
        try:
            wanted.backup(target)
            target.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            target.close()
    finally:
        wanted.close()
    restrict(live)
    with get_engine().begin() as conn:  # which also upgrades a backup from an older version
        # A number no running program has seen, so that none keeps its cached vectors.
        conn.exec_driver_sql("UPDATE meta SET value = ? WHERE key = 'vector_rev'", (time.time_ns(),))
    report: dict = {"restored": str(source), "database": str(live)}
    if previous:
        report["previous"] = str(previous)
    return report


def _keep_previous(live: Path) -> Path | None:
    """Copy the live database aside. A damaged one cannot be copied, so it is moved."""
    if not live.exists():
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    try:
        return backup(live.with_name(f"{live.name}.before-restore-{stamp}.bak"), check_schema=False)
    except sqlite3.OperationalError:
        raise  # full disk, busy, unreadable: says nothing about the database
    except (sqlite3.DatabaseError, RuntimeError):
        damaged = live.with_name(f"{live.name}.damaged-{stamp}")
        for suffix in ("", "-wal", "-shm"):
            part = live.with_name(live.name + suffix)
            if part.exists():
                part.rename(damaged.with_name(damaged.name + suffix))
        return damaged


def backup(target: str | Path | None = None, check_schema: bool = True) -> Path:
    """Copy the live database to a single consistent file, safe while in use."""
    if check_schema:
        get_engine()
    if target is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        target = Path(config.data_dir) / "backups" / f"memory-{stamp}.db"
    target = Path(target).expanduser()
    if target.exists():
        raise ValueError(f"{target} already exists")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    partial = target.with_name(target.name + ".partial")
    partial.unlink(missing_ok=True)
    partial.touch(mode=0o600)
    source = sqlite3.connect(config.memory_db)
    copy = sqlite3.connect(partial)
    verdict = "not copied"
    try:
        source.backup(copy)
        verdict = copy.execute("PRAGMA integrity_check").fetchone()[0]
        copy.execute("PRAGMA journal_mode = DELETE")
    finally:
        copy.close()
        source.close()
        if verdict != "ok":
            partial.unlink(missing_ok=True)
    if verdict != "ok":
        raise RuntimeError(f"The database failed its integrity check: {verdict}")
    partial.replace(target)
    return target
