"""Opening databases written by earlier versions, and by several processes at once."""

from __future__ import annotations

import multiprocessing
import sqlite3
import subprocess
import sys
import time

import pytest

from amnis import database, vectors
from amnis.memory import episodic, store
from amnis.rag.engine import get_engine as rag
from amnis.wiki.compiler import get_compiler

SCHEMA_02 = """
CREATE TABLE memory_facts (
    id VARCHAR(36) NOT NULL PRIMARY KEY, fact TEXT NOT NULL, category VARCHAR(50) NOT NULL,
    importance INTEGER, source VARCHAR(50), confidence FLOAT, tags JSON, context TEXT,
    timestamp DATETIME, last_accessed DATETIME, access_count INTEGER, expiry DATETIME{wiki_path});
CREATE TABLE wiki_pages (
    id VARCHAR(36) NOT NULL PRIMARY KEY, title VARCHAR(200) NOT NULL, content TEXT NOT NULL, summary TEXT,
    sources JSON, related JSON, tags JSON, last_compiled DATETIME, version INTEGER);
CREATE TABLE indexed_documents (
    id VARCHAR(36) NOT NULL PRIMARY KEY, path VARCHAR(500) NOT NULL UNIQUE, title VARCHAR(200),
    doc_type VARCHAR(50), chunk_count INTEGER, last_indexed DATETIME, file_hash VARCHAR(64),
    file_size INTEGER{origin});
CREATE TABLE conversation_logs (
    id VARCHAR(36) NOT NULL PRIMARY KEY, session_id VARCHAR(36) NOT NULL, role VARCHAR(20) NOT NULL,
    content TEXT NOT NULL, timestamp DATETIME, summary TEXT, topics JSON);
INSERT INTO memory_facts (id, fact, category, importance, confidence, tags, timestamp, last_accessed, access_count)
VALUES ('m1', 'User keeps bees', 'Weird Category', 7, 1.0, '["hobby"]',
        '2026-01-01 00:00:00.000000', '2026-01-01 00:00:00.000000', 3),
       ('m2', 'No tags here', 'general', NULL, NULL, 'null', NULL, NULL, NULL);
INSERT INTO wiki_pages (id, title, content, sources, version) VALUES ('w1', 'Bees', '# Bees', '[]', 2);
INSERT INTO conversation_logs (id, session_id, role, content, topics)
VALUES ('e1', 's', 'user', 'I like honey', '["honey"]');
INSERT INTO indexed_documents (id, path, title, chunk_count, file_hash) VALUES ('d1', '/n/a.md', 'a', 2, 'old');
"""


def write_old_database(env, version: str) -> None:
    env.data_dir.mkdir(parents=True)
    two = version == "0.2"
    with sqlite3.connect(env.memory_db) as conn:
        conn.executescript(
            SCHEMA_02.format(
                wiki_path=", wiki_path VARCHAR(500)" if two else "",
                origin=", origin VARCHAR(20) DEFAULT 'note'" if two else "",
            )
        )
        if two:
            conn.execute(
                "INSERT INTO indexed_documents (id, path, title, origin) VALUES ('d2', '/w/facts/m1.md', 'm1', 'memory')"
            )
    conn.close()
    with sqlite3.connect(env.data_dir / "keyword.db") as conn:
        conn.execute(
            "CREATE VIRTUAL TABLE keyword_index USING fts5(content, source, heading, chunk_idx, file_hash)"
        )
        conn.executemany(
            "INSERT INTO keyword_index VALUES (?, ?, ?, ?, 'old')",
            [
                ("smoker and veil", "/n/a.md", "Tools", 0),
                ("queen excluder", "/n/a.md", "Tools", 1),
                ("queen excluder", "/n/a.md", "Tools", 1),
                ("mirror of a memory", "/w/facts/m1.md", "", 0),
            ],
        )
    conn.close()


@pytest.mark.parametrize("version", ["0.1", "0.2"])
def test_upgrade_keeps_everything_searchable(env, version):
    write_old_database(env, version)
    assert [m["id"] for m in store.recall("bees") if m["relevant"]] == ["m1"]
    assert store.count() == 2
    assert store.get_by_id("m1")["access_count"] == 4
    assert [s["path"] for s in rag().sources()] == ["/n/a.md"]
    assert rag().search("queen excluder")[0]["source"] == "/n/a.md"
    assert get_compiler().query("bees")["pages"][0]["title"] == "Bees"
    assert episodic.recall_episodes(query="honey")[0]["id"] == "e1"
    vectors.embed_pending()
    assert vectors.pending() == 0


def test_upgrade_leaves_a_backup_and_runs_once(env):
    write_old_database(env, "0.2")
    store.count()
    copy = env.data_dir / "memory.db.pre-0.3.bak"
    assert copy.stat().st_mode & 0o077 == 0
    with sqlite3.connect(copy) as conn:
        assert "status" not in {row[1] for row in conn.execute("PRAGMA table_info(memory_facts)")}
        assert conn.execute("SELECT COUNT(*) FROM memory_facts").fetchone() == (2,)
    stamp = copy.stat().st_mtime_ns
    database.reset_engine()
    assert store.count() == 2
    assert copy.stat().st_mtime_ns == stamp


def test_a_failed_upgrade_changes_nothing(env, monkeypatch):
    write_old_database(env, "0.2")

    def explode(conn):
        raise RuntimeError("disk full")

    monkeypatch.setattr(database, "_import_legacy_chunks", explode)
    with pytest.raises(RuntimeError, match="disk full"):
        store.count()
    with sqlite3.connect(env.memory_db) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (0,)
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'items'").fetchone() is None
    assert not list(env.data_dir.glob("*.bak"))


def test_a_newer_database_is_refused(env):
    store.store("x")
    with database.get_engine().begin() as conn:
        conn.exec_driver_sql("PRAGMA user_version = 99")
    database.reset_engine()
    with pytest.raises(RuntimeError, match="newer Amnis"):
        store.count()


def test_new_databases_are_private(env):
    store.store("x")
    assert env.data_dir.stat().st_mode & 0o077 == 0
    for path in [p for p in env.data_dir.rglob("*") if p.is_file()]:
        assert path.stat().st_mode & 0o077 == 0, path


def test_upgraded_databases_become_private(env):
    write_old_database(env, "0.2")
    env.data_dir.chmod(0o755)
    env.memory_db.chmod(0o644)
    store.count()
    assert env.data_dir.stat().st_mode & 0o077 == 0
    for path in env.data_dir.glob("memory.db*"):
        assert path.stat().st_mode & 0o077 == 0, path


@pytest.mark.parametrize("version", ["0.1", "0.2"])
def test_copies_of_memories_do_not_survive_the_upgrade(env, version):
    """Earlier versions indexed each memory again as a document, and made a page of it."""
    write_old_database(env, version)
    stem = "user-keeps-bees-1a2b3c4d"
    mirror = str(env.wiki_facts_dir / f"{stem}.md")
    mine = str(env.wiki_facts_dir / "my-own-page.md")
    with sqlite3.connect(env.memory_db) as conn:
        conn.executemany(
            "INSERT INTO indexed_documents (id, path, title) VALUES (?, ?, ?)",
            [("d8", mirror, stem), ("d9", mine, "my-own-page")],
        )
        conn.execute(
            "INSERT INTO wiki_pages (id, title, content, sources, version) VALUES ('w2', ?, ?, '[]', 1)",
            ("User Keeps Bees 1A2B3C4D", "User keeps bees"),
        )
    conn.close()
    env.wiki_dir.mkdir(parents=True)
    file = env.wiki_dir / "user-keeps-bees-1a2b3c4d.md"
    file.write_text("# User Keeps Bees\n\n> *Auto-compiled wiki page — 1 sources*\n\nUser keeps bees\n")
    assert {s["path"] for s in rag().sources()} == {"/n/a.md", mine}
    assert [p["title"] for p in get_compiler().pages()] == ["Bees"]
    assert not file.exists()


def test_the_upgrade_keeps_pages_that_somebody_wrote(env):
    """0.2 marked every file in the wiki directory as compiled."""
    write_old_database(env, "0.2")
    env.wiki_dir.mkdir(parents=True)
    mine, theirs = env.wiki_dir / "plans.md", env.wiki_dir / "bees.md"
    mine.write_text("# Plans\n\nSell honey at the market\n")
    theirs.write_text("# Bees\n\n> *Auto-compiled wiki page — 1 sources*\n\nUser keeps bees\n")
    with sqlite3.connect(env.memory_db) as conn:
        conn.executemany(
            "INSERT INTO indexed_documents (id, path, title, origin) VALUES (?, ?, ?, 'compiled')",
            [("c1", str(mine), "plans"), ("c2", str(theirs), "bees")],
        )
    conn.close()
    found = {s["path"]: s["origin"] for s in rag().sources()}
    assert found.get(str(mine)) == "wiki" and str(theirs) not in found


def test_upgrading_leaves_no_deleted_text_and_tidies_labels(env):
    """0.2 only marked deleted rows as free, and stored categories and tags as they were typed."""
    write_old_database(env, "0.2")
    with sqlite3.connect(env.memory_db) as conn:
        conn.execute("PRAGMA secure_delete = OFF")
        conn.execute("UPDATE memory_facts SET tags = '[\"#Reports\"]' WHERE id = 'm1'")
        conn.execute("CREATE TABLE junk (x)")
        conn.executemany("INSERT INTO junk VALUES (?)", [("xylophonequartz " * 200,) for _ in range(50)])
        conn.commit()
        conn.execute("DROP TABLE junk")
    conn.close()
    assert b"xylophonequartz" in env.memory_db.read_bytes()
    found = store.recall(category="Weird Category", tags=["reports"])
    assert [m["id"] for m in found] == ["m1"] and store.categories() == {"weird-category": 1, "general": 1}
    assert b"xylophonequartz" not in env.memory_db.read_bytes()


def test_a_closed_database_is_one_complete_file(env):
    """Everything used to stay in the write-ahead log after a one-shot command."""
    code = "from amnis.memory import store; store.store('User drinks tea')"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
    with sqlite3.connect(f"file:{env.memory_db}?mode=ro&immutable=1", uri=True) as conn:
        assert conn.execute("SELECT fact FROM memory_facts").fetchall() == [("User drinks tea",)]
    assert not env.memory_db.with_name("memory.db-wal").exists()


def test_readers_are_not_blocked_by_a_writer(env):
    store.store("User drinks tea")
    with sqlite3.connect(env.memory_db, isolation_level=None) as other:
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE memory_facts SET importance = 1")
        started = time.perf_counter()
        assert store.recall("tea", touch=False)[0]["importance"] == 5
        assert time.perf_counter() - started < 2
        other.execute("ROLLBACK")
    other.close()


# ─── several processes ─────────────────────────────────────────────────


def _writer(data_dir: str, worker: int, count: int, results) -> None:
    import os

    os.environ["AMNIS_DATA_DIR"] = data_dir
    os.environ["AMNIS_EMBEDDING_BACKEND"] = "none"
    from amnis import config

    config.reload()
    from amnis.memory import store as own_store

    try:
        for n in range(count):
            own_store.store(f"Worker {worker} wrote number {n}")
            own_store.store("Everybody writes this one")
            own_store.recall("number", limit=3)
        results.put(None)
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        results.put(repr(exc))


def _opener(data_dir: str, barrier, results) -> None:
    import os

    os.environ["AMNIS_DATA_DIR"] = data_dir
    from amnis import config

    config.reload()
    from amnis.memory import store as own_store

    try:
        barrier.wait(30)
        results.put(own_store.count())
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        results.put(repr(exc))


def test_processes_starting_at_the_same_moment_upgrade_once(env, tmp_path):
    """An agent host launches several servers together, all on the old database."""
    context = multiprocessing.get_context("spawn")
    for attempt in range(3):
        env.data_dir = tmp_path / f"attempt-{attempt}"
        env.memory_db = env.data_dir / "memory.db"
        write_old_database(env, "0.2")
        barrier, results = context.Barrier(4), context.Queue()
        openers = [
            context.Process(target=_opener, args=(str(env.data_dir), barrier, results)) for _ in range(4)
        ]
        for opener in openers:
            opener.start()
        assert [results.get(timeout=60) for _ in openers] == [2] * 4
        for opener in openers:
            opener.join()
        assert len(list(env.data_dir.glob("*.bak"))) == 1


@pytest.mark.parametrize("old", [False, True])
def test_concurrent_processes_neither_fail_nor_lose_writes(env, old):
    if old:
        write_old_database(env, "0.2")
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    workers = [context.Process(target=_writer, args=(str(env.data_dir), w, 10, results)) for w in range(3)]
    for worker in workers:
        worker.start()
    assert [results.get(timeout=60) for _ in workers] == [None] * 3
    for worker in workers:
        worker.join()
    assert store.count() == 3 * 10 + 1 + (2 if old else 0)


def test_vectors_written_by_another_process_are_seen(env):
    store.store("First fact")
    assert len(store.recall("fact")) == 1
    other = sqlite3.connect(env.memory_db)
    other.create_function("casefold", 1, str.casefold)
    other.execute(
        "INSERT INTO memory_facts (id, fact, category, status, tags) VALUES ('ext', 'A cat', 'fact', 'active', '[]')"
    )
    other.commit()
    other.close()
    assert store.recall("feline")[0]["id"] == "ext"
