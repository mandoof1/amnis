"""Decay, duplicate merging, archiving, doctor, export, and backup."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from amnis import backup, doctor, vectors
from amnis.database import MemoryFact, get_engine, reset_engine, session_scope
from amnis.memory import episodic, pruning, store
from amnis.wiki.compiler import get_compiler


def age(memory_id: str, days: int, **fields) -> None:
    then = datetime.now(UTC) - timedelta(days=days)
    with session_scope() as session:
        entry = session.get(MemoryFact, memory_id)
        entry.last_accessed = entry.timestamp = then
        for key, value in fields.items():
            setattr(entry, key, value)


def confidence(memory_id: str) -> float:
    return store.get_by_id(memory_id)["confidence"]


# ─── decay ─────────────────────────────────────────────────────────────


def test_decay_counts_each_day_once(env):
    derived = store.store("Derived fact", source="consolidation", confidence=0.8)
    told = store.store("Told by an agent", source="agent", confidence=0.8)
    age(derived["id"], 30)
    age(told["id"], 30)
    assert pruning.decay_confidence()["decayed_facts"] == 1
    once = confidence(derived["id"])
    assert once == pytest.approx(0.8 * 0.98**30, abs=1e-3)
    pruning.decay_confidence()
    pruning.decay_confidence()
    assert confidence(derived["id"]) == once
    assert confidence(told["id"]) == 0.8


def test_dry_run_changes_nothing():
    derived = store.store("Derived fact here", source="consolidation", confidence=0.8, importance=1)
    store.store("User prefers dark mode")
    store.store("The user prefers dark mode")
    store.store("Gone soon", expiry="2001-01-01")
    age(derived["id"], 200)

    def dump():
        with get_engine().connect() as conn:
            return [
                conn.exec_driver_sql(f"SELECT * FROM {t}").fetchall()
                for t in ("memory_facts", "memory_revisions", "items")
            ]

    before = dump()
    report = pruning.run_pipeline(dry_run=True)
    assert (report["stale"], report["duplicates"], report["expired"]) == (1, 1, 1)
    assert report["confidence_decayed"] == 1
    assert dump() == before


# ─── duplicates ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("User prefers dark mode", "The user prefers dark mode."),
        ("I don't eat “gluten”", "i do not eat gluten"),
    ],
)
def test_same_statement(a, b):
    assert pruning.says_the_same(a, b) and pruning.says_the_same(b, a)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("The API listens on port 8080", "The API listens on port 9090"),
        ("The API listens on port 8080", "The API listens on port 8080 until 2025"),
        ("User likes coffee in winter", "User does not like coffee in winter"),
        ("Service alpha depends on beta", "Service beta depends on alpha"),
        (
            "The deploy script for the billing team is run by Alice",
            "The deploy script for the billing team is run by Bob",
        ),
        ("Tea", "Tea is served at noon"),
        ("User prefers dark mode", "User prefers dark mode everywhere"),
        ("The server runs Debian stable", "The backup server runs Debian stable"),
        ("Standup is every Monday", "Standup is every other Monday"),
        ("User can eat gluten", "User can rarely eat gluten"),
        ("My sister lives in Oslo", "Her sister lives in Oslo"),
        ("User was vegetarian", "User is vegetarian"),
        ("User writes C", "User writes C++"),
        ("The freezer is at 5 degrees", "The freezer is at -5 degrees"),
    ],
)
def test_different_statements(a, b):
    assert not pruning.says_the_same(a, b) and not pruning.says_the_same(b, a)


def test_facts_sharing_a_long_prefix_are_not_merged():
    """0.2 deleted one of any two facts whose first 50 characters matched."""
    prefix = "The production database cluster in the Frankfurt region "
    store.store(prefix + "runs PostgreSQL")
    store.store(prefix + "is backed up nightly by Carol")
    assert pruning.merge_duplicates()["merged"] == 0
    assert store.count() == 2


def test_close_facts_are_listed_for_judgement_but_never_merged():
    a = store.store("The server runs Debian stable", source="agent")
    b = store.store("The backup server runs Debian stable", source="agent")
    report = pruning.run_pipeline()
    assert report["duplicates"] == 0 and store.count() == 2
    (pair,) = report["possible_duplicates"]
    assert set(pair["ids"]) == {a["id"], b["id"]}


def test_merging_combines_the_details_and_is_reversible():
    short = store.store("User prefers dark mode", tags=["ui"], importance=9, source="cli")
    full = store.store("The user prefers dark mode", tags=["code"], source="agent")
    assert pruning.merge_duplicates()["merged"] == 1
    kept = store.get_by_id(full["id"])
    assert (kept["importance"], kept["tags"], kept["source"]) == (9, ["code", "ui"], "cli")
    gone = store.get_by_id(short["id"])
    assert (gone["status"], gone["superseded_by"]) == ("archived", full["id"])
    store.restore(short["id"])
    assert store.count() == 2


# ─── stale and expired ─────────────────────────────────────────────────


def test_only_facts_nobody_wrote_by_hand_go_stale():
    ids = {
        s: store.store(f"Fact from {s}", source=s, importance=1)["id"]
        for s in ("manual", "cli", "web-ui", "agent")
    }
    unknown = store.store("Fact of unknown origin", importance=1)["id"]
    for memory_id in [*ids.values(), unknown]:
        age(memory_id, 400)
    with session_scope() as session:
        session.get(MemoryFact, unknown).source = None
    assert pruning.prune_low_importance()["archived"] == 1
    assert store.get_by_id(ids["agent"])["status"] == "archived"


def test_expired_facts_are_archived_and_purge_erases_them():
    saved = store.store("Coupon", expiry="2020-01-01")
    assert pruning.run_pipeline()["expired"] == 1
    assert store.get_by_id(saved["id"])["status"] == "archived"
    assert pruning.purge_archived(days=30) == 0
    assert pruning.purge_archived(days=0) == 1
    assert store.get_by_id(saved["id"]) is None


# ─── doctor ────────────────────────────────────────────────────────────


def test_doctor_is_quiet_on_a_healthy_install():
    store.store("All good")
    assert doctor.run() == {"ok": True, "problems": [], "fixed": [], "notes": []}


def test_doctor_finds_and_repairs_index_damage(env):
    saved = store.store("Findable walrus")
    stray = env.wiki_facts_dir / "stray.md"
    stray.write_text("- Memory ID: 0ddba11\n\n*Written by Amnis from the memory store; …*")
    mine = env.wiki_facts_dir / "mine.md"
    mine.write_text("my own note")
    with get_engine().begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER items_fts_ad")
        conn.exec_driver_sql("DELETE FROM items")
        conn.exec_driver_sql("DELETE FROM vectors")
    found = {p["check"] for p in doctor.run()["problems"]}
    assert {"search entries", "keyword index", "generated files"} <= found
    assert len(doctor.run(fix=True)["fixed"]) >= 3
    assert doctor.run()["ok"]
    assert store.recall("walrus")[0]["id"] == saved["id"]
    assert mine.exists() and not stray.exists()
    # The database does not know that fact, so this may be the last copy of it.
    assert [p.name for p in (env.data_dir / "set-aside").iterdir()] == ["stray.md"]


def test_doctor_reports_unknown_settings_and_lost_files(note, monkeypatch):
    from amnis.rag.engine import get_engine as rag

    path = note("a.md", "# A\n\ntext")
    rag().index_file(path)
    path.unlink()
    monkeypatch.setenv("AMNIS_TYPO", "1")
    assert {p["check"] for p in doctor.run()["problems"]} == {"documents", "configuration"}


# ─── export / import / backup ──────────────────────────────────────────


def test_export_import_round_trip(env, tmp_path):
    old = store.store("Lives in Berlin", tags=["home"])
    store.store("Lives in Hamburg", supersedes=[old["id"]], context="moved")
    episodic.log_episode("s1", "user", "hello there")
    dump = list(backup.export_lines())
    before = {m["id"]: m for m in store.recall(status=None, touch=False)}

    env.memory_db = tmp_path / "other" / "memory.db"
    assert backup.import_lines(iter(dump)) == {"memories": 2, "episodes": 1, "skipped": 0}
    after = {m["id"]: m for m in store.recall(status=None, touch=False)}
    ignored = {"wiki_path"}
    strip = lambda ms: {i: {k: v for k, v in m.items() if k not in ignored} for i, m in ms.items()}  # noqa: E731
    assert strip(before) == strip(after)
    assert backup.import_lines(iter(dump)) == {"memories": 0, "episodes": 0, "skipped": 3}
    assert store.recall("hamburg")[0]["fact"] == "Lives in Hamburg"


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        '{"type": "memory"}',
        '{"type": "memory", "fact": "x", "status": "weird"}',
        '{"type": "memory", "fact": "x", "id": "../../etc/passwd"}',
        '{"type": "alien"}',
        "[]",
    ],
)
def test_a_bad_line_imports_nothing(bad):
    header = json.dumps({"type": backup.FORMAT, "version": 1})
    good = json.dumps({"type": "memory", "fact": "fine"})
    with pytest.raises(ValueError, match="line 3"):
        backup.import_lines(io.StringIO("\n".join([header, good, bad])))
    assert store.count(status=None) == 0


def test_import_refuses_foreign_and_newer_files():
    with pytest.raises(ValueError, match="missing header"):
        backup.import_lines(iter(['{"type": "memory", "fact": "x"}']))
    with pytest.raises(ValueError, match="newer"):
        backup.import_lines(iter([json.dumps({"type": backup.FORMAT, "version": 99})]))


def test_backup_is_a_complete_database(tmp_path):
    store.store("Precious")
    target = backup.backup(tmp_path / "copy.db")
    with sqlite3.connect(target) as conn:
        assert conn.execute("SELECT fact FROM memory_facts").fetchall() == [("Precious",)]
    assert target.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError, match="already exists"):
        backup.backup(target)


# ─── vectors ───────────────────────────────────────────────────────────


def test_vectors_follow_the_configured_model(env, monkeypatch):
    store.store("One")
    assert vectors.pending() == 0
    monkeypatch.setattr(env, "embedding_model", "another-model")
    assert vectors.pending() == 1
    assert vectors.embed_pending() == 1
    assert vectors.pending() == 0


def test_an_edit_during_embedding_does_not_leave_a_stale_vector(monkeypatch):
    from amnis import embedding

    saved = store.store("Original text")
    with get_engine().begin() as conn:
        conn.exec_driver_sql("DELETE FROM vectors")
    real = embedding.embed_passages

    def slow(texts, waiting=False):
        with get_engine().begin() as conn:
            conn.exec_driver_sql("UPDATE memory_facts SET fact = 'Edited' WHERE id = ?", (saved["id"],))
        return real(texts)

    monkeypatch.setattr(embedding, "embed_passages", slow)
    vectors.embed_pending()
    monkeypatch.setattr(embedding, "embed_passages", real)
    assert vectors.pending() == 1


def test_large_backlogs_go_to_the_background_thread(monkeypatch):
    header = json.dumps({"type": backup.FORMAT, "version": 1})
    records = [json.dumps({"type": "memory", "fact": f"Imported fact {n}"}) for n in range(100)]
    backup.import_lines(iter([header, *records]))
    assert vectors.pending() == 100
    monkeypatch.setattr(vectors, "run_in_background", True)
    store.recall("imported")
    vectors.backfill._thread.join(20)
    assert vectors.pending() == 0


def test_forgetting_a_fact_also_erases_twins_merged_into_it():
    twin = store.store("User prefers dark mode")
    full = store.store("The user prefers dark mode")
    assert pruning.merge_duplicates()["merged"] == 1
    assert store.forget(full["id"])
    assert store.get_by_id(twin["id"]) is None


def test_doctor_writes_lost_files_again_and_removes_leftover_pages(env):
    kept = store.store("User drinks tea")
    get_compiler().compile(["tea"])
    page = env.wiki_dir / "tea.md"
    before = page.read_text()
    page.unlink()
    Path(kept["wiki_path"]).unlink()
    leftover = env.wiki_dir / "old.md"
    leftover.write_text("# Old\n\n> *Auto-compiled wiki page — 2026-01-01 00:00 UTC*\n")
    assert not doctor.run()["ok"]
    doctor.run(fix=True)
    assert doctor.run()["ok"]
    assert page.read_text() == before
    assert "User drinks tea" in Path(kept["wiki_path"]).read_text()
    assert not leftover.exists()


def test_doctor_says_why_embedding_fails(offline):
    store.store("Something")
    details = [p["detail"] for p in doctor.run()["problems"] if p["check"] == "embeddings"]
    assert "no network" in details


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_doctor_notices_a_database_others_can_read(env, monkeypatch):
    store.store("Something")
    monkeypatch.setattr(doctor, "_reachable", lambda path: True)  # pytest's own folders are private
    env.memory_db.chmod(0o644)
    assert [p["check"] for p in doctor.run()["problems"]] == ["permissions"]
    doctor.run(fix=True)
    assert env.memory_db.stat().st_mode & 0o777 == 0o600


def test_a_huge_item_is_left_to_the_background(monkeypatch, fake_embedder):
    """A logged 700 KB turn blocked the next recall for most of a minute."""
    episodic.log_episode("s", "tool", "log line " * 80_000)
    store.store("User drinks tea")
    fake_embedder.calls.clear()
    monkeypatch.setattr(vectors, "SYNC_CHARS", 10_000)
    monkeypatch.setattr(vectors, "run_in_background", True)
    started = []
    monkeypatch.setattr(vectors.backfill, "start", lambda: started.append(1))
    episodic.recall_episodes(query="tea")
    assert started and [len(c) for c in fake_embedder.calls] == [1]  # only the query
    vectors.embed_pending()
    assert max(len(t) for call in fake_embedder.calls for t in call) <= vectors.MAX_EMBED_CHARS


def test_each_model_keeps_its_own_vectors(env, monkeypatch):
    """Two agents on one store with different models erased each other's work."""
    store.store("User drinks tea")
    usual = env.embedding_model
    monkeypatch.setattr(env, "embedding_model", "another")
    assert vectors.pending() == 1
    vectors.embed_pending()
    monkeypatch.setattr(env, "embedding_model", usual)
    with get_engine().connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(DISTINCT model) FROM vectors").scalar() == 2
    vectors.discard_other_models()
    with get_engine().connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(DISTINCT model) FROM vectors").scalar() == 1


def test_a_changed_vector_size_is_noticed_and_repaired(fake_embedder):
    store.store("User drinks tea")
    fake_embedder.dimension = 64
    assert store.recall("tea")[0]["match"] == "keyword"  # the old vectors cannot be compared
    assert store.recall("tea")[0]["match"] == "both"
    assert vectors.pending() == 0


def test_a_backup_is_restored_whatever_was_there(env, tmp_path):
    """Copying the file by hand leaves the old write-ahead log, which corrupts the new database."""
    kept = store.store("User keeps bees")
    copy = backup.backup(tmp_path / "copy.db")
    later = store.store("User sold the bees")
    report = backup.restore_backup(copy)
    assert store.get_by_id(kept["id"]) and store.get_by_id(later["id"]) is None
    assert store.recall("bees")[0]["id"] == kept["id"]
    backup.restore_backup(report["previous"])
    assert store.get_by_id(later["id"])


def test_a_backup_replaces_a_damaged_database(env, tmp_path):
    kept = store.store("User keeps bees")
    copy = backup.backup(tmp_path / "copy.db")
    reset_engine()
    env.memory_db.write_bytes(b"garbage" * 1000)
    report = backup.restore_backup(copy)
    assert "damaged" in report["previous"] and store.get_by_id(kept["id"])


def test_other_programs_see_a_restored_backup(env, tmp_path):
    store.store("User keeps bees")
    copy = backup.backup(tmp_path / "copy.db")
    store.store("User sold the bees")
    with sqlite3.connect(env.memory_db) as other:
        assert other.execute("SELECT count(*) FROM memory_facts").fetchone() == (2,)
        other.commit()
        backup.restore_backup(copy)
        assert other.execute("SELECT count(*) FROM memory_facts").fetchone() == (1,)
        assert other.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    other.close()


def test_what_is_not_a_backup_is_refused(env, tmp_path):
    store.store("User keeps bees")
    text, other = tmp_path / "text.db", tmp_path / "other.db"
    text.write_text("not a database at all, only text " * 50)
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE t (x)")
    conn.close()
    for path in (text, other, tmp_path / "missing.db", env.memory_db):
        with pytest.raises(ValueError):
            backup.restore_backup(path)
    assert len(store.recall()) == 1


def test_merging_keeps_the_longer_validity_and_the_context():
    """The fact holds for as long as one of its copies does."""
    first = store.store("User has the access to the Berlin office", expiry="2999-01-01")
    second = store.store("User has access to Berlin office", context="told by the landlord")
    assert pruning.merge_duplicates()["merged"] == 1
    kept = next(m for i in (first["id"], second["id"]) if (m := store.get_by_id(i))["status"] == "active")
    assert (kept["expiry"], kept["context"]) == (None, "told by the landlord")


def test_import_writes_the_markdown_files(env, tmp_path):
    store.store("User keeps bees")
    lines = list(backup.export_lines())
    store.forget(store.recall()[0]["id"])
    assert list(env.wiki_facts_dir.glob("*.md")) == []
    backup.import_lines(io.StringIO("\n".join(lines)))
    assert len(list(env.wiki_facts_dir.glob("*.md"))) == 1


def test_a_restored_backup_invalidates_cached_vectors(env, tmp_path):
    """The counter in the backup may equal the one a running program last saw."""
    store.store("User keeps bees")
    copy = backup.backup(tmp_path / "copy.db")

    def counter():
        with get_engine().connect() as conn:
            return conn.exec_driver_sql("SELECT value FROM meta WHERE key = 'vector_rev'").scalar()

    before = counter()
    backup.restore_backup(copy)
    assert counter() > before + 1000


def test_looking_for_duplicates_stays_small_among_look_alikes(monkeypatch):
    for n in range(60):
        store.store(f"Invoice number {n} was paid in full by bank transfer", find_similar=False)
    kept = []
    real = sorted
    monkeypatch.setattr(
        pruning, "sorted", lambda pairs, **kw: kept.append(len(pairs)) or real(pairs, **kw), False
    )
    pairs = pruning.possible_duplicates(limit=5)
    assert len(pairs) == 5 and max(kept) <= 10
    assert all(len(set(p["ids"])) == 2 for p in pairs)
    assert [p["similarity"] for p in pairs] == sorted((p["similarity"] for p in pairs), reverse=True)


def test_an_import_keeps_decay_and_links(env):
    old = store.store("User works at Globex", source="consolidation")
    new = store.store("User works at Initech", supersedes=[old["id"]])
    decayed = datetime.now(UTC) - timedelta(days=3)
    with session_scope() as session:
        session.get(MemoryFact, old["id"]).decayed_at = decayed
    lines = list(backup.export_lines())
    store.erase([old["id"], new["id"]])
    here = store.store("User works at Initech.")
    assert backup.import_lines(iter(lines))["skipped"] == 1
    with session_scope() as session:
        row = session.get(MemoryFact, old["id"])
        assert row.superseded_by == here["id"] and row.decayed_at == decayed


def test_a_link_to_a_fact_that_is_missing_is_dropped():
    old = store.store("User works at Globex")
    new = store.store("User works at Initech", supersedes=[old["id"]])
    lines = [line for line in backup.export_lines() if f'"id": "{new["id"]}"' not in line]
    store.erase([old["id"], new["id"]])
    backup.import_lines(iter(lines))
    assert store.get_by_id(old["id"])["superseded_by"] is None


def test_notices_are_about_what_was_searched(offline):
    from amnis.server import mcp

    store.store("User sails")
    assert "notice" in mcp._noted({}, "memory")


def test_a_notice_ignores_what_was_not_searched():
    from amnis.server import mcp

    store.store("User sails")
    episodic.log_episode("s", "user", "Anything at all")
    assert "notice" not in mcp._noted({}, "memory") and "notice" in mcp._noted({}, "episode")


def test_logged_turns_are_embedded_in_the_background():
    vectors.run_in_background = True
    episodic.log_episode("s", "user", "Anything at all")
    deadline = time.monotonic() + 10
    while vectors.pending() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert vectors.pending() == 0


def test_a_full_disk_is_not_a_damaged_database(env, tmp_path, monkeypatch):
    kept = store.store("Still here")["id"]
    copy = backup.backup(tmp_path / "copy.db")

    def full(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(backup, "backup", full)
    with pytest.raises(sqlite3.OperationalError):
        backup.restore_backup(copy)
    assert store.get_by_id(kept)["fact"] == "Still here"
    assert not list(env.memory_db.parent.glob("*.damaged-*"))


def test_working_memory_is_private_and_survives_a_strange_file(env):
    from amnis.memory.working import WorkingMemory

    path = env.data_dir / "working_memory.json"
    WorkingMemory().push("task", "secret plan")
    assert WorkingMemory().snapshot()["active_slots"] == 1
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
    for text in ("[]", "{", '{"slots": [1]}', "\xff"):
        path.write_text(text, encoding="latin-1")
        assert WorkingMemory().snapshot()["active_slots"] == 0
