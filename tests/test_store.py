"""Facts: writing, finding, revising, and forgetting them."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from amnis import embedding, vectors
from amnis.database import MemoryFact, session_scope
from amnis.database import get_engine as database
from amnis.memory import consolidation, episodic, pruning, store
from amnis.rag.engine import get_engine


def facts(results):
    return [m["fact"] for m in results]


# ─── store ─────────────────────────────────────────────────────────────


def test_store_and_recall_round_trip():
    saved = store.store("User keeps bees", category="Fact", importance=99, tags=["Hobby", "hobby", " "])
    assert saved["result"] == "created"
    assert (saved["category"], saved["importance"], saved["tags"]) == ("fact", 10, ["Hobby"])
    assert facts(store.recall("bees")) == ["User keeps bees"]


@pytest.mark.parametrize("fact", ["", "   ", None, "x" * (store.MAX_FACT_CHARS + 1)])
def test_unusable_facts_are_rejected(fact):
    with pytest.raises(ValueError):
        store.store(fact)
    assert store.count(status=None) == 0


def test_custom_categories_are_allowed():
    assert store.store("x is y", category="Pentest Notes!")["category"] == "pentest-notes"


def test_repeating_a_fact_reinforces_it_instead_of_storing_a_twin():
    first = store.store("User prefers tea.", tags=["drinks"], importance=4, confidence=0.6)
    again = store.store("  user prefers  TEA ", tags=["taste"], importance=7, confidence=0.6)
    assert again["result"] == "reinforced"
    assert again["id"] == first["id"]
    assert again["tags"] == ["drinks", "taste"]
    assert again["importance"] == 7
    assert again["confidence"] > first["confidence"]
    assert store.count() == 1


def test_similar_facts_are_reported_to_the_caller():
    old = store.store("User lives in the city of Berlin")
    new = store.store("User lives in the city of Hamburg")
    assert [s["id"] for s in new["similar"]] == [old["id"]]


def test_superseding_hides_the_old_fact_but_keeps_it():
    old = store.store("User lives in Berlin")
    new = store.store("User lives in Hamburg", supersedes=[old["id"][:8]])
    assert new["superseded"] == [old["id"]]
    assert facts(store.recall("where does the user live")) == ["User lives in Hamburg"]
    kept = store.get_by_id(old["id"])
    assert (kept["status"], kept["superseded_by"]) == ("superseded", new["id"])
    assert set(facts(store.recall("lives", status=None))) == {"User lives in Berlin", "User lives in Hamburg"}


def test_superseding_an_unknown_id_stores_nothing():
    with pytest.raises(ValueError, match="no memory"):
        store.store("New fact", supersedes=["deadbeef"])
    assert store.count(status=None) == 0


def test_as_of_answers_what_was_true_then():
    old = store.store("User works at Acme", valid_from="2020-01-01")
    store.store("User works at Globex", valid_from="2023-06-01", supersedes=[old["id"]])
    assert facts(store.recall("works", as_of="2021-05-05")) == ["User works at Acme"]
    assert facts(store.recall("works", as_of="2024-01-01")) == ["User works at Globex"]
    assert store.recall("works", as_of="2019-01-01") == []


# ─── recall ────────────────────────────────────────────────────────────


def test_the_best_match_wins_over_newer_and_more_important_facts():
    """0.2 cut the ranked candidates to the newest ones before ranking them."""
    store.store("The parrot is called Rio", importance=1)
    for n in range(60):
        store.store(f"The meeting number {n} is called off", importance=9)
    assert store.recall("what is the parrot called", limit=3)[0]["fact"] == "The parrot is called Rio"


def test_recall_finds_meaning_without_shared_words():
    store.store("Miso is a feline")
    store.store("The router sits in the hallway")
    best = store.recall("kitty", limit=1)[0]
    assert (best["fact"], best["match"]) == ("Miso is a feline", "semantic")


def test_recall_works_without_embeddings(offline):
    saved = store.store("User plays the cello")
    assert "similar" not in saved
    found = store.recall("cello")
    assert facts(found) == ["User plays the cello"]
    assert found[0]["similarity"] is None


@pytest.mark.parametrize("query", ['AND OR NOT "', "col:umn*", "100%", "'; DROP TABLE items; --", "ü ß 日本"])
def test_hostile_queries_are_just_text(query):
    store.store("Plain fact")
    store.recall(query)
    assert store.count() == 1


def test_filters_combine_and_apply_before_ranking():
    for n in range(80):
        store.store(f"Server alpha note {n}")
    store.store("Server alpha uses ZFS", category="procedure", importance=8, tags=["Storage"])
    for query in ("server alpha", ""):
        found = store.recall(query, limit=5, category="procedure", min_importance=7, tags=["storage"])
        assert facts(found) == ["Server alpha uses ZFS"]


def test_tag_filter_folds_case_beyond_ascii():
    store.store("Reist gern", tags=["ÜBERSEE"])
    assert store.recall(tags=["übersee"])


def test_expired_facts_are_not_recalled():
    store.store("Parking permit is valid", expiry=(datetime.now(UTC) - timedelta(days=1)).isoformat())
    assert store.recall("parking permit") == []
    assert store.recall() == []
    assert store.count() == 0


def test_only_real_use_counts_as_access():
    saved = store.store("User has a boat")
    store.recall("boat", touch=False)
    store.all_memories()
    assert store.get_by_id(saved["id"])["access_count"] == 0
    store.recall("boat")
    assert store.get_by_id(saved["id"])["access_count"] == 1


def test_paging_covers_everything_once():
    for n in range(25):
        store.store(f"Unique fact number {n}")
    seen = [m["id"] for offset in range(0, 30, 10) for m in store.recall(limit=10, offset=offset)]
    assert len(seen) == len(set(seen)) == 25


def test_weak_matches_are_labelled():
    store.store("Completely unrelated sentence")
    assert store.recall("zebra")[0]["relevant"] is False


# ─── update / history / forget ─────────────────────────────────────────


def test_update_keeps_identity_and_refreshes_every_index():
    saved = store.store("Backups go to the attic", context="old context")
    updated = store.update(saved["id"], fact="Backups go to the basement", context=None)
    assert updated["id"] == saved["id"]
    assert updated["context"] is None
    assert facts(store.recall("basement")) == ["Backups go to the basement"]
    assert store.recall("attic")[0]["match"] == "semantic"  # keyword index no longer has it
    assert "basement" in Path(updated["wiki_path"]).read_text()


def test_update_validates_input():
    saved = store.store("Something")
    for bad in ({"fact": " "}, {"category": None}, {"nope": 1}, {"expiry": "soon"}):
        with pytest.raises(ValueError):
            store.update(saved["id"], **bad)
    assert store.update("00000000-missing", fact="x") is None


def test_every_version_can_be_restored():
    saved = store.store("Port is 8080")
    store.update(saved["id"], fact="Port is 9090", importance=9)
    revision = store.history(saved["id"])["revisions"][0]
    assert revision["before"]["fact"] == "Port is 8080"
    restored = store.restore(saved["id"], revision["revision"])
    assert (restored["fact"], restored["importance"]) == ("Port is 8080", 5)
    with pytest.raises(ValueError, match="no revision"):
        store.restore(saved["id"], 999)


def test_restoring_a_superseded_fact():
    old = store.store("User lives in Berlin")
    new = store.store("User lives in Hamburg", supersedes=[old["id"]])
    assert store.history(new["id"])["replaced"][0]["id"] == old["id"]
    assert store.history(old["id"])["replaced_by"]["id"] == new["id"]
    assert store.restore(old["id"])["status"] == "active"
    assert "User lives in Berlin" in facts(store.recall("lives"))


def test_forget_leaves_no_trace_in_the_tables():
    old = store.store("Secret alpha")
    saved = store.store("Secret beta", supersedes=[old["id"]])
    store.update(saved["id"], fact="Secret gamma")
    path = Path(store.get_by_id(saved["id"])["wiki_path"])
    assert path.exists()
    assert store.forget(saved["id"])
    assert not path.exists()
    with session_scope() as session:
        conn = session.connection()
        for table in ("memory_facts", "memory_revisions", "items", "vectors", "wiki_pages"):
            text = str(conn.exec_driver_sql(f"SELECT * FROM {table}").fetchall())
            assert "gamma" not in text and "beta" not in text and saved["id"] not in text
    assert store.get_by_id(old["id"])["superseded_by"] is None
    assert not store.forget(saved["id"])


def test_ambiguous_prefixes_are_refused():
    with session_scope() as session:
        for tail in ("1", "2"):
            session.add(MemoryFact(id=f"abcdef0{tail}", fact=tail))
    with pytest.raises(ValueError, match="ambiguous"):
        store.get_by_id("abcdef")
    assert store.get_by_id("abcdef01")["fact"] == "1"
    assert store.get_by_id("abc") is None


# ─── mirror ────────────────────────────────────────────────────────────


def test_a_mirror_path_outside_the_facts_directory_is_never_touched(tmp_path):
    precious = tmp_path / "precious.md"
    precious.write_text("keep me")
    saved = store.store("Trap")
    with session_scope() as session:
        session.get(MemoryFact, saved["id"]).wiki_path = str(precious)
    store.update(saved["id"], fact="Trap updated")
    store.forget(saved["id"])
    assert precious.read_text() == "keep me"


def test_mirrors_can_be_turned_off(env, monkeypatch):
    monkeypatch.setattr(env, "mirror_memories", False)
    assert store.store("No file please")["wiki_path"] is None
    assert not env.wiki_facts_dir.exists()


def test_stats_and_categories():
    store.store("a one", category="fact")
    old = store.store("b two", category="event")
    store.store("c three", category="event", supersedes=[old["id"]])
    stats = store.stats()
    assert (stats["total_memories"], stats["superseded"]) == (2, 1)
    assert stats["by_category"] == {"event": 1, "fact": 1}


def test_as_of_includes_what_has_expired_or_been_edited_since():
    trip = store.store("User is on a trip to Oslo", valid_from="2024-05-01", expiry="2024-05-10")
    store.store("User has two cats", valid_from="2024-01-01")
    store.store("The user has two cats", valid_from="2024-01-01")
    assert pruning.run_pipeline()["total_archived"] == 2  # the trip and a twin
    assert facts(store.recall("trip oslo", as_of="2024-05-10"))[0] == "User is on a trip to Oslo"
    assert store.get_by_id(trip["id"])["status"] == "archived"
    assert "User is on a trip to Oslo" not in facts(store.recall("trip oslo", as_of="2024-05-11"))
    kept = next(m for m in store.recall("cats") if "two cats" in m["fact"])
    yesterday = datetime.now(UTC) - timedelta(days=1)
    store.update(kept["id"], fact="User has three cats")
    assert facts(store.recall("cats", as_of=yesterday)) == [kept["fact"]]
    assert facts(store.recall("cats")) == ["User has three cats"]


def test_a_bare_date_lasts_through_that_day():
    today = datetime.now(UTC).date().isoformat()
    store.store("Parking permit is valid", expiry=today)
    assert facts(store.recall("parking", as_of=today)) == ["Parking permit is valid"]
    assert facts(store.recall("parking")) == ["Parking permit is valid"]


def test_repeating_a_fact_and_its_expiry():
    saved = store.store("User is in Oslo", expiry="2999-01-10")
    assert store.store("User is in Oslo")["expiry"] == saved["expiry"]
    assert store.store("User is in Oslo", expiry="2999-01-05")["expiry"].startswith("2999-01-05")
    store.update(saved["id"], expiry="2001-01-01")
    assert store.recall("oslo") == []
    assert store.store("User is in Oslo")["expiry"] is None  # said again after it ran out
    assert facts(store.recall("oslo")) == ["User is in Oslo"]


def test_forget_says_where_the_words_remain(note):
    old = store.store("User banks with Contoso")
    saved = store.store("User banks with Fabrikam", supersedes=[old["id"]])
    turn = episodic.log_episode("s", "user", "By the way, user banks with fabrikam now")
    path = note("money.md", "# Money\n\nUser banks with Fabrikam since May.")
    get_engine().index_notes()
    theme = store.store("Money matters", category="theme", context=f"Based on: {saved['id']}")
    report = store.forget(saved["id"])
    assert [m["fact"] for m in report["earlier_versions"]] == ["User banks with Contoso"]
    still = report["still_in"]
    assert [t["id"] for t in still["conversations"]] == [turn["id"]]
    assert [d["path"] for d in still["documents"]] == [str(path)]
    assert [m["id"] for m in still["memories"]] == [theme["id"]]


def test_forgetting_finds_the_conversation_in_other_words():
    """The agent rewrote what was said, and the next consolidation would bring it back."""
    turn = episodic.log_episode("s", "user", "I live near the harbour in Hamburg these days")
    episodic.log_episode("s", "user", "What rhymes with orange?")
    saved = store.store("User lives in Hamburg near the harbour")
    still = store.forget(saved["id"])["still_in"]
    assert [t["id"] for t in still["conversations"]] == [turn["id"]]
    consolidation.consolidate_recent()
    assert store.recall("Hamburg harbour") == []


def test_forgetting_names_old_copies_of_the_database(env):
    saved = store.store("The vault combination is Xylophonequartz")
    copy = env.data_dir / "memory.db.pre-0.3.bak"
    copy.write_bytes(b"\0" * 50 + b"The vault combination is Xylophonequartz" + b"\0" * 50)
    assert store.forget(saved["id"])["still_in"]["files"] == [str(copy)]


def test_a_replacement_from_a_later_date_leaves_the_present_alone(monkeypatch):
    now = datetime.now(UTC)
    old = store.store("User works at Globex")
    later = (now + timedelta(days=30)).isoformat()
    new = store.store("User works at Initech", supersedes=[old["id"]], valid_from=later)
    assert new["superseded_later"] == [old["id"]] and "superseded" not in new

    def works(**kwargs):
        return {m["fact"] for m in store.recall("works", touch=False, **kwargs)}

    assert "User works at Globex" in works()
    assert works(as_of=(now + timedelta(days=60)).isoformat()) == {"User works at Initech"}
    with session_scope() as session:  # the day has come
        entry = session.get(MemoryFact, old["id"])
        entry.valid_to = now - timedelta(minutes=1)
    assert "User works at Globex" not in works()
    store.store("Anything else")
    assert store.get_by_id(old["id"])["status"] == "superseded"


def test_a_cancelled_replacement_ends_nothing():
    old = store.store("User works at Globex")
    later = (datetime.now(UTC) + timedelta(days=30)).isoformat()
    new = store.store("User works at Initech", supersedes=[old["id"]], valid_from=later)
    store.forget(new["id"])
    kept = store.get_by_id(old["id"])
    assert (kept["status"], kept["valid_to"], kept["superseded_by"]) == ("active", None, None)


def test_a_corrected_fact_gets_a_file_with_its_new_name(env):
    saved = store.store("User lives in Hambrug")
    store.update(saved["id"], fact="User lives in Hamburg")
    assert [p.name.rsplit("-", 1)[0] for p in env.wiki_facts_dir.glob("*.md")] == ["user-lives-in-hamburg"]


def test_storing_something_already_expired_says_so():
    assert "expired" in store.store("The sale is on", expiry="2020-01-01")["warning"]


def test_forgotten_text_is_not_left_in_the_files(env):
    """SQLite only marks deleted rows as free unless told otherwise."""
    store.store("Something else entirely")
    saved = store.store("The vault combination is Xylophonequartz")
    store.update(saved["id"], tags=["safe"])
    store.forget(saved["id"])
    left = b"".join(p.read_bytes() for p in env.data_dir.rglob("*") if p.is_file())
    assert b"xylophonequartz" not in left.lower()


def test_concurrent_repeats_store_one_fact(monkeypatch):
    """Without the write lock, each of them finds no twin and adds one."""
    barrier = threading.Barrier(8)
    find = store._find_exact

    def slowly(session, fact):
        found = find(session, fact)
        time.sleep(0.02)
        return found

    monkeypatch.setattr(store, "_find_exact", slowly)

    def remember(_):
        barrier.wait()
        return store.store("User drinks tea")["result"]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(remember, range(8)))
    assert sorted(results) == ["created"] + ["reinforced"] * 7
    assert store.count() == 1


def test_importance_and_age_only_separate_near_ties():
    old = store.store("Backup job alpha runs nightly", importance=5)
    new = store.store("Backup job gamma runs nightly", importance=5)
    with session_scope() as session:
        session.get(MemoryFact, old["id"]).timestamp = datetime.now(UTC) - timedelta(days=900)
    assert store.recall("backup job runs nightly")[0]["id"] == new["id"]
    store.update(old["id"], importance=10)
    assert store.recall("backup job runs nightly")[0]["id"] == old["id"]
    assert store.recall("backup job gamma")[0]["id"] == new["id"]
    assert vectors.pending() == 0


def test_what_is_not_true_yet_says_so():
    old = store.store("User works at Acme")
    new = store.store("User works at Globex", supersedes=[old["id"]], valid_from="2999-03-01")
    assert "similar" not in new  # the caller has just dealt with it
    first, second = store.recall("User works at", touch=False)
    assert (first["fact"], first["upcoming"]) == ("User works at Acme", False)
    assert (second["fact"], second["upcoming"]) == ("User works at Globex", True)


def test_a_fact_repeated_after_its_replacement_took_effect_is_new():
    old = store.store("User works at Acme")
    later = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    store.store("User works at Globex", supersedes=[old["id"]], valid_from=later)
    with session_scope() as session:
        session.get(MemoryFact, old["id"]).valid_to = datetime.now(UTC) - timedelta(minutes=1)
    again = store.store("User works at Acme")
    assert again["result"] == "created" and again["id"] != old["id"]
    assert "User works at Acme" in {m["fact"] for m in store.recall("works", touch=False)}


def test_replacing_or_restoring_what_was_replaced_names_the_successor():
    rome = store.store("User lives in Rome")
    milan = store.store("User lives in Milan", supersedes=[rome["id"]])
    turin = store.store("User lives in Turin", supersedes=[rome["id"]])
    assert milan["id"] in turin["warning"]
    assert store.get_by_id(rome["id"])["superseded_by"] == milan["id"]
    assert milan["id"] in store.restore(rome["id"])["warning"]


def test_only_relevant_results_count_as_use():
    saved = store.store("The kettle is red")
    store.recall("tungsten boiling point")
    assert store.get_by_id(saved["id"])["access_count"] == 0
    store.recall("red kettle")
    assert store.get_by_id(saved["id"])["access_count"] == 1


def test_recall_answers_even_if_it_cannot_count(env):
    store.store("The kettle is red")
    with sqlite3.connect(env.memory_db, isolation_level=None) as other:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        assert store.recall("red kettle")[0]["fact"] == "The kettle is red"
        assert time.monotonic() - started < 5
        other.execute("ROLLBACK")
    other.close()


def test_forgetting_a_turn_names_the_facts_taken_from_it():
    turn = episodic.log_episode("s", "user", "I am allergic to penicillin and I live in Lisbon")
    consolidation.consolidate_recent()
    fact = store.recall("penicillin", touch=False)[0]
    still = store.forget(turn["id"])["still_in"]
    assert [m["id"] for m in still["memories"]] == [fact["id"]]


def test_a_long_list_of_mentions_says_that_it_is_cut():
    for n in range(25):
        episodic.log_episode("s", "user", f"Note {n}: user banks with fabrikam")
    still = store.forget(store.store("User banks with Fabrikam")["id"])["still_in"]
    assert len(still["conversations"]) == 20 and still["not_listed"] == {"conversations": 5}


def test_changing_labels_keeps_the_vector():
    saved = store.store("The kettle is red")
    store.update(saved["id"], tags=["kitchen"], category="object")
    assert vectors.pending() == 0
    assert store.recall("kitchen")[0]["id"] == saved["id"]


def test_scripts_with_vowel_signs_are_found_by_whole_words(offline):
    store.store("मेरी गाड़ी नीली है")
    store.store("मुझे चाय पसंद है")
    assert [m["fact"] for m in store.recall("गाड़ी") if m["relevant"]] == ["मेरी गाड़ी नीली है"]


def test_files_go_when_they_are_switched_off(env, monkeypatch):
    saved = store.store("User lives in Hamburg")
    monkeypatch.setattr(env, "mirror_memories", False)
    store.update(saved["id"], fact="User lives in Bremen")
    assert list(env.wiki_facts_dir.glob("*.md")) == []


def test_a_good_answer_makes_distant_ones_irrelevant():
    store.store("red kettle kitchen")
    store.store("big old red barn north field")
    found = {m["fact"]: m for m in store.recall("red kettle kitchen", touch=False)}
    barn = found["big old red barn north field"]
    assert barn["similarity"] > embedding.spec().floor and not barn["relevant"]
    assert found["red kettle kitchen"]["relevant"]


def _mirrors(env):
    return sorted(p.name for p in env.wiki_facts_dir.glob("*.md"))


@pytest.mark.parametrize("recorded", [None, "/somewhere/else/facts/tea.md"])
def test_forgetting_deletes_the_markdown_file_wherever_it_was_recorded(env, recorded):
    """0.1 recorded no path, and a path is wrong once the data directory has moved."""
    saved = store.store("User drinks green tea")
    assert len(_mirrors(env)) == 1
    with database().begin() as conn:
        conn.exec_driver_sql("UPDATE memory_facts SET wiki_path = ?", (recorded,))
    store.update(saved["id"], fact="User drinks black tea")
    assert [name.startswith("user-drinks-black") for name in _mirrors(env)] == [True]
    with database().begin() as conn:
        conn.exec_driver_sql("UPDATE memory_facts SET wiki_path = ?", (recorded,))
    store.forget(saved["id"])
    assert _mirrors(env) == []


def test_only_files_of_the_forgotten_fact_are_deleted(env):
    saved = store.store("User drinks tea")
    other = env.wiki_facts_dir / f"my-own-{saved['id'][:8]}.md"
    other.write_text("- Memory ID: 12345678-0000-0000-0000-000000000000\nUser drinks tea\n")
    still = store.forget(saved["id"])["still_in"]
    assert other.exists() and still["files"] == [str(other)]


def test_an_unread_turn_about_the_same_thing_is_still_consolidated():
    old = store.store("User lives in Hamburg")
    said = episodic.log_episode("s", "user", "I live in Hamburg.")
    moved = episodic.log_episode("s", "user", "I moved from Hamburg to Berlin.")
    still = store.forget(old["id"])["still_in"]
    assert still["not_consolidated"] == [said["id"]]
    assert episodic.stats()["unconsolidated"] == 1 and episodic.get_episode(moved["id"])


def test_a_start_date_can_be_moved():
    now = datetime.now(UTC)
    old = store.store("User works at Globex")
    new = store.store("User works at Initech", supersedes=[old["id"]])
    assert store.get_by_id(old["id"])["status"] == "superseded"
    later, sooner = ((now + timedelta(days=d)).isoformat() for d in (40, 20))
    store.store("User works at Initech", valid_from=later)  # it was put off
    assert store.get_by_id(old["id"])["status"] == "active"
    assert store.get_by_id(new["id"])["upcoming"]
    store.update(new["id"], valid_from=sooner)
    assert store.get_by_id(old["id"])["valid_to"][:10] == sooner[:10]
    store.update(new["id"], valid_from=(now - timedelta(days=3)).isoformat())
    assert store.get_by_id(old["id"])["status"] == "superseded"
    assert not store.get_by_id(new["id"])["upcoming"]
    assert facts(store.recall("works", as_of=now - timedelta(days=5))) == []
    store.store("User works at Initech", valid_from=later)
    store.store("User works at Initech", valid_from=(now - timedelta(days=1)).isoformat())
    assert store.get_by_id(old["id"])["status"] == "superseded"


def test_new_context_replaces_the_old_unless_it_was_derived():
    store.store("User sails", context="said in May")
    assert store.store("User sails", context="said in June")["context"] == "said in June"
    again = store.store("User sails", context="From session x", source="consolidation")
    assert again["context"] == "said in June"


def test_the_user_is_not_a_search_word(offline):
    store.store("User keeps bees")
    store.store("User plays chess")
    assert [m["fact"] for m in store.recall("user bees") if m["relevant"]] == ["User keeps bees"]


def test_equal_scores_are_not_stretched_apart(monkeypatch):
    """With two facts, the farther one used to score zero however close it was."""
    monkeypatch.setattr(
        vectors.index, "similarities", lambda kind, query: (np.array(ids), np.array([0.60, 0.59]))
    )
    a, b = store.store("alpha one", find_similar=False), store.store("beta two", find_similar=False)
    with database().connect() as conn:
        ids = [
            conn.exec_driver_sql("SELECT id FROM items WHERE ref = ?", (m["id"],)).scalar() for m in (a, b)
        ]
    scores = [m["similarity"] and m["score"] for m in store.recall("gamma")]
    assert scores[1] > 0.9 * scores[0]


# ─── planned replacements ──────────────────────────────────────────────


def _soon(days: float = 30) -> str:
    return (datetime.now(UTC) + timedelta(days=days)).isoformat()


@pytest.mark.parametrize("how", ["archive", "supersede", "forget"])
def test_a_plan_that_is_dropped_ends_nothing(how):
    home = store.store("Lives in Oslo")["id"]
    plan = store.store("Lives in Bergen", supersedes=[home], valid_from=_soon())["id"]
    assert store.get_by_id(home)["valid_to"]
    if how == "archive":
        store.archive(plan)
    elif how == "forget":
        store.forget(plan)
    else:
        store.store("The move to Bergen is off", supersedes=[plan])
    kept = store.get_by_id(home)
    assert (kept["status"], kept["valid_to"], kept["superseded_by"]) == ("active", None, None)


def test_a_merged_plan_still_comes():
    home = store.store("Lives in Oslo")["id"]
    plan = store.store("Lives in Bergen", supersedes=[home], valid_from=_soon())["id"]
    twin = store.store("Will live in Bergen", valid_from=_soon())["id"]
    store.archive(plan, same_as=twin)
    kept = store.get_by_id(home)
    assert kept["superseded_by"] == twin and kept["valid_to"]


def test_ending_early_moves_the_end():
    job = store.store("Works at Initech")["id"]
    store.store("Works at Globex", supersedes=[job], valid_from=_soon())
    store.store("Is between jobs", supersedes=[job])
    assert store.get_by_id(job)["valid_to"] < _soon(1)


def test_dates_must_leave_room_for_the_fact():
    with pytest.raises(ValueError, match="after expiry"):
        store.store("Impossible", valid_from="2030-02-01", expiry="2030-01-01")
    made = store.store("Possible", expiry="2030-01-01")["id"]
    with pytest.raises(ValueError, match="after expiry"):
        store.update(made, valid_from="2030-02-01")
    assert store.update(made, valid_from="2030-02-01", expiry="2030-03-01")


def test_a_merge_keeps_the_earlier_beginning():
    a = store.store("The office is in Berlin")["id"]
    with session_scope() as session:  # recorded before the twin that knows since when
        session.add(MemoryFact(
            id="twin", fact="The office is in Berlin.", category="fact", importance=5, source="agent", tags=[],
            confidence=1.0, timestamp=datetime.now(UTC), last_accessed=datetime.now(UTC), access_count=0,
            valid_from=datetime(2020, 5, 1, tzinfo=UTC), status="active",
        ))  # fmt: skip
    assert pruning.merge_duplicates()["merged"] == 1
    kept = [m for m in store.all_memories() if m["status"] == "active"]
    assert len(kept) == 1 and kept[0]["valid_from"][:10] == "2020-05-01"
    assert a in (kept[0]["id"], *(m["id"] for m in store.all_memories(status="archived")))


def test_a_letter_is_not_an_article():
    assert not pruning.says_the_same("Takes vitamin A", "Takes vitamin")
    assert pruning.says_the_same("Has a cat", "Has the cat")


# ─── erasing ───────────────────────────────────────────────────────────


def test_forgetting_reaches_a_mirror_from_before_the_wiki_moved(env, tmp_path, monkeypatch):
    env.mirror_memories = True
    secret, other = store.store("The code word is heron")["id"], store.store("Something else")["id"]
    old = Path(store.get_by_id(secret)["wiki_path"])
    bystander = Path(store.get_by_id(other)["wiki_path"])
    assert old.exists()
    monkeypatch.setattr(env, "wiki_facts_dir", tmp_path / "elsewhere")
    store.forget(secret)
    assert not old.exists() and bystander.exists()


def test_a_recorded_path_alone_deletes_nothing(env, tmp_path):
    precious = tmp_path / "precious.md"
    precious.write_text("# My own file")
    made = store.store("Something")["id"]
    with session_scope() as session:
        session.get(MemoryFact, made).wiki_path = str(precious)
    store.forget(made)
    assert precious.exists()


def test_forgetting_names_facts_whose_history_says_it():
    other = store.store("The door code is 4711 at home")["id"]
    store.update(other, fact="The door opens with a key")
    gone = store.store("The door code is 4711")["id"]
    still = store.forget(gone)["still_in"]["memories"]
    assert [m["id"] for m in still] == [other] and "4711" in still[0]["text"]


def test_forgetting_takes_twins_of_twins_along():
    a, b, c = (store.store(f)["id"] for f in ("Has a red bike", "Owns a red bike", "Rides a red bike"))
    store.archive(a, same_as=b)
    store.archive(b, same_as=c)
    report = store.forget(c)
    assert "earlier_versions" not in report
    assert store.get_by_id(a) is None and store.get_by_id(b) is None


# ─── input ─────────────────────────────────────────────────────────────


def test_odd_input_is_cleaned():
    made = store.store("Half a pair \ud83d here", tags="work, home")
    assert made["fact"] == "Half a pair ? here" and made["tags"] == ["work", "home"]


def test_a_question_mark_in_the_path(env, tmp_path):
    from amnis.database import reset_engine

    reset_engine()
    env.memory_db = tmp_path / "what?" / "memory.db"
    env.memory_db.parent.mkdir()
    store.store("Kept where it was asked to be")
    reset_engine()
    assert env.memory_db.stat().st_size > 0 and not (tmp_path / "what").exists()


def test_searching_goes_on_while_another_program_writes(env):
    store.store("The lighthouse keeper is called Ida")
    with session_scope() as session:  # not embedded yet
        session.connection().exec_driver_sql("DELETE FROM vectors")
    vectors._known_size.clear()
    writer = sqlite3.connect(env.memory_db, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        found = store.recall("lighthouse")
        assert found and time.monotonic() - started < 5
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert vectors.pending(("memory",)) in (0, 1)
