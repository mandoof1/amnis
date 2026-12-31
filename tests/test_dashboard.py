"""The dashboard: the files of the page, and the endpoints that only it uses."""

from __future__ import annotations

import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import SecretStr

from amnis import context, timeline
from amnis.database import MemoryFact, session_scope
from amnis.memory import episodic, pruning, store
from amnis.server import web

UI = Path(web.__file__).parent / "ui"
SCRIPTS = sorted(UI.glob("*.js"))
SOURCE = "\n".join(f.read_text(encoding="utf-8") for f in [UI / "index.html", UI / "style.css", *SCRIPTS])


def day(offset: float) -> str:
    return (datetime.now(UTC) + timedelta(days=offset)).isoformat()


def recorded(memory_id: str, days_ago: float) -> None:
    with session_scope() as session:
        session.get(MemoryFact, memory_id).timestamp = datetime.now(UTC) - timedelta(days=days_ago)


# ─── the files ─────────────────────────────────────────────────────────


def test_the_page_is_locked_down(client):
    page = client.get("/")
    policy = page.headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy
    assert "unsafe" not in policy
    # Such a policy blocks whatever is written into the page itself.
    assert not re.search(r"<script(?![^>]*\ssrc=)|<style|\sstyle=|\son\w+=", page.text)


def test_every_file_the_page_asks_for_is_served(client):
    wanted = set(re.findall(r"/ui/([\w.-]+)", SOURCE)) | set(re.findall(r"from '\./([\w.-]+)'", SOURCE))
    wanted |= set(re.findall(r"url\(['\"]?(?:\./)?([\w.-]+\.woff2)", SOURCE))
    assert {"app.js", "style.css", "franklin.woff2"} <= wanted
    for name in wanted:
        served = client.get(f"/ui/{name}")
        assert served.status_code == 200, name
        assert served.headers["X-Content-Type-Options"] == "nosniff"
    assert client.get("/ui/app.js").headers["content-type"].startswith("text/javascript")


@pytest.mark.parametrize(
    "path",
    [
        "/ui/web.py",
        "/ui/../web.py",
        "/ui/..%2fweb.py",
        "/ui/%2e%2e%2fweb.py",
        "/ui/none.js",
        "/ui/FONTS-LICENSE.txt",
    ],
)
def test_nothing_else_is_served(client, path):
    assert client.get(path).status_code == 404


def test_a_token_protects_the_data_and_not_the_page(client, env, monkeypatch):
    monkeypatch.setattr(env, "api_token", SecretStr("s3cret"))
    assert client.get("/ui/app.js").status_code == 200
    for path in ("/api/river", "/api/pulse", "/ui/../api/river", "/ui/..%2fapi/river"):
        assert client.get(path).status_code in (401, 404), path


def test_the_page_loads_nothing_external_and_builds_no_html_from_strings():
    assert not re.search(
        r"""(?:src|href)\s*=\s*["']https?://|url\(["']?https?:|import\(?\s*["']https?:""", SOURCE
    )
    assert not re.search(
        r"\.(?:inner|outer)HTML|insertAdjacentHTML|document\.write|\beval\(|new Function", SOURCE
    )


def test_the_page_only_calls_endpoints_that_exist():
    routes = [re.sub(r"\{[^}]+\}", "x", r.path) for r in web.app.routes if hasattr(r, "path")]
    called = {m.split("?")[0] for m in re.findall(r"""['"`](/api/[\w/.-]*)""", SOURCE)}
    assert len(called) > 20
    for path in called:
        assert any(route == path.rstrip("/") or route.startswith(path) for route in routes), path


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_the_scripts_parse(script):
    kind = [] if script.name == "theme.js" else ["--input-type=module"]
    checked = subprocess.run(
        ["node", "--check", *kind, "-"],
        input=script.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0, checked.stderr


# ─── the river ─────────────────────────────────────────────────────────


def test_the_river_counts_what_was_true(client):
    assert client.get("/api/river").json()["times"] == []
    old = store.store("Lives in Oslo", category="fact")["id"]
    recorded(old, 100)
    recorded(store.store("Likes tea", category="preference")["id"], 50)
    new = store.store("Lives in Bergen", category="fact", supersedes=[old], valid_from=day(-20))["id"]
    store.store("Moves to Tromsø", category="event", valid_from=day(30))

    river = client.get("/api/river", params={"points": 101}).json()
    counts = {c["name"]: c["counts"] for c in river["categories"]}
    assert len(river["times"]) == 101
    assert counts["fact"][0] == counts["fact"][50] == counts["fact"][-1] == 1  # one home at a time
    assert (counts["preference"][40], counts["preference"][60]) == (0, 1)
    assert "event" not in counts and river["total"] == 2  # not true yet
    ended = next(m for m in river["marks"] if m["id"] == old)
    assert ended["replaced_by"] == new and ended["until"][:10] == day(-20)[:10]
    assert client.get("/api/categories").json()["by_age"][0] == "fact"


def test_facts_can_be_listed_as_of_a_day(client):
    old = store.store("Lives in Oslo")["id"]
    recorded(old, 100)
    store.store("Lives in Bergen", supersedes=[old], valid_from=day(-20))
    for when, home in ((day(-50), "Oslo"), (day(-1), "Bergen")):
        found = client.get("/api/memories", params={"as_of": when, "state": "all"}).json()
        assert [m["fact"] for m in found["memories"]] == [f"Lives in {home}"]
        assert found["total"] == 1


def test_the_page_hears_of_changes(client):
    seen = [client.get("/api/pulse").json()["pulse"]]
    made = store.store("Something new")["id"]
    steps = (
        lambda: store.update(made, importance=9),
        lambda: episodic.log_episode("s", "user", "hello"),
        lambda: store.archive(made),
        lambda: store.forget(made),
    )
    for step in (lambda: None, *steps):
        step()
        seen.append(client.get("/api/pulse").json()["pulse"])
    assert len(set(seen)) == len(seen)
    store.recall("anything")
    assert client.get("/api/pulse").json()["pulse"] == seen[-1]


def test_what_happened_lately(client, note):
    old = store.store("The server runs Debian")["id"]
    store.update(old, fact="The server runs Debian 12")
    store.store("The server runs Arch", supersedes=[old])
    episodic.log_episode("chat", "user", "hello")
    episodic.log_episode("chat", "assistant", "hi")
    note("a.md", "# A\n\ntext")
    client.post("/api/index-notes")
    events = client.get("/api/activity").json()["events"]
    kinds = {e["kind"]: e for e in events}
    assert {"learned", "update", "talked", "indexed"} <= set(kinds)
    assert kinds["update"]["before"] == "The server runs Debian"
    assert kinds["talked"]["count"] == 2
    assert (
        next(e for e in events if e["text"] == "The server runs Arch")["before"]
        == "The server runs Debian 12"
    )
    first = client.get("/api/activity", params={"limit": 1}).json()["events"]
    rest = client.get("/api/activity", params={"before": first[0]["at"]}).json()["events"]
    assert first[0] not in rest and len(rest) == len(events) - 1


def test_what_lies_ahead(client):
    store.store("The permit is valid", expiry=day(10)[:10])
    store.store("Starts a new job", valid_from=day(20))
    store.store("The lease runs out", expiry=day(400)[:10])
    ahead = client.get("/api/ahead").json()["memories"]
    assert [m["fact"] for m in ahead] == ["The permit is valid", "Starts a new job"]


# ─── deciding about facts ──────────────────────────────────────────────


def test_archiving_and_replacing(client):
    a, b, c = (store.store(f)["id"] for f in ("Uses vim daily", "Uses vim every day", "Uses helix"))
    assert client.post(f"/api/memories/{a}/archive", json={"same_as": b}).json()["status"] == "archived"
    assert client.post(f"/api/memories/{b}/replaced-by", json={"id": c}).json()["superseded_by"] == c
    assert client.post(f"/api/memories/{b}/replaced-by", json={"id": c}).status_code == 400
    assert client.post(f"/api/memories/{c}/archive").json()["status"] == "archived"
    assert client.post("/api/memories/unknown/archive").status_code == 404
    assert client.post(f"/api/memories/{c}/archive", json={"same_as": c}).status_code == 400


def test_a_pair_that_was_judged_is_not_shown_again(client):
    a = store.store("The staging server listens on port 8080")["id"]
    b = store.store("The staging server listens on port 9090")["id"]
    assert len(client.get("/api/duplicates").json()["pairs"]) == 1
    assert client.post("/api/duplicates/keep-both", json={"ids": [b, a]}).status_code == 200
    assert client.get("/api/duplicates").json()["pairs"] == []
    assert pruning.possible_duplicates() == []


def test_tags_are_counted(client):
    store.store("One", tags=["work", "rust"])
    store.archive(store.store("Two", tags=["gone"])["id"])
    store.store("Three", tags=["work"])
    assert client.get("/api/tags").json()["tags"] == {"work": 2, "rust": 1}


# ─── reading ───────────────────────────────────────────────────────────


def test_a_document_is_shown_whole(client, note, env, monkeypatch):
    monkeypatch.setattr(env, "chunk_size", 60)
    monkeypatch.setattr(env, "chunk_overlap", 20)
    words = " ".join(f"word{n}" for n in range(400))
    path = note("long.md", f"# Long\n\n{words}\n\n## End\n\nThe last line")
    client.post("/api/index-notes")
    shown = client.get("/api/document/text", params={"source": str(path)}).json()
    assert len(shown["passages"]) > 3
    whole = " ".join(p["content"] for p in shown["passages"])
    assert re.findall(r"word\d+", whole) == words.split()  # nothing lost, nothing twice
    assert client.get("/api/document/text", params={"source": "/nope"}).status_code == 404


def test_seeing_what_an_agent_gets_is_not_using_it(client):
    kept = store.store("Releases go out on Tuesdays")["id"]
    shown = client.get("/api/context", params={"query": "releases"}).json()
    assert "Tuesdays" in shown["context"]
    assert store.get_by_id(kept)["access_count"] == 0
    assert shown["context"] == context.build("releases", 1500)["context"]
    assert store.get_by_id(kept)["access_count"] == 1


def test_conversations_tell_what_they_are_about(client):
    for n in range(3):
        episodic.log_episode(f"s{n}", "user", f"I use editor number {n}")
        episodic.log_episode(f"s{n}", "assistant", "Noted")
    listed = client.get("/api/sessions", params={"limit": 2}).json()["sessions"]
    more = client.get("/api/sessions", params={"limit": 2, "offset": 2}).json()["sessions"]
    assert [s["session_id"] for s in listed + more] == ["s2", "s1", "s0"]
    assert (listed[0]["opening"], listed[0]["unread"]) == ("I use editor number 2", 2)
    turns = client.get("/api/episodes", params={"session_id": "s1", "oldest_first": True}).json()["episodes"]
    assert [t["role"] for t in turns] == ["user", "assistant"]
    asked = {"session_id": "s1"}
    assert client.get("/api/session-facts", params=asked).json()["unread"] == 2
    client.post("/api/consolidate")
    after = client.get("/api/session-facts", params=asked).json()
    facts = after["memories"]
    assert after["unread"] == 0
    assert len(facts) == 1 and "number 1" in facts[0]["fact"]


def test_empty_stores_have_a_river():
    assert timeline.river()["total"] == 0 and timeline.activity() == [] and timeline.pulse()
