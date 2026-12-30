"""The MCP tools, the dashboard API, and who is allowed to call them."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from pydantic import SecretStr

from amnis import embedding
from amnis.memory import episodic, store
from amnis.rag.engine import get_engine
from amnis.server import mcp as mcp_server
from amnis.server import security, web

# ─── MCP ───────────────────────────────────────────────────────────────


def call(name: str, **arguments):
    """Call a tool through the SDK, as a client would, on mcp 1.x and 2.x."""
    result = asyncio.run(mcp_server.create_server("full").call_tool(name, arguments))
    blocks = result[0] if isinstance(result, tuple) else getattr(result, "content", result)
    return json.loads(blocks[0].text)


def tool_list(kind: str):
    return asyncio.run(mcp_server.create_server(kind).list_tools())


def test_tool_sets():
    full = {t.name for t in tool_list("full")}
    core = {t.name for t in tool_list("core")}
    assert core < full
    assert {"amnis_context", "amnis_remember", "amnis_recall", "amnis_forget", "amnis_search"} <= core
    assert len(core) <= 10


def test_every_tool_is_described_and_annotated():
    for tool in tool_list("full"):
        dumped = tool.model_dump(by_alias=True)
        assert tool.description and dumped["annotations"]["readOnlyHint"] is not None, tool.name
        json.dumps(dumped["inputSchema"])
        assert dumped["annotations"].get("destructiveHint") in (
            (True,) if tool.name == "amnis_forget" else (False, None)
        )


def test_a_memory_through_its_whole_life():
    old = call("amnis_remember", fact="User lives in Berlin", tags=["home"])["memory"]
    new = call("amnis_remember", fact="User lives in Hamburg", supersedes=[old["id"]])
    assert new["superseded"] == [old["id"]]
    found = call("amnis_recall", query="where does the user live")
    assert [m["fact"] for m in found["memories"]] == ["User lives in Hamburg"]
    edited = call("amnis_update_memory", memory_id=new["memory"]["id"], importance=9, context="moved in May")
    assert (edited["memory"]["importance"], edited["memory"]["context"]) == (9, "moved in May")
    assert "context" not in call("amnis_update_memory", memory_id=new["memory"]["id"], context="")["memory"]
    assert call("amnis_memory_history", memory_id=new["memory"]["id"])["replaced"][0]["id"] == old["id"]
    assert call("amnis_restore_memory", memory_id=old["id"])["memory"]["fact"] == "User lives in Berlin"
    assert "Hamburg" in call("amnis_context", query="user lives")["context"]
    call("amnis_forget", memory_id=new["memory"]["id"])
    assert store.count() == 1


def test_results_do_not_carry_bookkeeping():
    call("amnis_remember", fact="User lives in Berlin")
    assert set(call("amnis_recall", query="berlin")["memories"][0]) == {
        "id", "fact", "category", "importance", "recorded", "score",
    }  # fmt: skip


@pytest.mark.parametrize(
    "tool", ["amnis_forget", "amnis_update_memory", "amnis_memory_history", "amnis_restore_memory"]
)
def test_unknown_ids_are_errors(tool):
    with pytest.raises(Exception, match="No memory with id"):
        call(tool, memory_id="missing-id")


def test_document_wiki_and_episode_tools(note):
    path = note("bees.md", "# Bees\n\nA hive needs a smoker")
    assert call("amnis_index_notes")["files_indexed"] == 1
    hit = call("amnis_search", query="smoker")["results"][0]
    assert hit["source"] == str(path)
    assert call("amnis_read_document", source=str(path), chunk=hit["chunk"])["chunks"]
    assert call("amnis_list_sources")["count"] == 1
    assert call("amnis_compile_wiki")["changed"] == 1
    assert call("amnis_wiki_query", question="hive smoker")["pages"][0]["title"] == "Bees"
    assert call("amnis_wiki_lint")["issues_found"] == 0
    call("amnis_episodic_log", session_id="s", role="user", content="I prefer green tea every morning")
    assert call("amnis_episodic_recall", query="tea")["episodes"][0]["role"] == "user"
    assert call("amnis_consolidate")["facts_created"] == 1
    assert call("amnis_prune_memory")["dry_run"] is True
    assert call("amnis_status")["status"] == "ok"


def test_stdio_carries_nothing_but_the_protocol(env):
    """One stray print on stdout breaks every client."""
    request = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    }  # fmt: skip
    done = subprocess.run(
        [sys.executable, "-m", "amnis"],
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "AMNIS_EMBEDDING_BACKEND": "none"},
    )
    lines = done.stdout.splitlines()
    assert lines, done.stderr
    reply = [json.loads(line) for line in lines][0]
    assert "long-term memory" in reply["result"]["instructions"]


# ─── dashboard API ─────────────────────────────────────────────────────


def test_memory_endpoints(client):
    made = client.post("/api/memories", json={"fact": "User sails", "category": "hobby", "tags": ["sea"]})
    assert made.status_code == 201
    url = f"/api/memories/{made.json()['id']}"
    assert client.patch(url, json={"context": "since 2019"}).json()["context"] == "since 2019"
    assert client.patch(url, json={"context": None}).json()["context"] is None
    assert client.patch(url, json={}).status_code == 400
    assert client.patch(url, json={"category": None}).status_code == 400
    listing = client.get("/api/memories", params={"query": "sails"}).json()
    assert (listing["count"], listing["total"]) == (1, 1)
    assert client.get(url).json()["access_count"] == 0  # looking is not using
    revision = client.get(f"{url}/history").json()["revisions"][0]["revision"]
    assert client.post(f"{url}/restore", json={"revision": revision}).status_code == 200
    assert client.get("/api/categories").json()["used"] == {"hobby": 1}
    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == client.delete(url).status_code == 404


def test_listing_pages_and_states(client):
    ids = [store.store(f"Fact {n}")["id"] for n in range(5)]
    store.store("Replacement", supersedes=[ids[0]])
    page = client.get("/api/memories", params={"limit": 2, "offset": 2}).json()
    assert (page["count"], page["total"]) == (2, 5)
    old = client.get("/api/memories", params={"state": "superseded"}).json()
    assert [m["id"] for m in old["memories"]] == [ids[0]]


def test_reading_endpoints(client, note):
    note("bees.md", "# Bees\n\nA hive needs a smoker")
    assert client.post("/api/index-notes").json()["files_indexed"] == 1
    source = client.get("/api/search", params={"query": "smoker"}).json()["results"][0]["source"]
    assert client.get("/api/document", params={"source": source}).json()["total_chunks"] == 1
    assert client.get("/api/document", params={"source": "/nope"}).status_code == 404
    page = client.post("/api/compile-wiki").json()["pages"][0]
    assert client.get(f"/api/wiki/{page['id']}").json()["title"] == "Bees"
    assert client.delete(f"/api/wiki/{page['id']}").status_code == 200
    entry = episodic.log_episode("s", "user", "long " * 500)
    assert len(client.get("/api/episodes").json()["episodes"][0]["content"]) < 400
    assert len(client.get(f"/api/episodes/{entry['id']}").json()["content"]) > 2000
    assert client.get("/api/sessions").json()["sessions"][0]["session_id"] == "s"
    assert client.get("/api/graph").json()["counts"]["documents"] == 1
    assert client.get("/api/graph.graphml").text.startswith("<?xml")
    for path in ("/api/consolidate", "/api/prune", "/api/doctor", "/api/index-wiki"):
        assert client.post(path).status_code == 200, path
    assert client.get("/api/status").json()["status"] == "ok"


def test_timeline_reports_real_counts(client):
    store.store("One")
    store.store("Two")
    line = client.get("/api/timeline", params={"days": 7}).json()
    assert len(line["days"]) == 7
    assert line["series"]["memories"] == [0] * 6 + [2]


def test_indexing_is_confined(client, env, tmp_path, monkeypatch):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    sneaky = env.notes_dir / "link.md"
    sneaky.parent.mkdir(parents=True, exist_ok=True)
    sneaky.symlink_to(outside)
    for path in (outside, sneaky, env.notes_dir / ".." / ".." / "secret.txt"):
        assert client.post("/api/index-file", json={"path": str(path)}).status_code == 403
    monkeypatch.setattr(env, "allow_index_outside_notes", True)
    assert client.post("/api/index-file", json={"path": str(outside)}).status_code == 200


def test_mcp_over_http_indexes_only_the_notes(env, tmp_path, monkeypatch):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    monkeypatch.setattr(mcp_server, "_over_http", True)
    with pytest.raises(Exception, match="outside the notes"):
        call("amnis_index_file", file_path=str(outside))
    monkeypatch.setattr(mcp_server, "_over_http", False)
    assert call("amnis_index_file", file_path=str(outside))["indexed"] == 1


def test_a_taken_port_is_reported_before_anything_starts():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        said = []
        with pytest.raises(OSError, match="cannot listen on 127.0.0.1 port"):
            security.serve(web.app, "127.0.0.1", taken.getsockname()[1], said.append)
        assert said == []


def test_the_source_list_says_how_many_there_are(note):
    for n in range(5):
        note(f"{n}.md", f"note {n}")
    call("amnis_index_notes")
    first = call("amnis_list_sources", limit=3)
    assert (first["count"], first["total"]) == (3, 5)
    rest = call("amnis_list_sources", limit=3, offset=3)
    assert len({s["path"] for s in first["sources"] + rest["sources"]}) == 5


# ─── security ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("origin", ["https://evil.example", "http://127.0.0.1:9999", "null"])
def test_other_websites_cannot_act_on_localhost(client, origin):
    for method, path in (("POST", "/api/consolidate"), ("GET", "/api/memories")):
        assert client.request(method, path, headers={"Origin": origin}).status_code == 403
    assert client.post("/api/consolidate", headers={"Origin": "http://127.0.0.1:8799"}).status_code == 200


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("evil.example", 421),
        ("127.0.0.1.evil.example:8799", 421),
        ("", 421),
        ("localhost:8799", 200),
        ("[::1]:8799", 200),
        ("192.168.1.5:8799", 200),
        ("amnis.home:8799", 200),
    ],
)
def test_dns_rebinding_is_refused(client, env, monkeypatch, host, expected):
    monkeypatch.setattr(env, "allowed_hosts", ["amnis.home"])
    assert client.get("/api/memories", headers={"Host": host}).status_code == expected


@pytest.mark.parametrize("listed", ["amnis.home:8443", "https://amnis.home/", " Amnis.Home "])
def test_hosts_may_be_listed_with_port_or_scheme(client, env, monkeypatch, listed):
    monkeypatch.setattr(env, "allowed_hosts", [listed])
    assert client.get("/api/memories", headers={"Host": "amnis.home"}).status_code == 200


def test_a_proxy_may_rewrite_the_host(client, env, monkeypatch):
    headers = {"Host": "127.0.0.1:8799", "Origin": "https://amnis.home"}
    assert client.post("/api/consolidate", headers=headers).status_code == 403
    monkeypatch.setattr(env, "allowed_hosts", ["amnis.home"])
    assert client.post("/api/consolidate", headers=headers).status_code == 200
    headers["Origin"] = "https://elsewhere.example"
    assert client.post("/api/consolidate", headers=headers).status_code == 403


def test_a_token_guards_reads_and_writes(client, env, monkeypatch):
    monkeypatch.setattr(env, "api_token", SecretStr("s3cret"))
    assert client.get("/").status_code == client.get("/health").status_code == 200
    for headers in ({}, {"X-Amnis-Token": "wrong"}, {"X-Amnis-Token": "sécret".encode()}):
        assert client.get("/api/memories", headers=headers).status_code == 401
        assert client.post("/api/consolidate", headers=headers).status_code == 401
    assert client.get("/api/memories", headers={"X-Amnis-Token": "s3cret"}).status_code == 200
    assert client.get("/api/memories", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_exposing_the_server_needs_a_token(env, monkeypatch):
    for host in ("127.0.0.1", "localhost", "::1"):
        security.check_bind(host)
    for host in ("0.0.0.0", "192.168.1.5", "::", "myhost"):
        with pytest.raises(ValueError, match="AMNIS_API_TOKEN"):
            security.check_bind(host)
        security.check_bind(host, insecure=True)
    monkeypatch.setattr(env, "api_token", SecretStr("x"))
    security.check_bind("0.0.0.0")


def test_the_http_mcp_transport_is_guarded(env, monkeypatch):
    from starlette.testclient import TestClient

    monkeypatch.setattr(mcp_server, "server", mcp_server.create_server("core"))
    monkeypatch.setattr(env, "api_token", SecretStr("s3cret"))
    body = {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
    }  # fmt: skip
    accept = {"Accept": "application/json, text/event-stream"}
    with TestClient(mcp_server.http_app(), base_url="http://127.0.0.1:8798") as http:
        assert http.post("/mcp", json=body, headers=accept).status_code == 401
        allowed = {**accept, "Authorization": "Bearer s3cret"}
        assert (
            http.post("/mcp", json=body, headers={**allowed, "Origin": "https://evil.example"}).status_code
            == 403
        )
        reply = http.post("/mcp", json=body, headers=allowed)
        assert reply.status_code == 200 and "serverInfo" in reply.text


# ─── the page ──────────────────────────────────────────────────────────

UI = (Path(web.__file__).parent / "ui.html").read_text(encoding="utf-8")


def test_the_page_is_locked_down(client):
    response = client.get("/")
    policy = response.headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "'sha256-" in policy
    assert "unsafe-inline" not in policy.split("script-src")[1].split(";")[0]


def test_the_page_loads_nothing_external_and_builds_no_html_from_strings():
    assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", UI)
    assert not re.search(r"\.innerHTML|insertAdjacentHTML|document\.write|\son\w+=\"", UI)


def test_the_page_only_calls_endpoints_that_exist():
    routes = [re.sub(r"\{[^}]+\}", "x", r.path) for r in web.app.routes if hasattr(r, "path")]
    called = {m.split("?")[0] for m in re.findall(r"""['"`](/api/[\w/.-]*)""", UI)}
    assert called
    for path in called:
        assert any(route == path.rstrip("/") or route.startswith(path) for route in routes), path


def test_get_engine_is_shared():
    assert get_engine() is get_engine()


def test_recall_tools_pass_on_dates_and_weak_matches():
    old = store.store("User lives in Bremen", valid_from="2020-01-01")
    store.store("User lives in Leipzig", supersedes=[old["id"]], valid_from="2024-01-01")
    then = call("amnis_recall", query="lives", as_of="2022-06-01")["memories"]
    assert [m["fact"] for m in then] == ["User lives in Bremen"]
    assert "weak_match" not in call("amnis_recall", query="lives in Leipzig")["memories"][0]
    assert call("amnis_recall", query="tungsten boiling point")["memories"][0]["weak_match"]


def test_episode_tools_filter_by_date_and_show_whole_turns():
    long = "gamma " + "x" * 3000
    turn = episodic.log_episode("s", "user", long, timestamp="2026-03-01")
    episodic.log_episode("s", "user", "alpha", timestamp="2026-01-01")
    found = call("amnis_episodic_recall", since="2026-02-01")["episodes"]
    assert [e["id"] for e in found] == [turn["id"]] and found[0]["truncated"]
    assert [e["content"] for e in call("amnis_episodic_recall", until="2026-02-01")["episodes"]] == ["alpha"]
    assert call("amnis_episodic_recall", turn_id=turn["id"])["episodes"][0]["content"] == long
    assert call("amnis_episodic_recall", query="zirconium melting")["episodes"][0]["weak_match"]
    assert call("amnis_forget", memory_id=turn["id"])["kind"] == "conversation turn"


@pytest.mark.parametrize("error", [RuntimeError("out of luck"), OSError(28, "No space left on device")])
def test_agents_learn_why_a_call_failed(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(store, "recall", fail)
    with pytest.raises(Exception, match=re.escape(str(error))):
        call("amnis_recall", query="x")


def test_a_slow_call_does_not_hold_up_the_others(monkeypatch):
    """mcp 1.x runs plain functions on the event loop itself."""
    other_done = threading.Event()
    monkeypatch.setattr(store, "recall", lambda *a, **k: [] if other_done.wait(10) else 1 / 0)

    async def both():
        server = mcp_server.create_server("full")

        async def quick():
            await server.call_tool("amnis_wiki_lint", {})
            other_done.set()

        await asyncio.gather(server.call_tool("amnis_recall", {"query": "x"}), quick())

    asyncio.run(both())


def test_an_episode_can_be_erased_from_the_dashboard(client):
    turn = episodic.log_episode("s", "user", "something private")
    assert client.delete(f"/api/episodes/{turn['id']}").json()["deleted"]
    assert client.delete(f"/api/episodes/{turn['id']}").status_code == 404
    assert client.get("/api/episodes").json()["count"] == 0


def test_the_memory_list_pages(client):
    for n in range(5):
        store.store(f"Fact number {n}")
    pages = [client.get(f"/api/memories?limit=2&offset={o}").json()["memories"] for o in (0, 2, 4)]
    assert [len(p) for p in pages] == [2, 2, 1]
    assert len({m["id"] for page in pages for m in page}) == 5


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_script_of_the_page_parses(client, tmp_path):
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", client.get("/").text, re.S)
    assert scripts
    for script in scripts:
        file = tmp_path / "page.js"
        file.write_text(script)
        checked = subprocess.run(["node", "--check", file], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr


def test_impossible_ports_are_refused():
    with pytest.raises(ValueError, match="74456"):
        security.serve(None, "127.0.0.1", 74456)


def test_agents_hear_about_dates_warnings_and_limits(monkeypatch):
    old = call("amnis_remember", fact="User works at Acme")["memory"]["id"]
    reply = call("amnis_remember", fact="User works at Globex", supersedes=[old], valid_from="2999-03-01")
    assert reply["superseded_later"] == [old] and "similar" not in reply
    assert reply["memory"]["not_yet_true"]
    assert "expired" in call("amnis_remember", fact="The sale is on", expiry="2020-01-01")["warning"]
    assert "notice" not in call("amnis_recall", query="works")
    embedding.report_failure("the key has expired")
    for tool, args in {
        "amnis_recall": {"query": "works"},
        "amnis_context": {"query": "works"},
        "amnis_search": {"query": "works", "mode": "semantic"},
        "amnis_episodic_recall": {"query": "works"},
        "amnis_wiki_query": {"question": "works"},
        "amnis_remember": {"fact": "User likes tea"},
    }.items():
        assert "the key has expired" in call(tool, **args)["notice"], tool


def test_an_agent_can_change_when_a_fact_expires():
    saved = call("amnis_remember", fact="User has a parking permit")["memory"]["id"]
    changed = call("amnis_update_memory", memory_id=saved, expiry="2999-05-10")["memory"]
    assert changed["expiry"].startswith("2999-05-10")
    assert "expiry" not in call("amnis_update_memory", memory_id=saved, expiry="")["memory"]


def test_wiki_pages_are_found_by_title(client):
    store.store("The pipeline is green", tags=["CI/CD"])
    client.post("/api/compile-wiki", json={"topics": ["CI/CD"]})
    assert client.get("/api/wiki/ci%2Fcd").json()["title"] == "CI/CD"
