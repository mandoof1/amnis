"""Derived views: wiki pages, context blocks, and the graph."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from test_conversations import model  # noqa: F401 - fixture

from amnis import context, embedding, graph
from amnis.database import WikiPage, session_scope
from amnis.memory import episodic, store
from amnis.rag.engine import get_engine
from amnis.text import estimate_tokens
from amnis.wiki.compiler import get_compiler


def by_title():
    return {p["title"]: p for p in get_compiler().pages()}


# ─── wiki ──────────────────────────────────────────────────────────────


def test_compile_builds_pages_from_notes_and_memories(note, env):
    note("beekeeping.md", "# Hives\n\nBeekeeping needs a smoker.")
    get_engine().index_notes()
    store.store("User started beekeeping in spring", tags=["beekeeping"])
    report = get_compiler().compile()
    assert report["changed"] == 1
    page = get_compiler().get_page("beekeeping")
    assert "User started beekeeping" in page["content"] and "needs a smoker" in page["content"]
    assert (env.wiki_dir / "beekeeping.md").read_text().startswith(page["content"].rstrip())
    assert "[[Beekeeping]]" in (env.wiki_dir / "index.md").read_text()


def test_only_changed_material_makes_a_new_version(note):
    note("rust.md", "Rust has ownership")
    get_engine().index_notes()
    compiler = get_compiler()
    compiler.compile()
    assert compiler.compile()["changed"] == 0
    assert compiler.compile(["rust"], force=True)["pages"][0]["version"] == 2
    store.store("User is learning rust")
    assert compiler.compile()["changed"] == 1
    assert by_title()["Rust"]["version"] == 3


def test_memories_do_not_become_topics_one_by_one():
    """0.2 compiled a page for every single memory mirror."""
    for n in range(4):
        store.store(f"Note about sailing number {n}", tags=["sailing"])
    store.store("Something else entirely", tags=["rare"])
    assert get_compiler().discover_topics() == ["sailing"]


def test_similar_titles_stay_separate_pages(env):
    for name in ("C", "C++", "C#", "NASA"):
        store.store(f"User writes {name} code")
    compiler = get_compiler()
    pages = compiler.compile(["C", "C++", "C#", "NASA"])["pages"]
    assert len({p["file"] for p in pages}) == 4
    assert {p["title"] for p in pages} == {"C", "C++", "C#", "NASA"}
    compiler.compile(["c"], force=True)
    assert len(by_title()) == 4


def test_hand_written_files_are_never_overwritten(env):
    env.wiki_dir.mkdir(parents=True)
    mine = env.wiki_dir / "tea.md"
    mine.write_text("my own page about tea")
    store.store("User drinks tea")
    page = get_compiler().compile(["tea"])["pages"][0]
    assert Path(page["file"]).name != "tea.md"
    assert get_compiler().delete_page(page["id"])
    assert mine.read_text() == "my own page about tea"


def test_unknown_topics_make_no_page():
    report = get_compiler().compile(["quantum basket weaving"])
    assert (report["skipped"], by_title()) == (1, {})
    with pytest.raises(ValueError):
        get_compiler().compile(["  "])


def test_index_wiki_skips_generated_pages(env):
    store.store("User drinks tea")
    get_compiler().compile(["tea"])
    (env.wiki_dir / "manual.md").write_text("hand-written")
    get_engine().index_wiki()
    assert [s["title"] for s in get_engine().sources()] == ["manual"]


def test_query_and_lint(note):
    path = note("rust.md", "Rust has ownership and borrowing")
    get_engine().index_notes()
    get_compiler().compile()
    assert get_compiler().query("what about borrowing")["pages"][0]["title"] == "Rust"
    assert get_compiler().lint()["issues"] == []
    path.unlink()
    get_engine().delete_source(str(path))
    assert [i["issue"] for i in get_compiler().lint()["issues"]] == ["missing_sources"]


def test_model_pages_cite_numbered_sources(model):  # noqa: F811
    store.store("User drinks tea")
    model.answers.append("Tea is what the user drinks [1].")
    get_compiler().compile(["tea"])
    content = get_compiler().get_page("tea")["content"]
    assert "drinks [1]." in content and "1. Memory: User drinks tea" in content
    model.answers.append(503)
    page = get_compiler().compile(["tea"], force=True)["pages"][0]
    assert "wrote a digest" in page["warning"]


# ─── context ───────────────────────────────────────────────────────────


def test_context_combines_layers_and_names_its_sources(note):
    fact = store.store("User prefers the sourdough recipe with rye")
    note("bread.md", "# Bread\n\nThe sourdough recipe needs 80% water")
    get_engine().index_notes()
    episodic.log_episode("s", "user", "the sourdough recipe turned out great")
    built = context.build("sourdough recipe")
    for heading in ("## Known facts", "## From documents", "## Earlier conversations"):
        assert heading in built["context"]
    assert {"memory": fact["id"]} in built["sources"]
    assert store.get_by_id(fact["id"])["access_count"] == 1


def test_an_unrelated_query_yields_nothing():
    store.store("User prefers sourdough")
    assert context.build("helicopter maintenance") == {
        "context": "",
        "tokens": 0,
        "sources": [],
        "omitted": 0,
    }


@pytest.mark.parametrize("budget", [100, 300, 1000])
def test_the_budget_is_respected(budget):
    for n in range(40):
        store.store(f"Garden fact {n}: the garden has plot number {n} with vegetables growing in it")
    built = context.build("garden plot vegetables", max_tokens=budget)
    assert built["sources"] and built["omitted"] > 0
    assert estimate_tokens(built["context"]) <= budget


def test_profile_without_a_query():
    store.store("Trivia", importance=2)
    store.store("User prefers tea", category="preference")
    built = context.build()
    assert "## About the user" in built["context"] and "prefers tea" in built["context"]
    with pytest.raises(ValueError):
        context.build("x", include=["everything"])


# ─── graph ─────────────────────────────────────────────────────────────


def test_edges_state_real_relations(note):
    note("a.md", "links to [[b]]")
    note("b.md", "plain")
    get_engine().index_notes()
    store.store("Copper wire", tags=["metal"])
    store.store("Iron nail", tags=["Metal"])
    data = graph.build()
    ids = {n["id"] for n in data["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in data["edges"])
    assert sorted(e["kind"] for e in data["edges"]) == ["link", "tag"]


def test_graphml_is_well_formed():
    store.store('Tricky <&> "fact" \x07 with control characters', tags=["a"])
    store.store("Another", tags=["a"])
    root = ET.fromstring(graph.to_graphml(graph.build()))
    names = {"g": "http://graphml.graphdrawing.org/xmlns"}
    assert len(root.findall(".//g:node", names)) == 2
    assert len(root.findall(".//g:edge", names)) == 1


def test_a_page_goes_when_nothing_supports_it_any_more(env):
    saved = store.store("User drinks tea")
    get_compiler().compile(["tea"])
    store.update(saved["id"], fact="User drinks coffee")
    assert get_compiler().compile(["tea"], force=True)["removed"] == 1
    assert by_title() == {} and not (env.wiki_dir / "tea.md").exists()


def test_pages_survive_while_search_is_impaired(monkeypatch):
    saved = store.store("User keeps a feline")
    assert get_compiler().compile(["cat"])["changed"] == 1
    assert saved["id"]
    monkeypatch.setattr(embedding, "embed_query", _unavailable)
    monkeypatch.setattr(embedding, "last_error", lambda: "down")
    assert get_compiler().compile(["cat"])["pages"][0]["status"] == "empty"
    assert set(by_title()) == {"Cat"}


def _unavailable(text):
    raise embedding.EmbeddingError("down")


def test_forgetting_reaches_compiled_pages(env):
    secret = store.store("User drinks tea with Alice on Fridays")
    store.store("User drinks tea at breakfast")
    alone = store.store("User met Zebedee")
    get_compiler().compile(["tea", "zebedee"])
    report = store.forget(secret["id"])
    assert report["wiki_pages"] == [{"title": "Tea", "status": "rebuilt"}]
    assert store.forget(alone["id"])["wiki_pages"] == [{"title": "Zebedee", "status": "removed"}]
    assert "breakfast" in get_compiler().get_page("tea")["content"]
    written = "".join(p.read_text() for p in env.wiki_dir.rglob("*.md"))
    assert "breakfast" in written and "Alice" not in written and "Zebedee" not in written


def test_forgetting_reaches_pages_from_before_facts_were_recorded(env):
    saved = store.store("User drinks tea with Alice on Fridays")
    get_compiler().compile(["tea"])
    with session_scope() as session:
        session.query(WikiPage).update({WikiPage.memory_ids: None})
    assert store.forget(saved["id"])["wiki_pages"][0]["status"] == "removed"


def test_a_personal_index_and_edited_pages_are_kept(env):
    """What a person wrote is theirs, whatever the file is called."""
    env.wiki_dir.mkdir(parents=True)
    index = env.wiki_dir / "index.md"
    index.write_text("# My index\n\nby hand")
    store.store("User started beekeeping", tags=["beekeeping"])
    compiler = get_compiler()
    compiler.compile(["beekeeping"])
    page = env.wiki_dir / "beekeeping.md"
    page.write_text(page.read_text() + "\nMy own remark\n")
    store.store("User bought a second beehive", tags=["beekeeping"])
    result = compiler.compile(["beekeeping"])["pages"][0]
    assert "edited by hand" in result["warning"]
    assert "My own remark" in page.read_text() and "second beehive" not in page.read_text()
    assert "second beehive" in Path(result["file"]).read_text() and Path(result["file"]) != page
    assert index.read_text() == "# My index\n\nby hand"
    assert "[[Beekeeping]]" in (env.wiki_dir / "amnis-index.md").read_text()
    compiler.delete_page("beekeeping")
    assert page.exists() and not Path(result["file"]).exists()


def test_pages_follow_facts_that_are_replaced(env):
    """A page whose topic no longer turns up used to show old facts for ever."""
    old = store.store("User commutes by tram", tags=["commute"])
    compiler = get_compiler()
    compiler.compile(["commute"])
    assert compiler.lint()["issues"] == []
    store.store("User commutes by bicycle", supersedes=[old["id"]])
    assert [i["issue"] for i in compiler.lint()["issues"]] == ["outdated"]
    compiler.compile()
    pages = [compiler.get_page(p["id"])["content"] for p in compiler.pages()]
    assert not any("tram" in content for content in pages)
    assert compiler.lint()["issues"] == []


def test_every_topic_gets_its_turn(env, monkeypatch):
    monkeypatch.setattr(env, "wiki_max_pages", 4)
    monkeypatch.setattr(env, "wiki_min_tag_memories", 1)
    for n in range(10):
        store.store(f"Fact number{n} about subject{n}", tags=[f"subject{n}"])
    compiler, waiting = get_compiler(), []
    for _ in range(5):
        waiting.append(compiler.compile()["waiting"])
    assert waiting[0] == 6
    assert {f"Subject{n}" for n in range(10)} <= set(by_title())


def test_weak_matches_are_told_apart():
    store.store("User plays the cello")
    assert store.recall("cello")[0]["relevant"]
    assert not any(m["relevant"] for m in store.recall("tungsten boiling point"))


def test_context_leaves_out_unrelated_conversations_and_dates_the_future():
    episodic.log_episode("s", "user", "alpha beta gamma")
    old = store.store("User works at Acme")
    store.store("User works at Globex", supersedes=[old["id"]], valid_from="2999-03-01")
    text = context.build("User works at")["context"]
    assert "not yet: from 2999-03-01" in text and "until 2999-03-01" in text
    assert "alpha beta" not in text


@pytest.mark.parametrize(
    ("topic", "title"), [("what's next", "What's Next"), ("home lab", "Home Lab"), ("iOS tips", "iOS tips")]
)
def test_titles(topic, title):
    from amnis.wiki.compiler import _titled

    assert _titled(topic) == title


def test_a_page_lists_the_important_facts_with_its_tag(env):
    for n in range(45):
        store.store(f"Router setting {n} is on", tags=["home-lab"], importance=3)
    key = store.store("Never reboot the firewall at noon", tags=["Home Lab"], importance=10)
    get_compiler().compile()
    page = next(p for p in get_compiler().pages() if p["title"].casefold() == "home lab")
    content = get_compiler().get_page(page["id"])["content"]
    assert key["fact"] in content and "6 less important facts have this tag too" in content


def test_a_bare_topic_gets_the_nearest_facts_marked_as_a_guess(monkeypatch):
    spec = embedding.ModelSpec(
        "", "", "", "mean", 512, floor=0.72, margin=0.2, similar=0.9, related=0.9, duplicate=0.95
    )
    store.store("cello lessons")
    monkeypatch.setattr(embedding, "spec", lambda: spec)
    monkeypatch.setattr("amnis.retrieval._keyword", lambda *args: {})
    built = context.build("cello")
    assert built["context"].startswith("## Possibly related") and len(built["sources"]) == 1
    assert context.build("which cello lessons does somebody attend nowadays")["context"] == ""


@pytest.mark.parametrize("name", ["Bees.md", "index.md"])
def test_what_someone_adds_to_a_compiled_page_is_kept(env, note, name):
    path = note("bees.md", "# Bees\n\nA hive needs a smoker")
    get_engine().index_notes()
    compiler = get_compiler()
    compiler.compile()
    written = next(p for p in Path(env.wiki_dir).glob("*.md") if p.name.lower() == name.lower())
    written.write_text(written.read_text() + "\nMy own remark\n")
    path.write_text("# Bees\n\nA hive needs a smoker and a veil")
    get_engine().index_notes()
    compiler.compile(force=True)
    assert "My own remark" in written.read_text()
    for page in compiler.pages():
        compiler.delete_page(page["id"])
    assert "My own remark" in written.read_text()


def test_an_index_from_before_0_3_is_taken_over(env):
    Path(env.wiki_dir).mkdir(parents=True, exist_ok=True)
    index = Path(env.wiki_dir) / "index.md"
    index.write_text("# Amnis Wiki Index\n\n- old\n")
    get_compiler().compile()
    assert "old" not in index.read_text()
