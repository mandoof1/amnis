"""Chunking, indexing, and searching files."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from amnis import vectors
from amnis.memory import store
from amnis.rag.chunking import chunk_text
from amnis.rag.engine import RagError, get_engine
from amnis.text import estimate_tokens, match_query, snippet
from amnis.wiki.compiler import get_compiler

# ─── chunking ──────────────────────────────────────────────────────────


def test_chunks_carry_their_heading_path():
    chunks = chunk_text("intro\n\n# A\n\na\n\n## B\n\nb\n\n# C\n\nc", 100, 10)
    assert [(c.heading, c.text.splitlines()[-1]) for c in chunks] == [
        ("", "intro"),
        ("A", "a"),
        ("A > B", "b"),
        ("C", "c"),
    ]


def test_comments_in_code_fences_are_not_headings():
    chunks = chunk_text("# Setup\n\n```bash\n# install\nmake\n\nmake test\n```\n\ndone", 200, 10)
    assert len(chunks) == 1
    assert "# install\nmake\n\nmake test" in chunks[0].text


def test_headings_without_text_only_survive_alone():
    assert [c.heading for c in chunk_text("# A\n\n## B\n\ntext", 100, 10)] == ["A > B"]
    assert [c.heading for c in chunk_text("# Only", 100, 10)] == ["Only"]


@pytest.mark.parametrize("size", [16, 64, 256])
@pytest.mark.parametrize(
    "text",
    [
        "word " * 3000,
        "\n".join(f"line {n} with some words" for n in range(500)),
        "x" * 20_000,
        "```\n" + "code();\n" * 800 + "```",
        "日本語のテキスト" * 500,
        "\n\n".join("Sentence one. Sentence two! Three?" for _ in range(200)),
    ],
)
def test_no_chunk_exceeds_the_limit_and_nothing_is_lost(text, size):
    chunks = chunk_text(text, size, size // 8)
    assert all(estimate_tokens(c.text) <= size * 1.3 for c in chunks)
    kept = "".join("".join(c.text for c in chunks).split())
    assert len(kept) >= len("".join(text.split()))


def test_empty_documents_have_no_chunks():
    assert chunk_text("", 100, 10) == chunk_text("\n \n", 100, 10) == []


# ─── indexing ──────────────────────────────────────────────────────────


def sources():
    return {s["title"] for s in get_engine().sources()}


def test_index_search_and_read(note):
    note("kitchen.md", "# Kitchen\n\n## Oven\n\nPreheat to 220 degrees.\n\n## Fridge\n\nKeep at 4 degrees.")
    report = get_engine().index_notes()
    assert (report["files_indexed"], report["errors"]) == (1, [])
    hit = get_engine().search("oven preheat", limit=1)[0]
    assert (hit["heading"], hit["match"]) == ("Kitchen > Oven", "both")
    around = get_engine().read(hit["source"], hit["chunk"], window=1)
    assert [c["heading"] for c in around["chunks"]] == ["Kitchen > Oven", "Kitchen > Fridge"]


def test_unchanged_files_are_skipped_and_edits_replace_only_what_changed(note, fake_embedder):
    note("a.md", "# One\n\nalpha\n\n# Two\n\nbeta")
    get_engine().index_notes()
    assert get_engine().index_notes()["files_indexed"] == 0
    fake_embedder.calls.clear()
    note("a.md", "# One\n\nalpha\n\n# Two\n\ngamma")
    get_engine().index_notes()
    assert sum(len(c) for c in fake_embedder.calls) == 1
    assert get_engine().search("beta", mode="keyword") == []
    assert get_engine().search("gamma", mode="keyword")


def test_a_file_that_becomes_empty_disappears_from_search(note):
    path = note("a.md", "walrus")
    get_engine().index_file(path)
    path.write_text("")
    get_engine().index_file(path)
    assert get_engine().search("walrus", mode="keyword") == []


def test_files_with_the_same_name_and_text_are_separate(note):
    """0.2 derived chunk ids from name and content, so the second file was lost."""
    for folder in ("x", "y"):
        note(f"{folder}/README.md", "identical words")
    get_engine().index_notes()
    assert len(get_engine().search("identical", limit=5)) == 2


def test_deleted_files_are_dropped(note, env):
    note("keep.md", "keep")
    gone = note("sub/gone.md", "gone")
    get_engine().index_notes()
    gone.unlink()
    assert get_engine().index_notes()["removed"] == 1
    assert sources() == {"keep"}
    (env.notes_dir / "keep.md").unlink()
    assert get_engine().index_notes()["removed"] == 1  # the last one goes like any other
    assert sources() == set()


def test_hidden_binary_oversized_and_foreign_files(note, env, monkeypatch):
    monkeypatch.setattr(env, "max_file_bytes", 1000)
    note(".obsidian/x.md", "hidden")
    note("node_modules/y.md", "vendored")
    note("photo.jpg", "not text")
    note("big.md", "x" * 2000)
    (env.notes_dir / "bin.txt").write_bytes(b"\x7fELF\x00\x00")
    (env.notes_dir / "utf16.txt").write_bytes("wide öl".encode("utf-16"))
    report = get_engine().index_notes()
    assert sources() == {"utf16"}
    assert len(report["errors"]) == 2
    assert get_engine().search("wide")


def test_extra_notes_directories(env, tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "v.md").write_text("vault note")
    monkeypatch.setattr(env, "extra_notes_dirs", [vault])
    get_engine().index_notes()
    assert sources() == {"v"}


def test_indexing_errors_are_explained(tmp_path):
    with pytest.raises(RagError, match="not found"):
        get_engine().index_file(tmp_path / "nope.md")
    with pytest.raises(RagError, match="regular file"):
        get_engine().index_file(tmp_path)
    with pytest.raises(RagError, match="origin"):
        get_engine().index_file(tmp_path, origin="evil")


def test_indexing_works_offline_and_catches_up(note, offline, monkeypatch):
    from conftest import FakeEmbedder

    from amnis import embedding

    note("a.md", "automobile repair")
    assert "keyword search only" in get_engine().index_notes()["warning"]
    assert get_engine().search("repair")
    monkeypatch.setattr(embedding, "_build", FakeEmbedder)
    embedding.reset()
    assert vectors.pending() == 1
    assert get_engine().search("vehicle")[0]["match"] == "semantic"


def test_search_filters(note):
    a = note("a/one.md", "shared words here")
    note("b/two.txt", "shared words here")
    get_engine().index_notes()
    search = get_engine().search
    assert len(search("shared")) == 2
    assert [r["source"] for r in search("shared", where={"path_prefix": str(a.parent)})] == [str(a)]
    assert [r["source"] for r in search("shared", where={"file_type": ".md"})] == [str(a)]
    assert search("shared", where={"origin": "wiki"}) == []
    with pytest.raises(RagError, match="Unknown filter"):
        search("shared", where={"$ne": 1})


def test_links_between_notes(note):
    a = note("a.md", "see [[B Note|the other]] and [[missing]]")
    b = note("deep/B Note.md", "back to [[a#section]]")
    get_engine().index_notes()
    assert set(get_engine().links()) == {(str(a), str(b)), (str(b), str(a))}


# ─── text helpers ──────────────────────────────────────────────────────


def test_match_query_quotes_everything_and_drops_stop_words():
    assert match_query("What is the NEAR(a* OR b)?") == '"near" OR "b"'
    assert match_query("the of and") == '"the" OR "of" OR "and"'
    assert match_query("?!") == ""


def test_snippet_centres_on_the_query():
    text = "filler " * 300 + "the needle sits here " + "filler " * 300
    cut = snippet(text, "needle", 200)
    assert "needle" in cut and len(cut) <= 203 and cut.startswith("…") and cut.endswith("…")
    assert snippet("short", "x", 200) == "short"


def test_an_empty_folder_elsewhere_may_be_an_unmounted_drive(env, tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "a.md").write_text("walrus facts")
    monkeypatch.setattr(env, "extra_notes_dirs", [drive])
    get_engine().index_notes()
    (drive / "a.md").unlink()
    report = get_engine().index_notes()
    assert report["removed"] == 0 and "keeping them" in report["errors"][0]
    assert sources() == {"a"}


def test_links_are_followed_once_and_dropped_with_the_link(env, note, tmp_path):
    outside = tmp_path / "vault"
    outside.mkdir()
    (outside / "linked.md").write_text("walrus facts")
    (outside / "loop").symlink_to(outside)
    note("own.md", "own text")
    (env.notes_dir / "copy.md").symlink_to(env.notes_dir / "own.md")
    folder, single = env.notes_dir / "vault", env.notes_dir / "single.md"
    folder.symlink_to(outside)
    get_engine().index_notes()
    assert sources() == {"own", "linked"}
    folder.unlink()
    single.symlink_to(outside / "linked.md")
    get_engine().index_notes()
    assert sources() == {"own", "single"}
    single.unlink()
    get_engine().index_notes()
    assert sources() == {"own"}


def test_generated_files_are_not_indexed_wherever_they_are(env, note, monkeypatch):
    """With the wiki inside a notes folder, pages were indexed and cited themselves."""
    monkeypatch.setattr(env, "wiki_dir", env.notes_dir / "wiki")
    monkeypatch.setattr(env, "wiki_facts_dir", env.notes_dir / "wiki" / "facts")
    saved = store.store("User drinks tea")
    get_compiler().compile(["tea"])
    note("wiki/mine.md", "a page I wrote")
    note("plain.md", "a note")
    report = get_engine().index_notes()
    assert (report["total_found"], sources()) == (2, {"mine", "plain"})
    assert {s["title"]: s["origin"] for s in get_engine().sources()} == {"mine": "wiki", "plain": "note"}
    assert get_engine().index_file(saved["wiki_path"])["reason"] == "generated by Amnis"
    assert get_engine().index_wiki()["files_indexed"] == 0


def test_a_path_filter_means_a_folder(env, note):
    note("work/a.md", "walrus one")
    note("work-old/b.md", "walrus two")
    get_engine().index_notes()

    def found(prefix):
        return {Path(r["source"]).stem for r in get_engine().search("walrus", where={"path_prefix": prefix})}

    assert found(str(env.notes_dir / "work")) == {"a"}
    assert found(str(env.notes_dir / "work") + "/") == {"a"}
    assert found("work") == {"a"}
    assert found("work-old/b.md") == {"b"}
    assert found(str(env.notes_dir)) == {"a", "b"}


@pytest.mark.parametrize(
    "line", ["# a" + " " * 3000 + "b", "# " + "# " * 1500 + "x", "#" * 3000, "# " + "a #" * 1000 + " "]
)
def test_strange_headings_do_not_stall_chunking(line):
    started = time.perf_counter()
    chunk_text(line + "\n\ntext", 100, 10)
    assert time.perf_counter() - started < 1


@pytest.mark.parametrize(
    ("line", "title"), [("## Title ##", "Title"), ("# C#", "C#"), ("# Ends in space  ", "Ends in space")]
)
def test_closing_marks_are_not_part_of_a_heading(line, title):
    assert chunk_text(line + "\n\ntext", 100, 10)[0].heading == title


@pytest.mark.parametrize(
    ("body", "query"),
    [
        ("ユーザーは東京の本社で働いています。", "東京の本社"),
        ("用户的服务器在法兰克福机房运行。", "服务器在哪里"),
        ("ผู้ใช้ชอบดื่มชาเขียวทุกเช้า", "ชาเขียว"),
    ],
)
def test_keyword_search_in_scripts_without_spaces(note, offline, body, query):
    note("a.md", body)
    note("b.md", "全然違う内容です")
    get_engine().index_notes()
    hits = get_engine().search(query)
    assert [Path(h["source"]).stem for h in hits] == ["a"]


def test_many_searches_at_once_do_not_wait_for_connections(note):
    """Sixteen used up the connection pool and stalled for 30 seconds."""
    note("a.md", "walrus facts")
    get_engine().index_notes()
    barrier = threading.Barrier(24)

    def search(_):
        barrier.wait()
        return len(get_engine().search("walrus"))

    started = time.perf_counter()
    with ThreadPoolExecutor(24) as pool:
        assert list(pool.map(search, range(24))) == [1] * 24
    assert time.perf_counter() - started < 10


def test_python_environments_are_skipped_by_what_they_contain(note):
    note("env/plan.md", "# Plan\n\nenvironment policy")
    note("tools/python/pyvenv.cfg", "home = /usr")
    note("tools/python/lib/readme.md", "# Readme\n\nsome package")
    get_engine().index_notes()
    assert [s["title"] for s in get_engine().sources()] == ["plan"]


def test_unchanged_files_are_not_read_again(env, note, monkeypatch):
    from amnis.rag import engine as module

    path = note("a.md", "# A\n\nfirst text")
    before = time.time() - 100
    real_time = time.time
    monkeypatch.setattr(module.time, "time", lambda: real_time() + 100)
    get_engine().index_notes()
    reads = []
    real = module._read_text
    monkeypatch.setattr(module, "_read_text", lambda p: reads.append(p) or real(p))
    assert get_engine().index_notes()["total_found"] == 1 and reads == []
    path.write_text("# A\n\nother text")
    os.utime(path, (before, before))  # a copy that keeps an old time is noticed too
    assert get_engine().index_notes()["files_indexed"] == 1
    monkeypatch.setattr(env, "chunk_size", env.chunk_size + 1)
    get_engine().index_notes()
    assert len(reads) == 2


def test_a_file_written_just_now_is_read_again(note):
    from amnis.rag import engine as module

    assert module._stamp(note("a.md", "text")) is None


def test_a_snippet_of_a_huge_text_is_quick():
    text = "the server said hello to the server again. " * 16_000
    started = time.monotonic()
    assert "server" in snippet(text, "server hello again", 200)
    assert time.monotonic() - started < 3


@pytest.mark.skipif(os.name != "posix", reason="POSIX file names")
def test_a_name_that_is_not_utf8_stops_nothing(env, note):
    note("a.md", "# A\n\nfirst")
    note("z.md", "# Z\n\nlast")
    try:
        with open(os.fsencode(env.notes_dir) + b"/caf\xe9.md", "w") as handle:
            handle.write("# Odd")
    except OSError:
        pytest.skip("this file system refuses such names")
    report = get_engine().index_notes()
    assert report["files_indexed"] == 2
    assert len(report["errors"]) == 1 and "UTF-8" in report["errors"][0]


def test_old_windows_files_are_read(env, note):
    (note("a.md", "x")).write_bytes("Zürich is für alle – schön".encode("cp1252"))
    (note("b.md", "x")).write_bytes("Zürich is broken: ".encode() + b"\xff" + b" here")
    get_engine().index_notes()
    texts = [
        get_engine().text(str(env.notes_dir.resolve() / n))["passages"][0]["content"]
        for n in ("a.md", "b.md")
    ]
    assert texts[0] == "Zürich is für alle – schön"
    assert texts[1] == "Zürich is broken: \ufffd here"


@pytest.mark.skipif(os.name != "posix", reason="needs symbolic links")
def test_a_linked_folder_is_one_place(env, note, tmp_path):
    note("a.md", "# A\n\nfirst")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "b.md").write_text("# B\n\nsecond")
    (env.notes_dir / "link").symlink_to(outside)
    get_engine().index_notes()
    given = env.notes_dir / "link" / "b.md"
    assert get_engine().index_file(given)["reason"] == "unchanged"
    assert len(get_engine().sources()) == 2


def test_a_folder_is_not_a_file(env):
    with pytest.raises(RagError, match="AMNIS_EXTRA_NOTES_DIRS"):
        get_engine().index_file(env.notes_dir if env.notes_dir.is_dir() else Path.cwd())
