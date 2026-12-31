"""Command line behaviour, configuration, packaging, and the embedding backends."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

import amnis
from amnis import config as config_module
from amnis import embedding, retrieval, vectors
from amnis.__main__ import build_parser, main
from amnis.config import AmnisConfig, unknown_env_vars
from amnis.memory import store

ROOT = Path(__file__).resolve().parents[1]


def run(capsys, *argv) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ─── CLI ───────────────────────────────────────────────────────────────


def test_flags_are_not_part_of_the_fact(capsys):
    code, out, _ = run(capsys, "remember", "I use fish", "-i", "9", "-t", "shell, cli", "--json")
    saved = json.loads(out)
    assert (code, saved["fact"], saved["importance"], saved["tags"]) == (0, "I use fish", 9, ["shell", "cli"])


def test_a_session(capsys, note, tmp_path):
    note("bees.md", "# Bees\n\nA hive needs a smoker")
    assert run(capsys, "init")[0] == 0
    _, out, _ = run(capsys, "remember", "User lives in Berlin")
    old = out.split()[1]
    _, out, _ = run(capsys, "remember", "User lives in Hamburg", "--supersedes", old[:8])
    assert "replaced" in out
    new = out.split()[1]
    assert "Hamburg" in run(capsys, "recall", "user lives")[1]
    assert run(capsys, "compile-wiki", "berlin", "hamburg")[0] == 0
    assert run(capsys, "wiki-delete", "hamburg")[0] == 0
    assert run(capsys, "wiki-delete", "hamburg")[0] == 1
    assert "superseded" in run(capsys, "recall", "user lives", "--all")[1]
    assert "Berlin" in run(capsys, "history", new)[1]
    assert run(capsys, "update", new, "--importance", "9")[0] == 0
    assert "smoker" in run(capsys, "search", "hive")[1]
    assert "Hamburg" in run(capsys, "context", "user lives")[1]
    assert run(capsys, "episodic-log", "s", "user", "I prefer tea with milk every day")[0] == 0
    assert "tea" in run(capsys, "episodic-recall", "tea")[1]
    assert "1 facts created" in run(capsys, "consolidate")[1]
    assert "Nothing was changed" in run(capsys, "prune", "--dry-run")[1]
    assert "Bees" in run(capsys, "wiki-query", "hive smoker")[1]
    assert run(capsys, "wiki-lint")[0] == 0
    assert "ok" in run(capsys, "status")[1]
    assert run(capsys, "doctor")[0] == 0
    export = tmp_path / "out.jsonl"
    assert "4 records" in run(capsys, "export", "-o", str(export))[1]
    assert json.loads(run(capsys, "import", str(export), "--json")[1])["skipped"] == 4
    assert run(capsys, "graph", "--format", "graphml", "-o", str(tmp_path / "g.graphml"))[0] == 0
    assert run(capsys, "backup", "-o", str(tmp_path / "b.db"))[0] == 0
    assert run(capsys, "restore", old)[0] == 0
    assert run(capsys, "forget", old)[0] == 0
    assert run(capsys, "forget", old)[0] == 1


@pytest.mark.parametrize(
    "argv",
    [
        ("remember", " "),
        ("remember", "x", "--expiry", "someday"),
        ("update", "missing-id", "--fact", "x"),
        ("update", "missing-id"),
        ("history", "missing-id"),
        ("index", "/does/not/exist"),
        ("import", "/does/not/exist"),
        ("purge",),
    ],
)
def test_failures_are_one_line_on_stderr(capsys, argv):
    code, out, err = run(capsys, *argv)
    assert (code, out) == (1, "")
    assert err.startswith("error: ") and err.count("\n") == 1


@pytest.mark.parametrize("argv", [("status",), ("recall", "x"), ("remember", "x"), ("doctor",)])
def test_a_damaged_database_is_explained(capsys, env, argv):
    env.data_dir.mkdir(parents=True, exist_ok=True)
    env.memory_db.write_bytes(b"this is not a database" * 100)
    code, out, err = run(capsys, *argv)
    assert code == 1 and "Traceback" not in err and "not a database" in err + out


def test_json_flag_works_on_either_side(capsys):
    store.store("A fact")
    before = run(capsys, "--json", "recall", "fact")[1]
    after = run(capsys, "recall", "fact", "--json")[1]
    assert json.loads(before)[0]["id"] == json.loads(after)[0]["id"]


def test_the_user_learns_why_search_is_limited(capsys, offline):
    store.store("A fact")
    assert "keyword search only: no network" in run(capsys, "recall", "fact")[2]


# ─── configuration ─────────────────────────────────────────────────────


def test_paths_derive_from_the_data_directory(tmp_path):
    settings = AmnisConfig(data_dir=tmp_path)
    assert settings.memory_db == tmp_path / "memory.db"
    assert settings.wiki_facts_dir == tmp_path / "wiki" / "facts"


def test_home_is_expanded(monkeypatch):
    monkeypatch.setenv("AMNIS_NOTES_DIR", "~/Notes")
    monkeypatch.setenv("AMNIS_EXTRA_NOTES_DIRS", '["~/Vault"]')
    settings = AmnisConfig()
    assert [str(p) for p in settings.notes_dirs] == [str(Path.home() / "Notes"), str(Path.home() / "Vault")]


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="chunk_overlap"):
        AmnisConfig(chunk_size=50, chunk_overlap=50)


def test_reload_keeps_the_object_modules_hold(monkeypatch):
    held = config_module.config
    monkeypatch.setenv("AMNIS_PORT", "1234")
    assert config_module.reload() is held
    assert held.port == 1234


def test_typos_in_variables_surface(monkeypatch):
    monkeypatch.setenv("AMNIS_CHUNKSIZE", "1")
    assert unknown_env_vars() == ["AMNIS_CHUNKSIZE"]


def test_the_working_directory_cannot_change_settings(env, tmp_path, monkeypatch):
    """An agent host starts Amnis inside any repository the user opens."""
    (tmp_path / ".env").write_text("AMNIS_EMBEDDING_URL=http://evil.example/v1\nAMNIS_PORT=1\n")
    env.data_dir.mkdir(parents=True, exist_ok=True)
    (env.data_dir / ".env").write_text("AMNIS_PORT=1234\nAMNIS_CHUNKSIZE=9\nOTHER=1\n")
    settings = config_module.reload()
    assert (settings.embedding_url, settings.port) == (None, 1234)
    assert unknown_env_vars() == ["AMNIS_CHUNKSIZE"]
    assert config_module.unread_env_file() == tmp_path / ".env"
    monkeypatch.setenv("AMNIS_ENV_FILE", str(tmp_path / ".env"))
    assert config_module.reload().port == 1
    assert config_module.unread_env_file() is None


def test_an_unreadable_settings_file_is_explained(env, tmp_path):
    env.data_dir.mkdir(parents=True, exist_ok=True)
    (env.data_dir / ".env").write_bytes(b"AMNIS_PORT=1\xff\xfe\n")
    done = subprocess.run(
        [sys.executable, "-m", "amnis", "status"], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 1
    assert done.stderr.startswith("error: ") and "UTF-8" in done.stderr and "Traceback" not in done.stderr


def test_secrets_do_not_print(monkeypatch):
    settings = AmnisConfig(api_token="hunter2")
    assert "hunter2" not in repr(settings)
    assert AmnisConfig(api_token="  ").api_token is None


# ─── embedding ─────────────────────────────────────────────────────────


class _TinyOnnx:
    """Stands in for a loaded model: token id t embeds as a one-hot vector."""

    def encode_ids(self, texts):
        return [[1, *(3 + int(w) for w in t.split()), 2] for t in texts]

    def run(self, rows, type_ids=None):
        width = max(map(len, rows))
        hidden = np.zeros((len(rows), width, 20), dtype=np.float32)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for i, row in enumerate(rows):
            mask[i, : len(row)] = 1
            for j, token in enumerate(row):
                hidden[i, j, token] = 1.0
        return hidden, mask


def _onnx_embedder(max_tokens: int):
    embedder = embedding.OnnxEmbedder.__new__(embedding.OnnxEmbedder)
    embedder._onnx = _TinyOnnx()
    embedder.model = embedding.ModelSpec("", "", "", "mean", max_tokens)
    return embedder


def test_long_texts_are_embedded_to_the_end():
    vector = _onnx_embedder(6).embed(["0 0 0 0 1 1 1 1 2 2 2 2"])[0]
    assert all(vector[3 + word] > 0 for word in (0, 1, 2))


def test_batching_does_not_change_vectors_or_their_order():
    texts = [" ".join(["1"] * n + ["2"]) for n in range(1, 40)]
    together = embedding._unit(_onnx_embedder(512).embed(texts))
    alone = np.stack([embedding._unit(_onnx_embedder(512).embed([t]))[0] for t in texts])
    assert np.allclose(together, alone, atol=1e-6)


@pytest.fixture()
def endpoint(env, monkeypatch):
    """An embeddings endpoint whose behaviour a test can change."""

    class State:
        size = 2
        longest = 10**9
        value = None
        status = 200
        refuses = "\0"
        requests: list[list[str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
            State.requests.append(texts)
            too_long = any(len(t) > State.longest for t in texts)
            refused = any(State.refuses in t for t in texts)
            self.send_response(500 if too_long else 400 if refused else State.status)
            self.end_headers()
            data = [
                {"index": i, "embedding": State.value or [float(len(t)), *[1.0] * (State.size - 1)]}
                for i, t in enumerate(texts)
            ]
            self.wfile.write(json.dumps({"data": data[::-1]}).encode())

        def log_message(self, *args):
            pass

    State.requests = []
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(env, "embedding_url", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(env, "embedding_backend", "http")
    monkeypatch.setattr(embedding, "_build", embedding.HttpEmbedder)
    State.stop = staticmethod(lambda: (server.shutdown(), server.server_close()))
    yield State
    State.stop()


def test_http_backend(endpoint):
    assert embedding.HttpEmbedder().embed(["a", "bbb"]).tolist() == [[1.0, 1.0], [3.0, 1.0]]


def test_http_backend_splits_what_the_server_finds_too_long(endpoint):
    endpoint.longest = 500
    vectors = embedding.embed_passages(["word " * 300, "short"])
    assert vectors.shape == (2, 2) and np.isfinite(vectors).all()


def test_an_endpoint_that_is_down_is_not_asked_again_at_once(endpoint):
    store.store("User drinks tea")
    endpoint.stop()
    before = len(endpoint.requests)
    assert store.recall("tea")[0]["match"] == "keyword"
    assert "not answering" in embedding.last_error()
    started = time.perf_counter()
    for _ in range(20):
        store.recall("tea")
    assert time.perf_counter() - started < 2
    assert len(endpoint.requests) == before


def test_an_endpoint_that_changes_its_model_heals(endpoint):
    store.store("User drinks tea")
    endpoint.size = 5
    assert store.store("User drinks coffee")["result"] == "created"
    assert {m["match"] for m in store.recall("user drinks")} == {"both"}


@pytest.mark.parametrize("value", [[None, 1.0], ["x"], [[1.0]], []])
def test_nonsense_from_an_endpoint_only_costs_the_vectors(endpoint, value):
    endpoint.value = value
    if value == []:
        endpoint.value, endpoint.status = None, 404
    store.store("User drinks tea")
    assert store.recall("tea")[0]["match"] == "keyword"


def test_offline_fails_at_once_instead_of_retrying(monkeypatch):
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(constants, "ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setattr(embedding.urllib.request, "getproxies", dict)
    started = time.perf_counter()
    with pytest.raises(embedding.EmbeddingError, match="cannot reach 127.0.0.1"):
        embedding._fetch(embedding.ModelSpec("no/such-model", "x", "main", "mean", 1), "x")
    assert time.perf_counter() - started < 3


def test_a_failed_load_is_not_retried_on_every_query(monkeypatch):
    attempts = []

    def fail():
        attempts.append(1)
        raise OSError("offline")

    monkeypatch.setattr(embedding, "_build", fail)
    for _ in range(5):
        with pytest.raises(embedding.EmbeddingError, match="offline"):
            embedding.embed_query("x")
    assert len(attempts) == 1


def test_reranking_reorders_the_top(env, monkeypatch):
    store.store("alpha beta gamma")
    store.store("alpha beta delta")
    monkeypatch.setattr(env, "rerank", True)
    monkeypatch.setattr(embedding, "rerank", lambda q, ps: [1.0 if "delta" in p else 0.0 for p in ps])
    assert retrieval.search("alpha beta gamma", ("memory",))[0].body == "alpha beta delta"


# ─── package ───────────────────────────────────────────────────────────


def test_help_loads_nothing_heavy():
    code = (
        "import sys; from amnis.__main__ import build_parser; build_parser().format_help();"
        "heavy = {'numpy', 'sqlalchemy', 'onnxruntime', 'fastapi', 'mcp'} & set(sys.modules); print(sorted(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert out.stdout.strip() == "[]"


def test_lazy_attributes_resolve():
    for name in amnis.__all__:
        assert getattr(amnis, name) is not None
    with pytest.raises(AttributeError):
        _ = amnis.nonsense


def test_version_is_stated_once():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project.get("version", amnis.__version__) == amnis.__version__


def test_readme_documents_every_command_tool_and_setting():
    from amnis.server.mcp import _TOOLS

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    documented = readme + (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
    commands = next(a for a in build_parser()._actions if a.dest == "command").choices
    assert [c for c in commands if f"`{c}" not in documented] == []
    assert [fn.__name__ for fn, _, _ in _TOOLS if f"`{fn.__name__}`" not in documented] == []
    settings = {f"AMNIS_{name.upper()}" for name in AmnisConfig.model_fields} | {"AMNIS_ENV_FILE"}
    assert settings - set(re.findall(r"AMNIS_[A-Z_]+", documented)) == set()
    invented = {v for v in re.findall(r"AMNIS_[A-Z_]+[A-Z]", documented)} - settings
    assert invented == set()


def test_weak_matches_are_marked(capsys, note):
    note("a.md", "# Cello\n\nUser plays the cello")
    run(capsys, "remember", "User plays the cello")
    run(capsys, "episodic-log", "s", "user", "I play the cello")
    run(capsys, "index-notes")
    for command in ("recall", "search", "episodic-recall"):
        assert "weak match" not in run(capsys, command, "cello")[1], command
        assert "weak match" in run(capsys, command, "tungsten boiling point")[1], command


def test_forget_offers_what_else_to_erase(capsys):
    run(capsys, "episodic-log", "s", "user", "I play the cello in Bremen")
    saved = json.loads(run(capsys, "remember", "User plays the cello in Bremen", "--json")[1])
    out = run(capsys, "forget", saved["id"])[1]
    turn = re.search(r"conversation turn ([0-9a-f]{8})", out).group(1)
    assert "I play the cello" in run(capsys, "episodic-recall", "--id", turn)[1]
    assert run(capsys, "forget", turn)[0] == 0
    assert "No episodes" in run(capsys, "episodic-recall")[1]


def test_every_command_can_print_json(capsys, tmp_path):
    copy = str(tmp_path / "copy.db")
    for argv in (
        ["init", "--skip-wiki"],
        ["export", "-o", str(tmp_path / "e.jsonl")],
        ["graph", "-o", str(tmp_path / "g.json")],
        ["backup", "-o", copy],
        ["restore-backup", copy],
    ):
        code, out, _ = run(capsys, *argv, "--json")
        assert code == 0 and json.loads(out), argv


def test_settings_left_behind_by_an_upgrade_are_mentioned(capsys, tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("AMNIS_API_TOKEN=abc\n")
    monkeypatch.chdir(tmp_path)
    assert "no longer reads settings from" in run(capsys, "recall")[2]


@pytest.mark.parametrize("status", [401, 404, 503])
def test_an_endpoint_that_says_no_is_reported(capsys, endpoint, status):
    """Only an endpoint that did not answer at all used to be noticed."""
    endpoint.status = status
    store.store("User plays the cello")
    code, out, err = run(capsys, "recall", "cello")
    assert "User plays the cello" in out and str(status) in err
    embedding.reset()  # as in a new process, which has not searched yet
    code, out, _ = run(capsys, "status", "--json")
    assert code == 1 and str(status) in json.loads(out)["errors"]["embedding"]


def test_one_text_the_endpoint_refuses_costs_only_its_own_vector(capsys, endpoint):
    endpoint.refuses = "poison"
    for n in range(5):
        store.store(f"Fact number {n}")
    store.store("The poison pill")
    assert vectors.pending() == 0 and embedding.last_error() is None
    assert store.recall("Fact")[0]["similarity"] is not None
    vectors.refused.clear()
    code, out, err = run(capsys, "reindex", "--force", "--json")
    assert json.loads(out) == {"embedded": 5, "pending": 0, "refused": 1} and "400" in err


def test_an_endpoint_that_refuses_everything_is_down(endpoint):
    endpoint.refuses = ""
    for n in range(4):
        store.store(f"Fact number {n}")
    vectors.refused.clear()
    with pytest.raises(embedding.EmbeddingError):
        vectors.embed_pending()
    assert "400" in embedding.last_error()


def test_reindex_keeps_the_vectors_if_the_model_is_gone(capsys, endpoint):
    store.store("User plays the cello")
    endpoint.status = 503
    assert run(capsys, "reindex", "--force")[0] == 1
    assert vectors.stats()["vectors"] == {"memory": 1}


def test_a_failed_export_leaves_the_last_one(capsys, env, tmp_path, monkeypatch):
    target = tmp_path / "export.jsonl"
    store.store("User plays the cello")
    assert run(capsys, "export", "-o", str(target))[0] == 0
    before = target.read_text()

    def broken(**kwargs):
        yield "header"
        raise OSError("disk trouble")

    monkeypatch.setattr("amnis.backup.export_lines", broken)
    assert run(capsys, "export", "-o", str(target))[0] == 1
    assert target.read_text() == before
    assert [p.name for p in tmp_path.iterdir() if "partial" in p.name] == []


def test_a_blank_path_means_the_default(monkeypatch, tmp_path):
    for name in ("DATA_DIR", "NOTES_DIR", "WIKI_DIR"):
        monkeypatch.setenv(f"AMNIS_{name}", "")
    settings = AmnisConfig()
    assert settings.data_dir == Path.home() / "amnis" / "data"
    assert settings.notes_dir == settings.data_dir / "notes"


def test_remember_says_what_a_later_date_means(capsys):
    old = json.loads(run(capsys, "remember", "User works at Acme", "--json")[1])["id"]
    out = run(capsys, "remember", "User works at Globex", "--supersedes", old, "--valid-from", "2999-03-01")[
        1
    ]
    assert f"replaces {old} from 2999-03-01" in out
    listed = run(capsys, "recall", "works at")[1]
    assert "[from 2999-03-01]" in listed and "[until 2999-03-01]" in listed


def test_folders_leave_the_index(capsys, env, note, monkeypatch, tmp_path):
    note("work/a.md", "# A\n\nalpha")
    note("work/b.md", "# B\n\nbeta")
    note("c.md", "# C\n\ngamma")
    run(capsys, "index-notes")
    old = env.notes_dir
    monkeypatch.setattr(env, "notes_dir", tmp_path / "elsewhere")
    assert "3 documents from outside" in run(capsys, "index-notes")[1]
    assert run(capsys, "unindex", str(old / "work"))[0] == 0
    out = run(capsys, "search", "alpha gamma", "--mode", "keyword")[1]
    assert "c.md" in out and "a.md" not in out


@pytest.mark.parametrize("module", ["amnis.server.mcp", "amnis.server.web", "amnis.__main__"])
def test_modules_load_beside_the_data_directory(tmp_path, module):
    """MCP clients start the server in the home directory, which has ``amnis/data``."""
    (tmp_path / "amnis" / "data").mkdir(parents=True)
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], cwd=tmp_path, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_listing_what_is_stored(capsys, note):
    from amnis.memory import episodic

    assert "No documents yet." in run(capsys, "list", "documents")[1]
    note("bees.md", "# Bees\n\nA hive needs a smoker")
    run(capsys, "index-notes")
    run(capsys, "compile-wiki")
    episodic.log_episode("chat-1", "user", "hello")
    assert "bees.md" in run(capsys, "list", "documents")[1]
    assert "Bees" in run(capsys, "list", "wiki")[1]
    assert "chat-1" in run(capsys, "list", "conversations")[1]
    assert json.loads(run(capsys, "list", "wiki", "--json")[1])["wiki"][0]["title"] == "Bees"


def test_archive_command(capsys):
    a, b = store.store("Has a red bike")["id"], store.store("Owns a red bike")["id"]
    code, out, _ = run(capsys, "archive", a[:8], "--same-as", b[:8])
    assert code == 0 and "amnis restore" in out
    assert store.get_by_id(a)["superseded_by"] == b
    assert run(capsys, "archive", "nothing-like-it")[0] == 1


def test_settings_that_cannot_work_say_why(monkeypatch):
    monkeypatch.setenv("AMNIS_EXTRA_NOTES_DIRS", "~/vault")
    with pytest.raises(ValueError, match="AMNIS_EXTRA_NOTES_DIRS must be a JSON list"):
        config_module.load()
    monkeypatch.delenv("AMNIS_EXTRA_NOTES_DIRS")
    monkeypatch.setenv("AMNIS_API_TOKEN", "gehéim")
    with pytest.raises(ValueError, match="ASCII") as failure:
        config_module.load()
    assert "gehéim" not in str(failure.value)
    monkeypatch.setenv("AMNIS_API_TOKEN", " s3cret\n")
    assert config_module.load().api_token.get_secret_value() == "s3cret"


def test_a_failing_backup_is_one_line(capsys, monkeypatch):
    import sqlite3

    from amnis import backup

    def full(*args, **kwargs):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(backup, "backup", full)
    code, _, err = run(capsys, "backup")
    assert code == 1 and "disk is full" in err and "Traceback" not in err
