"""One health report, shared by the CLI, the MCP server, and the dashboard."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

from . import embedding, llm
from .config import config, env_file, unknown_env_vars, unread_env_file
from .version import __version__


def report() -> dict[str, Any]:
    """Probe each layer on its own, so one failure does not hide the others."""
    from .memory import episodic, store
    from .rag.engine import get_engine
    from .wiki.compiler import get_compiler

    result: dict[str, Any] = {"version": __version__, "status": "ok", "errors": {}}
    for name, probe in (
        ("memory", store.stats),
        ("episodic", episodic.stats),
        ("rag", lambda: get_engine().stats()),
        ("wiki", lambda: get_compiler().stats()),
    ):
        try:
            result[name] = probe()
        except Exception as exc:  # noqa: BLE001 - reporting failures is the point
            result[name] = {}
            result["errors"][name] = f"{type(exc).__name__}: {exc}"

    notes = []
    obstacle = embedding.readiness()
    if embedding.last_error():
        result["errors"]["embedding"] = embedding.last_error()
    elif obstacle:
        notes.append(obstacle)
    unread = unread_env_file()
    if unread:
        notes.append(f"Settings in {unread} are not used; move them to {env_file()}.")
    if notes:
        result["notes"] = notes
    if result["errors"]:
        result["status"] = "degraded"

    result["config"] = {
        "data_dir": str(config.data_dir),
        "database": str(config.memory_db),
        "notes_dirs": [str(p) for p in config.notes_dirs],
        "wiki_dir": str(config.wiki_dir),
        "embedding_model": config.embedding_model,
        "llm": config.llm_model if llm.available() else None,
        "auth_required": config.api_token is not None,
    }
    beside_python = Path(sys.executable).with_name("amnis")
    result["config"]["command"] = (
        str(beside_python) if beside_python.exists() else shutil.which("amnis") or "amnis"
    )
    unknown = unknown_env_vars()
    if unknown:
        result["config"]["ignored_env_vars"] = unknown
    return result
