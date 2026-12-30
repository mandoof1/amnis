"""Consistency checks, and the repairs that are always safe to make."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import select

from . import embedding, files, vectors
from .config import config, env_file, unknown_env_vars, unread_env_file
from .database import IndexedDocument, MemoryFact, get_engine, session_scope, sync_items
from .memory import store


def run(fix: bool = False) -> dict:
    """Check every layer. ``fix`` rebuilds derived data; it never touches facts."""
    problems: list[dict] = []
    fixed: list[str] = []

    def problem(check: str, detail: str, hint: str | None = None) -> None:
        problems.append({"check": check, "detail": detail, **({"hint": hint} if hint else {})})

    engine = get_engine()
    with engine.connect() as conn:
        verdict = conn.exec_driver_sql("PRAGMA integrity_check").scalar()
        if verdict != "ok":
            problem(
                "database",
                str(verdict),
                "Run `amnis restore-backup` with your latest backup; do not try other repairs first.",
            )
            return {"ok": False, "problems": problems, "fixed": fixed}

    with engine.connect() as conn:
        drift = sync_items(conn)
        if fix:
            conn.commit()
        else:
            conn.rollback()
    if drift:
        if fix:
            fixed.append(f"Rebuilt {drift} search entries")
        else:
            problem("search entries", f"{drift} rows are missing or orphaned", "amnis doctor --fix")

    try:
        with engine.begin() as conn:
            conn.exec_driver_sql("INSERT INTO items_fts (items_fts, rank) VALUES ('integrity-check', 1)")
    except Exception:  # noqa: BLE001 - FTS5 reports corruption as an exception
        if fix:
            with engine.begin() as conn:
                conn.exec_driver_sql("INSERT INTO items_fts (items_fts) VALUES ('rebuild')")
            fixed.append("Rebuilt the keyword index")
        else:
            problem("keyword index", "out of step with the stored text", "amnis doctor --fix")

    if embedding.enabled():
        try:
            embedding.embed_query("ready")
        except embedding.EmbeddingError as exc:
            problem("embeddings", f"{exc}", "Search works by keyword only until this is fixed.")
        waiting = vectors.pending()
        if waiting and fix:
            try:
                fixed.append(f"Embedded {vectors.embed_pending()} items")
            except embedding.EmbeddingError:
                pass  # reported above
        elif waiting:
            problem("embeddings", f"{waiting} items have no vector yet", "amnis reindex")

    with session_scope() as session:
        lost = [p for p in session.scalars(select(IndexedDocument.path)) if not os.path.exists(p)]
        mirrors = dict(
            session.execute(
                select(MemoryFact.id, MemoryFact.wiki_path).where(MemoryFact.status == "active")
            ).all()
        )
    if lost:
        problem(
            "documents",
            f"{len(lost)} indexed files no longer exist (first: {lost[0]})",
            "amnis index-notes drops files deleted from a notes directory; amnis unindex <path> drops one.",
        )

    _check_files(mirrors, fix, problem, fixed)

    exposed = [
        p for p in (config.memory_db, *_backups()) if files.readable_by_others(p) and _reachable(Path(p))
    ]
    if exposed and fix:
        for path in exposed:
            files.restrict(path)
        fixed.append(f"Closed {len(exposed)} database files to other accounts")
    elif exposed:
        problem(
            "permissions",
            f"other accounts on this machine can read {', '.join(map(str, exposed))}",
            "amnis doctor --fix",
        )

    for name in unknown_env_vars():
        problem("configuration", f"{name} is set but not a known setting")

    legacy = [p for p in (config.data_dir / "chroma", config.legacy_keyword_db) if p.exists()]
    notes = (
        [f"No longer used since 0.3 and safe to delete: {', '.join(str(p) for p in legacy)}"]
        if legacy
        else []
    )
    if unread_env_file():
        notes.append(f"Settings in {unread_env_file()} are not used; move them to {env_file()}.")
    return {"ok": not problems, "problems": problems, "fixed": fixed, "notes": notes}


def _backups() -> list[Path]:
    """Copies of the database that Amnis made next to it, before an upgrade."""
    db = Path(config.memory_db)
    return sorted(db.parent.glob(f"{db.name}.pre-*.bak"))


def _reachable(path: Path) -> bool:
    """False if a directory above keeps other accounts out whatever the file's mode."""
    return all(p.stat().st_mode & 0o011 for p in path.resolve().parents if p.exists())


def _check_files(mirrors: dict[str, str | None], fix: bool, problem, fixed: list[str]) -> None:
    """Compare the markdown files Amnis writes with the rows they are written from."""
    from .wiki.compiler import get_compiler

    facts_dir, compiler = Path(config.wiki_facts_dir), get_compiler()
    wanted = mirrors.values() if config.mirror_memories else ()
    expected = {str(Path(p).resolve()) for p in wanted if p}
    stray = {
        p: files.read(p)
        for p in (facts_dir.glob("*.md") if facts_dir.is_dir() else ())
        if str(p.resolve()) not in expected
    }
    stray = {p: text for p, text in stray.items() if files.is_generated_mirror(text)}
    # A file whose fact the database does not know may be the only copy left of
    # it, for instance after an older backup was restored.
    copies = [p for p, text in stray.items() if store.holds(files.mirrored_id(text), text)]
    unknown = [p for p in stray if p not in copies] + compiler.stray_files()
    if fix:
        for path in copies:
            path.unlink(missing_ok=True)
        if copies:
            fixed.append(f"Removed {len(copies)} files of facts that are no longer active")
        for path in unknown:
            files.put_aside(path)
        if unknown:
            fixed.append(
                f"Moved {len(unknown)} files whose fact or page is not in the database to {files.set_aside()}; "
                "delete them, or store again what you miss"
            )
    elif stray or unknown:
        first = (copies + unknown)[0]
        problem(
            "generated files",
            f"{len(copies) + len(unknown)} show facts or pages that are gone or no longer mirrored (first: {first})",
            "amnis doctor --fix",
        )

    lost = [m for m, p in mirrors.items() if not p or not os.path.exists(p)] if config.mirror_memories else []
    lost_pages = compiler.missing_files()
    if (lost or lost_pages) and fix:
        for memory_id in lost:
            store._write_mirror(store.get_by_id(memory_id))
        compiler.write_missing_files(lost_pages)
        fixed.append(f"Wrote {len(lost) + len(lost_pages)} missing markdown files again")
    elif lost or lost_pages:
        problem(
            "generated files",
            f"{len(lost)} memories and {len(lost_pages)} wiki pages have no markdown file",
            "amnis doctor --fix",
        )
