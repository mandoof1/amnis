"""Dashboard backend.

Handlers are synchronous on purpose: they do blocking SQLite and embedding
work, which FastAPI runs in its thread pool.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import DBAPIError

from .. import context, embedding, graph, status, timeline, vectors
from ..config import config, unknown_env_vars
from ..memory import consolidation, episodic, pruning, store
from ..rag.engine import NotAllowed, RagError, check_allowed, get_engine
from ..version import __version__
from ..wiki.compiler import get_compiler
from .security import Guard, check_bind, serve

logger = logging.getLogger(__name__)


def _warm_up() -> None:
    try:
        embedding.embed_query("warm up")
    except embedding.EmbeddingError:
        return
    vectors.backfill.start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in unknown_env_vars():
        logger.warning("Ignoring unknown environment variable %s", name)
    vectors.run_in_background = True
    threading.Thread(target=_warm_up, name="amnis-warm-up", daemon=True).start()
    yield
    vectors.backfill.stop()


app = FastAPI(title="Amnis", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
# The page itself holds no data; it asks for the token when an API call needs one.
app.add_middleware(Guard, public_paths=("/", "/health"), public_prefix="/ui/")


@app.exception_handler(ValueError)
def _bad_value(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(RagError)
def _rag_failed(_: Request, exc: RagError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=403 if isinstance(exc, NotAllowed) else 400)


@app.exception_handler(DBAPIError)
def _database_failed(_: Request, exc: DBAPIError) -> JSONResponse:
    logger.error("Database error: %s", exc.orig)
    return JSONResponse({"detail": f"Database error: {exc.orig}"}, status_code=503)


# ─── Request models ────────────────────────────────────────────────────


class MemoryIn(BaseModel):
    fact: str = Field(min_length=1, max_length=store.MAX_FACT_CHARS)
    category: str = "general"
    importance: int = Field(default=5, ge=1, le=10)
    tags: list[str] | None = None
    context: str | None = None
    expiry: str | None = None
    valid_from: str | None = None
    supersedes: list[str] | None = None


class MemoryPatch(BaseModel):
    fact: str | None = Field(default=None, min_length=1, max_length=store.MAX_FACT_CHARS)
    category: str | None = None
    importance: int | None = Field(default=None, ge=1, le=10)
    tags: list[str] | None = None
    context: str | None = None
    expiry: str | None = None
    valid_from: str | None = None


class ArchiveIn(BaseModel):
    same_as: str | None = None


class ReplacedByIn(BaseModel):
    id: str


class PairIn(BaseModel):
    ids: tuple[str, str]


class RestoreIn(BaseModel):
    revision: int | None = None


class IndexFileIn(BaseModel):
    path: str = Field(min_length=1)


class CompileWikiIn(BaseModel):
    topics: list[str] | None = None
    force: bool = False


class PruneIn(BaseModel):
    dry_run: bool = True


# ─── Status ────────────────────────────────────────────────────────────


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/api/status")
def api_status() -> dict:
    return status.report()


@app.get("/api/river")
def api_river(points: int = Query(default=120, ge=2, le=1000)) -> dict:
    """Facts in force over time by category."""
    return timeline.river(points=points)


@app.get("/api/activity")
def api_activity(limit: int = Query(default=40, ge=1, le=200), before: str = "") -> dict:
    return {"events": timeline.activity(limit=limit, before=before or None)}


@app.get("/api/ahead")
def api_ahead(days: int = Query(default=60, ge=1, le=3650)) -> dict:
    """Facts that are about to become true or to expire."""
    return {"memories": store.ahead(days)}


@app.get("/api/pulse")
def api_pulse() -> dict:
    """Asked every few seconds by an open page, to notice what agents write meanwhile."""
    return {"pulse": timeline.pulse()}


# ─── Memories ──────────────────────────────────────────────────────────


@app.get("/api/memories")
def api_memories(
    query: str = "",
    category: str = "",
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    min_importance: int = Query(default=0, ge=0, le=10),
    tags: str = "",
    state: Literal["active", "superseded", "archived", "all"] = "active",
    order: Literal["importance", "recent", "used"] = "importance",
    as_of: str = "",
) -> dict:
    wanted = None if state == "all" else state
    tag_list = [t for t in tags.split(",") if t.strip()] or None
    results = store.recall(
        query=query,
        category=category or None,
        limit=limit,
        offset=offset,
        min_importance=min_importance,
        tags=tag_list,
        status=wanted,
        order=order,
        as_of=as_of or None,
        touch=False,
    )
    total = store.count(category or None, min_importance, tag_list, wanted, as_of or None)
    return {"memories": results, "count": len(results), "total": total}


@app.get("/api/categories")
def api_categories() -> dict:
    used = store.categories()
    return {
        "used": used,
        "suggested": [c for c in store.CATEGORIES if c not in used],
        "by_age": timeline.categories_by_age(),
    }


@app.get("/api/tags")
def api_tags() -> dict:
    return {"tags": store.tags()}


@app.get("/api/duplicates")
def api_duplicates(limit: int = Query(default=20, ge=1, le=100)) -> dict:
    """Pairs of facts that may say the same, for a person to judge."""
    return {"pairs": pruning.possible_duplicates(limit)}


@app.post("/api/duplicates/keep-both")
def api_keep_both(payload: PairIn) -> dict:
    return pruning.keep_both(*payload.ids)


@app.get("/api/memories/{memory_id}")
def api_get_memory(memory_id: str) -> dict:
    return _found(store.get_by_id(memory_id))


@app.get("/api/memories/{memory_id}/history")
def api_memory_history(memory_id: str) -> dict:
    return _found(store.history(memory_id))


@app.post("/api/memories", status_code=201)
def api_create_memory(payload: MemoryIn) -> dict:
    return store.store(**payload.model_dump(), source="web-ui")


@app.patch("/api/memories/{memory_id}")
def api_update_memory(memory_id: str, payload: MemoryPatch) -> dict:
    fields = payload.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")
    return _found(store.update(memory_id, **fields))


@app.post("/api/memories/{memory_id}/archive")
def api_archive_memory(memory_id: str, payload: ArchiveIn | None = None) -> dict:
    return _found(store.archive(memory_id, payload.same_as if payload else None))


@app.post("/api/memories/{memory_id}/replaced-by")
def api_replace_memory(memory_id: str, payload: ReplacedByIn) -> dict:
    return _found(store.replace(memory_id, payload.id))


@app.post("/api/memories/{memory_id}/restore")
def api_restore_memory(memory_id: str, payload: RestoreIn | None = None) -> dict:
    return _found(store.restore(memory_id, payload.revision if payload else None))


@app.delete("/api/memories/{memory_id}")
def api_delete_memory(memory_id: str) -> dict:
    return {"deleted": True, "id": memory_id, **_found(store.forget(memory_id))}


def _found(value: dict | None, what: str = "Memory") -> dict:
    if value is None:
        raise HTTPException(status_code=404, detail=f"{what} not found")
    return value


# ─── Documents ─────────────────────────────────────────────────────────


@app.get("/api/search")
def api_search(
    query: str = "",
    limit: int = Query(default=10, ge=1, le=100),
    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid",
) -> dict:
    return {"results": get_engine().search(query, limit=limit, mode=mode), "query": query, "mode": mode}


@app.get("/api/document")
def api_document(source: str, chunk: int = 0, window: int = Query(default=2, ge=0, le=20)) -> dict:
    return _found(get_engine().read(source, chunk, window), "Document")


@app.get("/api/document/text")
def api_document_text(source: str) -> dict:
    return _found(get_engine().text(source), "Document")


@app.get("/api/context")
def api_context(query: str = "", max_tokens: int = Query(default=1500, ge=100, le=50_000)) -> dict:
    """What an agent that asks for this gets, without counting as use."""
    return context.build(query, max_tokens, touch=False)


@app.get("/api/sources")
def api_sources(
    origin: str = "", limit: int = Query(default=200, ge=1, le=1000), offset: int = Query(default=0, ge=0)
) -> dict:
    sources = get_engine().sources(origin=origin or None, limit=limit, offset=offset)
    return {
        "sources": sources,
        "count": len(sources),
        "total": get_engine().count_sources(origin or None),
    }


@app.post("/api/index-file")
def api_index_file(payload: IndexFileIn) -> dict:
    return get_engine().index_file(check_allowed(payload.path))


@app.post("/api/index-notes")
def api_index_notes() -> dict:
    return get_engine().index_notes()


@app.post("/api/index-wiki")
def api_index_wiki() -> dict:
    return get_engine().index_wiki()


# ─── Wiki ──────────────────────────────────────────────────────────────


@app.get("/api/wiki")
def api_wiki(search: str = "") -> dict:
    return {"pages": get_compiler().pages(search=search)}


@app.get("/api/wiki/{page_id:path}")
def api_wiki_page(page_id: str) -> dict:
    return _found(get_compiler().get_page(page_id), "Wiki page")


@app.delete("/api/wiki/{page_id:path}")
def api_delete_wiki_page(page_id: str) -> dict:
    if not get_compiler().delete_page(page_id):
        raise HTTPException(status_code=404, detail="Wiki page not found")
    return {"deleted": True, "id": page_id}


@app.get("/api/wiki-search")
def api_wiki_search(query: str, limit: int = Query(default=5, ge=1, le=50)) -> dict:
    return get_compiler().query(query, limit=limit, max_chars=400)


@app.get("/api/wiki-lint")
def api_wiki_lint() -> dict:
    return get_compiler().lint()


@app.post("/api/compile-wiki")
def api_compile_wiki(payload: CompileWikiIn | None = None) -> dict:
    payload = payload or CompileWikiIn()
    return get_compiler().compile(topics=payload.topics, force=payload.force)


# ─── Episodes ──────────────────────────────────────────────────────────


@app.get("/api/episodes")
def api_episodes(
    session_id: str = "",
    query: str = "",
    role: str = "",
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    max_chars: int = Query(default=300, ge=50, le=100_000),
    oldest_first: bool = False,
) -> dict:
    wanted = {"session_id": session_id or None, "role": role or None}
    episodes = episodic.recall_episodes(
        **wanted,
        query=query or None,
        limit=limit,
        offset=offset,
        max_chars=max_chars,
        oldest_first=oldest_first,
    )
    return {"episodes": episodes, "count": len(episodes), "total": episodic.count(**wanted)}


@app.get("/api/episodes/{episode_id}")
def api_episode(episode_id: str) -> dict:
    return _found(episodic.get_episode(episode_id), "Episode")


@app.delete("/api/episodes/{episode_id}")
def api_delete_episode(episode_id: str) -> dict:
    return {"deleted": True, **_found(episodic.forget_turn(episode_id), "Episode")}


@app.get("/api/sessions")
def api_sessions(limit: int = Query(default=25, ge=1, le=200), offset: int = Query(default=0, ge=0)) -> dict:
    return {"sessions": episodic.list_sessions(limit=limit, offset=offset)}


@app.get("/api/session-facts")
def api_session_facts(session_id: str) -> dict:
    return {"memories": consolidation.facts_from(session_id), "unread": episodic.unread(session_id)}


# ─── Maintenance ───────────────────────────────────────────────────────


@app.post("/api/consolidate")
def api_consolidate() -> dict:
    return consolidation.run_pipeline()


@app.post("/api/prune")
def api_prune(payload: PruneIn | None = None) -> dict:
    return pruning.run_pipeline(dry_run=payload.dry_run if payload else True)


@app.post("/api/doctor")
def api_doctor(fix: bool = False) -> dict:
    from .. import doctor

    return doctor.run(fix=fix)


@app.get("/api/export")
def api_export() -> StreamingResponse:
    from .. import backup

    return StreamingResponse(
        (line + "\n" for line in backup.export_lines()), media_type="application/x-ndjson"
    )


# ─── Graph ─────────────────────────────────────────────────────────────


@app.get("/api/graph")
def api_graph(
    limit: int = Query(default=150, ge=1, le=1000),
    min_importance: int = Query(default=0, ge=0, le=10),
) -> dict:
    return graph.build(limit=limit, min_importance=min_importance)


@app.get("/api/graph.graphml")
def api_graphml(limit: int = Query(default=1000, ge=1, le=10000)) -> PlainTextResponse:
    return PlainTextResponse(
        graph.to_graphml(graph.build(limit=limit)),
        media_type="application/xml",
        headers={"Content-Disposition": 'attachment; filename="amnis.graphml"'},
    )


# ─── UI ────────────────────────────────────────────────────────────────

_UI_DIR = Path(__file__).parent / "ui"
_UI_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
_UI_HEADERS = {
    # Only files from this server run or load, and nothing inline does.
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    return HTMLResponse((_UI_DIR / "index.html").read_text(encoding="utf-8"), headers=_UI_HEADERS)


@app.get("/ui/{name}")
def ui_file(name: str) -> FileResponse:
    path = _UI_DIR / name
    if Path(name).name != name or path.suffix not in _UI_TYPES or not path.is_file():
        raise HTTPException(status_code=404, detail="No such file")
    return FileResponse(path, media_type=_UI_TYPES[path.suffix], headers=_UI_HEADERS)


def main(host: str | None = None, port: int | None = None, insecure: bool = False) -> None:
    """Entry point for ``amnis web``."""
    config.host = host or config.host
    config.port = config.port if port is None else port
    check_bind(config.host, insecure)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    serve(app, config.host, config.port, lambda address: print(f"Amnis dashboard: {address}", flush=True))


if __name__ == "__main__":
    main()
