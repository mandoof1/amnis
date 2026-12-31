"""Storage: one SQLite file holds everything Amnis knows.

Facts, episodes, documents, wiki pages, the FTS5 index, and the embedding
vectors all live in ``memory.db``. Rows that should be searchable are projected
into a single ``items`` table by SQL triggers, and the FTS index and vector
table hang off that projection. The consequence is the property the rest of the
code relies on: an index can never disagree with the row it was built from,
no matter which process (or which script) wrote the row, because both change in
the same transaction.

    memory_facts ─┐
    conversation_logs ─┼─ triggers ─▶ items ─▶ items_fts   (keyword)
    wiki_pages ─┘                       ▲  └─▶ vectors     (semantic, filled in by Python)
    documents ── rag.engine writes ─────┘
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
)
from sqlalchemy.engine import URL, Connection, Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.types import TypeDecorator

from .config import config
from .files import is_generated_page, legacy_page_file, make_private_dir, read, restrict

logger = logging.getLogger(__name__)

Base = declarative_base()

SCHEMA_VERSION = 3
BUSY_TIMEOUT_MS = 15_000


def utcnow() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator):
    """DateTime column that always returns timezone-aware UTC values.

    SQLite drops ``tzinfo``, so values are stored naive-UTC and re-hydrated as
    aware; callers never have to mix naive and aware datetimes.
    """

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


# ─── Models ────────────────────────────────────────────────────────────


class MemoryFact(Base):
    """A single persistent fact.

    ``status`` is ``active``, ``superseded`` (a newer fact replaced it), or
    ``archived`` (pruned or merged away). Only active facts are recalled by
    default; the others remain readable and restorable.
    """

    __tablename__ = "memory_facts"

    id = Column(String(36), primary_key=True)
    fact = Column(Text, nullable=False)
    category = Column(String(50), nullable=False, default="general", index=True)
    importance = Column(Integer, default=5, index=True)  # 1-10
    source = Column(String(50), default="manual")
    confidence = Column(Float, default=1.0)  # 0.0-1.0
    tags = Column(JSON, default=list)
    context = Column(Text, nullable=True)
    timestamp = Column(UTCDateTime, default=utcnow, index=True)
    last_accessed = Column(UTCDateTime, default=utcnow, index=True)
    access_count = Column(Integer, default=0)
    expiry = Column(UTCDateTime, nullable=True)
    wiki_path = Column(String(500), nullable=True)

    status = Column(String(12), nullable=False, default="active", server_default="active", index=True)
    superseded_by = Column(String(36), nullable=True, index=True)
    valid_from = Column(UTCDateTime, nullable=True)
    valid_to = Column(UTCDateTime, nullable=True)
    updated_at = Column(UTCDateTime, nullable=True)
    decayed_at = Column(UTCDateTime, nullable=True)

    __table_args__ = (Index("ix_memory_facts_importance_timestamp", "importance", "timestamp"),)


class MemoryRevision(Base):
    """What a memory looked like before each change, so changes can be undone."""

    __tablename__ = "memory_revisions"

    id = Column(Integer, primary_key=True)
    memory_id = Column(String(36), nullable=False, index=True)
    action = Column(String(20), nullable=False)
    before = Column(JSON, nullable=True)
    note = Column(Text, nullable=True)
    at = Column(UTCDateTime, default=utcnow, nullable=False)


class WikiPage(Base):
    __tablename__ = "wiki_pages"

    id = Column(String(36), primary_key=True)
    # Indexed but not UNIQUE: 0.1 databases can contain duplicate titles.
    title = Column(String(200), nullable=False, index=True)
    content = Column(Text, nullable=False)
    summary = Column(Text, nullable=True)
    sources = Column(JSON, default=list)
    related = Column(JSON, default=list)
    tags = Column(JSON, default=list)
    last_compiled = Column(UTCDateTime, default=utcnow)
    version = Column(Integer, default=1)
    input_hash = Column(String(64), nullable=True)
    file = Column(String(500), nullable=True)
    memory_ids = Column(JSON, default=list)  # facts it was built from, so erasing one reaches the page
    checked_at = Column(UTCDateTime, nullable=True)  # last time its material was looked at


class IndexedDocument(Base):
    """A file whose chunks are in ``items``."""

    __tablename__ = "indexed_documents"

    id = Column(String(36), primary_key=True)
    path = Column(String(500), nullable=False, unique=True)
    title = Column(String(200), nullable=True)
    doc_type = Column(String(50), default="markdown")
    chunk_count = Column(Integer, default=0)
    last_indexed = Column(UTCDateTime, default=utcnow)
    file_hash = Column(String(64), nullable=True)
    file_size = Column(Integer, default=0)
    origin = Column(String(20), default="note", server_default="note", index=True)  # "note" | "wiki"
    file_stamp = Column(String(100), nullable=True)  # size and times, to skip reading an unchanged file


class ConversationLog(Base):
    """Episodic memory — one logged conversation turn."""

    __tablename__ = "conversation_logs"

    id = Column(String(36), primary_key=True)
    session_id = Column(String(36), nullable=False, index=True)
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(UTCDateTime, default=utcnow, index=True)
    summary = Column(Text, nullable=True)
    topics = Column(JSON, default=list)
    outcome = Column(String(20), nullable=True)
    results = Column(JSON, nullable=True)
    consolidated_at = Column(UTCDateTime, nullable=True)


# ─── Search projection ─────────────────────────────────────────────────

# AUTOINCREMENT matters: ids are never reused, so a cached vector can be matched
# to its row by id alone.
_SEARCH_TABLES = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    ref TEXT NOT NULL,
    doc_id TEXT,
    position INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    UNIQUE (kind, ref)
);
CREATE INDEX IF NOT EXISTS ix_items_doc ON items (doc_id, position);
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    title, body, content='items', content_rowid='id', tokenize="porter unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'"
);
CREATE TABLE IF NOT EXISTS vectors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    data BLOB NOT NULL,
    UNIQUE (item_id, model)
);
CREATE INDEX IF NOT EXISTS ix_vectors_kind_model ON vectors (kind, model);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value) WITHOUT ROWID;
INSERT OR IGNORE INTO meta (key, value) VALUES ('vector_rev', 0);
"""

_JSON_WORDS = "COALESCE((SELECT group_concat(value, ' ') FROM json_each(COALESCE({col}, '[]'))), '')"


def _projection(table: str, kind: str, title: str, body: str, watched: str) -> dict[str, str]:
    """Triggers that keep ``items`` equal to a projection of ``table``."""
    return {
        f"{table}_items_ai": f"""
            AFTER INSERT ON {table} BEGIN
                INSERT INTO items (kind, ref, title, body) VALUES ('{kind}', new.id, {title}, {body});
            END""",
        f"{table}_items_ad": f"""
            AFTER DELETE ON {table} BEGIN
                DELETE FROM items WHERE kind = '{kind}' AND ref = old.id;
            END""",
        f"{table}_items_au": f"""
            AFTER UPDATE OF {watched} ON {table} BEGIN
                UPDATE items SET title = {title}, body = {body} WHERE kind = '{kind}' AND ref = new.id;
            END""",
    }


_MEMORY_TITLE = f"COALESCE(new.category, '') || ' ' || {_JSON_WORDS.format(col='new.tags')}"
# Extraction provenance ("from episode 1f3c…") is not something anyone searches for.
_MEMORY_BODY = (
    "new.fact || CASE WHEN COALESCE(new.context, '') = '' "
    "OR COALESCE(new.source, '') IN ('consolidation', 'reflection') "
    "THEN '' ELSE char(10) || new.context END"
)

_TRIGGERS: dict[str, str] = {
    **_projection(
        "memory_facts", "memory", _MEMORY_TITLE, _MEMORY_BODY, "fact, category, tags, context, source"
    ),
    **_projection(
        "conversation_logs", "episode", _JSON_WORDS.format(col="new.topics"), "new.content", "content, topics"
    ),
    **_projection("wiki_pages", "wiki", "new.title", "new.content", "title, content"),
    "items_fts_ai": """
        AFTER INSERT ON items BEGIN
            INSERT INTO items_fts (rowid, title, body) VALUES (new.id, new.title, new.body);
        END""",
    "items_fts_ad": """
        AFTER DELETE ON items BEGIN
            INSERT INTO items_fts (items_fts, rowid, title, body) VALUES ('delete', old.id, old.title, old.body);
            DELETE FROM vectors WHERE item_id = old.id;
        END""",
    "items_fts_au": """
        AFTER UPDATE OF title, body ON items WHEN old.title IS NOT new.title OR old.body IS NOT new.body BEGIN
            INSERT INTO items_fts (items_fts, rowid, title, body) VALUES ('delete', old.id, old.title, old.body);
            INSERT INTO items_fts (rowid, title, body) VALUES (new.id, new.title, new.body);
            DELETE FROM vectors WHERE item_id = old.id
                AND (old.body IS NOT new.body OR old.kind IN ('chunk', 'wiki'));  -- see vectors._text_for
        END""",
    "indexed_documents_items_ad": """
        AFTER DELETE ON indexed_documents BEGIN
            DELETE FROM items WHERE doc_id = old.id;
        END""",
    "vectors_rev_ai": """
        AFTER INSERT ON vectors BEGIN
            UPDATE meta SET value = value + 1 WHERE key = 'vector_rev';
        END""",
    "vectors_rev_ad": """
        AFTER DELETE ON vectors BEGIN
            UPDATE meta SET value = value + 1 WHERE key = 'vector_rev';
        END""",
}

# Rows that exist without a projection: written before the triggers did, or by
# a tool that disabled them. Also what `amnis doctor --fix` runs.
_BACKFILL = [
    ("memory_facts", "memory", _MEMORY_TITLE, _MEMORY_BODY),
    ("conversation_logs", "episode", _JSON_WORDS.format(col="new.topics"), "new.content"),
    ("wiki_pages", "wiki", "new.title", "new.content"),
]


def sync_items(conn: Connection) -> int:
    """Create missing projections and drop orphaned ones. Returns rows changed."""
    changed = 0
    for table, kind, title, body in _BACKFILL:
        changed += conn.exec_driver_sql(
            f"INSERT INTO items (kind, ref, title, body) SELECT '{kind}', new.id, {title}, {body} "
            f"FROM {table} AS new WHERE NOT EXISTS "
            f"(SELECT 1 FROM items i WHERE i.kind = '{kind}' AND i.ref = new.id)"
        ).rowcount
        changed += conn.exec_driver_sql(
            f"DELETE FROM items WHERE kind = '{kind}' AND ref NOT IN (SELECT id FROM {table})"
        ).rowcount
    changed += conn.exec_driver_sql(
        "DELETE FROM items WHERE kind = 'chunk' AND doc_id NOT IN (SELECT id FROM indexed_documents)"
    ).rowcount
    return changed


# ─── Migration ─────────────────────────────────────────────────────────

_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "memory_facts": {
        "wiki_path": "VARCHAR(500)",
        "status": "VARCHAR(12) NOT NULL DEFAULT 'active'",
        "superseded_by": "VARCHAR(36)",
        "valid_from": "DATETIME",
        "valid_to": "DATETIME",
        "updated_at": "DATETIME",
        "decayed_at": "DATETIME",
    },
    "indexed_documents": {"origin": "VARCHAR(20) DEFAULT 'note'", "file_stamp": "VARCHAR(100)"},
    "wiki_pages": {
        "input_hash": "VARCHAR(64)",
        "file": "VARCHAR(500)",
        "memory_ids": "JSON",
        "checked_at": "DATETIME",
    },
    "conversation_logs": {
        "outcome": "VARCHAR(20)",
        "results": "JSON",
        "consolidated_at": "DATETIME",
    },
}


def _user_version(conn: Connection) -> int:
    return int(conn.exec_driver_sql("PRAGMA user_version").scalar() or 0)


def _backup_before_migration(db: Path) -> Path:
    """Copy a pre-0.3 database aside. The caller holds the write lock."""
    target = db.with_name(db.name + ".pre-0.3.bak")
    if target.exists():
        target = db.with_name(f"{db.name}.pre-0.3.{utcnow():%Y%m%d-%H%M%S-%f}.bak")
    _create_private(target)
    with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
    return target


_MIRROR_NAME = re.compile(r"-[0-9a-f]{8}\.md$")


def _drop_copies_of_memories(conn: Connection) -> list[Path]:
    """Remove the second copies of each memory that earlier versions kept.

    0.1 and 0.2 indexed a markdown mirror of every memory as a document (0.1 as
    an ordinary note) and compiled one wiki page per mirror. Memories are now
    searchable directly, and a copy would still answer after ``forget``.
    Returns the files of the dropped pages, to be deleted after the commit.
    """
    facts_dir = Path(config.wiki_facts_dir)
    copies: list[tuple[str, str]] = []
    # 0.2 indexed everything in the wiki directory as "compiled", also pages
    # that somebody wrote. Those stay.
    for doc_id, path in conn.exec_driver_sql(
        "SELECT id, path FROM indexed_documents WHERE origin = 'compiled'"
    ).fetchall():
        if path and os.path.isfile(path) and not is_generated_page(read(path)):
            conn.exec_driver_sql("UPDATE indexed_documents SET origin = 'wiki' WHERE id = ?", (doc_id,))
    for doc_id, path, origin in conn.exec_driver_sql(
        "SELECT id, path, origin FROM indexed_documents"
    ).fetchall():
        file = Path(path or "")
        mirror = _MIRROR_NAME.search(file.name) and (
            file.parent == facts_dir or file.parent.parts[-2:] == ("wiki", "facts")
        )
        if mirror or origin in ("memory", "compiled"):
            copies.append((doc_id, file.stem))
    for doc_id, _ in copies:
        conn.exec_driver_sql("DELETE FROM indexed_documents WHERE id = ?", (doc_id,))

    def plain(title: str) -> str:
        return title.replace("-", " ").replace("_", " ").strip().casefold()

    titles = {plain(stem) for _, stem in copies if _MIRROR_NAME.search(f"{stem}.md")}
    pages = []
    for page_id, title in conn.exec_driver_sql("SELECT id, title FROM wiki_pages").fetchall():
        if plain(title or "") in titles:
            conn.exec_driver_sql("DELETE FROM wiki_pages WHERE id = ?", (page_id,))
            pages.append(Path(config.wiki_dir) / legacy_page_file(title))
    return pages


def _import_legacy_chunks(conn: Connection) -> list[Path]:
    """Carry document chunks over from 0.2's separate ``keyword.db``.

    This keeps documents searchable straight after an upgrade, including ones
    whose file has since gone. Hashes are cleared so the next indexing run
    re-chunks every file that still exists. Returns files to delete afterwards.
    """
    leftover = _drop_copies_of_memories(conn)
    conn.exec_driver_sql("UPDATE indexed_documents SET file_hash = NULL")

    legacy = config.legacy_keyword_db
    if not legacy.is_file():
        return leftover
    try:
        with sqlite3.connect(f"{legacy.resolve().as_uri()}?mode=ro", uri=True) as src:
            rows = src.execute(
                "SELECT source, heading, CAST(chunk_idx AS INTEGER), content FROM keyword_index"
            ).fetchall()
        src.close()
    except sqlite3.Error as exc:
        logger.warning("Could not read the 0.2 keyword index (%s); re-index your notes.", exc)
        return leftover

    docs = dict(conn.exec_driver_sql("SELECT path, id FROM indexed_documents").fetchall())
    seen: set[tuple[str, int]] = set()
    for source, heading, position, content in rows:
        doc_id = docs.get(source)
        if doc_id is None or not content or (doc_id, position) in seen:
            continue
        seen.add((doc_id, position))
        conn.exec_driver_sql(
            "INSERT INTO items (kind, ref, doc_id, position, title, body) VALUES ('chunk', ?, ?, ?, ?, ?)",
            (f"{doc_id}:{position}", doc_id, position, heading or "", content),
        )
    return leftover


def _tidy_labels(conn: Connection) -> None:
    """Give categories and tags the form that filters look for, as every write since 0.3 does."""
    from .memory.store import clean_category, clean_tags

    for memory_id, category, tags in conn.exec_driver_sql(
        "SELECT id, category, tags FROM memory_facts"
    ).fetchall():
        try:
            listed = json.loads(tags or "[]") or []
        except ValueError:
            listed = []
        tidy = (clean_category((category or "")[:50]), json.dumps(clean_tags(listed), ensure_ascii=False))
        if tidy != (category, tags):
            conn.exec_driver_sql(
                "UPDATE memory_facts SET category = ?, tags = ? WHERE id = ?", (*tidy, memory_id)
            )


def _rewrite_file() -> None:
    """Drop the remains of deleted text, which versions before 0.3 left in the file."""
    conn = sqlite3.connect(config.memory_db, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("VACUUM")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError as exc:
        logger.warning("Could not rewrite %s; `VACUUM` it to drop deleted text: %s", config.memory_db, exc)
    finally:
        conn.close()


def _create_schema(engine: Engine) -> None:
    """Create or upgrade the schema. Safe when several processes start at once."""
    with engine.connect() as conn:
        if _user_version(conn) == SCHEMA_VERSION:
            return
        found = _user_version(conn)
        if found > SCHEMA_VERSION:
            raise RuntimeError(
                f"{config.memory_db} was written by a newer Amnis (schema {found}, "
                f"this version supports {SCHEMA_VERSION}). Upgrade Amnis to open it."
            )

    with engine.connect() as conn:
        # Take the write lock first, then look again: another process may have
        # finished the upgrade while this one waited.
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        copy = None
        leftover: list[Path] = []
        try:
            if _user_version(conn) == SCHEMA_VERSION:
                conn.rollback()
                return
            upgrading = "memory_facts" in inspect(conn).get_table_names()
            if upgrading:
                _make_private(Path(config.memory_db))
                copy = _backup_before_migration(Path(config.memory_db))
                logger.warning(
                    "Upgrading %s to schema %d (backup: %s)", config.memory_db, SCHEMA_VERSION, copy
                )
            existing = {
                table: {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})")}
                for table in _ADDED_COLUMNS
            }
            for table, columns in _ADDED_COLUMNS.items():
                for name, ddl in columns.items():
                    if existing[table] and name not in existing[table]:
                        conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            Base.metadata.create_all(conn)
            for table in Base.metadata.sorted_tables:
                for index in table.indexes:
                    index.create(bind=conn, checkfirst=True)
            for statement in _SEARCH_TABLES.split(";\n"):
                if statement.strip():
                    conn.exec_driver_sql(statement)
            for name, body in _TRIGGERS.items():
                conn.exec_driver_sql(f"DROP TRIGGER IF EXISTS {name}")
                conn.exec_driver_sql(f"CREATE TRIGGER {name} {body}")
            sync_items(conn)
            if upgrading:
                leftover = _import_legacy_chunks(conn)
                _tidy_labels(conn)
            conn.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
            conn.commit()
        except BaseException:
            conn.rollback()
            if copy is not None:
                copy.unlink(missing_ok=True)  # the original is unchanged
            raise
    for path in leftover:
        if is_generated_page(read(path)):
            path.unlink(missing_ok=True)
    if upgrading:
        _rewrite_file()


# ─── Engine management ─────────────────────────────────────────────────

_engine: Engine | None = None
_engine_url: str | None = None
_session_factory: sessionmaker | None = None
_engine_lock = threading.RLock()


def _casefold(value):
    return value.casefold() if isinstance(value, str) else value


def _configure_connection(dbapi_conn, _record) -> None:
    # SQLite's own lower() only folds ASCII.
    dbapi_conn.create_function("casefold", 1, _casefold, deterministic=True)
    cursor = dbapi_conn.cursor()
    # Two writers queue instead of failing with "database is locked".
    cursor.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    cursor.execute("PRAGMA synchronous = NORMAL")
    # Overwrite deleted rows with zeros instead of leaving their text in the file.
    cursor.execute("PRAGMA secure_delete = ON")
    cursor.close()


def _create_private(db: Path) -> None:
    """Create a new database readable only by its owner.

    SQLite gives the WAL and shared-memory files the mode of the main file, so
    this has to happen before the first connection.
    """
    make_private_dir(db.parent)
    try:
        os.close(os.open(db, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    except FileExistsError:
        pass


def _make_private(db: Path) -> None:
    """Close an existing database, and its directory if it is ours, to other accounts.

    Done once, while upgrading: earlier versions left both open. Whoever loosens
    the modes afterwards does so on purpose, and ``amnis doctor`` mentions it.
    """
    if db.parent == Path(config.data_dir):
        restrict(db.parent)
    for suffix in ("", "-wal", "-shm"):
        restrict(f"{db}{suffix}")


def _enable_wal(engine: Engine) -> None:
    """Let the dashboard read while an agent writes.

    The mode is stored in the file, so this matters once. SQLite does not apply
    the busy timeout to the switch itself, hence the loop.
    """
    deadline = time.monotonic() + BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            with engine.connect() as conn:
                if conn.exec_driver_sql("PRAGMA journal_mode").scalar() != "wal":
                    conn.exec_driver_sql("PRAGMA journal_mode = WAL")
                return
        except OperationalError as exc:
            if "locked" not in str(exc) or time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def get_engine() -> Engine:
    """The process-wide engine, creating or upgrading the schema on first use."""
    global _engine, _engine_url, _session_factory

    url = str(config.memory_db)
    if _engine is not None and _engine_url == url:
        return _engine

    with _engine_lock:
        if _engine is not None and _engine_url == url:
            return _engine
        if _engine is not None:
            _engine.dispose()
            _engine = None
        db = Path(config.memory_db)
        _create_private(db)
        # A fixed limit would make a burst of requests wait for each other's
        # connections; SQLite connections are cheap, so there is none.
        engine = create_engine(
            URL.create("sqlite", database=url),
            connect_args={"timeout": BUSY_TIMEOUT_MS / 1000},
            max_overflow=-1,
        )
        event.listen(engine, "connect", _configure_connection)
        try:
            _enable_wal(engine)
            _create_schema(engine)
        except BaseException:
            engine.dispose()
            raise
        _session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        _engine_url = url
        _engine = engine
        return engine


def reset_engine() -> None:
    """Drop the cached engine — used by tests and after a config change."""
    global _engine, _engine_url, _session_factory
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _engine_url = None
        _session_factory = None


def read_note(key: str, default):
    """A small piece of state that Amnis keeps between runs."""
    with get_engine().connect() as conn:
        value = conn.exec_driver_sql("SELECT value FROM meta WHERE key = ?", (key,)).scalar()
    return default if value is None else json.loads(value)


def write_note(key: str, value) -> None:
    with get_engine().begin() as conn:
        conn.exec_driver_sql(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, json.dumps(value))
        )


def scrub() -> None:
    """Make what was deleted unrecoverable from the database files.

    Rewrites the keyword index, whose old entries would otherwise stay until a
    later merge, and empties the write-ahead log.
    """
    engine = get_engine()
    with engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO items_fts (items_fts) VALUES ('optimize')")
    checkpoint()


def checkpoint() -> bool:
    """Move the write-ahead log into the main file. False if a reader is in the way."""
    with get_engine().connect() as conn:
        try:
            return conn.exec_driver_sql("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        except OperationalError:
            return False


@atexit.register
def _close_at_exit() -> None:
    """Closing the last connection folds the write-ahead log into ``memory.db``.

    Without this a one-shot command leaves everything it wrote in the log, and a
    copy of ``memory.db`` alone would be empty.
    """
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception:  # noqa: BLE001 - nothing useful can be done while exiting
            logger.debug("Could not close the database cleanly", exc_info=True)


def get_session() -> Session:
    """A fresh session. Prefer ``session_scope()``."""
    get_engine()
    assert _session_factory is not None
    return _session_factory()


@contextmanager
def session_scope(patience_ms: int | None = None) -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception.

    ``patience_ms`` waits less than usual for another writer to finish.
    """
    session = get_session()
    try:
        if patience_ms is not None:
            session.connection().exec_driver_sql(f"PRAGMA busy_timeout = {int(patience_ms)}")
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        if patience_ms is not None:  # the connection goes back to the pool
            session.connection().exec_driver_sql(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        session.close()
