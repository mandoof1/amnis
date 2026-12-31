"""Vector storage and exact nearest-neighbour search on top of SQLite.

Vectors are float32 blobs in the ``vectors`` table. Each process keeps the ones
it has searched in a NumPy matrix and compares ``meta.vector_rev`` — bumped by
triggers on every insert and delete — to know when another process changed
something. A brute-force scan is exact and costs a few milliseconds at the size
of a personal knowledge base (100k vectors ≈ 150 MB of RAM), so there is no
approximate index to build, tune, or corrupt.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import embedding
from .database import get_engine, session_scope

logger = logging.getLogger(__name__)

KINDS = ("memory", "chunk", "wiki", "episode")
_BATCH = 32
_WAITING_BATCH = 8
_PATIENCE = 10.0  # seconds that a search may spend on embedding what is new
_LOCK_PATIENCE_MS = 300  # and on waiting for another program that writes
_BATCH_CHARS = 40_000  # so that a background run can stop within a few seconds
# Longer texts are embedded from their beginning. Averaging a whole pasted log
# into one vector takes minutes and matches nothing; its words stay searchable.
MAX_EMBED_CHARS = 16_000


def _text_for(kind: str, title: str, body: str) -> str:
    # A chunk or page is ambiguous without its heading; a memory's "title" is
    # only its category and tags, which would blur the sentence itself.
    text = f"{title}\n{body}" if kind in ("chunk", "wiki") and title else body
    return text[:MAX_EMBED_CHARS]


# ─── Filling the table ─────────────────────────────────────────────────


# Texts the endpoint would not embed: (model, item id) to when, and why. Trying
# them again on every search would only slow it down.
refused: dict[tuple[str, int], tuple[float, str]] = {}
_REFUSED_SECONDS = 600.0


def _except_refused(model: str) -> str:
    now = time.monotonic()
    ids = [str(i) for (m, i), (at, _) in list(refused.items()) if m == model and now - at < _REFUSED_SECONDS]
    return f" AND i.id NOT IN ({', '.join(ids)})" if ids else ""


def _backlog(kinds: tuple[str, ...]) -> tuple[int, int]:
    """How many items lack a vector for the configured model, and how much text that is."""
    if not embedding.enabled():
        return 0, 0
    marks = ", ".join("?" for _ in kinds)
    with get_engine().connect() as conn:
        count, chars = conn.exec_driver_sql(
            f"SELECT COUNT(*), SUM(MIN(length(i.body), {MAX_EMBED_CHARS})) FROM items i "
            f"WHERE i.kind IN ({marks}) AND NOT EXISTS "
            "(SELECT 1 FROM vectors v WHERE v.item_id = i.id AND v.model = ?)"
            + _except_refused(embedding.model_key()),
            (*kinds, embedding.model_key()),
        ).fetchone()
    return int(count or 0), int(chars or 0)


def pending(kinds: tuple[str, ...] = KINDS) -> int:
    """Items that have no vector for the configured model yet, but can get one."""
    return _backlog(kinds)[0]


def notice(kinds: tuple[str, ...] = KINDS) -> str | None:
    """Why a search may miss things at the moment, or ``None``."""
    if embedding.last_error():
        return (
            f"Search by meaning is not available, so only matching words were found: {embedding.last_error()}"
        )
    waiting = pending(kinds)
    if waiting:
        return f"{waiting} items are not embedded yet, so they were only searched by word."
    return None


def _fitting(texts: list[str], room: int) -> int:
    """How many texts from the start of the list fit into ``room`` characters."""
    for count, text in enumerate(texts):
        room -= len(text)
        if room < 0:
            return count
    return len(texts)


def embed_pending(
    kinds: tuple[str, ...] = KINDS,
    limit: int | None = None,
    progress: Callable[[int], None] | None = None,
    stop: threading.Event | None = None,
    max_chars: int | None = None,
    seconds: float | None = None,
) -> int:
    """Embed items that lack a vector. Raises ``EmbeddingError`` if it cannot.

    ``limit``, ``max_chars`` and ``seconds`` end the run early; at least one
    item is done. ``seconds`` says that somebody waits for it.
    """
    if not embedding.enabled():
        return 0
    model = embedding.model_key()
    waiting = seconds is not None
    started = time.monotonic()
    done = chars = 0
    for kind in kinds:
        last_id = 0
        while not (stop and stop.is_set()):
            size = _BATCH if limit is None else min(_BATCH, limit - done)
            if size <= 0 or (waiting and done and time.monotonic() - started > seconds):
                return done
            if waiting:
                size = min(size, _WAITING_BATCH)
            with get_engine().connect() as conn:
                rows = conn.exec_driver_sql(
                    "SELECT i.id, i.title, i.body FROM items i WHERE i.kind = ? AND i.id > ? AND NOT EXISTS "
                    "(SELECT 1 FROM vectors v WHERE v.item_id = i.id AND v.model = ?)"
                    + _except_refused(model)
                    + " ORDER BY i.id LIMIT ?",
                    (kind, last_id, model, size),
                ).fetchall()
            if not rows:
                break
            texts = [_text_for(kind, r[1], r[2]) for r in rows]
            room = _BATCH_CHARS if max_chars is None else min(_BATCH_CHARS, max_chars - chars)
            fits = _fitting(texts, room)
            if not fits:
                if max_chars is not None and done:
                    return done
                fits = 1
            rows, texts = rows[:fits], texts[:fits]
            chars += sum(map(len, texts))
            last_id = rows[-1][0]
            try:
                matrix = embedding.embed_passages(texts, waiting)
            except embedding.TextRefused:
                rows, matrix = _one_by_one(model, rows, texts, done > 0, waiting)
            if rows:
                _save(model, rows, matrix, _LOCK_PATIENCE_MS if waiting else None)
            done += len(rows)
            if progress:
                progress(done)
    return done


def _one_by_one(
    model: str, rows: list, texts: list[str], sure: bool, waiting: bool
) -> tuple[list, list[np.ndarray]]:
    """Embed what can be, and remember what the endpoint refuses.

    ``sure`` says that it has accepted others. If it has not and refuses the
    first three as well, the texts are not what is wrong.
    """
    accepted, matrix = [], []
    failed = 0
    for row, text in zip(rows, texts, strict=True):
        try:
            matrix.append(embedding.embed_passages([text], waiting)[0])
            accepted.append(row)
        except embedding.TextRefused as exc:
            failed += 1
            if failed == 3 and not accepted and not sure:
                embedding.report_failure(str(exc))
                raise embedding.EmbeddingError(str(exc)) from exc
            refused[(model, row[0])] = (time.monotonic(), str(exc))
    return accepted, matrix


def embed_item(kind: str, ref: str) -> np.ndarray | None:
    """Embed one item immediately, ahead of any backlog, and return its vector."""
    if not embedding.enabled():
        return None
    model = embedding.model_key()
    with get_engine().connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT i.id, i.title, i.body, v.data FROM items i "
            "LEFT JOIN vectors v ON v.item_id = i.id AND v.model = ? WHERE i.kind = ? AND i.ref = ?",
            (model, kind, ref),
        ).fetchone()
    if row is None:
        return None
    item_id, title, body, data = row
    if data is not None:
        return np.frombuffer(data, dtype=np.float32)
    try:
        vector = embedding.embed_passages([_text_for(kind, title, body)], waiting=True)[0]
    except embedding.TextRefused as exc:
        refused[(model, item_id)] = (time.monotonic(), str(exc))
        raise
    refused.pop((model, item_id), None)
    _save(model, [(item_id, title, body)], [vector])
    return vector


def _save(model: str, rows, matrix, patience_ms: int | None = None) -> None:
    _check_size(len(matrix[0]))
    with session_scope(patience_ms) as session:
        conn = session.connection()
        # Two agents may use different models on one store, so a vector only
        # replaces the one from the same model.
        for (item_id, title, body), vector in zip(rows, matrix, strict=True):
            conn.exec_driver_sql("DELETE FROM vectors WHERE item_id = ? AND model = ?", (item_id, model))
            # The text may have been edited while it was being embedded; storing
            # that vector would pin the old meaning to the new text.
            conn.exec_driver_sql(
                "INSERT INTO vectors (item_id, kind, model, data) SELECT id, kind, ?, ? FROM items "
                "WHERE id = ? AND title = ? AND body = ?",
                (model, vector.tobytes(), item_id, title, body),
            )


_known_size: dict[tuple[str, str], int] = {}


def _check_size(dimension: int) -> None:
    """Drop vectors of the configured model that cannot be compared with its current ones.

    An endpoint can start serving another model under the same name. The items
    then count as pending and are embedded again.
    """
    key = (str(get_engine().url), embedding.model_key())
    if _known_size.get(key) == dimension:
        return
    other = (key[1], dimension * 4)
    with get_engine().connect() as conn:  # a search must not wait for whoever is writing
        found = conn.exec_driver_sql(
            "SELECT 1 FROM vectors WHERE model = ? AND length(data) <> ? LIMIT 1", other
        ).scalar()
    dropped = 0
    if found:
        with get_engine().begin() as conn:
            dropped = conn.exec_driver_sql(
                "DELETE FROM vectors WHERE model = ? AND length(data) <> ?", other
            ).rowcount
    _known_size[key] = dimension
    if dropped:
        logger.warning(
            "%s now returns vectors of size %d; %d items will be embedded again",
            key[1],
            dimension,
            dropped,
        )


def discard_all() -> int:
    """Drop every vector of the configured model, so that all items are embedded again."""
    with get_engine().begin() as conn:
        return conn.exec_driver_sql("DELETE FROM vectors WHERE model = ?", (embedding.model_key(),)).rowcount


def discard_other_models() -> int:
    """Drop vectors made by models other than the configured one."""
    with get_engine().begin() as conn:
        return conn.exec_driver_sql("DELETE FROM vectors WHERE model <> ?", (embedding.model_key(),)).rowcount


class Backfill:
    """At most one background thread that embeds whatever is pending."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="amnis-embed", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        try:
            count = embed_pending(stop=self._stop)
            if count:
                logger.info("Embedded %d pending items", count)
        except embedding.EmbeddingError as exc:
            logger.info("Embedding postponed: %s", exc)
        except Exception:
            logger.exception("Background embedding failed")

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout)


backfill = Backfill()
# Exiting while the runtime is in the middle of a batch aborts the process.
atexit.register(backfill.stop)

# Servers set this so a large backlog is embedded in the background. One-shot
# CLI commands leave it off: a daemon thread would die with the process.
run_in_background = False
SYNC_LIMIT = 32
SYNC_CHARS = 40_000  # two to three seconds of work on a laptop


def catch_up(kinds: tuple[str, ...]) -> None:
    """Embed a small backlog now; hand a large one to the background thread.

    Raises ``OperationalError`` if the vectors could not be stored at present.
    """
    waiting, chars = _backlog(kinds)
    if not waiting:
        return
    if run_in_background and (waiting > SYNC_LIMIT or chars > SYNC_CHARS):
        backfill.start()
        return
    with session_scope(_LOCK_PATIENCE_MS) as session:  # find out before doing the work
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
    embed_pending(kinds, limit=SYNC_LIMIT, max_chars=SYNC_CHARS, seconds=_PATIENCE)


def embed_later() -> None:
    """In a server, embed what is new in the background instead of on the next search."""
    if run_in_background and embedding.enabled() and not embedding.last_error():
        backfill.start()


# ─── Searching ─────────────────────────────────────────────────────────


@dataclass
class _Matrix:
    row_ids: np.ndarray
    item_ids: np.ndarray
    data: np.ndarray


class VectorIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, str] | None = None
        self._rev: dict[str, int] = {}
        self._cache: dict[str, _Matrix] = {}

    def reset(self) -> None:
        with self._lock:
            self._key = None
            self._rev.clear()
            self._cache.clear()

    def _sync(self, kind: str) -> _Matrix:
        engine = get_engine()
        key = (str(engine.url), embedding.model_key())
        if key != self._key:
            self._rev.clear()
            self._cache.clear()
            self._key = key

        with engine.connect() as conn:
            rev = int(conn.exec_driver_sql("SELECT value FROM meta WHERE key = 'vector_rev'").scalar() or 0)
            cached = self._cache.get(kind)
            if cached is not None and self._rev.get(kind) == rev:
                return cached
            wanted = np.fromiter(
                (
                    r[0]
                    for r in conn.exec_driver_sql(
                        "SELECT id FROM vectors WHERE kind = ? AND model = ? ORDER BY id", (kind, key[1])
                    )
                ),
                dtype=np.int64,
            )
            have = cached.row_ids if cached is not None else np.zeros(0, dtype=np.int64)
            fresh = np.setdiff1d(wanted, have)
            rows = []
            if len(fresh):
                rows = conn.exec_driver_sql(
                    "SELECT id, item_id, data FROM vectors WHERE kind = ? AND model = ? AND id >= ? ORDER BY id",
                    (kind, key[1], int(fresh[0])),
                ).fetchall()
                known = set(have.tolist())
                rows = [r for r in rows if r[0] not in known]

        matrix = self._merge(cached, wanted, rows)
        self._cache[kind] = matrix
        self._rev[kind] = rev
        return matrix

    @staticmethod
    def _merge(cached: _Matrix | None, wanted: np.ndarray, rows: list) -> _Matrix:
        parts_row, parts_item, parts_data = [], [], []
        if rows and cached is not None and cached.data.shape[1] * 4 != len(rows[0][2]):
            cached = None  # the model changed its vector size; see _check_size()
        if cached is not None and len(cached.row_ids):
            keep = np.isin(cached.row_ids, wanted)
            if keep.any():
                parts_row.append(cached.row_ids[keep])
                parts_item.append(cached.item_ids[keep])
                parts_data.append(cached.data[keep])
        if rows:
            parts_row.append(np.array([r[0] for r in rows], dtype=np.int64))
            parts_item.append(np.array([r[1] for r in rows], dtype=np.int64))
            parts_data.append(np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows]))
        if not parts_row:
            empty = np.zeros(0, dtype=np.int64)
            return _Matrix(empty, empty, np.zeros((0, 0), dtype=np.float32))
        return _Matrix(np.concatenate(parts_row), np.concatenate(parts_item), np.concatenate(parts_data))

    def similarities(self, kind: str, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(item_ids, cosine)`` for every vector of a kind, unsorted."""
        _check_size(len(query))
        with self._lock:
            matrix = self._sync(kind)
        if not len(matrix.item_ids):
            return matrix.item_ids, np.zeros(0, dtype=np.float32)
        return matrix.item_ids, matrix.data @ query

    def matrix(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """``(item_ids, vectors)`` for bulk comparisons."""
        with self._lock:
            matrix = self._sync(kind)
        return matrix.item_ids, matrix.data


index = VectorIndex()


def stats() -> dict:
    with get_engine().connect() as conn:
        rows = conn.exec_driver_sql(
            "SELECT kind, COUNT(*) FROM vectors WHERE model = ? GROUP BY kind", (embedding.model_key(),)
        ).fetchall()
    report = {
        "backend": embedding.config.embedding_backend,
        "model": embedding.model_key() if embedding.enabled() else None,
        "vectors": {kind: count for kind, count in rows},
        "pending": pending(),
    }
    if embedding.last_error():
        report["error"] = embedding.last_error()
    if refused:
        report["refused"] = {"items": len(refused), "reason": next(reversed(refused.values()))[1]}
    return report
