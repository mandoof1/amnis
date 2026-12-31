"""Document indexing and search.

A document is a file on disk; its passages are rows in ``items``. Indexing never
needs the embedding model: passages are stored and keyword-searchable at once,
and vectors are added straight after or, if the model is unavailable, whenever
it next is.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select

from .. import embedding, retrieval, vectors
from ..config import config
from ..database import IndexedDocument, session_scope
from ..database import get_engine as get_db
from ..files import is_generated, make_private_dir
from ..text import digest, snippet
from . import chunking

logger = logging.getLogger(__name__)

ORIGINS = ("note", "wiki")
_MARKDOWN = (".md", ".markdown")
_SKIP_DIRS = {"node_modules", "__pycache__", "site-packages"}
_SEARCH_FILTERS = ("origin", "path_prefix", "file_type")


class RagError(RuntimeError):
    """Indexing or searching documents failed for a reason the caller can act on."""


class NotAllowed(RagError):
    """The caller may not have this file indexed."""


def _stamp(path: Path) -> str | None:
    """What changes whenever a file does, or None if that is not certain.

    A file written within the last moments could change again without a new
    time, so it is read once more next time.
    """
    try:
        found = path.stat()
    except OSError:
        return None
    if time.time() - max(found.st_mtime, found.st_ctime) < 2:
        return None
    settings = f"{chunking.VERSION}:{config.chunk_size}:{config.chunk_overlap}"
    return f"{settings}:{found.st_ino}:{found.st_size}:{found.st_mtime_ns}:{found.st_ctime_ns}"


def _read_text(path: Path) -> str:
    size = path.stat().st_size
    if size > config.max_file_bytes:
        raise RagError(
            f"{path} is {size:,} bytes; the limit is {config.max_file_bytes:,} (AMNIS_MAX_FILE_BYTES)"
        )
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if b"\x00" in raw[:8192]:
        raise RagError(f"{path} looks like a binary file")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("utf-8-sig", errors="replace")
    # One broken byte in a UTF-8 file, or a file in the old encoding of Windows?
    if any(ord(c) > 127 and c != "\ufffd" for c in text):
        return text
    return raw.decode("cp1252", errors="replace")


def _place(path: str | Path) -> Path:
    """Where a file is recorded: under the name it has inside a notes or wiki directory.

    Elsewhere, and for a file that is in none of them, that is where its links lead.
    """
    given = Path(os.path.abspath(Path(path).expanduser()))
    for root in _roots():
        for base in (Path(os.path.abspath(root)), Path(root).resolve()):
            if base in given.parents:
                return Path(root).resolve() / given.relative_to(base)
    return given.resolve()


def _roots() -> list[Path]:
    return [*config.notes_dirs, config.wiki_dir]


def check_allowed(raw_path: str | Path) -> Path:
    """The resolved path if a network client may have it indexed, else ``NotAllowed``.

    Indexing makes a file readable through search. Whoever reaches a server over
    HTTP must not get at the owner's other files that way.
    """
    path = Path(raw_path).expanduser().resolve()
    if config.allow_index_outside_notes or any(Path(r).resolve() in path.parents for r in _roots()):
        return path
    raise NotAllowed(
        "Path is outside the notes and wiki directories. "
        "Set AMNIS_ALLOW_INDEX_OUTSIDE_NOTES=true to permit it."
    )


def _filter(where: dict | None) -> retrieval.Filter | None:
    """Translate a small, safe filter vocabulary into SQL."""
    if not where:
        return None
    unknown = set(where) - set(_SEARCH_FILTERS)
    if unknown:
        raise RagError(
            f"Unknown filter(s): {', '.join(sorted(unknown))}. Supported: {', '.join(_SEARCH_FILTERS)}"
        )
    sql, params = [], []
    if where.get("origin"):
        sql.append("d.origin = ?")
        params.append(str(where["origin"]))
    if where.get("path_prefix"):
        given = Path(str(where["path_prefix"])).expanduser()
        # A relative path is a folder inside one of the notes directories.
        folders = [given] if given.is_absolute() else [Path(root) / given for root in _roots()]
        places = dict.fromkeys(p for f in folders for p in (os.path.normpath(f), str(f.resolve())))
        sql.append("(" + " OR ".join("d.path = ? OR substr(d.path, 1, ?) = ?" for _ in places) + ")")
        for place in places:
            inside = place.rstrip(os.sep) + os.sep
            params += [place, len(inside), inside]
    if where.get("file_type"):
        sql.append("d.doc_type = ?")
        params.append(str(where["file_type"]).lstrip(".").lower())
    if not sql:
        return None
    return retrieval.Filter(
        f"i.doc_id IN (SELECT d.id FROM indexed_documents d WHERE {' AND '.join(sql)})", tuple(params)
    )


class RagEngine:
    # ─── indexing ──────────────────────────────────────────────────────

    def index_file(
        self,
        file_path: str | Path,
        origin: str = "note",
        embed: bool = True,
        listed_as: str | None = None,
    ) -> dict:
        """Index one file. Unchanged files, and files Amnis generated, are skipped.

        ``listed_as`` is the path to record, for a file reached through a link.
        """
        if origin not in ORIGINS:
            raise RagError(f"origin must be one of {', '.join(ORIGINS)}, got {origin!r}")
        path = Path(os.path.abspath(Path(file_path).expanduser()))
        if not path.exists():
            raise RagError(f"File not found: {file_path}")
        if path.is_dir():
            raise RagError(
                f"{file_path} is a folder, not a regular file. Name it in AMNIS_EXTRA_NOTES_DIRS='[\"{path}\"]' and index the notes."
            )
        if not path.is_file():
            raise RagError(f"Not a regular file: {file_path}")
        source = listed_as or str(_place(path))
        path = path.resolve()
        stamp = _stamp(path)
        try:
            text = _read_text(path)
        except OSError as exc:
            raise RagError(f"Could not read {file_path}: {exc}") from exc

        if is_generated(text):
            # Memories and compiled pages are searchable themselves. A second
            # copy would let the wiki cite itself and outlive ``forget``.
            self.delete_source(source)
            return {"file": source, "indexed": 0, "reason": "generated by Amnis", "chunks": 0}
        # Chunking settings are part of the hash: changing them re-chunks files.
        file_hash = digest(chunking.VERSION, str(config.chunk_size), str(config.chunk_overlap), text)
        with session_scope() as session:
            known = session.scalar(select(IndexedDocument).where(IndexedDocument.path == source))
            if known is not None and known.file_hash == file_hash and known.origin == origin:
                known.file_stamp = stamp
                return {"file": source, "indexed": 0, "reason": "unchanged", "chunks": known.chunk_count}

        chunks = chunking.chunk_text(
            text,
            config.chunk_size,
            config.chunk_overlap,
            markdown=path.suffix.lower() in _MARKDOWN,
        )
        with session_scope() as session:
            conn = session.connection()
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            document = session.scalar(select(IndexedDocument).where(IndexedDocument.path == source))
            if document is None:
                document = IndexedDocument(id=str(uuid.uuid4()), path=source)
                session.add(document)
            document.title = Path(source).stem
            document.doc_type = path.suffix.lstrip(".").lower()
            document.chunk_count = len(chunks)
            document.last_indexed = datetime.now(UTC)
            document.file_hash = file_hash
            document.file_stamp = stamp
            document.file_size = path.stat().st_size
            document.origin = origin
            session.flush()
            self._replace_chunks(conn, document.id, Path(source).stem, chunks)

        result = {"file": source, "indexed": len(chunks), "chunks": len(chunks), "origin": origin}
        if not chunks:
            result["reason"] = "empty"
        if embed and chunks:
            self._embed(result)
        return result

    @staticmethod
    def _replace_chunks(conn, doc_id: str, stem: str, chunks: list[chunking.Chunk]) -> None:
        """Update only the passages that changed, so their vectors are reused."""
        old = {
            row[1]: (row[0], row[2], row[3])
            for row in conn.exec_driver_sql(
                "SELECT id, position, title, body FROM items WHERE doc_id = ?", (doc_id,)
            )
        }
        for position, chunk in enumerate(chunks):
            title = f"{stem} > {chunk.heading}" if chunk.heading and chunk.heading != stem else stem
            previous = old.pop(position, None)
            if previous is None:
                conn.exec_driver_sql(
                    "INSERT INTO items (kind, ref, doc_id, position, title, body) "
                    "VALUES ('chunk', ?, ?, ?, ?, ?)",
                    (f"{doc_id}:{position}", doc_id, position, title, chunk.text),
                )
            elif previous[1:] != (title, chunk.text):
                conn.exec_driver_sql(
                    "UPDATE items SET title = ?, body = ? WHERE id = ?", (title, chunk.text, previous[0])
                )
        for item_id, _, _ in old.values():
            conn.exec_driver_sql("DELETE FROM items WHERE id = ?", (item_id,))

    @staticmethod
    def _embed(report: dict, progress=None) -> None:
        try:
            vectors.embed_pending(("chunk",), progress=progress)
        except embedding.EmbeddingError as exc:
            report["warning"] = f"Indexed for keyword search only: {exc}"

    def _files_under(self, root: Path) -> list[Path]:
        """Files to index, including those behind links, each of them once."""
        extensions = set(config.index_extensions)
        found: dict[str, Path] = {}  # by real path, so a link never adds a second copy
        links: list[Path] = []
        visited: set[str] = set()
        queue = [root]
        while queue:
            for folder, dirs, files in os.walk(queue.pop(0)):
                real = os.path.realpath(folder)
                if real in visited:
                    dirs.clear()
                    continue
                visited.add(real)
                here = Path(folder)
                if "pyvenv.cfg" in files:  # a Python environment, whatever it is called
                    dirs.clear()
                    continue
                wanted = [d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS]
                queue += [here / d for d in sorted(wanted) if (here / d).is_symlink()]
                dirs[:] = [d for d in wanted if not (here / d).is_symlink()]
                for name in files:
                    if name.startswith(".") or os.path.splitext(name)[1].lower() not in extensions:
                        continue
                    if (here / name).is_symlink():
                        links.append(here / name)
                    else:
                        found.setdefault(os.path.realpath(here / name), here / name)
        for link in sorted(links):
            found.setdefault(os.path.realpath(link), link)
        return sorted(found.values())

    def _index_tree(self, root: Path, origin: str) -> dict:
        report = {
            "files_indexed": 0,
            "chunks_indexed": 0,
            "total_found": 0,
            "removed": 0,
            "errors": [],
        }
        if not root.is_dir():
            report["errors"].append(f"Not a directory: {root}")
            return report
        root = root.resolve()
        wiki = Path(config.wiki_dir).resolve()
        present: set[str] = set()
        with session_scope() as session:
            unchanged = {
                row.path: (row.file_stamp, row.origin)
                for row in session.execute(
                    select(IndexedDocument.path, IndexedDocument.file_stamp, IndexedDocument.origin).where(
                        IndexedDocument.file_stamp.is_not(None)
                    )
                )
            }
        for path in self._files_under(root):
            # Recorded where it was found, not where a link leads, so that it is
            # dropped when the link goes.
            present.add(str(path))
            try:
                str(path).encode()
            except UnicodeEncodeError:
                report["total_found"] += 1
                report["errors"].append(f"{os.fsencode(path)!r}: the file name is not valid UTF-8; rename it")
                continue
            # The wiki may live inside a notes directory; its pages stay wiki pages.
            kind = "wiki" if wiki in path.parents else origin
            if str(path) in unchanged and unchanged[str(path)] == (_stamp(path), kind):
                report["total_found"] += 1
                continue
            try:
                result = self.index_file(path, origin=kind, embed=False, listed_as=str(path))
            except (RagError, OSError) as exc:
                report["total_found"] += 1
                report["errors"].append(str(exc))
                continue
            if result.get("reason") == "generated by Amnis":
                continue
            report["total_found"] += 1
            if result.get("reason") != "unchanged":
                report["files_indexed"] += 1
                report["chunks_indexed"] += result["indexed"]
        report["removed"] = self._drop_missing(root, present, report)
        return report

    def _drop_missing(self, root: Path, present: set[str], report: dict) -> int:
        """Forget documents whose file under ``root`` has been deleted."""
        prefix = str(root).rstrip(os.sep) + os.sep
        with session_scope() as session:
            gone = [
                path
                for path in session.scalars(select(IndexedDocument.path))
                if path.startswith(prefix) and path not in present and not os.path.exists(path)
            ]
        ours = Path(config.data_dir).resolve() in root.parents
        if gone and not ours and not any(os.scandir(root)):
            # An empty folder outside the data directory is more likely an
            # unmounted drive than someone deleting everything.
            report["errors"].append(
                f"{root} is empty but {len(gone)} documents were indexed from it; keeping them. "
                "If you did delete them, drop each with: amnis unindex <path>"
            )
            return 0
        for path in gone:
            self.delete_source(path)
        return len(gone)

    def index_notes(self, progress=None) -> dict:
        """Index every notes directory, including deletions since the last run."""
        make_private_dir(config.notes_dir)
        total: dict = {}
        for root in config.notes_dirs:
            report = self._index_tree(Path(root), "note")
            for key, value in report.items():
                total[key] = total[key] + value if key in total else value
        outside = self.count_outside()
        if outside:
            total["outside"] = outside
        self._embed(total, progress)
        return total

    def count_outside(self) -> int:
        """Notes that are in none of the notes directories, so nothing keeps them up to date."""
        with session_scope() as session:
            paths = session.scalars(
                select(IndexedDocument.path).where(IndexedDocument.origin == "note")
            ).all()
        roots = [
            os.path.join(form(r), "")
            for r in config.notes_dirs
            for form in (os.path.abspath, os.path.realpath)
        ]
        return sum(not p.startswith(tuple(roots)) for p in paths)

    def delete_folder(self, folder: str) -> int:
        """Remove every document below a folder from the index. Returns the number of documents."""
        prefix = os.path.join(folder, "")
        with session_scope() as session:
            below = [d for d in session.scalars(select(IndexedDocument)) if d.path.startswith(prefix)]
            for document in below:
                session.delete(document)
            return len(below)

    def index_wiki(self, progress=None) -> dict:
        """Index hand-written pages in the wiki directory."""
        root = Path(config.wiki_dir)
        make_private_dir(root)
        report = self._index_tree(root, "wiki")
        self._embed(report, progress)
        return report

    def delete_source(self, source_path: str) -> int:
        """Remove a document and its passages. Returns the number of passages."""
        with session_scope() as session:
            document = session.scalar(select(IndexedDocument).where(IndexedDocument.path == source_path))
            if document is None:
                return 0
            count = (
                session.connection()
                .exec_driver_sql("SELECT COUNT(*) FROM items WHERE doc_id = ?", (document.id,))
                .scalar()
            )
            session.delete(document)
            return int(count or 0)

    # ─── search ────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        limit: int = 5,
        where: dict | None = None,
        mode: retrieval.Mode = "hybrid",
        max_chars: int = 800,
    ) -> list[dict]:
        """Find passages. ``where`` accepts origin, path_prefix, and file_type."""
        hits = retrieval.search(query, kinds=("chunk",), limit=limit, mode=mode, where=_filter(where))
        paths = self._documents({h.doc_id for h in hits if h.doc_id})
        results = []
        for hit in hits:
            document = paths.get(hit.doc_id)
            if document is None:
                continue
            results.append(
                {
                    "content": snippet(hit.body, query, max_chars),
                    "source": document["path"],
                    "heading": hit.title.partition(" > ")[2],
                    "chunk": hit.position,
                    "total_chunks": document["chunks"],
                    "origin": document["origin"],
                    "score": hit.score,
                    "similarity": hit.similarity,
                    "match": hit.match,
                    "relevant": hit.relevant,
                    "near": hit.near,
                }
            )
        return results

    def _documents(self, ids: set[str]) -> dict[str, dict]:
        if not ids:
            return {}
        with session_scope() as session:
            return {
                d.id: {"path": d.path, "chunks": d.chunk_count, "origin": d.origin}
                for d in session.scalars(select(IndexedDocument).where(IndexedDocument.id.in_(ids)))
            }

    def read(self, source: str, chunk: int = 0, window: int = 2) -> dict | None:
        """Passages around one chunk, to read on from a search result."""
        with session_scope() as session:
            document = session.scalar(select(IndexedDocument).where(IndexedDocument.path == source))
            if document is None:
                return None
            window = max(0, min(window, 20))
            rows = (
                session.connection()
                .exec_driver_sql(
                    "SELECT position, title, body FROM items WHERE doc_id = ? AND position BETWEEN ? AND ? "
                    "ORDER BY position",
                    (document.id, chunk - window, chunk + window),
                )
                .fetchall()
            )
            return {
                "source": document.path,
                "total_chunks": document.chunk_count,
                "chunks": [
                    {"chunk": r[0], "heading": r[1].partition(" > ")[2], "content": r[2]} for r in rows
                ],
            }

    def text(self, source: str) -> dict | None:
        """A whole document as it is indexed, put together from its passages.

        Read from the index and not from the disk, so it shows what searches can find.
        """
        with session_scope() as session:
            document = session.scalar(select(IndexedDocument).where(IndexedDocument.path == source))
            if document is None:
                return None
            rows = (
                session.connection()
                .exec_driver_sql(
                    "SELECT position, title, body FROM items WHERE doc_id = ? ORDER BY position",
                    (document.id,),
                )
                .fetchall()
            )
            passages: list[dict] = []
            previous, heading = "", None
            for position, title, body in rows:
                here = title.partition(" > ")[2]
                first, gap, rest = body.partition("\n\n")
                if here == heading and " ".join(previous.split()).endswith(" ".join(first.split())):
                    body = rest if gap else ""  # the overlap with the passage before
                passages.append(
                    {"chunk": position, "heading": here if here != heading else "", "content": body}
                )
                previous, heading = body or previous, here
            return {
                "source": document.path,
                "title": document.title,
                "origin": document.origin,
                "size": document.file_size,
                "last_indexed": document.last_indexed.isoformat() if document.last_indexed else None,
                "passages": passages,
            }

    # ─── inspection ────────────────────────────────────────────────────

    def count_sources(self, origin: str | None = None) -> int:
        with session_scope() as session:
            query = select(func.count()).select_from(IndexedDocument)
            return int(
                session.scalar(query.where(IndexedDocument.origin == origin) if origin else query) or 0
            )

    def sources(self, origin: str | None = None, limit: int = 500, offset: int = 0) -> list[dict]:
        with session_scope() as session:
            query = select(IndexedDocument)
            if origin:
                query = query.where(IndexedDocument.origin == origin)
            rows = session.scalars(query.order_by(IndexedDocument.path).limit(limit).offset(offset))
            return [
                {
                    "id": r.id,
                    "path": r.path,
                    "title": r.title,
                    "chunks": r.chunk_count,
                    "origin": r.origin,
                    "size": r.file_size,
                    "last_indexed": r.last_indexed.isoformat() if r.last_indexed else None,
                }
                for r in rows
            ]

    def links(self) -> list[tuple[str, str]]:
        """``(source_path, target_path)`` for every resolvable ``[[note link]]``."""
        with get_db().connect() as conn:
            documents = conn.exec_driver_sql("SELECT id, path, title FROM indexed_documents").fetchall()
            bodies = conn.exec_driver_sql(
                "SELECT doc_id, body FROM items WHERE kind = 'chunk' AND body LIKE '%[[%'"
            ).fetchall()
        path_of = {d[0]: d[1] for d in documents}
        by_title: dict[str, str] = {}
        for _, path, title in documents:
            by_title.setdefault((title or "").casefold(), path)
        found: dict[tuple[str, str], None] = {}
        for doc_id, body in bodies:
            for target in re.findall(r"\[\[([^\]|#\n]+)", body):
                resolved = by_title.get(target.strip().rsplit("/", 1)[-1].casefold())
                source = path_of.get(doc_id)
                if resolved and source and resolved != source:
                    found[(source, resolved)] = None
        return list(found)

    def stats(self) -> dict:
        with session_scope() as session:
            by_origin = dict(
                session.execute(
                    select(IndexedDocument.origin, func.count()).group_by(IndexedDocument.origin)
                ).all()
            )
            chunks = session.connection().exec_driver_sql("SELECT COUNT(*) FROM items WHERE kind = 'chunk'")
            total_chunks = int(chunks.scalar() or 0)
        semantic = vectors.stats()
        return {
            "total_chunks": total_chunks,
            "unique_sources": sum(by_origin.values()),
            "by_origin": by_origin,
            "embedding_model": semantic["model"],
            "embedding": semantic,
        }


_engine = RagEngine()


def get_engine() -> RagEngine:
    return _engine
