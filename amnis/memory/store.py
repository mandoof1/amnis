"""The fact store: remember, recall, revise, forget.

Two rules shape this module:

* **Nothing is lost by accident.** Edits keep the previous version, a fact that
  is replaced is marked ``superseded`` rather than deleted, and every automatic
  clean-up archives instead of deleting. ``forget()`` is the one operation that
  really erases, because that is what the word promises.
* **The caller is told what is already known.** ``store()`` recognises an exact
  repeat and reinforces it, and reports similar facts so the agent — which can
  actually judge whether "moved to Hamburg" replaces "lives in Berlin" — can
  pass ``supersedes``.
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import func, or_, select
from sqlalchemy.exc import OperationalError

from .. import embedding, files, retrieval, vectors
from ..config import config
from ..database import ConversationLog, MemoryFact, MemoryRevision, get_engine, scrub, session_scope
from ..files import make_private_dir, write_private
from ..text import content_words, coverage, normalise, snippet

logger = logging.getLogger(__name__)

CATEGORIES = ("preference", "fact", "event", "procedure", "concept", "theme", "meta", "general")

# Facts written by a person are never touched by automatic clean-up.
USER_SOURCES = ("manual", "cli", "web-ui")
# Facts Amnis derived by itself; only these lose confidence with time.
DERIVED_SOURCES = ("consolidation", "reflection", "auto-extracted")

MAX_FACT_CHARS = 20_000
_REVISED_FIELDS = (
    "fact",
    "category",
    "importance",
    "source",
    "confidence",
    "tags",
    "context",
    "expiry",
    "status",
    "superseded_by",
    "valid_from",
    "valid_to",
)
_TIME_FIELDS = ("expiry", "valid_from", "valid_to")
_REWOUND_FIELDS = ("fact", "category", "importance", "confidence", "tags", "context")


# ─── Input cleaning ────────────────────────────────────────────────────


def _storable(text: str) -> str:
    """Half of a surrogate pair, as language models sometimes return, cannot be written to a database."""
    return text.encode("utf-8", "replace").decode("utf-8")


def clean_category(value: str | None) -> str:
    """Categories are free-form slugs; ``CATEGORIES`` are only the suggestions."""
    slug = re.sub(r"[^\w-]+", "-", (value or "general").strip().lower()).strip("-")
    if not slug:
        return "general"
    if len(slug) > 50:
        raise ValueError("category must be at most 50 characters")
    return slug


def clean_tags(tags: Iterable[str] | None) -> list[str]:
    seen: dict[str, str] = {}
    if isinstance(tags, str):
        tags = tags.split(",")
    for tag in tags or []:
        text = re.sub(r"\s+", " ", _storable(str(tag))).strip().lstrip("#")[:64]
        if text:
            seen.setdefault(text.casefold(), text)
    return list(seen.values())


def clean_fact(fact: str | None) -> str:
    text = _storable(fact or "").strip()
    if not text:
        raise ValueError("fact must not be empty")
    if len(text) > MAX_FACT_CHARS:
        raise ValueError(
            f"fact is {len(text)} characters; the limit is {MAX_FACT_CHARS}. "
            "Save long material as a note and index it instead."
        )
    return text


def parse_time(value: str | datetime | None, name: str = "time", end_of_day: bool = False) -> datetime | None:
    """An aware UTC time from ISO-8601 text; a value without a zone is UTC.

    ``end_of_day`` reads a bare date as the last moment of that day, which is
    what "until the 5th" means.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            value = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"{name} must be an ISO-8601 date or time, got {value!r}") from exc
        if end_of_day and re.fullmatch(r"\d{4}-?\d{2}-?\d{2}", text):
            value += timedelta(days=1, microseconds=-1)
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _sql_time(value: datetime) -> str:
    """The text form SQLAlchemy stores datetimes in, for raw comparisons."""
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")


def resolve_id(memory_id: str) -> str | None:
    """Full id for an id or an unambiguous prefix of at least 6 characters."""
    memory_id = (memory_id or "").strip()
    if not memory_id:
        return None
    with session_scope() as session:
        if session.get(MemoryFact, memory_id) is not None:
            return memory_id
        if len(memory_id) < 6 or not re.fullmatch(r"[\w-]+", memory_id):
            return None
        found = session.scalars(
            select(MemoryFact.id).where(MemoryFact.id.startswith(memory_id, autoescape=True)).limit(2)
        ).all()
    if len(found) > 1:
        raise ValueError(f"id prefix {memory_id!r} is ambiguous; use more characters")
    return found[0] if found else None


# ─── Markdown mirror ───────────────────────────────────────────────────


def _mirror_name(fact: str, memory_id: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", fact.lower())
    slug = re.sub(r"[\s_]+", "-", slug.strip())[:60].strip("-") or "memory"
    return f"{slug}-{memory_id[:8]}.md"


def _delete_mirrors(memory_ids: Iterable[str], keep: str | None = None) -> None:
    """Delete the markdown files of these memories, except the one called ``keep``.

    They are found by the id in their name and text, not by ``wiki_path``: that is
    missing for facts from 0.1, wrong after the data directory has moved, and data
    that must not decide which file on disk is deleted.
    """
    wanted = {memory_id[:8]: memory_id for memory_id in memory_ids}
    if not wanted:
        return
    try:
        names = os.listdir(config.wiki_facts_dir)
    except OSError:
        return  # none were ever written
    for name in names:
        stem, extension = os.path.splitext(name)
        memory_id = wanted.get(stem[-8:]) if extension == ".md" and stem[-9:-8] == "-" else None
        if memory_id is None or name == keep:
            continue
        path = Path(config.wiki_facts_dir) / name
        try:
            written_for = files.mirrored_id(path.read_text(encoding="utf-8", errors="replace"))
            if written_for is None or memory_id.startswith(written_for):
                path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Could not delete %s: %s", path, exc)


def _delete_moved_mirror(memory_id: str, recorded: str) -> bool:
    """Delete a mirror written before the wiki directory was changed. False if it is still there.

    The recorded path alone is no reason to delete a file: it has to say that it is this mirror.
    """
    path = Path(recorded)
    try:
        if not path.is_file():
            return True
        text = path.read_text(encoding="utf-8", errors="replace")
        written_for = files.mirrored_id(text)
        if not files.is_generated_mirror(text) or not memory_id.startswith(written_for or "-"):
            return True  # another file has taken that name
        path.unlink()
        return True
    except OSError as exc:
        logger.warning("Could not delete %s: %s", path, exc)
        return False


def _write_mirror(memory: dict, new: bool = False) -> None:
    """Keep one readable markdown file per active memory. Best effort."""
    if not config.mirror_memories:
        if not new:
            _delete_mirrors([memory["id"]])  # from when it was on; it would go out of date
        return
    previous = memory.get("wiki_path")
    path = str(Path(config.wiki_facts_dir) / _mirror_name(memory["fact"], memory["id"]))
    title = memory["fact"].splitlines()[0][:120]
    lines = [
        f"# {title}",
        "",
        memory["fact"],
        "",
        *([f"> {memory['context']}", ""] if memory.get("context") else []),
        f"- Category: {memory['category']}",
        f"- Importance: {memory['importance']}/10",
        f"- Tags: {', '.join(memory['tags']) or 'none'}",
        f"- Source: {memory['source'] or 'unknown'}",
        f"- Recorded: {(memory['timestamp'] or '')[:16]}",
        f"- Memory ID: {memory['id']}",
        "",
        "*Written by Amnis from the memory store; edits here are not read back.*",
        "",
    ]
    try:
        make_private_dir(config.wiki_facts_dir)
        write_private(path, "\n".join(lines))
    except OSError as exc:
        logger.warning("Could not write %s: %s", path, exc)
        return
    if path != previous:
        if not new:  # the name repeats the fact, so it changes with it
            _delete_mirrors([memory["id"]], keep=Path(path).name)
        with session_scope() as session:
            row = session.get(MemoryFact, memory["id"])
            if row is not None:
                row.wiki_path = path
        memory["wiki_path"] = path


# ─── Revisions ─────────────────────────────────────────────────────────


def _snapshot(entry: MemoryFact) -> dict:
    state = {name: getattr(entry, name) for name in _REVISED_FIELDS}
    for name in _TIME_FIELDS:
        state[name] = state[name].isoformat() if state[name] else None
    return state


def record_revision(session, entry: MemoryFact, action: str, note: str | None = None) -> None:
    session.add(
        MemoryRevision(
            memory_id=entry.id, action=action, before=_snapshot(entry), note=note, at=datetime.now(UTC)
        )
    )


def retire(
    session,
    entry: MemoryFact,
    status: str,
    note: str | None = None,
    superseded_by: str | None = None,
    until: datetime | None = None,
) -> None:
    """Take a fact out of recall without deleting it. It held true ``until`` then, or now."""
    now = datetime.now(UTC)
    if _is_upcoming(entry, now):
        twin = superseded_by if status == "archived" else None
        _call_off(session, entry, twin, now)
    record_revision(session, entry, "supersede" if status == "superseded" else "archive", note)
    entry.status = status
    entry.superseded_by = superseded_by
    entry.valid_to = min(filter(None, (entry.valid_to, until or now)))
    entry.updated_at = now


def _call_off(session, entry: MemoryFact, twin: str | None, now: datetime) -> None:
    """What a fact was going to replace stays true if that fact is retired before it begins.

    Unless it was merged into a ``twin``, which then takes over at the same time.
    """
    for old in session.scalars(
        select(MemoryFact).where(MemoryFact.superseded_by == entry.id, MemoryFact.status == "active")
    ):
        if twin and old.id != twin:
            old.superseded_by, old.updated_at = twin, now
            continue
        record_revision(session, old, "update", "its replacement was called off")
        old.superseded_by, old.valid_to, old.updated_at = None, None, now


# ─── Write ─────────────────────────────────────────────────────────────


def _find_exact(session, fact: str) -> MemoryFact | None:
    wanted = normalise(fact)
    rows = session.execute(
        select(MemoryFact.id, MemoryFact.fact).where(
            MemoryFact.status == "active", func.length(MemoryFact.fact) >= len(wanted) // 2
        )
    )
    for memory_id, text in rows:
        if normalise(text) == wanted:
            return session.get(MemoryFact, memory_id)
    return None


def store(
    fact: str,
    category: str = "general",
    importance: int = 5,
    source: str = "manual",
    tags: list | None = None,
    context: str | None = None,
    confidence: float = 1.0,
    expiry: str | datetime | None = None,
    supersedes: list[str] | None = None,
    valid_from: str | datetime | None = None,
    find_similar: bool = True,
) -> dict:
    """Remember a fact.

    The result carries ``result``: ``"created"``, or ``"reinforced"`` when the
    same fact was already active (its tags are merged and its confidence raised
    instead of storing a twin). ``similar`` lists existing facts close enough
    that one may be outdated.
    """
    fact = clean_fact(fact)
    category = clean_category(category)
    tags = clean_tags(tags)
    importance = int(_clamp(int(importance), 1, 10))
    confidence = float(_clamp(float(confidence), 0.0, 1.0))
    expiry_at = parse_time(expiry, "expiry", end_of_day=True)
    starts_at = parse_time(valid_from, "valid_from")
    _check_dates(starts_at, expiry_at)

    replaced: list[str] = []
    for ref in supersedes or []:
        full = resolve_id(ref)
        if full is None:
            raise ValueError(f"supersedes: no memory with id {ref!r}")
        if full not in replaced:
            replaced.append(full)

    now = datetime.now(UTC)
    if starts_at and starts_at > now and starts_at.date() == datetime.now().date():
        starts_at = now  # "today", said east of Greenwich before midnight there
    revived: list[dict] = []
    with session_scope() as session:
        # Serialise writers before looking for a twin; otherwise two agents
        # remembering the same thing at once would each find none.
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        settled = _settle(session, now)
        session.flush()
        entry = _find_exact(session, fact)
        if entry is not None:
            outcome = "reinforced"
            record_revision(session, entry, "reinforce")
            entry.tags = clean_tags([*(entry.tags or []), *tags])
            entry.importance = max(entry.importance or 1, importance)
            entry.confidence = min(1.0, max(entry.confidence or 0.0, confidence) + 0.05)
            # A date or context given now is the latest word on it. Saying the
            # fact again without one changes nothing.
            if context and not (entry.context and source == "consolidation"):
                entry.context = context
            entry.last_accessed = now
            entry.updated_at = now
            if starts_at is not None:
                revived = _move_start(session, entry, starts_at, now)
                settled += _settle(session, now)
            # Except for an expiry that has already passed.
            if expiry_at is not None or (entry.expiry and entry.expiry <= now):
                entry.expiry = expiry_at
            if entry.category == "general":
                entry.category = category
            # Hearing it from the user outranks having inferred it.
            if source in USER_SOURCES or entry.source in DERIVED_SOURCES:
                entry.source = source
        else:
            outcome = "created"
            entry = MemoryFact(
                id=str(uuid.uuid4()),
                fact=fact,
                category=category,
                importance=importance,
                source=(source or "manual")[:200],
                tags=tags,
                context=context or None,
                confidence=confidence,
                timestamp=now,
                last_accessed=now,
                access_count=0,
                expiry=expiry_at,
                valid_from=starts_at,
                status="active",
            )
            session.add(entry)
            session.flush()

        superseded, replaced_later, still_active = [], [], {}
        for old in session.scalars(select(MemoryFact).where(MemoryFact.id.in_(replaced))):
            if old.id == entry.id:
                continue
            if old.status == "superseded":
                successor = _active_successor(session, old)
                if successor is not None and successor.id not in (entry.id, *replaced):
                    still_active[successor.id] = successor.fact
                if old.superseded_by:
                    continue  # what replaced it then stays on record
            if starts_at and starts_at > now and old.status == "active":
                record_revision(session, old, "supersede", "a newer fact takes over later")
                old.superseded_by, old.valid_to, old.updated_at = entry.id, starts_at, now
                replaced_later.append(old.id)
                continue
            retire(
                session,
                old,
                "superseded",
                "replaced by a newer fact",
                superseded_by=entry.id,
                until=starts_at,
            )
            superseded.append(old.id)
        session.flush()
        result = _fact_to_dict(entry)

    _write_mirror(result, new=outcome == "created")
    _delete_mirrors([*settled, *superseded])
    for memory in revived:
        if memory["id"] not in superseded:
            _write_mirror(memory)

    result["result"] = outcome
    if superseded:
        result["superseded"] = superseded
    if replaced_later:
        result["superseded_later"] = replaced_later
    if expiry_at and expiry_at <= now and result["expiry"]:
        result["warning"] = "This has already expired, so only a recall with as_of will find it."
    if still_active:
        result["warning"] = (
            "What this supersedes had already been replaced by another fact, which is still active: "
            + "; ".join(f"{fact[:200]} (id {i})" for i, fact in still_active.items())
        )
    try:
        vector = vectors.embed_item("memory", result["id"])
        if vector is not None and find_similar and outcome == "created":
            similar = _similar(vector, exclude={result["id"], *replaced})
            if similar:
                result["similar"] = similar
    except embedding.EmbeddingError as exc:
        logger.debug("Stored %s without a vector: %s", result["id"], exc)
    return result


def _similar(vector: np.ndarray, exclude: set[str], limit: int = 3) -> list[dict]:
    ids, sims = vectors.index.similarities("memory", vector)
    close = [i for i in np.argsort(-sims) if sims[i] >= embedding.spec().similar]
    close = close[: limit + len(exclude) + 5]
    if not close:
        return []
    by_item = {int(ids[i]): float(sims[i]) for i in close}
    marks = ", ".join("?" for _ in by_item)
    with get_engine().connect() as conn:
        rows = conn.exec_driver_sql(
            f"SELECT i.id, m.id, m.fact FROM items i JOIN memory_facts m ON m.id = i.ref "
            f"WHERE i.id IN ({marks}) AND m.status = 'active'",
            tuple(by_item),
        ).fetchall()
    found = [
        {"id": r[1], "fact": r[2][:300], "similarity": round(by_item[r[0]], 3)}
        for r in rows
        if r[1] not in exclude
    ]
    return sorted(found, key=lambda f: -f["similarity"])[:limit]


def update(memory_id: str, **fields) -> dict | None:
    """Edit a memory in place; the previous version stays in its history.

    Pass only what should change. ``None`` clears ``context``, ``expiry`` and
    ``valid_from``.
    """
    clearable = {"context", "expiry", "valid_from"}
    unknown = set(fields) - clearable - {"fact", "category", "importance", "source", "tags", "confidence"}
    if unknown:
        raise ValueError(f"Unknown field(s): {', '.join(sorted(unknown))}")

    cleaned: dict = {}
    for key, value in fields.items():
        if value is None and key not in clearable | {"tags"}:
            raise ValueError(f"{key} cannot be empty")
        if key == "fact":
            value = clean_fact(value)
        elif key == "category":
            value = clean_category(value)
        elif key == "importance":
            value = int(_clamp(int(value), 1, 10))
        elif key == "confidence":
            value = float(_clamp(float(value), 0.0, 1.0))
        elif key == "tags":
            value = clean_tags(value)
        elif key == "expiry":
            value = parse_time(value, "expiry", end_of_day=True)
        elif key == "valid_from":
            value = parse_time(value, "valid_from")
        elif key == "context":
            value = value or None
        cleaned[key] = value

    full = resolve_id(memory_id)
    if full is None:
        return None
    with session_scope() as session:
        entry = session.get(MemoryFact, full)
        if entry is None:
            return None
        now = datetime.now(UTC)
        changed = {k: v for k, v in cleaned.items() if getattr(entry, k) != v}
        revived: list[dict] = []
        settled: list[str] = []
        if changed.keys() & {"valid_from", "expiry"}:
            _check_dates(changed.get("valid_from", entry.valid_from), changed.get("expiry", entry.expiry))
        if changed:
            record_revision(session, entry, "update")
            if "valid_from" in changed:
                revived = _move_start(session, entry, changed["valid_from"], now)
                settled = _settle(session, now)
            for key, value in changed.items():
                setattr(entry, key, value)
            entry.updated_at = now
            session.flush()
        result = _fact_to_dict(entry)

    if changed and result["status"] == "active":
        _write_mirror(result)
    for memory in revived:
        _write_mirror(memory)
    _delete_mirrors(settled)
    if "fact" in changed or "context" in changed:
        try:
            vectors.embed_item("memory", full)
        except embedding.EmbeddingError as exc:
            logger.debug("Updated %s without a vector: %s", full, exc)
    return result


def forget(memory_id: str) -> dict | None:
    """Erase a memory, or a logged conversation turn, for good. ``None`` if the id is unknown.

    With a memory goes its history, its vector, its markdown mirror, and the
    wiki pages built from it. See ``erase()`` for what the report says.
    """
    from . import episodic

    full = resolve_id(memory_id)
    if full is None:
        return episodic.forget_turn(memory_id)
    report = erase([full])
    return report if report["erased"] else None


def erase(memory_ids: Iterable[str], look_elsewhere: bool = True) -> dict:
    """Delete facts for good, along with the duplicates once merged into them.

    A twin left behind in the archive would still hold what was to be forgotten.
    What was said elsewhere is not Amnis's to delete, so the report names it
    instead: ``earlier_versions`` are facts these had replaced, and ``still_in``
    lists conversation turns, documents, other memories, and old copies of the
    database that say, or may say, the same.
    """
    requested = list(dict.fromkeys(memory_ids))
    texts: dict[str, None] = {}
    erased: list[str] = []
    no_theme: list[str] = []
    mirrors: dict[str, str] = {}
    with session_scope() as session:
        doomed, latest = list(requested), requested
        while latest:  # a twin may have absorbed others before it was merged itself
            twins = session.scalars(
                select(MemoryFact.id).where(
                    MemoryFact.superseded_by.in_(latest), MemoryFact.status == "archived"
                )
            ).all()
            latest = [t for t in twins if t not in doomed]
            doomed += latest
        earlier = [
            {"id": row.id, "fact": row.fact[:300]}
            for row in session.scalars(
                select(MemoryFact).where(MemoryFact.superseded_by.in_(doomed), MemoryFact.id.not_in(doomed))
            )
        ]
        for memory_id in doomed:
            entry = session.get(MemoryFact, memory_id)
            if entry is None:
                continue
            erased.append(memory_id)
            if entry.wiki_path:
                mirrors[memory_id] = entry.wiki_path
            if entry.category == "theme" and entry.context:
                no_theme.append(entry.context)
            texts[entry.fact] = None
            revisions = session.query(MemoryRevision).filter(MemoryRevision.memory_id == memory_id)
            texts.update(dict.fromkeys(r.before["fact"] for r in revisions if (r.before or {}).get("fact")))
            revisions.delete()
            replaced = session.query(MemoryFact).filter(MemoryFact.superseded_by == memory_id)
            # A replacement that is not coming any more ends nothing.
            replaced.filter(MemoryFact.status == "active").update({MemoryFact.valid_to: None})
            replaced.update({MemoryFact.superseded_by: None})
            session.delete(entry)
    report: dict = {"erased": len(set(erased) & set(requested))}
    if not erased:
        return report
    _delete_mirrors(erased)
    left = [path for i, path in mirrors.items() if not _delete_moved_mirror(i, path)]
    if no_theme:
        from .consolidation import remember_no_theme

        remember_no_theme(no_theme)  # or the same facts would lead to it again

    from ..wiki.compiler import get_compiler

    pages = get_compiler().forget_memories(erased, texts)
    scrub()
    if pages:
        report["wiki_pages"] = pages
    if earlier:
        report["earlier_versions"] = earlier
    if look_elsewhere:
        elsewhere = _mentions(texts, {m["id"] for m in earlier}, erased)
        if left:
            elsewhere["files"] = list(dict.fromkeys([*elsewhere.get("files", []), *left]))
        if elsewhere:
            report["still_in"] = elsewhere
    return report


_LISTED = 20


def _gist(text: str) -> str:
    """What a fact says, without the words that every fact has."""
    # Consolidation wraps what the user said in this phrase.
    said = re.sub(r"^User said: “(.*)”$", r"\1", text.strip(), flags=re.S)
    return re.sub(r"\b[Uu]ser(?:['’]s)?\b", " ", said).strip() or said


def _mentions(texts: Iterable[str], listed: set[str], erased: Iterable[str] = ()) -> dict:
    """What else is stored that says the same as erased facts, or was concluded from them.

    Agents write facts in their own words, so besides the exact words this
    lists what a search for the fact finds. Whoever asked has to judge.
    """
    names = {"episode": "conversations", "chunk": "documents", "memory": "memories"}
    found: dict[str, dict[str, dict | None]] = {name: {} for name in names.values()}

    def add(kind: str, ref: str, path: str | None, body: str, query: str) -> None:
        if ref in listed:
            return
        entries, key = found[names[kind]], path if kind == "chunk" else ref
        if key not in entries:
            entry = {"path": path} if kind == "chunk" else {"id": ref}
            shown = len(entries) < _LISTED
            entries[key] = {**entry, "text": snippet(body, query, 160)} if shown else None

    for text in texts:
        said = re.sub(r"^User said: “(.*)”$", r"\1", text.strip(), flags=re.S)
        about = _gist(text)
        hits = [
            hit
            for kind in names
            for hit in retrieval.search(about, (kind,), limit=5, allow_rerank=False)
            if hit.relevant or coverage(about, hit.body) >= 0.5
        ]
        with get_engine().connect() as conn:
            if len(said) >= 4:
                for row in conn.exec_driver_sql(
                    "SELECT i.kind, i.ref, d.path, i.body FROM items i "
                    "LEFT JOIN indexed_documents d ON d.id = i.doc_id "
                    "WHERE i.kind IN ('episode', 'chunk', 'memory') AND instr(casefold(i.body), ?) > 0",
                    (said.casefold(),),
                ):
                    add(*row, about)
                # The earlier wording of another fact, which its history keeps.
                for memory_id, earlier in conn.exec_driver_sql(
                    "SELECT memory_id, json_extract(before, '$.fact') FROM memory_revisions "
                    "WHERE instr(casefold(json_extract(before, '$.fact')), ?) > 0",
                    (said.casefold(),),
                ):
                    add("memory", memory_id, None, earlier, about)
            for hit in hits:
                path = conn.exec_driver_sql(
                    "SELECT path FROM indexed_documents WHERE id = ?", (hit.doc_id,)
                ).scalar()
                add(hit.kind, hit.ref, path, hit.body, about)
    with session_scope() as session:
        for memory_id in erased:
            for theme in session.scalars(
                select(MemoryFact).where(
                    MemoryFact.category == "theme", MemoryFact.context.contains(memory_id, autoescape=True)
                )
            ):
                add("memory", theme.id, None, theme.fact, "")
        # A turn that says the forgotten fact would bring it back with the next
        # consolidation. One that is only about the same thing may hold what is
        # true now, so it is still read.
        abouts = [_gist(text) for text in texts]
        unread = session.scalars(
            select(ConversationLog).where(
                ConversationLog.id.in_(list(found["conversations"])),
                ConversationLog.consolidated_at.is_(None),
            )
        ).all()
        skipped = [turn for turn in unread if any(coverage(about, turn.content) >= 1.0 for about in abouts)]
        for turn in skipped:
            turn.consolidated_at = datetime.now(UTC)
        not_read = [turn.id for turn in skipped]
    report: dict = {name: [e for e in entries.values() if e] for name, entries in found.items() if entries}
    more = {name: len(entries) - _LISTED for name, entries in found.items() if len(entries) > _LISTED}
    if more:
        report["not_listed"] = more
    copies = files.copies_containing(texts) + _stray_mirrors(texts)
    if copies:
        report["files"] = copies
    if not_read:
        report["not_consolidated"] = not_read
    return report


def _stray_mirrors(texts: Iterable[str]) -> list[str]:
    """Markdown files in the facts directory that say this, though no stored fact does."""
    found = files.containing(Path(config.wiki_facts_dir).glob("*.md"), texts)
    stray = []
    for path in found:
        owner = files.mirrored_id(Path(path).read_text(encoding="utf-8", errors="replace"))
        if owner is None or resolve_id(owner) is None:
            stray.append(path)
    return stray


def facts_from_turn(session_id: str, content: str) -> list[dict]:
    """Active facts that say what a conversation turn said, most likely taken from it."""
    wanted = content.casefold()
    found: dict[str, dict] = {}
    with session_scope() as session:
        for entry in session.scalars(select(MemoryFact).where(MemoryFact.status == "active")):
            gist = _gist(entry.fact)
            same_session = entry.source == "consolidation" and entry.context == f"From session {session_id}"
            if (len(gist) >= 4 and gist.rstrip(".").casefold() in wanted) or (
                same_session and coverage(gist, content) >= 0.5
            ):
                found[entry.id] = {"id": entry.id, "text": entry.fact[:160]}
    # Facts an agent stored itself are in its own words, so look by meaning too.
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", content) if len(content_words(s)) >= 3]
    for sentence in sentences[:12]:
        for hit in retrieval.search(sentence, ("memory",), limit=3, allow_rerank=False):
            if hit.relevant or coverage(sentence, hit.body) >= 0.5:
                memory = get_by_id(hit.ref)
                if memory and memory["status"] == "active":
                    found.setdefault(hit.ref, {"id": hit.ref, "text": memory["fact"][:160]})
    return list(found.values())


def holds(memory_id: str | None, text: str) -> bool:
    """True if a memory is stored, in any state, and its present wording occurs in ``text``."""
    if not memory_id:
        return False
    with session_scope() as session:
        entry = session.get(MemoryFact, memory_id)
        return entry is not None and entry.fact.strip() in text


def _active_successor(session, entry: MemoryFact) -> MemoryFact | None:
    """The active fact at the end of the chain of replacements that starts here."""
    seen = {entry.id}
    while entry.superseded_by and entry.superseded_by not in seen:
        seen.add(entry.superseded_by)
        successor = session.get(MemoryFact, entry.superseded_by)
        if successor is None:
            return None
        if successor.status == "active":
            return successor
        entry = successor
    return None


def _move_start(session, entry: MemoryFact, starts_at: datetime | None, now: datetime) -> list[dict]:
    """Change when a fact began, and with it when the facts it replaced ended.

    Returns facts that are active again, because their replacement was put off.
    """
    began, entry.valid_from = entry.valid_from or entry.timestamp, starts_at
    revived = []
    for old in session.scalars(select(MemoryFact).where(MemoryFact.superseded_by == entry.id)):
        ended_with_it = old.valid_to and began and abs(old.valid_to - began) < timedelta(minutes=1)
        if old.status == "archived" or (old.status == "superseded" and not ended_with_it):
            continue  # merged, or it ended for a reason of its own
        record_revision(session, old, "update", "its replacement starts at another date")
        old.valid_to, old.updated_at = starts_at or now, now
        if old.status == "superseded" and starts_at and starts_at > now:
            old.status = "active"
            revived.append(_fact_to_dict(old))
    session.flush()
    return revived


def _settle(session, now: datetime) -> list[str]:
    """Retire facts whose announced replacement has taken effect. Returns their ids."""
    due = session.scalars(
        select(MemoryFact).where(
            MemoryFact.status == "active",
            MemoryFact.superseded_by.is_not(None),
            MemoryFact.valid_to.is_not(None),
            MemoryFact.valid_to <= now,
        )
    ).all()
    for entry in due:
        entry.status = "superseded"
        entry.updated_at = now
    return [entry.id for entry in due]


def archive(memory_id: str, same_as: str | None = None) -> dict | None:
    """Take a fact out of recall without erasing it; ``restore`` brings it back.

    ``same_as`` names an active fact that says the same and takes this one's place.
    """
    full, twin = resolve_id(memory_id), resolve_id(same_as) if same_as else None
    if full is None:
        return None
    if same_as and twin in (None, full):
        raise ValueError(f"no other memory with id {same_as}")
    with session_scope() as session:
        entry = session.get(MemoryFact, full)
        if twin and session.get(MemoryFact, twin).status != "active":
            raise ValueError(f"memory {twin} is not active, so it cannot take the place of another")
        if entry.status == "active":
            retire(
                session, entry, "archived", "same as another fact" if twin else "by hand", superseded_by=twin
            )
            session.flush()
        result = _fact_to_dict(entry)
    _delete_mirrors([full])
    return result


def replace(memory_id: str, by: str) -> dict | None:
    """Record that one stored fact took the place of another, as ``supersedes`` does for a new one."""
    old_id, new_id = resolve_id(memory_id), resolve_id(by)
    if old_id is None:
        return None
    if new_id in (None, old_id):
        raise ValueError(f"no other memory with id {by}")
    now = datetime.now(UTC)
    with session_scope() as session:
        old, new = session.get(MemoryFact, old_id), session.get(MemoryFact, new_id)
        if old.status != "active" or new.status != "active":
            raise ValueError("both memories must be active")
        later = _is_upcoming(new, now)
        if later:
            record_revision(session, old, "supersede", "a newer fact takes over later")
            old.superseded_by, old.valid_to, old.updated_at = new_id, new.valid_from, now
        else:
            retire(session, old, "superseded", "replaced by a newer fact", superseded_by=new_id)
        session.flush()
        result = _fact_to_dict(old)
    if not later:
        _delete_mirrors([old_id])
    return result


def restore(memory_id: str, revision: int | None = None) -> dict | None:
    """Bring back an archived or superseded fact, or an earlier version of one."""
    full = resolve_id(memory_id)
    if full is None:
        return None
    with session_scope() as session:
        entry = session.get(MemoryFact, full)
        if entry is None:
            return None
        before = None
        if revision is not None:
            row = session.get(MemoryRevision, revision)
            if row is None or row.memory_id != full or not row.before:
                raise ValueError(f"memory {full} has no revision {revision}")
            before = dict(row.before)
        successor = _active_successor(session, entry)
        record_revision(session, entry, "restore")
        for name, value in (before or {}).items():
            if name in _REVISED_FIELDS:
                setattr(entry, name, parse_time(value, name) if name in _TIME_FIELDS else value)
        entry.status = "active"
        entry.superseded_by = None
        entry.valid_to = None
        entry.last_accessed = entry.updated_at = datetime.now(UTC)
        if entry.expiry and entry.expiry <= datetime.now(UTC):
            entry.expiry = None  # restoring something only for it to vanish again helps nobody
        result = _fact_to_dict(entry)
        if successor is not None:
            result["warning"] = (
                f"It had been replaced by a fact that is still active: {successor.fact[:200]} "
                f"(id {successor.id}). Both now count as true."
            )
    _write_mirror(result)
    return result


def history(memory_id: str) -> dict | None:
    """Revisions of a memory plus the facts it replaced and was replaced by."""
    full = resolve_id(memory_id)
    if full is None:
        return None
    with session_scope() as session:
        entry = session.get(MemoryFact, full)
        revisions = session.scalars(
            select(MemoryRevision).where(MemoryRevision.memory_id == full).order_by(MemoryRevision.id)
        ).all()
        older = session.scalars(select(MemoryFact).where(MemoryFact.superseded_by == full)).all()
        newer = session.get(MemoryFact, entry.superseded_by) if entry.superseded_by else None
        return {
            "memory": _fact_to_dict(entry),
            "revisions": [
                {
                    "revision": r.id,
                    "action": r.action,
                    "at": r.at.isoformat(),
                    "note": r.note,
                    "before": r.before,
                }
                for r in revisions
            ],
            "replaced": [_fact_to_dict(o) for o in older],
            "replaced_by": _fact_to_dict(newer) if newer else None,
        }


# ─── Read ──────────────────────────────────────────────────────────────


def get_by_id(memory_id: str) -> dict | None:
    full = resolve_id(memory_id)
    if full is None:
        return None
    with session_scope() as session:
        entry = session.get(MemoryFact, full)
        return _fact_to_dict(entry) if entry else None


def _conditions(
    category: str | None,
    min_importance: int,
    tags: list | None,
    status: str | None,
    as_of: datetime | None,
) -> tuple[str, tuple]:
    """WHERE clause over ``memory_facts m``."""
    sql: list[str] = []
    params: list = []
    if as_of is not None:
        # What was believed at that moment, including facts that have since been
        # superseded, expired, or tidied away. Only merged twins are left out:
        # the fact they were merged into covers their time as well.
        moment = _sql_time(as_of)
        sql.append(
            "(m.status <> 'archived' OR m.superseded_by IS NULL) AND COALESCE(m.valid_from, m.timestamp) <= ? "
            "AND (m.valid_to IS NULL OR m.valid_to > ? OR m.valid_to = m.expiry) "
            "AND (m.expiry IS NULL OR m.expiry >= ?)"
        )
        params += [moment, moment, moment]
    else:
        if status:
            sql.append("m.status = ?")
            params.append(status)
        if status == "active":
            sql.append("(m.expiry IS NULL OR m.expiry > ?) AND (m.valid_to IS NULL OR m.valid_to > ?)")
            params += [_sql_time(datetime.now(UTC))] * 2
    if category:
        sql.append("m.category = ?")
        params.append(clean_category(category))
    if min_importance > 0:
        sql.append("m.importance >= ?")
        params.append(int(min_importance))
    wanted = [t.casefold() for t in clean_tags(tags)]
    if wanted:
        marks = ", ".join("?" for _ in wanted)
        sql.append(
            f"EXISTS (SELECT 1 FROM json_each(COALESCE(m.tags, '[]')) t WHERE casefold(t.value) IN ({marks}))"
        )
        params += wanted
    return " AND ".join(sql) or "1", tuple(params)


def _check_dates(starts_at: datetime | None, expiry: datetime | None) -> None:
    if starts_at and expiry and starts_at > expiry:
        raise ValueError(
            f"valid_from ({starts_at.date()}) is after expiry ({expiry.date()}), so this would never be true"
        )


def _is_upcoming(memory: MemoryFact, now: datetime) -> bool:
    return memory.status == "active" and memory.valid_from is not None and memory.valid_from > now


def _prior(memory: MemoryFact, now: datetime) -> float:
    """Gentle preference for important, trusted, recent facts.

    Deliberately small: it separates near-ties. Relevance decides everything else.
    """
    importance = ((memory.importance or 5) - 5) / 5
    age_days = max(0.0, (now - memory.timestamp).total_seconds() / 86400) if memory.timestamp else 365.0
    recency = 0.5 ** (age_days / 60)
    trust = 0.85 + 0.15 * (1.0 if memory.confidence is None else memory.confidence)
    if _is_upcoming(memory, now):
        trust *= 0.8  # what is true today comes first
    return (1.0 + 0.08 * importance + 0.04 * recency) * trust


_ORDERS = {
    "importance": "m.importance DESC, m.timestamp DESC",
    "recent": "m.timestamp DESC",
    "used": "m.access_count DESC, m.importance DESC",
}


def recall(
    query: str = "",
    category: str | None = None,
    limit: int = 10,
    min_importance: int = 0,
    tags: list | None = None,
    semantic: bool = True,
    status: str | None = "active",
    as_of: str | datetime | None = None,
    offset: int = 0,
    touch: bool = True,
    order: str = "importance",
) -> list[dict]:
    """Recall memories by meaning and keyword, with filters.

    ``status=None`` includes superseded and archived facts. ``as_of`` answers
    "what was true then". ``touch=False`` reads without counting as use, for
    browsing and internal callers. ``order`` ("importance", "recent", or "used") applies
    without a query; with one, the best match comes first.
    """
    if order not in _ORDERS:
        raise ValueError(f"order must be one of {', '.join(_ORDERS)}")
    limit = max(1, limit)
    offset = max(0, offset)
    moment = parse_time(as_of, "as_of", end_of_day=True)
    where, params = _conditions(category, min_importance, tags, status, moment)
    now = datetime.now(UTC)

    hits: dict[str, retrieval.Hit] = {}
    if query and query.strip():
        found = retrieval.search(
            query,
            kinds=("memory",),
            limit=max(30, (limit + offset) * 3),
            mode="hybrid" if semantic else "keyword",
            where=retrieval.Filter(
                f"EXISTS (SELECT 1 FROM memory_facts m WHERE m.id = i.ref AND {where})", params
            ),
        )
        hits = {h.ref: h for h in found}
        ids = list(hits)
    else:
        with get_engine().connect() as conn:
            ids = [
                r[0]
                for r in conn.exec_driver_sql(
                    f"SELECT m.id FROM memory_facts m WHERE {where} "
                    f"ORDER BY {_ORDERS[order]}, m.id LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                )
            ]

    with session_scope() as session:
        rows = {
            r.id: r
            for start in range(0, len(ids), 500)
            for r in session.scalars(select(MemoryFact).where(MemoryFact.id.in_(ids[start : start + 500])))
        }
        chosen = [rows[i] for i in ids if i in rows]
        if hits:
            chosen.sort(key=lambda r: -hits[r.id].score * _prior(r, now))
            chosen = chosen[offset : offset + limit]
        results = []
        for row in chosen:
            result = _fact_to_dict(row)
            hit = hits.get(row.id)
            if hit:
                result["score"] = round(hit.score * _prior(row, now), 4)
                result["similarity"] = hit.similarity
                result["match"] = hit.match
                result["relevant"] = hit.relevant
                result["near"] = hit.near
            results.append(result)
        if moment is not None:
            _rewind(session, results, moment)
            for result in results:
                result["upcoming"] = False
    if touch:
        _count_use([r["id"] for r in results if r.get("relevant", True)])
    return results


def _rewind(session, memories: list[dict], moment: datetime) -> None:
    """Show facts that were edited since ``moment`` the way they read then."""
    by_id = {m["id"]: m for m in memories}
    seen: set[str] = set()
    for revision in session.scalars(
        select(MemoryRevision)
        .where(MemoryRevision.memory_id.in_(by_id), MemoryRevision.at > moment)
        .order_by(MemoryRevision.id)
    ):
        # The first change after that moment recorded what it replaced.
        if revision.memory_id not in seen and revision.before:
            seen.add(revision.memory_id)
            by_id[revision.memory_id].update(
                {k: revision.before[k] for k in _REWOUND_FIELDS if k in revision.before}
            )


def all_memories(limit: int = 50, offset: int = 0, status: str | None = "active") -> list[dict]:
    """Browse by importance, then recency, without touching access counters."""
    return recall(limit=limit, offset=offset, status=status, touch=False)


def recent(limit: int = 10) -> list[dict]:
    """The newest active facts, without touching access counters."""
    return recall(limit=limit, order="recent", touch=False)


def touch(memory_ids: Iterable[str]) -> None:
    """Count these facts as used just now."""
    ids = list(memory_ids)
    if not ids:
        return
    try:
        with session_scope(patience_ms=1000) as session:
            session.query(MemoryFact).filter(MemoryFact.id.in_(ids)).update(
                {
                    MemoryFact.last_accessed: datetime.now(UTC),
                    MemoryFact.access_count: func.coalesce(MemoryFact.access_count, 0) + 1,
                },
                synchronize_session=False,
            )
    except OperationalError as exc:  # read-only, or busy: no reason to withhold the answer
        logger.debug("Could not count a use: %s", exc)


_count_use = touch  # ``recall`` has a parameter of the same name


def count(
    category: str | None = None,
    min_importance: int = 0,
    tags: list | None = None,
    status: str | None = "active",
    as_of: str | datetime | None = None,
) -> int:
    moment = parse_time(as_of, "as_of", end_of_day=True)
    where, params = _conditions(category, min_importance, tags, status, moment)
    with get_engine().connect() as conn:
        return int(
            conn.exec_driver_sql(f"SELECT COUNT(*) FROM memory_facts m WHERE {where}", params).scalar() or 0
        )


def clear_expired() -> int:
    """Archive facts that are past their expiry date."""
    now = datetime.now(UTC)
    expired = []
    with session_scope() as session:
        settled = _settle(session, now)
        session.flush()
        for entry in session.scalars(
            select(MemoryFact).where(
                MemoryFact.status == "active", MemoryFact.expiry.is_not(None), MemoryFact.expiry <= now
            )
        ):
            retire(session, entry, "archived", "expired")
            entry.valid_to = entry.expiry
            expired.append(entry.id)
    _delete_mirrors([*settled, *expired])
    return len(expired)


def categories() -> dict[str, int]:
    with session_scope() as session:
        rows = session.execute(
            select(MemoryFact.category, func.count())
            .where(MemoryFact.status == "active")
            .group_by(MemoryFact.category)
            .order_by(func.count().desc(), MemoryFact.category)
        ).all()
        return {category: n for category, n in rows}


def ahead(days: int = 60, limit: int = 6) -> list[dict]:
    """Facts that start or stop being true within the next ``days``, the nearest first."""
    now = datetime.now(UTC)
    until = now + timedelta(days=days)
    with session_scope() as session:
        rows = session.scalars(
            select(MemoryFact).where(
                MemoryFact.status == "active",
                or_(MemoryFact.valid_from.between(now, until), MemoryFact.expiry.between(now, until)),
            )
        ).all()
        rows.sort(key=lambda r: min(t for t in (r.valid_from, r.expiry) if t and t > now))
        return [_fact_to_dict(r) for r in rows[: max(1, limit)]]


def tags(limit: int = 200) -> dict[str, int]:
    """Tags of active facts, the most used first. Spellings that differ in case count as one."""
    with get_engine().connect() as conn:
        rows = conn.exec_driver_sql(
            "SELECT MIN(t.value), COUNT(*) AS n FROM memory_facts m, json_each(COALESCE(m.tags, '[]')) t "
            "WHERE m.status = 'active' GROUP BY casefold(t.value) ORDER BY n DESC, casefold(t.value) LIMIT ?",
            (max(1, limit),),
        ).fetchall()
    return {tag: n for tag, n in rows}


def stats() -> dict:
    with session_scope() as session:
        by_status = dict(
            session.execute(select(MemoryFact.status, func.count()).group_by(MemoryFact.status)).all()
        )
        avg_importance, avg_confidence = session.execute(
            select(func.avg(MemoryFact.importance), func.avg(MemoryFact.confidence)).where(
                MemoryFact.status == "active"
            )
        ).one()
        expired = session.scalar(
            select(func.count()).where(MemoryFact.status == "active", MemoryFact.expiry <= datetime.now(UTC))
        )
    return {
        "total_memories": by_status.get("active", 0),
        "superseded": by_status.get("superseded", 0),
        "archived": by_status.get("archived", 0),
        "by_category": categories(),
        "avg_importance": round(float(avg_importance or 0), 1),
        "avg_confidence": round(float(avg_confidence or 0), 2),
        "expired": int(expired or 0),
    }


def _fact_to_dict(fact: MemoryFact) -> dict:
    def iso(value: datetime | None) -> str | None:
        return value.isoformat() if value else None

    return {
        "id": fact.id,
        "fact": fact.fact,
        "category": fact.category,
        "importance": fact.importance,
        "source": fact.source,
        "tags": fact.tags or [],
        "context": fact.context,
        "confidence": fact.confidence,
        "timestamp": iso(fact.timestamp),
        "last_accessed": iso(fact.last_accessed),
        "access_count": fact.access_count or 0,
        "expiry": iso(fact.expiry),
        "wiki_path": fact.wiki_path,
        "status": fact.status,
        "superseded_by": fact.superseded_by,
        "valid_from": iso(fact.valid_from),
        "valid_to": iso(fact.valid_to),
        "updated_at": iso(fact.updated_at),
        "upcoming": _is_upcoming(fact, datetime.now(UTC)),  # true only from ``valid_from`` on
    }
