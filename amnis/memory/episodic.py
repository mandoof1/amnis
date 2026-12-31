"""Episodic memory — what was said, when, and how it turned out.

Episodes are raw and expire; facts are distilled and stay. Consolidation turns
the former into the latter, and marks each episode it has read.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from .. import files, retrieval, vectors
from ..config import config
from ..database import ConversationLog, get_engine, scrub, session_scope
from ..text import STOP_WORDS, snippet
from . import store
from .store import _sql_time, parse_time

ROLES = ("user", "assistant", "tool", "system")
OUTCOMES = ("success", "failure", "neutral")

_FILLER = STOP_WORDS | set(
    "get got go going went come came take took make made know knows think thinks say says said see let "
    "like want use used using need needs okay yes please thanks really actually basically well back".split()
)


def extract_topics(text: str, max_topics: int = 5) -> list[str]:
    """The most frequent meaningful words. Works for any alphabet."""
    found = [w for w in re.findall(r"[^\W\d_]{3,}", (text or "").lower()) if w not in _FILLER]
    return [word for word, _ in Counter(found).most_common(max_topics)]


def generate_summary(text: str, max_words: int = 30) -> str:
    split = (text or "").split()
    return " ".join(split) if len(split) <= max_words else " ".join(split[:max_words]) + "…"


def log_episode(
    session_id: str,
    role: str,
    content: str,
    summary: str | None = None,
    topics: list[str] | None = None,
    outcome: str | None = None,
    results: dict | None = None,
    timestamp: str | datetime | None = None,
) -> dict:
    """Log a conversation turn, deriving summary and topics when omitted."""
    if not (session_id or "").strip():
        raise ValueError("session_id must not be empty")
    if not (content or "").strip():
        raise ValueError("content must not be empty")
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}, got {role!r}")
    if outcome is not None and outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}, got {outcome!r}")

    with session_scope() as session:
        entry = ConversationLog(
            id=str(uuid.uuid4()),
            session_id=session_id.strip(),
            role=role,
            content=content,
            timestamp=parse_time(timestamp, "timestamp") or datetime.now(UTC),
            summary=summary or generate_summary(content),
            topics=topics or extract_topics(content),
            outcome=outcome,
            results=results,
        )
        session.add(entry)
        session.flush()
        logged = _episode_to_dict(entry)
    vectors.embed_later()
    return logged


def _conditions(
    session_id=None, topic=None, role=None, since=None, until=None, outcome=None
) -> tuple[str, tuple]:
    sql: list[str] = []
    params: list = []
    for column, value in (("session_id", session_id), ("role", role), ("outcome", outcome)):
        if value:
            sql.append(f"e.{column} = ?")
            params.append(value)
    if since:
        sql.append("e.timestamp >= ?")
        params.append(_sql_time(parse_time(since, "since")))
    if until:
        sql.append("e.timestamp <= ?")
        params.append(_sql_time(parse_time(until, "until", end_of_day=True)))
    if topic:
        sql.append(
            "EXISTS (SELECT 1 FROM json_each(COALESCE(e.topics, '[]')) t "
            "WHERE instr(casefold(t.value), ?) > 0)"
        )
        params.append(topic.casefold())
    return " AND ".join(sql) or "1", tuple(params)


def count(**filters) -> int:
    """How many turns there are, with the filters of ``recall_episodes``."""
    where, params = _conditions(**filters)
    with get_engine().connect() as conn:
        found = conn.exec_driver_sql(f"SELECT COUNT(*) FROM conversation_logs e WHERE {where}", params)
        return int(found.scalar() or 0)


def recall_episodes(
    session_id: str | None = None,
    topic: str | None = None,
    role: str | None = None,
    limit: int = 20,
    since: str | datetime | None = None,
    until: str | datetime | None = None,
    query: str | None = None,
    outcome: str | None = None,
    max_chars: int = 1000,
    offset: int = 0,
    oldest_first: bool = False,
) -> list[dict]:
    """Past turns: newest first unless ``oldest_first``, or best match first when ``query`` is given."""
    limit, offset = max(1, limit), max(0, offset)
    where, params = _conditions(session_id, topic, role, since, until, outcome)
    direction = "ASC" if oldest_first else "DESC"

    hits: dict[str, retrieval.Hit] = {}
    if query and query.strip():
        found = retrieval.search(
            query,
            kinds=("episode",),
            limit=limit + offset,
            where=retrieval.Filter(
                f"EXISTS (SELECT 1 FROM conversation_logs e WHERE e.id = i.ref AND {where})", params
            ),
        )
        hits = {h.ref: h for h in found[offset:]}
        ids = list(hits)
    with session_scope() as session:
        if not hits and not (query and query.strip()):
            ids = [
                r[0]
                for r in session.connection().exec_driver_sql(
                    f"SELECT e.id FROM conversation_logs e WHERE {where} "
                    f"ORDER BY e.timestamp {direction}, e.rowid {direction} LIMIT ? OFFSET ?",
                    (*params, limit, offset),
                )
            ]
        rows = {
            r.id: r
            for start in range(0, len(ids), 500)
            for r in session.scalars(
                select(ConversationLog).where(ConversationLog.id.in_(ids[start : start + 500]))
            )
        }
        episodes = []
        for episode_id in ids:
            if episode_id not in rows:
                continue
            episode = _episode_to_dict(rows[episode_id], query or "", max_chars)
            if episode_id in hits:
                episode["score"] = hits[episode_id].score
                episode["similarity"] = hits[episode_id].similarity
                episode["relevant"] = hits[episode_id].relevant
                episode["near"] = hits[episode_id].near
            episodes.append(episode)
        return episodes


def _find_turn(session, episode_id: str) -> ConversationLog | None:
    """A turn by its id or an unambiguous prefix of it."""
    wanted = (episode_id or "").strip()
    if len(wanted) < 6:
        return None
    found = session.scalars(
        select(ConversationLog).where(ConversationLog.id.startswith(wanted, autoescape=True)).limit(2)
    ).all()
    exact = [turn for turn in found if turn.id == wanted] or found
    if len(exact) > 1:
        raise ValueError(f"id prefix {wanted!r} is ambiguous; use more characters")
    return exact[0] if exact else None


def get_episode(episode_id: str) -> dict | None:
    """One turn in full."""
    with session_scope() as session:
        entry = _find_turn(session, episode_id)
        return _episode_to_dict(entry, max_chars=10**9) if entry else None


def forget_turn(episode_id: str) -> dict | None:
    """Erase one logged turn, given its id or an unambiguous prefix of it."""
    with session_scope() as session:
        turn = _find_turn(session, episode_id)
        if turn is None:
            return None
        text, turn_id, session_id = turn.content, turn.id, turn.session_id
        session.delete(turn)
    scrub()
    report: dict = {"erased": 1, "kind": "conversation turn", "id": turn_id}
    still = {"memories": store.facts_from_turn(session_id, text), "files": files.copies_containing([text])}
    still = {name: entries for name, entries in still.items() if entries}
    if still:
        report["still_in"] = still
    return report


def get_session_summary(session_id: str) -> dict:
    with session_scope() as session:
        episodes = session.scalars(
            select(ConversationLog)
            .where(ConversationLog.session_id == session_id)
            .order_by(ConversationLog.timestamp)
        ).all()
        topics: Counter = Counter()
        for episode in episodes:
            topics.update(episode.topics or [])
        report = {
            "session_id": session_id,
            "episodes": len(episodes),
            "duration_minutes": 0,
            "topics": [t for t, _ in topics.most_common(10)],
        }
        if episodes:
            first, last = episodes[0].timestamp, episodes[-1].timestamp
            report["duration_minutes"] = round((last - first).total_seconds() / 60, 1)
            report["start_time"] = first.isoformat()
            report["end_time"] = last.isoformat()
        return report


def unread(session_id: str) -> int:
    """How many turns of a conversation were not read for facts yet."""
    with session_scope() as session:
        return session.scalar(
            select(func.count()).where(
                ConversationLog.session_id == session_id, ConversationLog.consolidated_at.is_(None)
            )
        )


def list_sessions(limit: int = 25, offset: int = 0) -> list[dict]:
    """Conversations, the latest first, each with the words it began with."""
    with session_scope() as session:
        latest = func.max(ConversationLog.timestamp)
        rows = session.execute(
            select(
                ConversationLog.session_id,
                func.count(),
                func.min(ConversationLog.timestamp),
                latest,
                func.count(ConversationLog.consolidated_at),
            )
            .group_by(ConversationLog.session_id)
            .order_by(latest.desc(), ConversationLog.session_id)
            .limit(max(1, limit))
            .offset(max(0, offset))
        ).all()
        sessions = []
        for session_id, turns, first, last, read in rows:
            opening = session.scalar(
                select(ConversationLog.content)
                .where(ConversationLog.session_id == session_id)
                .order_by(ConversationLog.role != "user", ConversationLog.timestamp)
                .limit(1)
            )
            sessions.append(
                {
                    "session_id": session_id,
                    "episodes": turns,
                    "first_seen": first.isoformat() if first else None,
                    "last_seen": last.isoformat() if last else None,
                    "unread": turns - read,
                    "opening": snippet(" ".join((opening or "").split()), max_chars=140),
                }
            )
        return sessions


def prune_old_episodes(days: int | None = None) -> int:
    """Delete turns past the retention window, and the oldest of very long sessions.

    Of a session over ``AMNIS_EPISODIC_MAX_PER_SESSION`` only turns that
    consolidation has read are dropped; an unread one may hold the one fact
    worth keeping. Nothing calls this by itself.
    """
    days = config.episodic_retention_days if days is None else days
    if days < 1:
        raise ValueError("days must be at least 1")
    cutoff = datetime.now(UTC) - timedelta(days=days)
    with session_scope() as session:
        deleted = (
            session.query(ConversationLog)
            .filter(ConversationLog.timestamp < cutoff)
            .delete(synchronize_session=False)
        )
        most = config.episodic_max_per_session
        crowded = session.execute(
            select(ConversationLog.session_id, func.count())
            .group_by(ConversationLog.session_id)
            .having(func.count() > most)
        ).all()
        for session_id, total in crowded:
            for old in session.scalars(
                select(ConversationLog)
                .where(ConversationLog.session_id == session_id, ConversationLog.consolidated_at.is_not(None))
                .order_by(ConversationLog.timestamp)
                .limit(total - most)
            ):
                session.delete(old)
                deleted += 1
    if deleted:
        scrub()
    return deleted


def stats() -> dict:
    with session_scope() as session:
        total, sessions, oldest, newest = session.execute(
            select(
                func.count(),
                func.count(func.distinct(ConversationLog.session_id)),
                func.min(ConversationLog.timestamp),
                func.max(ConversationLog.timestamp),
            )
        ).one()
        waiting = session.scalar(select(func.count()).where(ConversationLog.consolidated_at.is_(None)))
    return {
        "total_episodes": total,
        "unique_sessions": sessions,
        "unconsolidated": waiting,
        "oldest_episode": oldest.isoformat() if oldest else None,
        "newest_episode": newest.isoformat() if newest else None,
    }


def _episode_to_dict(ep: ConversationLog, query: str = "", max_chars: int = 1000) -> dict:
    content = snippet(ep.content, query, max_chars)
    return {
        "id": ep.id,
        "session_id": ep.session_id,
        "role": ep.role,
        "content": content,
        "truncated": len(content) < len(ep.content.strip()),
        "summary": ep.summary or generate_summary(ep.content),
        "topics": ep.topics or [],
        "outcome": ep.outcome,
        "results": ep.results,
        "timestamp": ep.timestamp.isoformat() if ep.timestamp else None,
        "consolidated": ep.consolidated_at is not None,
    }
