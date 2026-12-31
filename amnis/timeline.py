"""How the store changed over time: the river and the activity list of the dashboard."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np

from .database import get_engine as get_db
from .memory import store
from .text import snippet

# A fact counts from the day it became true, or was learned, until it was replaced or
# archived. The same rule as ``as_of`` in ``store.recall``, so the picture and the list agree.
_START = "COALESCE(valid_from, timestamp)"
_END = "CASE WHEN valid_to IS NULL OR valid_to = expiry THEN expiry ELSE MIN(valid_to, COALESCE(expiry, valid_to)) END"
_COUNTED = "(status <> 'archived' OR superseded_by IS NULL)"


def _time(value: str | None) -> float:
    """Seconds since 1970 of a time as SQLite holds it, which is UTC without a zone."""
    return datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() if value else float("inf")


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).isoformat()


def categories_by_age() -> list[str]:
    """Every category in use, the one used first first, so that each can keep its colour."""
    with get_db().connect() as conn:
        rows = conn.exec_driver_sql(
            "SELECT category FROM memory_facts GROUP BY category ORDER BY MIN(timestamp), category"
        ).fetchall()
    return [r[0] for r in rows]


def river(points: int = 120, marks: int = 240) -> dict:
    """Facts in force over time by category, and the facts worth marking on the way.

    ``times`` runs from the first stored fact to now. ``counts`` holds how many facts of a
    category were true at each of those times.
    """
    now = datetime.now(UTC)
    with get_db().connect() as conn:
        rows = conn.exec_driver_sql(
            f"SELECT category, {_START}, {_END} FROM memory_facts WHERE {_COUNTED}"
        ).fetchall()
        first = conn.exec_driver_sql("SELECT MIN(timestamp) FROM memory_facts").scalar()
        chosen = conn.exec_driver_sql(
            f"SELECT id, substr(fact, 1, 160), category, importance, {_START}, {_END}, status, superseded_by, "
            "COALESCE(access_count, 0) FROM memory_facts "
            f"WHERE {_COUNTED} AND status <> 'archived' "
            "ORDER BY status = 'superseded' DESC, importance DESC, timestamp DESC LIMIT ?",
            (marks,),
        ).fetchall()
    if not rows:
        return {"times": [], "categories": [], "marks": [], "total": 0}

    # At least a day, so that a store filled in one sitting still has a length.
    begin = min(_time(first), now.timestamp() - 86400)
    times = np.linspace(begin, now.timestamp(), max(2, points))
    categories = []
    for name in categories_by_age():
        starts = np.sort([_time(r[1]) for r in rows if r[0] == name])
        ends = np.sort([_time(r[2]) for r in rows if r[0] == name])
        counts = np.searchsorted(starts, times, side="right") - np.searchsorted(ends, times, side="right")
        if counts.any():
            categories.append({"name": name, "counts": np.maximum(counts, 0).tolist()})
    return {
        "times": [_iso(t) for t in times],
        "categories": categories,
        "marks": [
            {
                "id": r[0],
                "fact": r[1],
                "category": r[2],
                "importance": r[3],
                "from": _iso(_time(r[4])),
                "until": _iso(_time(r[5])) if r[5] else None,
                "status": r[6],
                "replaced_by": r[7],
                "recalls": r[8],
            }
            for r in chosen
        ],
        "total": sum(c["counts"][-1] for c in categories),
    }


_ACTIVITY = """
SELECT 'learned' AS kind, m.timestamp AS at, m.id AS ref, m.fact AS text, m.category AS extra, m.source AS source,
       (SELECT o.fact FROM memory_facts o WHERE o.superseded_by = m.id AND o.status = 'superseded' LIMIT 1) AS other
  FROM memory_facts m
UNION ALL
SELECT r.action, r.at, r.memory_id, m.fact, m.category, r.note, json_extract(r.before, '$.fact')
  FROM memory_revisions r JOIN memory_facts m ON m.id = r.memory_id
 WHERE r.action NOT IN ('supersede', 'reinforce', 'merge')
UNION ALL
SELECT 'talked', MAX(timestamp), session_id, MIN(session_id), COUNT(*), NULL, NULL
  FROM conversation_logs GROUP BY session_id, date(timestamp)
UNION ALL
SELECT 'indexed', MAX(last_indexed), MIN(path), MIN(title), COUNT(*), NULL, NULL
  FROM indexed_documents GROUP BY date(last_indexed)
UNION ALL
SELECT 'compiled', MAX(last_compiled), MIN(id), MIN(title), COUNT(*), NULL, NULL
  FROM wiki_pages GROUP BY date(last_compiled)
"""


def activity(limit: int = 40, before: str | None = None) -> list[dict]:
    """What happened, newest first. Turns, documents, and pages are summed up by day."""
    moment = store.parse_time(before, "before") if before else datetime.now(UTC) + timedelta(days=1)
    with get_db().connect() as conn:
        rows = conn.exec_driver_sql(
            f"SELECT * FROM ({_ACTIVITY}) WHERE at < ? ORDER BY at DESC, kind LIMIT ?",
            (store._sql_time(moment), max(1, limit)),
        ).fetchall()
    events = []
    for kind, at, ref, text, extra, note, other in rows:
        event = {"kind": kind, "at": _iso(_time(at)), "ref": ref, "text": snippet(text or "", max_chars=300)}
        if kind in ("talked", "indexed", "compiled"):
            event["count"] = extra
        else:
            event["category"] = extra
            event["source" if kind == "learned" else "note"] = note
            if other and other != text:
                event["before"] = snippet(other, max_chars=300)
        events.append(event)
    return events


def pulse() -> str:
    """A short text that changes when anything the dashboard shows does."""
    with get_db().connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT (SELECT COUNT(*) || '.' || COALESCE(MAX(rowid), 0) FROM memory_facts), "
            "(SELECT COALESCE(MAX(id), 0) FROM memory_revisions), "
            "(SELECT COUNT(*) || '.' || COALESCE(MAX(rowid), 0) || '.' || COUNT(consolidated_at) FROM conversation_logs), "
            "(SELECT COUNT(*) || '.' || COALESCE(MAX(last_indexed), '') FROM indexed_documents), "
            "(SELECT COUNT(*) || '.' || COALESCE(MAX(last_compiled), '') FROM wiki_pages)"
        ).one()
    return "/".join(str(value) for value in row)
