"""Build a ready-to-use context block for an agent, within a token budget.

One call replaces recall + document search + episode search and returns only
what clears the relevance floor, so an off-topic query yields an empty block
instead of the least irrelevant noise. A bare topic ("employer") may match its
fact only just below the floor, so then the nearest are added, marked as a guess.
"""

from __future__ import annotations

from pathlib import Path

from .memory import episodic, store
from .rag.engine import get_engine
from .text import estimate_tokens, snippet

INCLUDE = ("memories", "documents", "episodes")
# Share of the budget each layer may take while others still have material.
_SHARE = {"guesses": 0.5, "memories": 0.5, "documents": 0.35, "episodes": 0.15}


def _memory_line(memory: dict) -> str:
    fact = " ".join(memory["fact"].split())
    date = (memory.get("valid_from") or memory.get("timestamp") or "")[:10]
    line = f"- {snippet(fact, max_chars=600)} ({memory['category']}, {date}, id {memory['id'][:8]})"
    if memory.get("upcoming"):
        line += f" [not yet: from {memory['valid_from'][:10]}]"
    elif memory.get("superseded_by") and memory.get("valid_to"):
        line += f" [until {memory['valid_to'][:10]}]"
    if (memory.get("confidence") or 1.0) < 0.5:
        line += " [low confidence]"
    return line


def _document_lines(passage: dict) -> str:
    where = Path(passage["source"]).name + (f" > {passage['heading']}" if passage["heading"] else "")
    return f"- From {where} (chunk {passage['chunk']} of {passage['source']}):\n{passage['content']}"


def _episode_line(episode: dict) -> str:
    said = snippet(" ".join(episode["content"].split()), max_chars=300)
    return f"- {(episode['timestamp'] or '')[:10]} {episode['role']}: {said}"


def build(
    query: str = "",
    max_tokens: int = 1500,
    include: list[str] | tuple[str, ...] = INCLUDE,
    touch: bool = True,
) -> dict:
    """Assemble context for ``query``, or a profile of the user without one.

    ``touch=False`` shows the block without counting its facts as used.
    """
    unknown = set(include) - set(INCLUDE)
    if unknown:
        raise ValueError(f"include accepts {', '.join(INCLUDE)}; got {', '.join(sorted(unknown))}")
    max_tokens = max(100, min(int(max_tokens), 50_000))
    query = (query or "").strip()

    sections: dict[str, list[tuple[str, dict]]] = {}
    guesses: list[dict] = []
    if "memories" in include:
        if query:
            found = store.recall(query, limit=max(25, max_tokens // 30), touch=False)
            memories = [m for m in found if m["relevant"]]
            guesses = [m for m in found if m["near"]][:2] if len(memories) < 3 else []
        else:
            memories = _profile()
        sections["memories"] = [(_memory_line(m), {"memory": m["id"]}) for m in memories]
    if query and "documents" in include:
        passages = [
            p
            for p in get_engine().search(query, limit=max(10, max_tokens // 150), max_chars=900)
            if p["relevant"]
        ]
        sections["documents"] = [
            (_document_lines(p), {"document": p["source"], "chunk": p["chunk"]}) for p in passages
        ]
    if query and "episodes" in include:
        episodes = [
            e for e in episodic.recall_episodes(query=query, limit=max(8, max_tokens // 100)) if e["relevant"]
        ]
        sections["episodes"] = [(_episode_line(e), {"episode": e["id"]}) for e in episodes]

    if guesses and not (sections.get("documents") or sections.get("episodes")):
        sections["guesses"] = [(_memory_line(m), {"memory": m["id"], "guess": True}) for m in guesses]
    chosen, used = _allocate(sections, max_tokens)
    titles = {
        "memories": "Known facts" if query else "About the user",
        "documents": "From documents",
        "episodes": "Earlier conversations",
        "guesses": "Possibly related",
    }
    blocks, sources = [], []
    for name in titles:
        if chosen.get(name):
            blocks.append("\n".join([f"## {titles[name]}", *(text for text, _ in chosen[name])]))
            sources += [ref for _, ref in chosen[name]]
    if touch:
        store.touch([ref["memory"] for ref in sources if "memory" in ref and "guess" not in ref])
    return {
        "context": "\n\n".join(blocks),
        "tokens": used,
        "sources": sources,
        "omitted": sum(len(v) for v in sections.values()) - len(sources),
    }


def _profile() -> list[dict]:
    """What to know at the start of a session: who the user is, then what is new."""
    preferences = store.recall(category="preference", limit=15, touch=False)
    important = store.recall(min_importance=8, limit=25, touch=False)
    recent = store.recent(limit=8)
    unique = {m["id"]: m for m in [*preferences, *important, *recent]}
    return list(unique.values())


def _allocate(
    sections: dict[str, list[tuple[str, dict]]], budget: int
) -> tuple[dict[str, list[tuple[str, dict]]], int]:
    """Fill each layer to its share, then hand unused budget to whoever wants it."""
    chosen: dict[str, list[tuple[str, dict]]] = {name: [] for name in sections}
    position = dict.fromkeys(sections, 0)
    used = 8 * sum(bool(items) for items in sections.values())  # section headings
    spent = dict.fromkeys(sections, 0)
    for round_ in ("share", "leftover"):
        for name, items in sections.items():
            limit = budget * _SHARE[name] if round_ == "share" else budget
            while position[name] < len(items):
                text, ref = items[position[name]]
                cost = estimate_tokens(text) + 1
                over_share = round_ == "share" and spent[name] + cost > limit
                if used + cost > budget or over_share:
                    break
                chosen[name].append((text, ref))
                position[name] += 1
                spent[name] += cost
                used += cost
    return chosen, used if any(chosen.values()) else 0
