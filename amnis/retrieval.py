"""Hybrid retrieval over the ``items`` projection.

One function serves memory recall, document search, wiki lookup, and episodic
recall. Two signals are combined:

* **semantic** — cosine similarity, rescaled to 0-1 over the searched set
* **keyword** — BM25, divided by the best BM25 score for this query

and blended as ``w * semantic + (1 - w) * keyword``. Blending the scores beat
Reciprocal Rank Fusion on LoCoMo (see ``benchmarks/``): RRF only sees positions,
so it treats a runaway best match and a marginal one the same.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sqlalchemy.exc import OperationalError

from . import embedding, vectors
from .config import config
from .database import get_engine
from .text import content_words, coverage, match_query, unspaced_terms

logger = logging.getLogger(__name__)

Mode = Literal["hybrid", "semantic", "keyword"]


@dataclass
class Hit:
    item_id: int
    kind: str
    ref: str
    doc_id: str | None
    position: int
    title: str
    body: str
    score: float
    similarity: float | None = None  # raw cosine, comparable between queries
    keyword: float | None = None  # share of the best BM25 score, or of the query's characters, 0-1
    rerank: float | None = None
    # False for the "nearest of nothing" hits that semantic search always returns.
    relevant: bool = True
    # Not relevant by that measure, but near enough to mention.
    near: bool = False

    @property
    def match(self) -> str:
        if self.similarity is not None and self.keyword is not None:
            return "both"
        return "keyword" if self.keyword is not None else "semantic"


@dataclass
class Filter:
    """An extra SQL condition on ``items`` (aliased ``i``)."""

    sql: str
    params: tuple = ()


def _keyword(conn, kinds: Sequence[str], query: str, where: Filter | None, limit: int) -> dict[int, float]:
    marks = ", ".join("?" for _ in kinds)
    condition = f" AND ({where.sql})" if where else ""
    params = where.params if where else ()
    scores: dict[int, float] = {}

    match = match_query(query)
    if match:
        rows = conn.exec_driver_sql(
            "SELECT i.id, items_fts.rank FROM items_fts JOIN items i ON i.id = items_fts.rowid "
            f"WHERE items_fts MATCH ? AND i.kind IN ({marks}){condition} ORDER BY items_fts.rank LIMIT ?",
            (match, *kinds, *params, limit),
        ).fetchall()
        if rows:
            # BM25 is negative, best first. It can reach 0 when a term is in most rows.
            best = min(rows[0][1], -1e-9)
            scores = {item_id: max(0.0, rank / best) for item_id, rank in rows}

    terms = unspaced_terms(query)
    if terms:
        shared = " + ".join("(instr(i.title || ' ' || i.body, ?) > 0)" for _ in terms)
        rows = conn.exec_driver_sql(
            f"SELECT id, n FROM (SELECT i.id AS id, {shared} AS n FROM items i "
            f"WHERE i.kind IN ({marks}){condition}) WHERE n >= ? ORDER BY n DESC, id LIMIT ?",
            (*terms, *kinds, *params, max(1, len(terms) * 0.3), limit),
        ).fetchall()
        for item_id, count in rows:
            scores[item_id] = max(scores.get(item_id, 0.0), count / len(terms))
    return scores


def _semantic(kinds: Sequence[str], query: str) -> tuple[np.ndarray, np.ndarray] | None:
    """``(item_ids, cosine)`` for every item of these kinds that has a vector."""
    if not embedding.enabled():
        return None
    try:
        vectors.catch_up(tuple(kinds))
    except embedding.EmbeddingError as exc:
        logger.debug("Some items stay without a vector: %s", exc)
    except OperationalError as exc:  # another program is writing, or the file is read-only
        logger.debug("New items are searched by word for now: %s", exc)
    try:
        vector = embedding.embed_query(query)
    except embedding.EmbeddingError as exc:
        logger.debug("Semantic search skipped: %s", exc)
        return None
    found = [vectors.index.similarities(kind, vector) for kind in kinds]
    found = [(ids, sims) for ids, sims in found if len(ids)]
    if not found:
        return None
    return np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])


def _closest(conn, ids: np.ndarray, sims: np.ndarray, where: Filter | None, count: int) -> list[int]:
    """The ``count`` most similar items that pass the filter.

    Most filters let most items through, so checking the nearest few hundred is
    usually enough and keeps the cost independent of the size of the store.
    """
    order = ids[np.argsort(-sims, kind="stable")]
    if where is None:
        return order[:count].tolist()
    passed: list[int] = []
    start, step = 0, max(200, count * 2)
    while start < len(order) and len(passed) < count:
        part = order[start : start + step].tolist()
        # The ids are integers from our own index; inlined, because a filter
        # that matches little makes these batches outgrow SQLite's parameters.
        allowed = {
            row[0]
            for row in conn.exec_driver_sql(
                f"SELECT i.id FROM items i WHERE i.id IN ({','.join(map(str, part))}) AND ({where.sql})",
                where.params,
            )
        }
        passed += [i for i in part if i in allowed]
        start, step = start + step, step * 4
    return passed[:count]


def search(
    query: str,
    kinds: Sequence[str],
    limit: int = 10,
    mode: Mode = "hybrid",
    where: Filter | None = None,
    allow_rerank: bool = True,
) -> list[Hit]:
    """Best matches first. Falls back to keywords when embeddings are unavailable."""
    query = (query or "").strip()
    if not query or limit < 1:
        return []
    pool = max(50, limit * 5)

    # Before taking a connection: this opens its own, and may embed for a while.
    if mode == "semantic" and not embedding.enabled():
        raise ValueError("Search by meaning is switched off (AMNIS_EMBEDDING_BACKEND=none)")
    semantic = _semantic(kinds, query) if mode != "keyword" else None
    if semantic is None:
        mode = "keyword"
    with get_engine().connect() as conn:
        keyword = _keyword(conn, kinds, query, where, pool) if mode != "semantic" else {}

        similarity: dict[int, float] = {}
        scaled: dict[int, float] = {}
        if semantic is not None:
            ids, sims = semantic
            nearest = _closest(conn, ids, sims, where, pool)
            chosen = np.isin(ids, np.fromiter({*nearest, *keyword}, dtype=np.int64))
            similarity = dict(zip(ids[chosen].tolist(), sims[chosen].tolist(), strict=True))
            # Scaled between the best match and the least similar item, because
            # models differ in how much of the cosine range they use.
            low, high = float(sims.min()), max(similarity.values(), default=0.0)
            # In a store of a few facts that range is mostly noise.
            span = max(high - low, 2.5 * embedding.spec().margin)
            scaled = {i: 1.0 - (high - sim) / span for i, sim in similarity.items()}

        weight = 0.0 if semantic is None else 1.0 if mode == "semantic" else config.semantic_weight
        scores = {
            item_id: weight * scaled.get(item_id, 0.0) + (1.0 - weight) * keyword.get(item_id, 0.0)
            for item_id in similarity.keys() | keyword.keys()
        }
        reranking = allow_rerank and config.rerank and mode == "hybrid"
        keep = max(limit, config.rerank_candidates) if reranking else limit
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:keep]
        rows = _load(conn, ranked)

    hits = [
        Hit(
            item_id=i,
            kind=rows[i][0],
            ref=rows[i][1],
            doc_id=rows[i][2],
            position=rows[i][3],
            title=rows[i][4],
            body=rows[i][5],
            score=round(scores[i], 4),
            similarity=round(similarity[i], 4) if i in similarity else None,
            keyword=round(keyword[i], 4) if i in keyword else None,
        )
        for i in ranked
        if i in rows
    ]
    _judge(query, hits, max(similarity.values(), default=0.0))
    if reranking and len(hits) > 1:
        hits = _rerank(query, hits)
    return hits[:limit]


def _judge(query: str, hits: list[Hit], best: float) -> None:
    """Decide which hits are about the query rather than merely nearest to it."""
    model = embedding.spec()
    least = max(model.floor, best - model.margin)
    # A question scores well above the floor when there is an answer. The name of
    # a topic ("employer") may land just below it.
    topic = len(content_words(query)) <= 2
    for hit in hits:
        if hit.similarity is not None and hit.similarity >= least:
            continue
        # Short queries and names score low even for a perfect answer. Without a
        # vector to go by, half of the words have to do.
        share = coverage(query, f"{hit.title}\n{hit.body}") if hit.keyword is not None else 0.0
        hit.relevant = share >= (0.5 if hit.similarity is None else 1.0)
        if topic and not hit.relevant and hit.similarity is not None:
            hit.near = hit.similarity >= max(model.floor, best) - min(model.margin / 2, 0.05)


def _load(conn, item_ids: list[int]) -> dict[int, tuple]:
    rows: dict[int, tuple] = {}
    for start in range(0, len(item_ids), 500):
        part = item_ids[start : start + 500]
        marks = ", ".join("?" for _ in part)
        for row in conn.exec_driver_sql(
            f"SELECT id, kind, ref, doc_id, position, title, body FROM items WHERE id IN ({marks})",
            tuple(part),
        ):
            rows[row[0]] = tuple(row[1:])
    return rows


def _rerank(query: str, hits: list[Hit]) -> list[Hit]:
    head, tail = hits[: config.rerank_candidates], hits[config.rerank_candidates :]
    try:
        relevance = embedding.rerank(
            query, [f"{h.title}\n{h.body}" if h.kind == "chunk" else h.body for h in head]
        )
    except embedding.EmbeddingError as exc:
        logger.warning("%s", exc)
        return hits
    for hit, value in zip(head, relevance, strict=True):
        hit.rerank = round(value, 4)
        hit.score = round((hit.score + value) / 2, 4)
    head.sort(key=lambda h: -h.score)
    return head + tail
