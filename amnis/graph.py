"""The knowledge graph: real relations between facts, pages, and documents.

An edge exists only where something states the relation: a shared tag, a page
built from a source, a ``[[link]]`` in a note, or two facts whose meaning is
close.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from . import embedding, vectors
from .database import get_engine as get_db
from .memory import store
from .rag.engine import get_engine
from .wiki.compiler import get_compiler


def build(limit: int = 150, min_importance: int = 0) -> dict:
    """Nodes and edges. ``limit`` caps memories and documents separately."""
    nodes: list[dict] = []
    edges: dict[tuple[str, str, str], dict] = {}

    def connect(a: str, b: str, kind: str, label: str = "") -> None:
        if a != b and (b, a, kind) not in edges:
            edges.setdefault((a, b, kind), {"from": a, "to": b, "kind": kind, "label": label})

    memories = store.recall(limit=limit, min_importance=min_importance, touch=False)
    for m in memories:
        nodes.append(
            {
                "id": f"mem_{m['id']}",
                "label": m["fact"][:70] + ("…" if len(m["fact"]) > 70 else ""),
                "tooltip": m["fact"][:400],
                "group": "memory",
                "category": m["category"],
                "weight": m["importance"],
                "meta": {"id": m["id"], "category": m["category"], "tags": m["tags"]},
            }
        )

    pages = get_compiler().pages()
    page_node = {p["title"].casefold(): f"wiki_{p['id']}" for p in pages}
    for p in pages:
        nodes.append(
            {
                "id": f"wiki_{p['id']}",
                "label": p["title"][:44],
                "tooltip": f"{p['title']} — {len(p['sources'])} sources, revision {p['version']}",
                "group": "wiki",
                "weight": 6,
                "meta": {"id": p["id"], "title": p["title"]},
            }
        )

    documents = get_engine().sources(limit=limit)
    doc_node = {d["path"]: f"doc_{d['id']}" for d in documents}
    for d in documents:
        nodes.append(
            {
                "id": f"doc_{d['id']}",
                "label": (d["title"] or Path(d["path"]).stem)[:44],
                "tooltip": d["path"],
                "group": "document",
                "weight": 4,
                "meta": {"path": d["path"], "chunks": d["chunks"]},
            }
        )

    # Shared tags, joined as a ring: same connectivity as a clique with far
    # fewer lines. A tag on a quarter of everything is a category, not a link.
    by_tag: dict[str, list[str]] = {}
    for m in memories:
        for tag in m["tags"]:
            by_tag.setdefault(tag.casefold(), []).append(f"mem_{m['id']}")
    cap = max(4, len(memories) // 4)
    for tag, members in by_tag.items():
        if 2 <= len(members) <= cap:
            for a, b in zip(members, members[1:] + members[:1], strict=True):
                connect(a, b, "tag", tag)
        target = page_node.get(tag.replace("-", " ").replace("_", " "))
        if target:
            for member in members:
                connect(member, target, "topic", tag)

    for a, b, similarity in _similar_pairs([m["id"] for m in memories]):
        connect(f"mem_{a}", f"mem_{b}", "similar", f"{similarity:.2f}")

    for p in pages:
        for source in p["sources"]:
            if source in doc_node:
                connect(f"wiki_{p['id']}", doc_node[source], "source")
        for title in p["related"]:
            if title.casefold() in page_node:
                connect(f"wiki_{p['id']}", page_node[title.casefold()], "related")
    for source, target in get_engine().links():
        if source in doc_node and target in doc_node:
            connect(doc_node[source], doc_node[target], "link")

    return {
        "nodes": nodes,
        "edges": list(edges.values()),
        "counts": {
            "memories": len(memories),
            "wiki": len(pages),
            "documents": len(documents),
            "edges": len(edges),
            "total_memories": store.count(min_importance=min_importance),
        },
    }


def _similar_pairs(memory_ids: list[str], per_node: int = 2) -> list[tuple[str, str, float]]:
    """Each memory's closest neighbours, if they clear the model's threshold."""
    if not embedding.enabled() or len(memory_ids) < 2:
        return []
    item_ids, matrix = vectors.index.matrix("memory")
    if not len(item_ids):
        return []
    with get_db().connect() as conn:
        ref_of = dict(conn.exec_driver_sql("SELECT id, ref FROM items WHERE kind = 'memory'").fetchall())
    wanted = set(memory_ids)
    refs = [ref_of.get(int(i)) for i in item_ids]
    keep = np.array([r in wanted for r in refs], dtype=bool)
    refs = [r for r in refs if r in wanted]
    sims = matrix[keep] @ matrix[keep].T
    np.fill_diagonal(sims, -1.0)
    threshold = embedding.spec().related
    pairs = []
    for i, row in enumerate(sims):
        for j in np.argsort(-row)[:per_node]:
            if row[j] >= threshold:
                pairs.append((refs[i], refs[int(j)], float(row[j])))
    return pairs


def to_graphml(graph: dict) -> str:
    """GraphML for Gephi, yEd, Cytoscape, or networkx."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="group" for="node" attr.name="group" attr.type="string"/>',
        '  <key id="weight" for="node" attr.name="weight" attr.type="double"/>',
        '  <key id="kind" for="edge" attr.name="kind" attr.type="string"/>',
        '  <key id="elabel" for="edge" attr.name="label" attr.type="string"/>',
        '  <graph id="amnis" edgedefault="undirected">',
    ]
    for node in graph["nodes"]:
        lines.append(f"    <node id={quoteattr(node['id'])}>")
        lines.append(f'      <data key="label">{escape(_xml_safe(node["label"]))}</data>')
        lines.append(f'      <data key="group">{escape(node["group"])}</data>')
        lines.append(f'      <data key="weight">{node["weight"]}</data>')
        lines.append("    </node>")
    for edge in graph["edges"]:
        lines.append(f"    <edge source={quoteattr(edge['from'])} target={quoteattr(edge['to'])}>")
        lines.append(f'      <data key="kind">{escape(edge["kind"])}</data>')
        lines.append(f'      <data key="elabel">{escape(_xml_safe(edge["label"]))}</data>')
        lines.append("    </edge>")
    return "\n".join([*lines, "  </graph>", "</graphml>", ""])


def _xml_safe(text: str) -> str:
    """Drop control characters XML 1.0 cannot represent."""
    return "".join(c for c in text if c in "\t\n\r" or ord(c) >= 0x20)
