"""Amnis command line interface."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Any

from .version import __version__


def _json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str, ensure_ascii=False))


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _report(args: argparse.Namespace, data: dict, lines: list[str] | None = None) -> int:
    """JSON with ``--json``; otherwise the given lines, or ``key: value`` pairs."""
    if args.json:
        _json(data)
        return 0
    if lines is None:
        lines = [
            f"{key.replace('_', ' ')}: {value}"
            for key, value in data.items()
            if not isinstance(value, (dict, list)) and value is not None
        ]
    print("\n".join(lines))
    return 0


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _progress(label: str):
    if not sys.stderr.isatty():
        return None

    def show(count: int) -> None:
        print(f"\r{label} {count}", end="", file=sys.stderr, flush=True)

    return show


def _semantic_hint() -> None:
    """Say why results may be thinner than expected, once, on stderr."""
    from . import embedding, vectors

    if embedding.last_error():
        _warn(f"keyword search only: {embedding.last_error()}")
        return
    waiting = vectors.pending()
    if waiting:
        _warn(f"{waiting} items are not embedded yet; run `amnis reindex` to finish")


def _settings_hint() -> None:
    from .config import env_file, unread_env_file

    path = unread_env_file()
    if path:
        _warn(f"Amnis no longer reads settings from {path}; move them to {env_file()}")


def _memory_lines(memories: list[dict]) -> list[str]:
    lines = []
    for m in memories:
        state = "" if m["status"] == "active" else f" [{m['status']}]"
        state += "" if m.get("relevant", True) else " (weak match)"
        if m.get("upcoming"):
            state += f" [from {m['valid_from'][:10]}]"
        elif m["status"] == "active" and m.get("superseded_by") and m.get("valid_to"):
            state += f" [until {m['valid_to'][:10]}]"
        lines.append(f"{m['id'][:8]}  {m['importance']:>2}/10  {m['category']:<11} {m['fact']}{state}")
        details = [(m["timestamp"] or "")[:10], *(f"#{t}" for t in m["tags"])]
        lines.append(f"{'':17}{' '.join(d for d in details if d)}")
    return lines


# ─── Commands ──────────────────────────────────────────────────────────


def cmd_server(args: argparse.Namespace) -> int:
    from .server.mcp import main as run

    run(
        http=getattr(args, "http", False),
        host=getattr(args, "host", None),
        port=getattr(args, "port", None),
        insecure=getattr(args, "insecure", False),
    )
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from .server.web import main as run

    run(host=args.host, port=args.port, insecure=args.insecure)
    return 0


def cmd_remember(args: argparse.Namespace) -> int:
    from .memory import store

    saved = store.store(
        fact=args.fact,
        category=args.category,
        importance=args.importance,
        source=args.source,
        tags=args.tags,
        context=args.context,
        expiry=args.expiry,
        supersedes=args.supersedes,
        valid_from=args.valid_from,
    )
    lines = [f"{saved['result']} {saved['id']}"]
    for old in saved.get("superseded", []):
        lines.append(f"  replaced {old}")
    for old in saved.get("superseded_later", []):
        lines.append(f"  replaces {old} from {saved['valid_from'][:10]}")
    if saved.get("warning"):
        lines.append(f"  {saved['warning']}")
    for other in saved.get("similar", []):
        lines.append(f"  similar  {other['id'][:8]} ({other['similarity']:.2f}) {other['fact']}")
    if saved.get("similar"):
        lines.append("  If one is outdated: amnis remember … --supersedes <id>")
    return _report(args, saved, lines)


def cmd_recall(args: argparse.Namespace) -> int:
    from .memory import store

    results = store.recall(
        query=args.query,
        category=args.category,
        limit=args.limit,
        min_importance=args.min_importance,
        tags=args.tags,
        semantic=not args.no_semantic,
        as_of=args.as_of,
        status=None if args.all else "active",
    )
    if args.json:
        _json(results)
    else:
        shown = [m for m in results if m.get("relevant", True)] or results
        print("\n".join(_memory_lines(shown)) if results else "No memories matched.")
        if len(shown) < len(results):
            print(f"({len(results) - len(shown)} weak matches hidden; --json shows them)")
    if args.query and not args.no_semantic:
        _semantic_hint()
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    from .memory import store

    given = {
        "fact": args.fact,
        "category": args.category,
        "importance": args.importance,
        "tags": args.tags,
        "context": args.context,
        "expiry": args.expiry,
        "valid_from": args.valid_from,
    }
    fields = {k: v for k, v in given.items() if v is not None}
    if not fields:
        raise ValueError("nothing to change; pass at least one option")
    updated = store.update(args.memory_id, **fields)
    if updated is None:
        raise ValueError(f"no memory with id {args.memory_id}")
    return _report(args, updated, _memory_lines([updated]))


def cmd_forget(args: argparse.Namespace) -> int:
    from .memory import store

    report = store.forget(args.memory_id)
    if report is None:
        raise ValueError(f"no memory or conversation turn with id {args.memory_id}")
    lines = [f"Erased {report.get('kind', 'memory')} {args.memory_id}"]
    lines += [f"  wiki page {p['status']}: {p['title']}" for p in report.get("wiki_pages", [])]
    still = report.get("still_in", {})
    if report.get("earlier_versions") or still:
        lines.append("Not erased, but says or may say the same (`amnis forget <id>` erases more):")
    lines += [f"  it had replaced {m['id'][:8]}  {m['fact']}" for m in report.get("earlier_versions", [])]
    lines += [f"  conversation turn {t['id'][:8]}  {t['text']}" for t in still.get("conversations", [])]
    lines += [f"  memory {m['id'][:8]}  {m['text']}" for m in still.get("memories", [])]
    lines += [f"  document {d['path']}: {d['text']}" for d in still.get("documents", [])]
    lines += [f"  file {path}" for path in still.get("files", [])]
    lines += [f"  and {n} more {name}" for name, n in still.get("not_listed", {}).items()]
    return _report(args, {"deleted": True, "id": args.memory_id, **report}, lines)


def cmd_history(args: argparse.Namespace) -> int:
    from .memory import store

    found = store.history(args.memory_id)
    if found is None:
        raise ValueError(f"no memory with id {args.memory_id}")
    lines = _memory_lines([found["memory"]])
    for r in found["revisions"]:
        before = (r["before"] or {}).get("fact", "")
        lines.append(f"  revision {r['revision']:<5} {r['at'][:16]}  {r['action']:<10} before: {before}")
    lines += [f"  replaced     {m['id'][:8]}  {m['fact']}" for m in found["replaced"]]
    if found["replaced_by"]:
        lines.append(f"  replaced by  {found['replaced_by']['id'][:8]}  {found['replaced_by']['fact']}")
    return _report(args, found, lines)


def cmd_restore(args: argparse.Namespace) -> int:
    from .memory import store

    restored = store.restore(args.memory_id, args.revision)
    if restored is None:
        raise ValueError(f"no memory with id {args.memory_id}")
    lines = _memory_lines([restored])
    if restored.get("warning"):
        lines.append(restored["warning"])
    return _report(args, restored, lines)


def cmd_archive(args: argparse.Namespace) -> int:
    from .memory import store

    archived = store.archive(args.memory_id, args.same_as)
    if archived is None:
        raise ValueError(f"no memory with id {args.memory_id}")
    return _report(args, archived, [f"Archived. Bring it back with `amnis restore {archived['id'][:8]}`."])


def cmd_list(args: argparse.Namespace) -> int:
    from .memory import episodic
    from .rag.engine import get_engine
    from .wiki.compiler import get_compiler

    if args.what == "documents":
        found = get_engine().sources(limit=args.limit, offset=args.offset)
        lines = [f"{d['chunks'] or 0:>5} passages  {d['path']}" for d in found]
    elif args.what == "wiki":
        found = get_compiler().pages(limit=args.offset + args.limit)[args.offset :]
        lines = [f"{p['last_compiled'][:10] if p['last_compiled'] else '-':>10}  {p['title']}" for p in found]
    else:
        found = episodic.list_sessions(limit=args.limit, offset=args.offset)
        lines = [f"{s['last_seen'][:10]}  {s['episodes']:>4} turns  {s['session_id']}" for s in found]
    return _report(args, {args.what: found}, lines or [f"No {args.what} yet."])


def cmd_context(args: argparse.Namespace) -> int:
    from . import context

    built = context.build(args.query, args.max_tokens, args.include or context.INCLUDE)
    return _report(args, built, [built["context"]] if built["context"] else [])


def cmd_search(args: argparse.Namespace) -> int:
    from .rag.engine import get_engine

    where = {"path_prefix": args.path} if args.path else None
    results = get_engine().search(args.query, limit=args.limit, mode=args.mode, where=where)
    if args.json:
        _json(results)
    elif not results:
        print("No results.")
    else:
        for r in results:
            heading = f" > {r['heading']}" if r["heading"] else ""
            weak = "" if r["relevant"] else "  (weak match)"
            print(f"{r['score']:.3f}  {r['source']}{heading}  [{r['chunk']}/{r['total_chunks']}]{weak}")
            print("       " + " ".join(r["content"].split())[:300])
    if args.mode != "keyword":
        _semantic_hint()
    return 0


def _index_lines(result: dict) -> list[str]:
    lines = [
        f"{result['files_indexed']} of {result['total_found']} files changed, "
        f"{result['chunks_indexed']} passages written, {result['removed']} deleted files dropped"
    ]
    if result.get("outside"):
        lines.append(
            f"  {result['outside']} documents from outside the notes directories stay searchable; "
            "`amnis unindex FILE-OR-FOLDER` drops them"
        )
    return lines + [f"  ! {e}" for e in result["errors"]]


def cmd_index(args: argparse.Namespace) -> int:
    from .rag.engine import get_engine

    result = get_engine().index_file(args.path, origin=args.origin)
    line = f"{result.get('reason', 'indexed')}: {result['file']} ({result['chunks'] or 0} passages)"
    if result.get("warning"):
        _warn(result["warning"])
    return _report(args, result, [line])


def cmd_unindex(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .rag.engine import get_engine

    engine = get_engine()
    path = Path(args.path).expanduser()
    names = dict.fromkeys((args.path, os.path.abspath(path), str(path.resolve())))
    passages = sum(engine.delete_source(name) for name in names)
    documents = sum(engine.delete_folder(name) for name in names) + bool(passages)
    _report(args, {"path": args.path, "documents_removed": documents})
    return 0 if documents else 1


def cmd_index_notes(args: argparse.Namespace) -> int:
    from .rag.engine import get_engine

    result = get_engine().index_notes(progress=_progress("embedding"))
    if result.get("warning"):
        _warn(result["warning"])
    return _report(args, result, _index_lines(result))


def cmd_index_wiki(args: argparse.Namespace) -> int:
    from .rag.engine import get_engine

    result = get_engine().index_wiki(progress=_progress("embedding"))
    return _report(args, result, _index_lines(result))


def cmd_watch(args: argparse.Namespace) -> int:
    from .config import config
    from .rag.engine import get_engine

    print(f"Watching {', '.join(str(p) for p in config.notes_dirs)} (every {args.interval}s, Ctrl+C stops)")
    engine = get_engine()
    told: list[str] = []
    while True:
        result = engine.index_notes()
        if result["files_indexed"] or result["removed"]:
            print(time.strftime("%H:%M:%S"), _index_lines(result)[0], flush=True)
        for error in result["errors"]:
            if error not in told:  # once, not every few seconds
                _warn(error)
        told = result["errors"]
        time.sleep(args.interval)


def cmd_reindex(args: argparse.Namespace) -> int:
    from . import embedding, vectors

    try:
        if args.force:
            embedding.embed_passages(["ready"])  # or there would be no vectors at all for a while
            vectors.discard_all()
        done = vectors.embed_pending(progress=_progress("embedded"))
    except embedding.EmbeddingError as exc:
        raise ValueError(f"cannot embed: {exc}") from exc
    if embedding.enabled():
        vectors.discard_other_models()
    result = {"embedded": done, "pending": vectors.pending()}
    if vectors.refused:
        result["refused"] = len(vectors.refused)
        _warn(
            f"{len(vectors.refused)} items stay without a vector: {next(iter(vectors.refused.values()))[1]}"
        )
    return _report(args, result)


def cmd_compile_wiki(args: argparse.Namespace) -> int:
    from .wiki.compiler import get_compiler

    result = get_compiler().compile(topics=args.topics or None, force=args.force)
    lines = [f"{result['changed']} of {result['compiled']} pages written"]
    lines += [f"  {p['status']:<9} {p['title']}" for p in result["pages"] if p["status"] != "unchanged"]
    for page in result["pages"]:
        if page.get("warning"):
            _warn(f"{page['title']}: {page['warning']}")
    return _report(args, result, lines)


def cmd_wiki_query(args: argparse.Namespace) -> int:
    from .wiki.compiler import get_compiler

    result = get_compiler().query(args.question, limit=args.limit)
    lines = []
    for page in result["pages"]:
        weak = "" if page["relevant"] else "  (weak match)"
        lines += [f"── {page['title']}{weak}", page["content"], ""]
    return _report(args, result, lines or ["No page covers that."])


def cmd_wiki_lint(args: argparse.Namespace) -> int:
    from .wiki.compiler import get_compiler

    result = get_compiler().lint()
    lines = [f"{result['issues_found']} issues in {result['pages_checked']} pages"]
    lines += [f"  {i['issue']:<16} {i['page']}: {i['detail']}" for i in result["issues"]]
    _report(args, result, lines)
    return 1 if result["issues_found"] else 0


def cmd_wiki_delete(args: argparse.Namespace) -> int:
    from .wiki.compiler import get_compiler

    if not get_compiler().delete_page(args.page):
        raise ValueError(f"no wiki page named {args.page!r}")
    return _report(args, {"deleted": args.page})


def cmd_consolidate(args: argparse.Namespace) -> int:
    from .memory import consolidation

    result = consolidation.run_pipeline(limit=args.limit)
    lines = [
        f"{result['episodes_read']} episodes read, {result['facts_created']} facts created, "
        f"{result['facts_reinforced']} reinforced, {result['reflection']['themes_created']} themes"
    ]
    lines += [
        f"  conflict: {c['new_id'][:8]} “{c['new']}” vs {c['existing_id'][:8]} “{c['existing']}”"
        for c in result["conflicts"]
    ]
    for warning in result.get("warnings", []):
        _warn(warning)
    return _report(args, result, lines)


def cmd_prune(args: argparse.Namespace) -> int:
    from .memory import pruning

    result = pruning.run_pipeline(dry_run=args.dry_run)
    lines = [
        f"{'Would archive' if args.dry_run else 'Archived'}: {result['expired']} expired, "
        f"{result['duplicates']} duplicates, {result['stale']} stale. "
        f"Confidence lowered on {result['confidence_decayed']}."
    ]
    lines += [
        f"  duplicate {d['removed_id'][:8]} of {d['kept_id'][:8]}: {d['removed']}"
        for d in result["duplicate_details"]
    ]
    lines += [f"  stale     {d['id'][:8]}: {d['fact']}" for d in result["stale_details"]]
    lines.append(result["note"])
    if result["possible_duplicates"]:
        lines.append("Similar facts, left for you to judge (amnis forget <id>, or remember … --supersedes):")
    for pair in result["possible_duplicates"]:
        lines += [f"  {i[:8]}  {fact}" for i, fact in zip(pair["ids"], pair["facts"], strict=True)] + [""]
    return _report(args, result, lines)


def cmd_purge(args: argparse.Namespace) -> int:
    from .memory import pruning

    if not args.yes:
        raise ValueError("this erases archived facts for good; add --yes to confirm")
    return _report(args, {"erased": pruning.purge_archived(args.days)})


def cmd_episodic_log(args: argparse.Namespace) -> int:
    from .memory import episodic

    content = sys.stdin.read() if args.content == "-" else args.content
    entry = episodic.log_episode(
        args.session_id, args.role, content, summary=args.summary, topics=args.topics, outcome=args.outcome
    )
    return _report(args, entry, [f"logged {entry['id']}"])


def cmd_episodic_recall(args: argparse.Namespace) -> int:
    from .memory import episodic

    if args.id:
        turn = episodic.get_episode(args.id)
        if turn is None:
            raise ValueError(f"no conversation turn with id {args.id}")
        return _report(args, turn, [turn["content"]])
    episodes = episodic.recall_episodes(
        session_id=args.session_id,
        topic=args.topic,
        role=args.role,
        limit=args.limit,
        since=args.since,
        until=args.until,
        query=args.query,
        offset=args.offset,
    )
    if args.json:
        _json(episodes)
    else:
        for e in episodes:
            weak = "" if e.get("relevant", True) else "  (weak match)"
            print(f"{e['id'][:8]}  {(e['timestamp'] or '')[:16]}  {e['role']:<9} [{e['session_id']}]{weak}")
            print("  " + " ".join(e["content"].split()) + (" …" if e["truncated"] else ""))
        if not episodes:
            print("No episodes matched.")
    return 0


def cmd_episodic_prune(args: argparse.Namespace) -> int:
    from .config import config
    from .memory import episodic

    days = args.days or config.episodic_retention_days
    return _report(args, {"pruned": episodic.prune_old_episodes(days=days), "retention_days": days})


def cmd_graph(args: argparse.Namespace) -> int:
    from . import graph
    from .files import write_private

    data = graph.build(limit=args.limit)
    text = (
        graph.to_graphml(data) if args.format == "graphml" else json.dumps(data, indent=2, ensure_ascii=False)
    )
    if args.output == "-":
        print(text)
    else:
        write_private(args.output, text)
        counts = {"nodes": len(data["nodes"]), "edges": len(data["edges"]), "file": args.output}
        line = f"{counts['nodes']} nodes and {counts['edges']} edges written to {args.output}"
        return _report(args, counts, [line])
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from . import backup
    from .files import open_private

    lines = backup.export_lines(include_episodes=not args.no_episodes)
    if args.output == "-":
        for line in lines:
            print(line)
        return 0
    count = -1  # the header is not a record
    with open_private(args.output) as handle:
        for line in lines:
            handle.write(line + "\n")
            count += 1
    return _report(
        args, {"records": count, "file": args.output}, [f"{count} records written to {args.output}"]
    )


def cmd_import(args: argparse.Namespace) -> int:
    from . import backup

    if args.input == "-":
        result = backup.import_lines(sys.stdin)
    else:
        with open(args.input, encoding="utf-8") as handle:
            result = backup.import_lines(handle)
    return _report(args, result)


def cmd_backup(args: argparse.Namespace) -> int:
    from . import backup

    return _report(args, {"backup": str(backup.backup(args.output))})


def cmd_restore_backup(args: argparse.Namespace) -> int:
    from . import backup

    result = backup.restore_backup(args.backup)
    lines = [f"Restored {result['database']} from {result['restored']}"]
    if result.get("previous"):
        lines.append(f"What was there before is in {result['previous']}")
    lines.append("Restart Amnis servers that are running, and run `amnis doctor`.")
    return _report(args, result, lines)


def cmd_doctor(args: argparse.Namespace) -> int:
    from . import doctor

    result = doctor.run(fix=args.fix)
    lines = [f"  fixed: {f}" for f in result["fixed"]]
    for p in result["problems"]:
        lines.append(f"  {p['check']}: {p['detail']}")
        if p.get("hint"):
            lines.append(f"      {p['hint']}")
    lines += [f"  note: {n}" for n in result.get("notes", [])]
    _report(args, result, ["Everything checks out." if result["ok"] else "Problems found:", *lines])
    return 0 if result["ok"] else 1


def cmd_status(args: argparse.Namespace) -> int:
    from . import status

    report = status.report()
    if args.json:
        _json(report)
        return 1 if report["errors"] else 0
    memory, rag = report["memory"], report["rag"]
    inactive = memory.get("superseded", 0) + memory.get("archived", 0)
    print(f"Amnis {report['version']}: {report['status']}")
    print(
        f"  Memories   {memory.get('total_memories', 0)}" + (f" (+{inactive} inactive)" if inactive else "")
    )
    print(f"  Documents  {rag.get('unique_sources', 0)} ({rag.get('total_chunks', 0)} passages)")
    print(f"  Wiki       {report['wiki'].get('total_pages', 0)} pages")
    print(
        f"  Episodes   {report['episodic'].get('total_episodes', 0)}"
        f" ({report['episodic'].get('unconsolidated', 0)} not consolidated)"
    )
    semantic = rag.get("embedding", {})
    waiting = semantic.get("pending", 0)
    print(f"  Embedding  {semantic.get('model') or 'off'}" + (f", {waiting} pending" if waiting else ""))
    print(f"  Data       {report['config']['data_dir']}")
    for layer, message in report["errors"].items():
        print(f"  ! {layer}: {message}", file=sys.stderr)
    for note in report.get("notes", []):
        print(f"  {note}", file=sys.stderr)
    for name in report["config"].get("ignored_env_vars", []):
        print(f"  ! {name} is set but not a known setting", file=sys.stderr)
    return 1 if report["errors"] else 0


def cmd_init(args: argparse.Namespace) -> int:
    from .config import config
    from .files import make_private_dir
    from .rag.engine import get_engine
    from .wiki.compiler import get_compiler

    for directory in (config.data_dir, config.notes_dir, config.wiki_dir):
        make_private_dir(directory)
    notes = [str(p) for p in config.notes_dirs]
    if not args.json:
        print(f"Data   {config.data_dir}")
        print(f"Notes  {', '.join(notes)}")
    result = get_engine().index_notes(progress=_progress("embedding"))
    lines = _index_lines(result)
    if result.get("warning"):
        _warn(result["warning"])
    report = {"data_dir": str(config.data_dir), "notes_dirs": notes, "index": result}
    if not args.skip_wiki:
        report["wiki_pages"] = get_compiler().compile()["changed"]
        lines.append(f"{report['wiki_pages']} wiki pages written")
    lines.append('Ready. Try: amnis remember "I prefer dark mode" -c preference')
    return _report(args, report, lines)


# ─── Parser ────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amnis",
        description="Long-term memory for AI agents: facts, documents, and a compiled wiki.",
        epilog="Run `amnis <command> --help` for the options of one command.",
    )
    parser.add_argument("--version", action="version", version=f"amnis {__version__}")
    parser.add_argument("--json", action="store_true", help="print JSON")
    # Accepted after the command too, without overwriting a --json given before it.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print JSON")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add(name: str, func, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text, parents=[shared])
        p.set_defaults(func=func)
        return p

    def listen(p: argparse.ArgumentParser) -> None:
        p.add_argument("--host", help="address to listen on")
        p.add_argument("--port", type=int)
        p.add_argument("--insecure", action="store_true", help="allow a non-local address without a token")

    p = add("init", cmd_init, "Create the data directories, index notes, compile the wiki.")
    p.add_argument("--skip-wiki", action="store_true")
    add("status", cmd_status, "Show the health and size of every layer.")
    p = add("doctor", cmd_doctor, "Check that every index agrees with the data.")
    p.add_argument("--fix", action="store_true", help="rebuild derived data where needed")

    p = add("server", cmd_server, "Run the MCP server (the default command).")
    p.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    listen(p)
    p = add("web", cmd_web, "Run the dashboard.")
    listen(p)

    p = add("remember", cmd_remember, "Store a fact.")
    p.add_argument("fact")
    p.add_argument(
        "-c", "--category", default="general", help="preference, fact, event, procedure, … or your own"
    )
    p.add_argument("-i", "--importance", type=int, default=5, choices=range(1, 11), metavar="1-10")
    p.add_argument("-t", "--tags", type=_csv, help="comma-separated")
    p.add_argument("--context", help="background that helps interpret the fact")
    p.add_argument("--supersedes", type=_csv, metavar="IDS", help="ids of facts this one replaces")
    p.add_argument("--valid-from", metavar="DATE", help="when it became true")
    p.add_argument("--expiry", metavar="DATE", help="the last day it holds")
    p.add_argument("--source", default="cli")

    p = add("recall", cmd_recall, "Recall facts by meaning and keyword.")
    p.add_argument("query", nargs="?", default="")
    p.add_argument("-c", "--category")
    p.add_argument("-n", "--limit", type=_positive, default=10)
    p.add_argument("-m", "--min-importance", type=int, default=0)
    p.add_argument("-t", "--tags", type=_csv)
    p.add_argument("--as-of", metavar="DATE", help="what was true on that date")
    p.add_argument("--all", action="store_true", help="include superseded and archived facts")
    p.add_argument("--no-semantic", action="store_true", help="keywords only")

    p = add("update", cmd_update, "Correct a fact in place.")
    p.add_argument("memory_id")
    p.add_argument("--fact")
    p.add_argument("-c", "--category")
    p.add_argument("-i", "--importance", type=int, choices=range(1, 11), metavar="1-10")
    p.add_argument("-t", "--tags", type=_csv)
    p.add_argument("--context", help='"" clears it')
    p.add_argument("--expiry", help='"" clears it')
    p.add_argument("--valid-from", metavar="DATE", help='since when it holds; "" clears it')

    p = add("forget", cmd_forget, "Erase a fact and its history, or a logged turn.")
    p.add_argument("memory_id", metavar="id")
    p = add("history", cmd_history, "Show earlier versions of a fact.")
    p.add_argument("memory_id")
    p = add("restore", cmd_restore, "Bring back an archived fact or an earlier version.")
    p.add_argument("memory_id")
    p.add_argument("--revision", type=int, help="revision number from `amnis history`")

    p = add("archive", cmd_archive, "Take a fact out of recall without erasing it.")
    p.add_argument("memory_id")
    p.add_argument("--same-as", metavar="ID", help="the fact that says the same and stays")

    p = add("context", cmd_context, "Print a context block for an agent.")
    p.add_argument("query", nargs="?", default="", help="topic; omit for a profile of the user")
    p.add_argument("--max-tokens", type=_positive, default=1500)
    p.add_argument("--include", type=_csv, help="memories,documents,episodes")

    p = add("search", cmd_search, "Search indexed documents.")
    p.add_argument("query")
    p.add_argument("-n", "--limit", type=_positive, default=5)
    p.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    p.add_argument("--path", metavar="PATH", help="only documents in this folder, or this file")

    p = add("list", cmd_list, "List indexed documents, wiki pages, or conversations.")
    p.add_argument("what", choices=["documents", "wiki", "conversations"])
    p.add_argument("-n", "--limit", type=_positive, default=100)
    p.add_argument("--offset", type=int, default=0, help="skip this many first")

    p = add("index", cmd_index, "Index one file.")
    p.add_argument("path")
    p.add_argument("--origin", default="note", choices=["note", "wiki"])
    p = add("unindex", cmd_unindex, "Drop a file, or everything below a folder, from the index.")
    p.add_argument("path")
    add("index-notes", cmd_index_notes, "Bring the index up to date with the notes directories.")
    add("index-wiki", cmd_index_wiki, "Index hand-written pages in the wiki directory.")
    p = add("watch", cmd_watch, "Keep the notes index up to date until stopped.")
    p.add_argument("--interval", type=_positive, default=10, metavar="SECONDS")
    p = add("reindex", cmd_reindex, "Embed everything that has no vector yet.")
    p.add_argument("--force", action="store_true", help="embed everything again")

    p = add("compile-wiki", cmd_compile_wiki, "Build wiki pages from notes and memories.")
    p.add_argument("topics", nargs="*", help="default: every topic found")
    p.add_argument("--force", action="store_true", help="rebuild unchanged pages too")
    p = add("wiki-query", cmd_wiki_query, "Find the wiki pages that cover a question.")
    p.add_argument("question")
    p.add_argument("-n", "--limit", type=_positive, default=3)
    add("wiki-lint", cmd_wiki_lint, "List wiki pages that need attention (exit 1 if any).")

    p = add("wiki-delete", cmd_wiki_delete, "Delete a compiled page and its file.")
    p.add_argument("page", help="title or id")

    p = add("consolidate", cmd_consolidate, "Distil new episodes into facts.")
    p.add_argument("--limit", type=_positive, help="episodes to read at most")
    p = add("prune", cmd_prune, "Archive expired, repeated, and stale facts.")
    p.add_argument("--dry-run", action="store_true", help="only show what would happen")
    p = add("purge", cmd_purge, "Erase archived facts for good.")
    p.add_argument("--days", type=int, default=90, help="archived at least this long ago (default 90)")
    p.add_argument("--yes", action="store_true")

    p = add("episodic-log", cmd_episodic_log, "Log a conversation turn.")
    p.add_argument("session_id")
    p.add_argument("role", choices=["user", "assistant", "tool", "system"])
    p.add_argument("content", help="'-' reads standard input")
    p.add_argument("--summary")
    p.add_argument("--topics", type=_csv)
    p.add_argument("--outcome", choices=["success", "failure", "neutral"])
    p = add("episodic-recall", cmd_episodic_recall, "Find logged turns.")
    p.add_argument("query", nargs="?")
    p.add_argument("--id", help="print this one turn in full")
    p.add_argument("--session-id")
    p.add_argument("--topic")
    p.add_argument("--role", choices=["user", "assistant", "tool", "system"])
    p.add_argument("--since", metavar="DATE")
    p.add_argument("--until", metavar="DATE")
    p.add_argument("-n", "--limit", type=_positive, default=20)
    p.add_argument("--offset", type=int, default=0, help="skip this many first")
    p = add(
        "episodic-prune", cmd_episodic_prune, "Delete episodes past the retention window or session limit."
    )
    p.add_argument("--days", type=_positive)

    p = add("graph", cmd_graph, "Export the knowledge graph.")
    p.add_argument("-o", "--output", default="-")
    p.add_argument("--format", choices=["json", "graphml"], default="json")
    p.add_argument("--limit", type=_positive, default=1000)
    p = add("export", cmd_export, "Write facts and episodes as JSON lines.")
    p.add_argument("-o", "--output", default="-")
    p.add_argument("--no-episodes", action="store_true")
    p = add("import", cmd_import, "Read an export; what already exists is skipped.")
    p.add_argument("input", help="file, or '-' for standard input")
    p = add("backup", cmd_backup, "Copy the live database to a single file.")
    p.add_argument("-o", "--output")
    p = add("restore-backup", cmd_restore_backup, "Replace the live database with a backup.")
    p.add_argument("backup", help="file written by `amnis backup`")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command not in ("status", "doctor"):  # these report it themselves
            _settings_hint()
        # Agent hosts start the server without arguments.
        code = (args.func(args) if args.command else cmd_server(args)) or 0
        sys.stdout.flush()  # here, where a closed pipe can still be handled
        return code
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        # The reader, such as `head`, has seen enough. Python would complain while exiting.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except Exception as exc:
        message = _known_failure(exc)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
        return 1


def _known_failure(exc: Exception) -> str | None:
    """One line for a failure the user can act on; ``None`` for a bug, which keeps its traceback."""
    if isinstance(exc, (ValueError, OSError, RuntimeError)):
        return str(exc)
    if isinstance(exc, sqlite3.Error):  # from a backup, which works below SQLAlchemy
        return f"The database could not be read or written: {exc}."
    from sqlalchemy.exc import DBAPIError

    if not isinstance(exc, DBAPIError):
        return None
    from .config import config

    hint = {
        "file is not a database": "It is damaged or not an Amnis database; see `amnis restore-backup`.",
        "database disk image is malformed": "It is damaged; see `amnis restore-backup`.",
        "attempt to write a readonly database": "Check who owns the file and its directory.",
    }
    return " ".join([f"{config.memory_db}: {exc.orig}.", hint.get(str(exc.orig), "")]).strip()


if __name__ == "__main__":
    sys.exit(main())
