# Amnis ☀️

**Long-term memory for AI agents: facts, documents, and a compiled wiki in one local SQLite file.**

Language models start every conversation from zero. Amnis is an [MCP](https://modelcontextprotocol.io/) server that
gives any agent (Hermes, Claude, and others) a memory that lasts, plus a dashboard for you to see and correct what it
knows. It runs on the CPU, needs no API key, and sends nothing anywhere.

![Amnis dashboard](assets/screenshots/dashboard.png)

## What it does

- **Remembers facts** with category, importance, tags, and dates. A fact that stops being true is *superseded*, not
  overwritten: recall returns the current one, `as_of` returns what was true then.
- **Searches your notes** by meaning and by keyword together, and reads around a hit.
- **Logs conversations** and distils them into facts, reading each turn once.
- **Compiles a wiki** from notes and facts: one page per topic, rebuilt only when its material changes.
- **Hands an agent the right context** in one call, within a token budget.
- **Never deletes behind your back.** Clean-up archives; facts are erased only by `forget` and `purge`, logged turns only
  by `episodic-prune`.

## Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/mandoof1/amnis.git
cd amnis
python3 -m venv env
source env/bin/activate          # fish: source env/bin/activate.fish
pip install -e .

amnis init                       # create the data directory, index notes, compile the wiki
amnis remember "I prefer dark mode in every editor" -c preference -i 8
amnis recall "what theme do I like"
amnis web                        # http://127.0.0.1:8799
```

The first search downloads the embedding model (34 MB) from Hugging Face. Without a network everything still works
by keyword, and catches up later.

### Connect an agent

Point your MCP client at the `amnis` command inside the environment. Most clients use this form:

```json
{"mcpServers": {"amnis": {"command": "/path/to/amnis/env/bin/amnis", "args": ["server"]}}}
```

Hermes (`config.yaml`):

```yaml
mcp_servers:
  amnis:
    command: /path/to/amnis/env/bin/amnis
    args: ["server"]
```

The server tells the agent when to use it. For more guidance, install the skill in
[`skills/amnis-skill`](skills/amnis-skill/SKILL.md).

For clients that connect over HTTP, run `amnis server --http` and use `http://127.0.0.1:8798/mcp`.

## How well it retrieves

[LoCoMo](https://github.com/snap-research/locomo) holds ten long conversations and 1,535 answerable questions
annotated with the turns that answer them. Every turn becomes one memory; recall then has to find the right ones among
370 to 690. No language model is involved, so this measures retrieval, not question answering.

| | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|
| Amnis 0.2 | 7.4% | 8.4% | 6.7% |
| Amnis 0.3, keywords only | 54.6% | 62.5% | 47.1% |
| **Amnis 0.3** | **65.2%** | **72.7%** | **56.7%** |

0.2 scored low because of a bug: it discarded most good matches before ranking them. The fusion weight was chosen on
the first five conversations; on the other five Recall@10 is 71.3%, against 74.1% on the first. Reproduce with
`python benchmarks/locomo.py`.

Recall takes a median of 12 ms with 1,000 facts, 46 ms with 10,000, and 143 ms with 50,000 on a desktop CPU
(`python benchmarks/scale.py`), using between 170 and 420 MB of memory.

## MCP tools

`AMNIS_TOOLS=core` advertises only the first group: 9 tools instead of 20, about 2,300 tokens of agent context instead
of 3,700.

| Core tool | Purpose |
|---|---|
| `amnis_context` | Everything relevant to a topic in one block, or a profile of the user |
| `amnis_remember` | Store a fact; `supersedes` replaces outdated ones |
| `amnis_recall` | Find facts by meaning and keyword, now or `as_of` a date |
| `amnis_update_memory` | Correct a fact in place |
| `amnis_forget` | Erase a fact and its history |
| `amnis_search` | Search documents: hybrid, semantic, or keyword |
| `amnis_read_document` | Read around a passage |
| `amnis_episodic_log` | Log a conversation turn |
| `amnis_status` | Health and size of every layer |

| Further tool | Purpose |
|---|---|
| `amnis_episodic_recall` | Find earlier turns by meaning, session, topic, speaker, or date |
| `amnis_memory_history` | Earlier versions of a fact |
| `amnis_restore_memory` | Bring back an archived fact or an earlier version |
| `amnis_consolidate` | Distil logged turns into facts |
| `amnis_prune_memory` | Archive expired, repeated, and stale facts, and list similar ones; previews by default |
| `amnis_index_file` | Index one file |
| `amnis_index_notes` | Bring the notes index up to date |
| `amnis_list_sources` | List indexed documents |
| `amnis_compile_wiki` | Build wiki pages |
| `amnis_wiki_query` | Find the pages that cover a question |
| `amnis_wiki_lint` | Find outdated pages, lost sources, and duplicate titles |

## Command line

Every command accepts `--json`; `amnis <command> --help` lists its options.

| Command | Purpose |
|---|---|
| `init` | Create the data directories, index notes, compile the wiki |
| `status` | Health and size of every layer |
| `doctor [--fix]` | Check that every index agrees with the data, and rebuild what does not |
| `server [--http]` | Run the MCP server (the default) |
| `web [--host H] [--port P]` | Run the dashboard |
| `remember "fact" [-c CATEGORY] [-i 1-10] [-t a,b] [--supersedes ID]` | Store a fact |
| `recall ["query"] [--as-of DATE] [--all]` | Find facts |
| `update ID [--fact …]` | Correct a fact |
| `forget ID` | Erase a fact and its history, or one logged turn, and list what else says the same |
| `history ID` | Earlier versions of a fact |
| `archive ID [--same-as ID]` | Take a fact out of recall without erasing it |
| `restore ID [--revision N]` | Bring back an archived fact or an earlier version |
| `context ["topic"] [--max-tokens N]` | Print a context block for an agent |
| `search "query" [--mode hybrid\|semantic\|keyword] [--path FOLDER]` | Search documents |
| `list documents\|wiki\|conversations` | List what is stored besides facts |
| `index PATH` | Index one file |
| `unindex PATH` | Drop a file, or everything below a folder, from the index |
| `index-notes` | Bring the index up to date with the notes directories |
| `index-wiki` | Index hand-written pages in the wiki directory |
| `watch [--interval S]` | Keep the notes index up to date until stopped |
| `reindex [--force]` | Embed everything that has no vector yet, or everything |
| `compile-wiki [topic …] [--force]` | Build wiki pages |
| `wiki-query "question"` | Find the pages that cover a question |
| `wiki-lint` | List pages that need attention (exit 1 if any) |
| `wiki-delete PAGE` | Delete a compiled page and its file |
| `consolidate` | Distil logged turns into facts |
| `prune [--dry-run]` | Archive expired, repeated, and stale facts, and list similar ones |
| `purge --yes [--days N]` | Erase archived facts for good |
| `episodic-log SESSION ROLE TEXT` | Log a turn (`-` reads standard input) |
| `episodic-recall ["query"]` | Find logged turns |
| `episodic-prune [--days N]` | Delete turns past the retention window or the session limit |
| `graph [--format graphml] [-o FILE]` | Export the knowledge graph |
| `export [-o FILE]` | Write facts and turns as JSON lines, without the edit history (`backup` has it) |
| `import FILE` | Read an export; what already exists is skipped |
| `backup [-o FILE]` | Copy the live database to a single file |
| `restore-backup FILE` | Replace the live database with a backup, keeping a copy of what was there |

## Dashboard

`amnis web` opens on a river: every fact that is true flows in it, coloured by kind, from the first one stored to
today. Drag the marker back to see what was true on any earlier day. The small lakes beside it are facts that were
replaced.

![Facts, with one opened](assets/screenshots/facts.png)

- **Facts** are edited in place, with every earlier version one click away. Several can be tagged, moved, or archived
  at once.
- **Library** holds the wiki and your notes, readable and linked to each other.
- **Conversations** shows what was said, and which facts came out of it.
- **Map** draws what is connected: shared tags, pages, links between notes, and facts close in meaning.
- **Upkeep** checks the indexes and asks about facts that look alike.
- **Search** covers all of it, and shows the exact text an agent would get for the same words.

`/` searches, `Ctrl K` opens the commands, `n` adds a fact, `1` to `6` switch sections, and `?` lists the rest. An open
page follows along while agents write. It works on a phone, in light and dark, and loads nothing from other servers.

![Map of a memory](assets/screenshots/map.png)

To start it with your session, create `~/.config/systemd/user/amnis-web.service`:

```ini
[Unit]
Description=Amnis dashboard

[Service]
ExecStart=%h/amnis/env/bin/amnis web
Restart=on-failure

[Install]
WantedBy=default.target
```

and run `systemctl --user enable --now amnis-web`.

## Configuration

Settings are environment variables, or lines in `~/amnis/data/.env`. These matter most:

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_DATA_DIR` | `~/amnis/data` | Where everything lives |
| `AMNIS_NOTES_DIR` | `<data>/notes` | Documents to index |
| `AMNIS_EXTRA_NOTES_DIRS` | `[]` | More of them: `'["~/vault"]'` |
| `AMNIS_EMBEDDING_MODEL` | `snowflake-arctic-embed-s` | `multilingual-e5-small` for other languages than English |
| `AMNIS_LLM_URL` | | An OpenAI-compatible server, for better consolidation and wiki prose |
| `AMNIS_TOOLS` | `full` | `core` for fewer tools |
| `AMNIS_API_TOKEN` | | Required on every request when set |

[docs/configuration.md](docs/configuration.md) lists all of them.

## Security

- Both servers listen on localhost only, and refuse any other address unless a token is set.
- Web pages you visit cannot reach them: requests from other origins and unknown host names are rejected.
- With `AMNIS_API_TOKEN` set, reads need the token as well as writes, in an `X-Amnis-Token` or bearer header.
- Over HTTP, only files inside the notes and wiki directories can be indexed.
- A `.env` file in the directory an agent happens to work in is ignored, so a cloned repository cannot redirect Amnis.
- Everything Amnis writes is readable by your user only. It is not encrypted.
- `forget` erases a fact, its history, its markdown file, and the wiki pages built from it, and overwrites the text in
  the database file. It then lists what else says, or may say, the same: conversation turns, your notes, other facts,
  and old copies of the database in the data directory. `forget` with the id of a turn erases that too. Backups and
  exports kept elsewhere are yours to delete.
- Stored text can come from anywhere. Amnis tells agents to treat it as data, but cannot enforce that.

## Where things are

```
~/amnis/data/
├── memory.db        # facts, history, documents, wiki, episodes, both search indexes
├── notes/           # your documents
└── wiki/            # compiled pages, next to any you write yourself
    └── facts/       # one markdown file per fact
```

`memory.db` is the only source of truth. Copy it with `amnis backup` and bring a copy back with
`amnis restore-backup`, not with `cp`: recent changes are in `memory.db-wal` beside it, and SQLite would apply an old
one to a new file. Pages you write or edit in `wiki/` are never overwritten. [docs/architecture.md](docs/architecture.md) explains how it fits together.

## Upgrading from 0.1 or 0.2

```bash
git pull && pip install -e .
amnis status        # upgrades the database, keeping a copy as memory.db.pre-0.3.bak
amnis reindex       # embeds everything with the new model
```

Stop running servers first, so that old and new code do not share the database. If your settings are in a `.env` in the
directory you start Amnis from, move them to `~/amnis/data/.env`, or name the file in `AMNIS_ENV_FILE`; otherwise a data
directory or token set there no longer applies. Nothing is lost in the upgrade, and search works by keyword until
`reindex` is done. Afterwards `data/chroma/` and `data/keyword.db` are unused and can be
deleted, and ChromaDB, PyTorch, and sentence-transformers can be uninstalled.
[CHANGELOG.md](CHANGELOG.md) lists renamed tools and settings.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests use a deterministic embedder and download nothing. Those of the real model run where it is already present.

## Background

The design follows the memory types of [CoALA](https://arxiv.org/abs/2309.02427) and the reflection step of
[Generative Agents](https://arxiv.org/abs/2304.03442). [docs/research-memory-rag.md](docs/research-memory-rag.md)
surveys the field.

## License

MIT. See [LICENSE](LICENSE).
