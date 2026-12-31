# Changelog

## 0.3.0

Everything now lives in one SQLite file, searched through one retrieval path, without ChromaDB or PyTorch.

### Upgrading

The database upgrades itself on first use and leaves a copy beside it. Run `amnis reindex` once. See the README.

### Fixed

- `recall` cut the ranked candidates to the most important ones before ranking them, so the best match was usually
  lost. Recall@10 on LoCoMo rises from 8.4% to 72.7%.
- `prune --dry-run` changed confidence values, and decay compounded with every run.
- Duplicate merging deleted one of any two facts that shared their first 50 characters.
- Editing a fact left its old vector and markdown file in place.
- Files with the same name and content overwrote each other in the index, and deleted files never left it.
- Chunks were longer than the embedding model could read, so the end of each was ignored.
- Consolidation read the same turns again on every run and inflated the facts it had found.
- The wiki compiled one page for every single fact, and pages such as "C++" and "C#" shared a file.
- The dashboard drew invented trend lines, showed at most 100 facts, and lost custom categories when editing.
- Text added below a compiled wiki page was lost with the next compilation.
- Restoring a backup onto a full disk set the healthy database aside as damaged.
- One file whose name is not valid UTF-8 stopped the indexing of all others.
- Searches failed while another program was writing.
- Forgetting a fact left it in compiled wiki pages, in second copies indexed as notes, and readable in the database file.
- Files were readable by every account on the machine.
- Compiling the wiki overwrote pages edited by hand and a personal `index.md`, and kept showing facts that had been
  replaced.
- Consolidation stored advice given by the assistant, and passing states, as facts about the user.
- The page of a tag listed the facts nearest to its name instead of the most important ones with that tag.
- A failed export left a truncated file in place of the previous one.
- Text deleted by earlier versions stayed readable in the database file; the upgrade rewrites it.
- A `.env` file in the working directory could change any setting, including where text is sent for embedding.
- Any website could trigger maintenance actions on the dashboard API, and reads needed no token even when one was set.

### Added

- Superseding, history, restore, archiving, and `as_of` queries.
- `amnis_context` and `amnis context`: relevant context within a token budget.
- Commands `context`, `update`, `history`, `restore`, `purge`, `watch`, `unindex`, `doctor`, `backup`,
  `restore-backup`, `export`, `import`, `wiki-delete`, and `graph` (GraphML or JSON).
- `forget` lists conversation turns, notes, and facts that say the same in other words, and erases single turns.
- When search by meaning is unavailable, for instance because a key has expired, `amnis status` and the replies to
  agents say so.
- Results that are merely the nearest, and not about the question, are marked as weak matches.
- MCP over HTTP, tool annotations, server instructions, a profile resource, and a smaller `core` tool set.
- Several notes directories, links between notes in the graph, optional reranking, a multilingual model, and
  OpenAI-compatible embedding and language model servers.
- A new dashboard: a river of facts over time that can be rewound, editing in place with history, a reader for
  notes and wiki, conversations, a map, and a view of what an agent would get.
- `amnis archive` and `amnis list`.
- Benchmarks in `benchmarks/`.

### Changed

- The default embedding model is `snowflake-arctic-embed-s` in ONNX. Other sentence-transformers models need
  `pip install 'amnis[torch]'`.
- Clean-up archives facts instead of deleting them, and merges only facts that are the same word for word. Similar ones
  are listed.
- Settings are read from the environment and `<data>/.env`, no longer from `.env` in the working directory.
- `amnis_hybrid_search` is now `amnis_search`, which is hybrid by default. The separate `*_stats` tools are part of
  `amnis_status`. `amnis_reindex_memories` and `amnis_episodic_prune` are gone from MCP; the indexes maintain
  themselves, and retention is a command.
- `amnis reindex` embeds what has no vector. The keyword index needs no rebuilding.
- `AMNIS_CHUNK_SIZE` counts tokens instead of words. `AMNIS_RRF_K`, `AMNIS_DEDUP_SIMILARITY_THRESHOLD`, and the ChromaDB
  settings are gone; `amnis status` lists any that are still set.
- With `AMNIS_API_TOKEN` set, every API request needs it. Listening beyond localhost without a token is refused.
