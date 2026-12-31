# Architecture

## One file

Everything lives in one SQLite database. Facts, conversation turns, wiki pages, and document passages each have their
own table; SQL triggers copy the searchable text of all of them into one `items` table. Keyword search (FTS5) and
vectors hang off `items`.

```
memory_facts ────────┐
conversation_logs ───┼─ triggers ─▶ items ─┬─▶ items_fts   keyword search
wiki_pages ──────────┘                ▲    └─▶ vectors     semantic search
indexed_documents ── rag/engine.py ───┘
```

Because the triggers run in the same transaction as the write, an index cannot disagree with the data, whichever
process wrote it. Changing a text deletes its vector; the item is found by keyword until it is embedded again.

The MCP server, the dashboard, and the command line are separate processes on the same file. SQLite's write-ahead log
lets them read while one writes.

## Search

`retrieval.py` is the only search path; facts, documents, episodes, and wiki pages differ only in their filters.

1. **Meaning.** The query is embedded and compared with every vector of that kind. This is an exact scan in NumPy: at
   the size of a personal memory it is faster than keeping an approximate index correct. The matrix stays in memory
   and is refreshed when a counter in the database says that vectors changed.
2. **Words.** FTS5 ranks by BM25. Stop words are left out of the query. Scripts written without spaces, such as
   Japanese, Chinese, and Thai, are matched by pairs of characters instead.
3. **Fusion.** Cosine similarity, scaled to 0–1 over the store, counts 70%; BM25 relative to the best hit counts 30%.
   Unlike reciprocal rank fusion this keeps *how much* better a match is.
4. **Reranking**, if enabled, lets a cross-encoder read the top 20.

Facts are then nudged by importance, confidence, and recency. The nudge can reorder near ties and nothing more.

Semantic search always returns something, so hits that are merely the nearest are marked as weak and left out of
context blocks. A hit counts if it is close to the best one and the best one is close enough to the query, both by
limits measured for each model, or if it contains every telling word of the query. In a store of 60 facts this keeps
the answer to 47 of 52 questions with about two facts shown on average, and shows nothing for 33 of 40 unrelated
questions. The bare name of a topic, such as "employer", scores lower than a question, so context blocks then add up to
two facts from just below the limit under "Possibly related".

## Embedding

The model runs in ONNX Runtime, without PyTorch. Weights are pinned to a revision. Texts longer than the model's window
are embedded in pieces and averaged. Of very long ones, such as a pasted log, the first 16,000 characters count towards
the meaning; their words are searchable to the end.

A write embeds its own text. Larger backlogs, such as an import, go to a background thread in the servers; on the
command line each search does a part, and `amnis reindex` the rest. When embedding fails, nothing else does: search
continues with keywords, and the reply, the command line, and `amnis status` say why. A single text that an endpoint
refuses stays without a vector and is tried again later.

## The life of a fact

```
            remember ──▶ active ──▶ superseded      by a newer fact; still answers as_of
                          │   ▲
     prune, expiry, merge ▼   │ restore
                        archived ──▶ erased         only by purge or forget
```

- Every change keeps the previous version.
- Storing a fact again, up to case, spacing, and final punctuation, reinforces the existing one.
- Similar facts are reported to the caller, which can tell an update from a coincidence. Amnis does not guess.
- Facts are merged automatically only when they are the same word for word, apart from case, articles, contractions,
  and punctuation around words. One more word can be the whole point ("every other Monday"), so facts that are merely
  close are listed by `prune` and left alone.
- `forget` reaches everything derived from a fact: history, vector, markdown file, merged twins, and compiled pages,
  which record the facts they were built from. Deleted rows are overwritten, not just unlinked. What was said elsewhere
  is searched by words and by meaning, and listed for the user to decide. Unread turns with all telling words of the
  forgotten fact are not consolidated, and are named; other turns about the same thing still are.
- A replacement that starts at a later date leaves the present fact active until then, and is marked as not yet true.
  If it is archived, replaced, or erased before that day, the present fact simply stays.
- Only recalling a fact as a relevant answer counts as using it.
- A bare date means that whole day (UTC): a fact with expiry `2026-05-10` holds through the 10th.
- Only extracted facts lose confidence over time, and only unimportant facts that no person wrote can go stale.

## Consolidation

Each conversation turn is read once. Without a language model, conservative rules keep first-person statements by the
user, and drop questions, requests, passing states, code, text handed over to be worked on, and anything that looks
like a secret. What they find has a low importance, so `prune` archives it if nothing ever recalls it.

With a model (`AMNIS_LLM_URL`), it extracts the facts and also writes one-sentence themes for clusters of related
facts. A theme is replaced when its cluster grows, reconsidered when one of its facts is edited, and archived when too
few of them are left. Contradictions are reported, never resolved automatically.

## Modules

| Module | Responsibility |
|---|---|
| `database.py` | Schema, triggers, migration |
| `embedding.py`, `vectors.py` | Models; storing and caching vectors |
| `retrieval.py` | Search |
| `memory/store.py` | Facts and their history |
| `memory/episodic.py`, `memory/consolidation.py`, `memory/pruning.py` | Conversations; distilling; clean-up |
| `memory/working.py` | A small persistent scratchpad for programs that embed Amnis as a library |
| `rag/chunking.py`, `rag/engine.py` | Splitting and indexing files |
| `wiki/compiler.py` | Wiki pages |
| `context.py` | Context blocks within a token budget |
| `graph.py` | The knowledge graph |
| `doctor.py`, `backup.py`, `status.py`, `files.py` | Upkeep; private files |
| `timeline.py` | What was true when, and what happened lately, for the dashboard |
| `server/mcp.py`, `server/web.py`, `server/security.py` | The two servers and their shared request checks |
| `server/ui/` | The dashboard; see [dashboard.md](dashboard.md) |
