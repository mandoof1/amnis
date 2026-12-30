# Configuration

Every setting is an environment variable, or a line in the settings file `<data>/.env`, normally
`~/amnis/data/.env`. All are optional, a blank one counts as unset, and the environment wins. Lists are JSON:
`AMNIS_EXTRA_NOTES_DIRS='["~/vault"]'`. `amnis status` names any `AMNIS_*` name in either place that no setting reads, so
a typo does not go unnoticed. The schema lives in `amnis/config.py`.

To keep the file elsewhere, name it in the environment variable `AMNIS_ENV_FILE`. A `.env` in the working directory is
not read: agent hosts start Amnis inside whatever project is open, and that project must not decide where your memories
are sent.

## Paths

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_DATA_DIR` | `~/amnis/data` | Everything else derives from it |
| `AMNIS_NOTES_DIR` | `<data>/notes` | Documents to index |
| `AMNIS_EXTRA_NOTES_DIRS` | `[]` | More directories to index, such as an Obsidian vault |
| `AMNIS_WIKI_DIR` | `<data>/wiki` | Compiled and hand-written wiki pages |
| `AMNIS_WIKI_FACTS_DIR` | `<wiki>/facts` | One markdown file per fact |
| `AMNIS_MEMORY_DB` | `<data>/memory.db` | The database |

## Embedding

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_EMBEDDING_MODEL` | `snowflake-arctic-embed-s` | See below |
| `AMNIS_EMBEDDING_BACKEND` | `auto` | `onnx`, `sentence-transformers`, `http`, or `none` for keyword search only |
| `AMNIS_EMBEDDING_URL` | | Base URL of an OpenAI-compatible server, such as `http://127.0.0.1:8080/v1` |
| `AMNIS_EMBEDDING_API_KEY` | | Sent as a bearer token to that server |
| `AMNIS_EMBEDDING_THREADS` | `0` | CPU threads; 0 lets the runtime decide |

Built-in models, downloaded once from Hugging Face at a pinned revision:

| Name | Download | Use it for |
|---|---|---|
| `snowflake-arctic-embed-s` | 34 MB | English (default) |
| `all-MiniLM-L6-v2` | 90 MB | English; faster queries, lower recall in our tests |
| `multilingual-e5-small` | 118 MB | Around 100 languages |

Any other name is loaded with sentence-transformers, which needs `pip install 'amnis[torch]'`. After changing the
model, run `amnis reindex`; until it finishes, items without a new vector are found by keyword. If an HTTP server
starts serving another model under the same name, run `amnis reindex --force`, unless the vectors changed size: that is
noticed.

## Retrieval

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_SEMANTIC_WEIGHT` | `0.7` | Share of the hybrid score that comes from embeddings |
| `AMNIS_RERANK` | `false` | Re-order the best hits with a cross-encoder: better order, much slower |
| `AMNIS_RERANK_CANDIDATES` | `20` | How many hits it reads |
| `AMNIS_CHUNK_SIZE` | `256` | Target passage size in tokens |
| `AMNIS_CHUNK_OVERLAP` | `32` | Overlap when a long section is split |
| `AMNIS_INDEX_EXTENSIONS` | `[".md", ".markdown", ".txt", ".rst", ".org"]` | File types picked up from a directory |
| `AMNIS_MAX_FILE_BYTES` | `5000000` | Larger files are skipped and reported. Hidden files and folders, `node_modules`, `__pycache__`, `site-packages`, and Python environments are always skipped |

## Memory

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_MIRROR_MEMORIES` | `true` | Also write each fact as a markdown file |
| `AMNIS_IMPORTANCE_KEYWORDS` | `[]` | Words that raise the importance of an extracted fact by one |
| `AMNIS_CONSOLIDATION_BATCH_SIZE` | `100` | Conversation turns read per run |
| `AMNIS_CONSOLIDATION_MIN_LINE_LENGTH` | `12` | Shorter lines are never taken as facts |
| `AMNIS_PRUNE_LOW_IMPORTANCE` | `3` | Facts below this importance can go stale |
| `AMNIS_PRUNE_UNACCESSED_DAYS` | `60` | …after this many days without use |
| `AMNIS_CONFIDENCE_DECAY_RATE` | `0.98` | Daily factor on the confidence of extracted facts nobody uses |
| `AMNIS_EPISODIC_RETENTION_DAYS` | `180` | Days of conversation that `amnis episodic-prune` keeps |
| `AMNIS_EPISODIC_MAX_PER_SESSION` | `1000` | `amnis episodic-prune` drops the oldest turns beyond this, once consolidated |
| `AMNIS_WIKI_MAX_PAGES` | `100` | Topics compiled per run; the others have their turn in the next runs |
| `AMNIS_WIKI_MIN_TAG_MEMORIES` | `3` | Facts a tag needs to earn a page |

## Optional language model

Amnis never contacts a language model unless `AMNIS_LLM_URL` is set. With one, it extracts facts from conversations,
names themes, and writes wiki prose. While it cannot be reached, conversations stay unread and wait for it; when it
gives no usable answer about some turns twice, the built-in rules read those. Unset the variable to use only the rules.

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_LLM_URL` | | OpenAI-compatible base URL, such as `http://127.0.0.1:8080/v1` |
| `AMNIS_LLM_MODEL` | `default` | Model name sent with each request |
| `AMNIS_LLM_API_KEY` | | Sent as a bearer token |
| `AMNIS_LLM_TIMEOUT` | `600` | Seconds |

## Servers

| Variable | Default | Meaning |
|---|---|---|
| `AMNIS_TOOLS` | `full` | `core` advertises 9 MCP tools instead of 20, which saves agent context |
| `AMNIS_HOST` | `127.0.0.1` | Address the servers listen on |
| `AMNIS_PORT` | `8799` | Dashboard port |
| `AMNIS_API_TOKEN` | | Required on every API call when set |
| `AMNIS_ALLOWED_HOSTS` | `[]` | Host names to answer to and accept requests from, behind a proxy or tunnel |
| `AMNIS_ALLOW_INDEX_OUTSIDE_NOTES` | `false` | Let HTTP clients (dashboard and MCP) index any file the server can read |
