"""Text embeddings, without a deep-learning framework.

The default backend runs a small quantised ONNX model through ``onnxruntime``.
It needs a 34 MB download once, no GPU, and no PyTorch. Alternatives:

* ``sentence-transformers`` — any model from that library (``pip install amnis[torch]``)
* ``http`` — an OpenAI-compatible ``/embeddings`` endpoint, e.g. a local llama.cpp
* ``none`` — keyword search only

Embedding can fail (no network on first run, server down). Callers get an
``EmbeddingError`` and are expected to carry on with keyword search; whatever
was not embedded stays pending in the database and is picked up later.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import config

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """The embedding backend is unavailable or returned something unusable."""


@dataclass(frozen=True)
class ModelSpec:
    """How to run one ONNX model, plus cosine levels measured for it.

    Cosine similarity has no universal scale: 0.8 is "nearly identical" for one
    model and "vaguely related" for another, so the thresholds live here.

    * ``floor``     — if not even the best hit reaches this, nothing stored is relevant
    * ``margin``    — how far below the best hit another one may be and still count
    * ``similar``   — worth showing as "this may be outdated now"
    * ``related``   — belongs to the same subject, for clusters and the graph
    * ``duplicate`` — may say the same thing; for a person or agent to judge

    Measured on 60 personal facts, with 52 questions and 65 topics of one or two
    words about them, and 40 of each about something else. For the default model the
    floor keeps the right fact for 47 questions and 54 topics, and 18% of the
    unrelated ones still find something.
    """

    repo: str
    file: str
    revision: str
    pooling: str  # "cls" | "mean"
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""
    floor: float = 0.0
    margin: float = 0.1
    similar: float = 0.85
    related: float = 0.88
    duplicate: float = 0.95


MODELS: dict[str, ModelSpec] = {
    "snowflake-arctic-embed-s": ModelSpec(
        repo="Snowflake/snowflake-arctic-embed-s",
        file="onnx/model_int8.onnx",
        revision="e596f507467533e48a2e17c007f0e1dacc837b33",
        pooling="cls",
        max_tokens=512,
        query_prefix="Represent this sentence for searching relevant passages: ",
        floor=0.57,
        margin=0.08,
        similar=0.84,
        related=0.88,
        duplicate=0.95,
    ),
    "all-MiniLM-L6-v2": ModelSpec(
        repo="sentence-transformers/all-MiniLM-L6-v2",
        file="onnx/model.onnx",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        pooling="mean",
        max_tokens=256,
        floor=0.24,
        margin=0.2,
        similar=0.5,
        related=0.6,
        duplicate=0.85,
    ),
    "multilingual-e5-small": ModelSpec(
        repo="Xenova/multilingual-e5-small",
        file="onnx/model_int8.onnx",
        revision="761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        pooling="mean",
        max_tokens=512,
        query_prefix="query: ",
        passage_prefix="passage: ",
        floor=0.8,
        margin=0.04,
        similar=0.89,
        related=0.9,
        duplicate=0.95,
    ),
}

RERANKER = ModelSpec(
    repo="cross-encoder/ms-marco-MiniLM-L6-v2",
    file="onnx/model.onnx",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    pooling="none",
    max_tokens=512,
)

_GENERIC = ModelSpec(repo="", file="", revision="", pooling="mean", max_tokens=512)


def _short_name(model: str) -> str:
    return model.rsplit("/", 1)[-1]


def spec() -> ModelSpec:
    """Thresholds and prefixes for the configured model."""
    return MODELS.get(_short_name(config.embedding_model), _GENERIC)


# ─── ONNX ──────────────────────────────────────────────────────────────


def _load_tokenizer(path: str):
    """An ``encode_batch(texts) -> [ids]`` callable for any tokenizers release.

    tokenizers 1.0 split the class into an editable tokenizer and a compiled
    one, and turned padding and truncation into attributes.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    if hasattr(tokenizer, "compile"):
        tokenizer.padding = None
        tokenizer.truncation = None
        tokenizer = tokenizer.compile()
    else:
        tokenizer.no_padding()
        tokenizer.no_truncation()
    return lambda texts: [list(e.ids) for e in tokenizer.encode_batch(list(texts))]


def _cached(model: ModelSpec, filename: str) -> str | None:
    from huggingface_hub import hf_hub_download

    try:
        # A revision is immutable, so a cached copy never needs a second look.
        return hf_hub_download(model.repo, filename, revision=model.revision, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss means "download it"
        return None


def _check_reachable() -> None:
    """Fail at once when there is no way to the model host.

    The hub client retries for about 25 seconds, which an offline machine would
    otherwise spend on every single command.
    """
    from huggingface_hub import constants

    if constants.HF_HUB_OFFLINE:
        raise EmbeddingError("HF_HUB_OFFLINE is set")
    if any(urllib.request.getproxies().get(scheme) for scheme in ("https", "http", "all")):
        return  # only the proxy can tell
    host = urllib.parse.urlsplit(constants.ENDPOINT)
    port = host.port or (80 if host.scheme == "http" else 443)
    try:
        socket.create_connection((host.hostname, port), timeout=5).close()
    except OSError as exc:
        raise EmbeddingError(f"cannot reach {host.hostname} ({exc})") from exc


def _fetch(model: ModelSpec, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    found = _cached(model, filename)
    if found:
        return found
    try:
        _check_reachable()
        logger.info("Downloading %s/%s", model.repo, filename)
        return hf_hub_download(model.repo, filename, revision=model.revision)
    except Exception as exc:  # noqa: BLE001 - normalised for callers
        raise EmbeddingError(f"Could not download the model {model.repo}: {exc}") from exc


class _OnnxModel:
    def __init__(self, model: ModelSpec) -> None:
        import onnxruntime as ort

        self.model = model
        self.encode_ids = _load_tokenizer(_fetch(model, "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = config.embedding_threads or min(4, os.cpu_count() or 1)
        # The arena keeps the peak allocation of the largest batch forever.
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            _fetch(model, model.file), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, rows: list[list[int]], type_ids: list[list[int]] | None = None):
        width = max(len(r) for r in rows)
        ids = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros_like(ids)
        types = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
            if type_ids:
                types[i, : len(row)] = type_ids[i]
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
        output = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return output, mask


class OnnxEmbedder:
    BATCH = 16

    def __init__(self, model: ModelSpec) -> None:
        self._onnx = _OnnxModel(model)
        self.model = model

    def embed(self, texts: list[str]) -> np.ndarray:
        """One vector per text. Over-long texts are split and averaged.

        Letting the tokenizer truncate would drop the tail of the text from the
        index without anything reporting it.
        """
        limit = self.model.max_tokens
        windows: list[list[int]] = []
        owner: list[int] = []
        for i, ids in enumerate(self._onnx.encode_ids(texts)):
            if len(ids) <= limit:
                windows.append(ids)
                owner.append(i)
                continue
            first, body, last = ids[:1], ids[1:-1], ids[-1:]
            step = limit - 2
            for start in range(0, len(body), step):
                windows.append(first + body[start : start + step] + last)
                owner.append(i)

        total: np.ndarray | None = None
        by_length = sorted(range(len(windows)), key=lambda w: len(windows[w]))
        for start in range(0, len(by_length), self.BATCH):
            batch = by_length[start : start + self.BATCH]
            hidden, mask = self._onnx.run([windows[w] for w in batch])
            if hidden.ndim == 2:  # model already pools
                pooled = hidden
            elif self.model.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                weights = mask[..., None].astype(np.float32)
                pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            pooled = _unit(pooled)
            if total is None:
                total = np.zeros((len(texts), pooled.shape[1]), dtype=np.float32)
            for row, w in enumerate(batch):
                total[owner[w]] += pooled[row] * len(windows[w])
        return total


class SentenceTransformerEmbedder:
    def __init__(self, name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                f"Model {name!r} is not one of the built-in ONNX models ({', '.join(MODELS)}). "
                "Install the sentence-transformers backend with: pip install 'amnis[torch]'"
            ) from exc
        self._model = SentenceTransformer(name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, show_progress_bar=False), dtype=np.float32)


class TextRefused(EmbeddingError):
    """The endpoint works, but will not embed this one text."""


class HttpEmbedder:
    BATCH = 32
    # Someone waits for the answer to a question; nobody does for indexing.
    WAITING_BATCH = 8
    WAITING_TIMEOUT = 10.0
    TIMEOUT = 120.0
    # What servers answer when the input is longer than they are set up for.
    _TOO_LONG = (400, 413, 422, 500)

    def __init__(self) -> None:
        if not config.embedding_url:
            raise EmbeddingError("AMNIS_EMBEDDING_BACKEND=http needs AMNIS_EMBEDDING_URL.")
        self.url = config.embedding_url.rstrip("/") + "/embeddings"

    def embed(self, texts: list[str], waiting: bool = False) -> np.ndarray:
        timeout = self.WAITING_TIMEOUT if waiting else self.TIMEOUT
        size = self.WAITING_BATCH if waiting else self.BATCH
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            try:
                rows += self._request(batch, timeout)
            except urllib.error.HTTPError as exc:
                if exc.code not in self._TOO_LONG:
                    raise EmbeddingError(f"Embedding endpoint {self.url} failed: {exc}") from exc
                rows += [self._embed_one(text, timeout) for text in batch]
        sizes = {len(row) for row in rows}
        if len(sizes) != 1:
            raise EmbeddingError(f"{self.url} returned vectors of different sizes: {sorted(sizes)}")
        return np.stack(rows)

    def _embed_one(self, text: str, timeout: float) -> np.ndarray:
        """Embed a text on its own, in halves if the server finds it too long."""
        try:
            return self._request([text], timeout)[0]
        except urllib.error.HTTPError as exc:
            if exc.code not in self._TOO_LONG:
                raise EmbeddingError(f"Embedding endpoint {self.url} failed: {exc}") from exc
            if len(text) < 400:
                raise TextRefused(f"Embedding endpoint {self.url} refused a text: {exc}") from exc
        middle = text.rfind(" ", 1, len(text) // 2 + 1)
        middle = middle if middle > len(text) // 4 else len(text) // 2
        halves = [self._embed_one(part, timeout) for part in (text[:middle], text[middle:])]
        return _unit(np.stack(halves)).sum(axis=0)

    def _request(self, batch: list[str], timeout: float) -> list[np.ndarray]:
        headers = {"Content-Type": "application/json"}
        if config.embedding_api_key:
            headers["Authorization"] = f"Bearer {config.embedding_api_key.get_secret_value()}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps({"model": config.embedding_model, "input": batch}).encode(),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)["data"]
            rows = [
                np.asarray(d["embedding"], dtype=np.float32)
                for d in sorted(data, key=lambda d: d.get("index", 0))
            ]
        except urllib.error.HTTPError:
            raise
        except OSError as exc:
            raise EmbeddingError(f"Embedding endpoint {self.url} is not answering: {exc}") from exc
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingError(f"{self.url} did not return embeddings: {exc!r}") from exc
        if len(rows) != len(batch) or any(row.ndim != 1 or not row.size for row in rows):
            raise EmbeddingError(f"{self.url} returned unusable vectors for {len(batch)} texts")
        return rows


# ─── Module API ────────────────────────────────────────────────────────

RETRY_SECONDS = 60.0
MAX_QUERY_CHARS = 4_000

_lock = threading.RLock()
_embedder = None
_embedder_key: tuple | None = None
_failure: tuple[float, str] | None = None
_answered = float("-inf")  # when embedding last worked
_reranker: _OnnxModel | None = None


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def enabled() -> bool:
    return config.embedding_backend != "none"


def model_key() -> str:
    """Identifies the vector space. Vectors from another key are never compared."""
    if config.embedding_backend == "http":
        return f"http:{config.embedding_model}"
    if config.embedding_backend == "sentence-transformers":
        return f"st:{config.embedding_model}"
    return _short_name(config.embedding_model)


def _build():
    backend = config.embedding_backend
    known = MODELS.get(_short_name(config.embedding_model))
    if backend == "none":
        raise EmbeddingError("Embeddings are disabled (AMNIS_EMBEDDING_BACKEND=none)")
    if backend == "http":
        return HttpEmbedder()
    if backend == "onnx" and known is None:
        raise EmbeddingError(
            f"No built-in ONNX model named {config.embedding_model!r}. Available: {', '.join(MODELS)}"
        )
    if known is not None and backend in ("auto", "onnx"):
        return OnnxEmbedder(known)
    return SentenceTransformerEmbedder(config.embedding_model)


def get_embedder():
    """The configured backend, loaded once.

    A failed load is remembered briefly, so an offline machine does not wait
    for a network timeout on every single query.
    """
    global _embedder, _embedder_key, _failure
    key = (config.embedding_backend, config.embedding_model, config.embedding_url)
    with _lock:
        if _embedder_key != key:
            _embedder = None
            _failure = None
        if _failure and time.monotonic() - _failure[0] < RETRY_SECONDS:
            raise EmbeddingError(_failure[1])
        if _embedder is not None:
            return _embedder
        _embedder_key = key
        try:
            _embedder = _build()
        except Exception as exc:  # noqa: BLE001 - normalised for callers
            _embedder = None
            message = str(exc) if isinstance(exc, EmbeddingError) else f"{type(exc).__name__}: {exc}"
            _failure = (time.monotonic(), message)
            if enabled():
                logger.warning("Semantic search unavailable, using keywords only: %s", message)
            raise EmbeddingError(message) from exc
        _failure = None
        return _embedder


def last_error() -> str | None:
    """Why embedding does not work at the moment, as of the last attempt."""
    return _failure[1] if _failure and enabled() else None


def report_failure(message: str, retry_after: float = RETRY_SECONDS) -> None:
    """Remember why embedding failed, and do not try again for a moment."""
    global _failure
    if _failure is None:
        logger.warning("Semantic search unavailable, using keywords only: %s", message)
    _failure = (time.monotonic() - RETRY_SECONDS + retry_after, message)


def readiness() -> str | None:
    """What stands in the way of embedding. Asks an endpoint, but loads no model."""
    if not enabled():
        return None
    if config.embedding_backend == "http" and time.monotonic() - _answered > RETRY_SECONDS:
        try:
            embed_query("ready")
        except EmbeddingError:
            pass  # last_error() has it
    if last_error():
        return last_error()
    model = MODELS.get(_short_name(config.embedding_model))
    if model is not None and config.embedding_backend in ("auto", "onnx"):
        if not (_cached(model, "tokenizer.json") and _cached(model, model.file)):
            return f"The model {model.repo} is not downloaded yet; the first use fetches it."
    return None


def _embed(texts: list[str], query: bool = False, waiting: bool = False) -> np.ndarray:
    global _failure, _answered
    embedder = get_embedder()
    try:
        vectors = _checked(embedder, texts, query or waiting)
    except TextRefused as exc:
        if query:
            report_failure(str(exc), retry_after=0)  # the next question may well be fine
        raise
    except EmbeddingError as exc:
        report_failure(str(exc))
        raise
    except Exception as exc:  # noqa: BLE001 - normalised for callers
        message = f"{type(exc).__name__}: {exc}"
        report_failure(message)
        raise EmbeddingError(message) from exc
    _failure, _answered = None, time.monotonic()
    return _unit(vectors)


def _checked(embedder, texts: list[str], waiting: bool) -> np.ndarray:
    if isinstance(embedder, HttpEmbedder):
        # The server queues by itself; a question must not wait for a long batch.
        vectors = embedder.embed(texts, waiting=waiting)
    else:
        with _lock:
            vectors = embedder.embed(texts)
    if vectors is None or vectors.ndim != 2 or len(vectors) != len(texts):
        raise EmbeddingError("The embedding backend returned an unexpected shape")
    if not np.isfinite(vectors).all():
        raise EmbeddingError("The embedding backend returned values that are not numbers")
    return vectors


def embed_passages(texts: list[str], waiting: bool = False) -> np.ndarray:
    """L2-normalised float32 matrix, one row per text.

    ``waiting`` gives up on a slow endpoint sooner, because somebody waits.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    prefix = spec().passage_prefix
    return _embed([prefix + (t or " ") for t in texts], waiting=waiting)


def embed_query(text: str) -> np.ndarray:
    return _embed([spec().query_prefix + text[:MAX_QUERY_CHARS]], query=True)[0]


def rerank(query: str, passages: list[str]) -> list[float]:
    """Cross-encoder relevance (0-1) of each passage to the query."""
    global _reranker
    if not passages:
        return []
    try:
        with _lock:
            if _reranker is None:
                _reranker = _OnnxModel(RERANKER)
            encoded = _reranker.encode_ids([query, *passages])
            head = encoded[0][:128]
            rows, types = [], []
            for ids in encoded[1:]:
                tail = ids[1:][: RERANKER.max_tokens - len(head)]
                rows.append(head + tail)
                types.append([0] * len(head) + [1] * len(tail))
            logits = np.concatenate(
                [_reranker.run(rows[i : i + 8], types[i : i + 8])[0][:, 0] for i in range(0, len(rows), 8)]
            )
    except Exception as exc:  # noqa: BLE001 - normalised for callers
        raise EmbeddingError(f"Reranker unavailable: {exc}") from exc
    return (1.0 / (1.0 + np.exp(-logits.astype(np.float64)))).tolist()


def reset() -> None:
    """Forget loaded models — used by tests and after a config change."""
    global _embedder, _embedder_key, _failure, _answered, _reranker
    with _lock:
        _answered = float("-inf")
        _embedder = None
        _embedder_key = None
        _failure = None
        _reranker = None


def cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)
