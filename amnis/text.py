"""Small text utilities shared by every layer: tokens, stop words, snippets."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from bisect import bisect_left

NEGATIONS = frozenset(
    "not no never none nor neither without cannot can't don't doesn't didn't won't wouldn't "
    "couldn't shouldn't isn't aren't wasn't weren't haven't hasn't hadn't stopped quit".split()
)

# Negations are deliberately absent: "likes X" and "does not like X" must never
# reduce to the same bag of content words.
STOP_WORDS = frozenset(
    (
        "a an the and or but if then else of to in on at by for from with about into through during over "
        "after before above below between out off up down again further once is are was were be been being "
        "am do does did have has had having i me my mine we our ours you your yours he him his she her hers "
        "it its they them their theirs this that these those what which who whom whose when where why how "
        "can could will would should may might shall must so as than too very just also here there all any "
        "both each few more most other some such only own same s t d ll m re ve"
    ).split()
)

# Vowel signs in Hindi, Tamil, Thai, and others are marks, which \w leaves out.
_LETTER = (
    r"[\w" + "".join(chr(c) for c in range(0x300, 0xFE30) if unicodedata.category(chr(c))[0] == "M") + "]"
)
_TOKEN_RE = re.compile(f"{_LETTER}+")
_WORD_RE = re.compile(f"{_LETTER}+(?:['’]{_LETTER}+)?")
_PIECE_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def words(text: str) -> list[str]:
    return [w.replace("’", "'") for w in _WORD_RE.findall((text or "").lower())]


def content_words(text: str) -> list[str]:
    """Words that carry meaning, in order. Falls back to all words if none do."""
    every = words(text)
    return [w for w in every if w not in STOP_WORDS] or every


def negations(text: str) -> frozenset[str]:
    """Canonical negation markers present in ``text`` (any negation is "not")."""
    return frozenset("not" for w in words(text) if w in NEGATIONS or w.endswith("n't"))


def estimate_tokens(text: str) -> int:
    """Approximate model tokens without needing a tokenizer.

    Sub-word tokenizers split long words roughly every four to six characters and
    give each punctuation mark its own token. Text outside ASCII costs about
    one token for every two characters.
    """
    total = 0
    for piece in _PIECE_RE.findall(text or ""):
        if piece.isascii():
            total += 1 + (len(piece) - 1) // 6
        else:
            total += max(1, (len(piece) + 1) // 2)
    return total


def normalise(text: str) -> str:
    """Case, whitespace, and trailing-punctuation insensitive form of a fact."""
    return re.sub(r"\s+", " ", text or "").strip().rstrip(".!;,").casefold()


def storable(text: str) -> str:
    """Half of a surrogate pair, as language models sometimes return, cannot be written to a database."""
    return text.encode("utf-8", "replace").decode("utf-8")


def digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", "surrogatepass")).hexdigest()


def match_query(query: str, limit: int = 32) -> str:
    """Turn free text into a safe FTS5 MATCH expression, or "" if nothing is left.

    Every token is quoted, so operators (``AND``, ``*``, ``col:``) are literals.
    Stop words are dropped because an OR query over them mostly ranks noise.
    """
    tokens: list[str] = []
    for word in content_words(query):
        tokens.extend(_TOKEN_RE.findall(word))
    unique = list(dict.fromkeys(tokens))[:limit]
    return " OR ".join(f'"{t}"' for t in unique)


# Thai, Lao, Burmese, Khmer, kana, and Han: written without spaces between words.
_UNSPACED_RE = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0003ffff]+"
)
_HIRAGANA_RE = re.compile("[\u3040-\u309f]+")


def unspaced_terms(query: str, limit: int = 32) -> list[str]:
    """Pairs of neighbouring characters from text in scripts without spaces.

    FTS5 indexes a whole phrase in such a script as one word, so looking for
    part of it finds nothing. Matching on pairs is the usual substitute for a
    dictionary.
    """
    pairs: list[str] = []
    for run in _UNSPACED_RE.findall(query or ""):
        pairs += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
    # In Japanese, pairs of hiragana are mostly particles and verb endings.
    telling = [p for p in pairs if not _HIRAGANA_RE.fullmatch(p)]
    return list(dict.fromkeys(telling or pairs))[:limit]


def _stem(word: str) -> str:
    """Enough of a word to match its plural and simple verb forms."""
    short = re.sub(r"(?:'s|ies|ing|ed|es|s|y|e)$", "", word)
    return short if len(short) > 2 else word


def coverage(query: str, text: str) -> float:
    """Share of the query's telling words that occur in ``text``, 0-1."""
    pairs = unspaced_terms(query)
    wanted = {_stem(w) for w in content_words(query) if not _UNSPACED_RE.search(w)}
    wanted = wanted - {"user"} or wanted  # nearly every fact is about the user
    if not wanted and not pairs:
        return 0.0
    present = {_stem(w) for w in words(text)} if wanted else set()
    found = len(wanted & present) + sum(p in text for p in pairs)
    return found / (len(wanted) + len(pairs))


def snippet(text: str, query: str = "", max_chars: int = 600) -> str:
    """The most query-relevant window of ``text``, cut on word boundaries."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    start = 0
    terms = {t for t in content_words(query) if len(t) > 2} | set(unspaced_terms(query))
    if terms:
        low = text.lower()
        hits = sorted(m.start() for t in terms for m in re.finditer(re.escape(t), low))
        if hits:
            # Window that covers the most hits, opened a little before the first.
            best = max(range(len(hits)), key=lambda i: bisect_left(hits, hits[i] + max_chars * 0.8) - i)
            best = hits[best]
            start = max(0, best - max_chars // 6)
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    if start:
        cut = text.find(" ", start, start + 40)
        start = cut + 1 if cut != -1 else start
    if end < len(text):
        cut = text.rfind(" ", end - 40, end)
        end = cut if cut != -1 else end
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def escape_like(value: str) -> str:
    """Escape LIKE wildcards so user input cannot become a pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
