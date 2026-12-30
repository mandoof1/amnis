"""Split documents into passages small enough to embed whole.

Text is cut at the largest structure that fits: heading sections first, then
blank-line blocks (a fenced code block counts as one), then lines, then words.
Original line breaks survive, so code and lists are still readable when an
agent gets the passage back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..text import estimate_tokens

# Bump when the output for the same input changes, so files get re-chunked.
VERSION = "4"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(\S.*)$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


@dataclass
class Chunk:
    text: str
    heading: str = ""  # breadcrumb: "Setup > Linux > Fedora"


@dataclass
class _Section:
    path: str
    lines: list[str]


def _sections(text: str) -> list[_Section]:
    """Split markdown at headings, ignoring ``#`` lines inside code fences."""
    sections = [_Section("", [])]
    stack: list[tuple[int, str]] = []
    fence: str | None = None
    for line in text.split("\n"):
        marker = _FENCE_RE.match(line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not line.strip().strip(token[0]):
                fence = None
        heading = None if fence or marker else _HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            # "## Title ##" is the same as "## Title", but "# C#" is not "# C".
            title = re.sub(r"(?:^|[ \t])#+$", "", heading.group(2).rstrip()).rstrip()
            stack = [entry for entry in stack if entry[0] < level]
            stack.append((level, title))
            sections.append(_Section(" > ".join(title for _, title in stack), [line]))
        else:
            sections[-1].lines.append(line)
    return sections


def _blocks(lines: list[str]) -> list[str]:
    """Group lines into paragraphs and whole fenced code blocks."""
    blocks: list[str] = []
    current: list[str] = []
    fence: str | None = None
    for line in lines:
        marker = _FENCE_RE.match(line)
        if marker and fence is None:
            if current:
                blocks.append("\n".join(current))
                current = []
            fence = marker.group(1)
            current.append(line)
            continue
        if fence is not None:
            current.append(line)
            token = marker.group(1) if marker else ""
            if token[:1] == fence[0] and len(token) >= len(fence):
                blocks.append("\n".join(current))
                current, fence = [], None
            continue
        if line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_words(text: str, size: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    used = 0
    for word in re.findall(r"\S+\s*", text):
        # A single "word" can be a minified file, or a whole paragraph in a
        # script that does not put spaces between words.
        width = size * 3 if word.isascii() else size
        parts = [word] if estimate_tokens(word) <= size else re.findall(rf"(?s).{{1,{width}}}", word)
        for part in parts:
            cost = max(1, estimate_tokens(part))
            if current and used + cost > size:
                pieces.append("".join(current).rstrip())
                current, used = [], 0
            current.append(part)
            used += cost
    if current:
        pieces.append("".join(current).rstrip())
    return [p for p in pieces if p.strip()]


def _shrink(block: str, size: int) -> list[str]:
    """Break one oversized block by lines, and oversized lines by words."""
    pieces: list[str] = []
    current: list[str] = []
    used = 0
    for line in block.split("\n"):
        cost = estimate_tokens(line)
        if cost > size:
            if current:
                pieces.append("\n".join(current))
                current, used = [], 0
            pieces.extend(_split_words(line, size))
            continue
        if current and used + cost > size:
            pieces.append("\n".join(current))
            current, used = [], 0
        current.append(line)
        used += cost
    if current:
        pieces.append("\n".join(current))
    return [p for p in pieces if p.strip()]


def _tail(text: str, budget: int) -> str:
    """The last whole sentences or lines of ``text`` within ``budget`` tokens."""
    if budget <= 0:
        return ""
    kept: list[str] = []
    used = 0
    for part in reversed(re.split(r"(?<=[.!?])\s+|\n", text)):
        cost = estimate_tokens(part)
        if used + cost > budget:
            break
        kept.append(part)
        used += cost
    return " ".join(p for p in reversed(kept) if p.strip()).strip()


def _pack(blocks: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    used = 0
    for block in blocks:
        for piece in [block] if estimate_tokens(block) <= size else _shrink(block, size):
            cost = estimate_tokens(piece)
            if current and used + cost > size:
                chunks.append("\n\n".join(current))
                carry = _tail(current[-1], min(overlap, size - cost))
                current, used = ([carry], estimate_tokens(carry)) if carry else ([], 0)
            current.append(piece)
            used += cost
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_text(text: str, size: int, overlap: int, markdown: bool = True) -> list[Chunk]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    sections = _sections(text) if markdown else [_Section("", text.split("\n"))]
    chunks: list[Chunk] = []
    for i, section in enumerate(sections):
        body = section.lines[1:] if section.path else section.lines
        if not any(line.strip() for line in body):
            # A heading followed directly by a deeper one is carried by the
            # breadcrumb of its children; alone it would be a chunk of nothing.
            following = sections[i + 1].path if i + 1 < len(sections) else ""
            if not section.path or following.startswith(section.path + " > "):
                continue
        for piece in _pack(_blocks(section.lines), size, overlap):
            chunks.append(Chunk(piece, section.path))
    return chunks
