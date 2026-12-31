"""Writing files that only their owner may read.

Memories, exports, and backups are personal; the default mode of a new file
usually lets every account on the machine read it.
"""

from __future__ import annotations

import mmap
import os
import re
import shutil
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from .config import config
from .text import digest

# Lines that only files written by Amnis contain, in the forms used since 0.1.
_PAGE = re.compile(r"^> \*Auto-compiled wiki page — |\A# Amnis Wiki Index$", re.M)
_SEAL = re.compile(r"\n<!-- amnis:([0-9a-f]{16}) -->")
_MIRROR_ID = re.compile(r"^- (?:\*\*)?Memory ID:(?:\*\*)? `?([0-9a-f][0-9a-f-]*)", re.M)
_MIRROR_MARKS = ("*Written by Amnis from the memory store", "> *Auto-created wiki entry")


def make_private_dir(path: str | Path) -> Path:
    """Create a directory readable only by its owner. An existing one is left as it is."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


@contextmanager
def open_private(path: str | Path) -> Iterator[IO[str]]:
    """Write a text file, readable only by its owner if it is new.

    A file that exists is replaced once the new one is complete, so a failure
    on the way leaves it as it was.
    """
    path = Path(path)
    if path.exists() and not path.is_file():  # a pipe, or /dev/stdout
        with open(path, "w", encoding="utf-8") as handle:
            yield handle
        return
    target = path.resolve()
    partial = target.with_name(f".{os.getpid()}-{threading.get_ident()}.partial")
    try:
        with open(partial, "w", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as handle:
            yield handle
        if target.exists():
            os.chmod(partial, target.stat().st_mode & 0o777)
        os.replace(partial, target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def write_private(path: str | Path, text: str) -> None:
    with open_private(path) as handle:
        handle.write(text)


def readable_by_others(path: str | Path) -> bool:
    try:
        return os.name == "posix" and bool(os.stat(path).st_mode & 0o077)
    except OSError:
        return False


def restrict(path: str | Path) -> bool:
    """Take away access for group and others. Returns True if that changed anything."""
    if not readable_by_others(path):
        return False
    try:
        os.chmod(path, os.stat(path).st_mode & 0o700)
    except OSError:
        return False
    return True


def set_aside() -> Path:
    """Where files go that Amnis no longer needs but that may be the last copy of something."""
    return Path(config.data_dir) / "set-aside"


def put_aside(path: Path) -> Path:
    """Move a file to ``set_aside()`` under a name that is free there."""
    folder = make_private_dir(set_aside())
    target = folder / path.name
    for n in range(2, 10_000):
        if not target.exists():
            break
        target = folder / f"{path.stem}-{n}{path.suffix}"
    shutil.move(path, target)
    return target


def mirrored_id(text: str) -> str | None:
    """The memory a markdown mirror was written for."""
    found = _MIRROR_ID.search(text)
    return found.group(1) if found else None


def copies_containing(texts: Iterable[str]) -> list[str]:
    """Old databases, backups, and files set aside that still contain one of these texts."""
    data, db = Path(config.data_dir), Path(config.memory_db)
    candidates = [
        *db.parent.glob(f"{db.name}.*.bak"),
        *db.parent.glob(f"{db.name}.damaged-*"),
        *(data / "backups").glob("*"),
        config.legacy_keyword_db,
        *(data / "chroma").rglob("*"),
        *set_aside().rglob("*"),
        *Path(config.wiki_dir).glob("*.md"),
    ]
    return containing(candidates, texts)


def containing(candidates: Iterable[Path], texts: Iterable[str]) -> list[str]:
    """The files among ``candidates`` in which one of these texts occurs."""
    # The start is enough to recognise a text, and stays in one piece on disk.
    wanted = {text.strip()[:40].encode() for text in texts if len(text.strip()) >= 4}
    found = []
    for path in dict.fromkeys(candidates):
        try:
            if not path.is_file() or not path.stat().st_size:
                continue
            with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data_:
                if any(data_.find(w) >= 0 for w in wanted):
                    found.append(str(path))
        except OSError:
            continue
    return found


def legacy_page_file(title: str) -> str:
    """The file name 0.2 gave a compiled page; it did not record one."""
    kept = "".join(c for c in title.lower().replace(" ", "-").replace("/", "-") if c.isalnum() or c in "-_.")
    return f"{kept[:100].strip('-') or 'untitled'}.md"


def seal(text: str) -> str:
    """Add a checksum to a compiled page, which shows later whether someone edited it."""
    text = text.rstrip()
    return f"{text}\n\n<!-- amnis:{digest(text)[:16]} -->\n"


def is_sealed(text: str) -> bool:
    return bool(_SEAL.search(text))


def is_generated_page(text: str) -> bool:
    """True for a compiled wiki page, or the index of them, that nobody has edited since."""
    if not _PAGE.search(text[:600]):
        return False
    found = _SEAL.search(text)
    # Pages from before 0.3 have no checksum.
    if found is None:
        return True
    untouched = digest(text[: found.start()].rstrip())[:16] == found.group(1)
    return untouched and not text[found.end() :].strip()


def is_generated_mirror(text: str) -> bool:
    """True for the markdown copy of a single memory."""
    return bool(_MIRROR_ID.search(text)) and any(mark in text for mark in _MIRROR_MARKS)


def is_generated(text: str) -> bool:
    """True if Amnis wrote this text, wherever the file is now.

    Indexing such a file would let the wiki cite itself, and keep a second copy
    of a memory that ``forget`` does not know about.
    """
    return is_generated_page(text) or is_generated_mirror(text)


def read(path: str | Path) -> str:
    """A text file, or "" if it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""
