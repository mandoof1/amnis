"""Amnis — long-term memory for AI agents.

Submodules load on first use, so ``import amnis`` and ``amnis --help`` stay
fast and touch neither the database nor the embedding model.
"""

from __future__ import annotations

import importlib

from .version import __version__

_LAZY = {
    "config": "amnis.config",
    "database": "amnis.database",
    "context": "amnis.context",
    "memory_store": "amnis.memory.store",
    "memory_episodic": "amnis.memory.episodic",
    "memory_pruning": "amnis.memory.pruning",
    "memory_consolidation": "amnis.memory.consolidation",
    "rag_engine": "amnis.rag.engine",
    "wiki_compiler": "amnis.wiki.compiler",
}

__all__ = [*_LAZY, "__version__"]


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target)
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted(__all__)
