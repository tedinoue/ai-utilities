"""SMART — Synthetic Memory Activation and Retrieval Threading.

Local-first, linked, calibrated episodic and procedural memory server
exposed over the Model Context Protocol (MCP).
"""

from smart_memory.db import DEFAULT_DB_PATH, get_db, init_db
from smart_memory.embedder import (
    CredentialGuard,
    Embedder,
    FastEmbedder,
    HashEmbedder,
    get_credential_guard,
    get_embedder,
    has_content,
    is_credential_row,
    is_indexable,
    reset_embedder,
    set_credential_guard,
    set_embedder,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_DB_PATH",
    "CredentialGuard",
    "Embedder",
    "FastEmbedder",
    "HashEmbedder",
    "get_credential_guard",
    "get_db",
    "get_embedder",
    "has_content",
    "init_db",
    "is_credential_row",
    "is_indexable",
    "reset_embedder",
    "set_credential_guard",
    "set_embedder",
]
