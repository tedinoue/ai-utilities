"""Strict FastMCP server exposing the SMART memory tools over stdio.

Installs `_CheckedArgs` before tool registration so FastMCP forbids unknown or
misspelled arguments (`extra="forbid"`) instead of silently dropping them, and
returns a single self-healing error listing every valid parameter.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.utilities import func_metadata as _func_metadata
from pydantic import ConfigDict, ValidationError as _ValidationError, model_validator as _model_validator
from pydantic_core import PydanticCustomError as _PydanticCustomError

_UNKNOWN_ARGS_MODE = os.environ.get("SMART_MEMORY_UNKNOWN_ARGS", "refuse").strip().lower()
if _UNKNOWN_ARGS_MODE not in ("refuse", "warn", "ignore"):
    sys.stderr.write(
        f"smart-memory: SMART_MEMORY_UNKNOWN_ARGS={_UNKNOWN_ARGS_MODE!r} is not refuse|warn|ignore; using refuse\n"
    )
    _UNKNOWN_ARGS_MODE = "refuse"


if _UNKNOWN_ARGS_MODE != "ignore":

    class _CheckedArgs(_func_metadata.ArgModelBase):
        """Strict FastMCP argument model forbidding silent dropping of unknown parameters."""

        model_config = ConfigDict(
            arbitrary_types_allowed=True,
            extra="allow" if _UNKNOWN_ARGS_MODE == "warn" else "forbid",
        )

        @_model_validator(mode="wrap")
        @classmethod
        def _say_what_to_send(cls, data, handler):
            try:
                return handler(data)
            except _ValidationError as exc:
                msg = None
                try:
                    missing: list[str] = []
                    unknown: list[str] = []
                    wrong: list[str] = []
                    for err in exc.errors(
                        include_url=False, include_input=False, include_context=False
                    ):
                        name = ".".join(str(x) for x in (err.get("loc") or ())) or "(arguments)"
                        kind = err.get("type")
                        if kind == "missing":
                            missing.append(name)
                        elif kind == "extra_forbidden":
                            unknown.append(name)
                        else:
                            wrong.append(f"{name} ({err.get('msg') or kind})")
                    if missing or unknown or wrong:
                        fields = cls.model_fields
                        takes = ", ".join(
                            (f.alias or n) + ("*" if f.is_required() else "")
                            for n, f in fields.items()
                        )
                        tool_name = cls.__name__.replace("Arguments", "")
                        msg = (
                            tool_name
                            + (f" takes: {takes} (* = required)." if fields else " takes no arguments.")
                            + (f" Missing: {', '.join(missing)}." if missing else "")
                            + (f" Not an argument: {', '.join(unknown)}." if unknown else "")
                            + (f" Wrong value: {'; '.join(wrong)}." if wrong else "")
                            + " Nothing was done."
                        )
                except Exception:
                    msg = None
                if msg is None:
                    raise
                raise _PydanticCustomError("tool_arguments", msg) from None

        @_model_validator(mode="after")
        def _warn_unknown(self):
            extra = self.model_extra
            if extra and _UNKNOWN_ARGS_MODE == "warn":
                tool_name = type(self).__name__.replace("Arguments", "")
                sys.stderr.write(
                    f"smart-memory: warning: {tool_name} received unknown arguments: {sorted(extra)}\n"
                )
            return self

    _func_metadata.ArgModelBase = _CheckedArgs


from smart_memory import db, embedder as emb_mod, links, procedures, recall as recall_mod, search as search_mod, store  # noqa: E402

mcp = FastMCP("smart-memory")

_DB_PATH_OVERRIDE: str | None = None


def configure(db_path: str | None = None, embedder_backend: str | None = None) -> None:
    """Configure active database path and embedding backend for the server."""
    global _DB_PATH_OVERRIDE
    if db_path is not None:
        _DB_PATH_OVERRIDE = db_path
    if embedder_backend is not None:
        emb_mod.reset_embedder()
        emb_mod.set_embedder(emb_mod.get_embedder(embedder_backend))
    db.init_db(_DB_PATH_OVERRIDE)


def _open_db():
    conn = db.get_db(_DB_PATH_OVERRIDE)
    db.init_db(conn)
    return conn


def _parse_exclude_ids(exclude_ids: str | list[int] | None) -> list[int]:
    if not exclude_ids:
        return []
    if isinstance(exclude_ids, (list, tuple)):
        return [int(x) for x in exclude_ids]
    out: list[int] = []
    for piece in str(exclude_ids).split(","):
        p = piece.strip()
        if p:
            try:
                out.append(int(p))
            except ValueError:
                pass
    return out


# ---------- Core Memory Tools ----------


@mcp.tool()
def memory_save(
    title: str,
    content: str,
    author: str,
    namespace: str = "default",
    tags: str | None = None,
    importance: int = 3,
    session_date: str | None = None,
    unresolved: str | None = None,
    untrusted_ctx: str | None = None,
    breadcrumb: bool = False,
    visibility: str = "namespace",
    mem_type: str = "episodic",
    session_id: str | None = None,
) -> str:
    """Save a new episodic, semantic, or procedural memory.

    Embeds indexable content (skipping credentials and <5 alnum stubs), returns up to 3
    nearest existing memories (`check_these`) for contradiction review, and enqueues
    formation link candidates in the author's link queue.
    """
    conn = _open_db()
    try:
        res = store.memory_save(
            conn,
            title=title,
            content=content,
            author=author,
            namespace=namespace,
            tags=tags,
            importance=importance,
            session_date=session_date,
            unresolved=unresolved,
            untrusted_ctx=untrusted_ctx,
            breadcrumb=breadcrumb,
            visibility=visibility,
            mem_type=mem_type,
            session_id=session_id,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_query(
    search: str | None = None,
    ids: str | list[int] | None = None,
    namespace: str | None = None,
    author: str | None = None,
    tags: str | None = None,
    mem_type: str | None = None,
    min_importance: int | None = None,
    limit: int = 20,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
    include_retired: bool = False,
    history: bool = False,
) -> str:
    """Search memories by direct IDs, FTS5 full-text search, or structured filters.

    Direct `ids` lookup opens any row transparently (courtesy visibility is not a lock),
    attaches full supersession chains, and credits intentional recall reinforcement.
    """
    conn = _open_db()
    try:
        res = store.memory_query(
            conn,
            search=search,
            ids=ids,
            namespace=namespace,
            author=author,
            tags=tags,
            mem_type=mem_type,
            min_importance=min_importance,
            limit=limit,
            full=full,
            caller=caller,
            caller_namespace=caller_namespace,
            include_private=include_private,
            include_superseded=include_superseded,
            include_retired=include_retired,
            history=history,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_recent(
    n: int = 5,
    namespace: str | None = None,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
) -> str:
    """Return the `n` most recent memories visible to the caller."""
    conn = _open_db()
    try:
        res = store.memory_recent(
            conn,
            n=n,
            namespace=namespace,
            full=full,
            caller=caller,
            caller_namespace=caller_namespace,
            include_private=include_private,
            include_superseded=include_superseded,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_surprise_search(
    query: str,
    namespace: str | None = None,
    k: int = 10,
    exclude_ids: str | list[int] | None = None,
    lambda_: float = 0.8,
    min_content_chars: int = 80,
    index_only: bool = False,
    snippet_chars: int = 0,
    budget_chars: int | None = None,
    decay: bool = False,
    full: bool = False,
    caller: str | None = None,
    caller_namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
) -> str:
    """Shannon surprise-weighted MMR associative search over memories.

    Uses chunk-level best-vector scoring, a 2-slot whole-row similarity head guarantee,
    budget-cap enforcement (`min(k, budget_rows)` with head floor), non-destructive
    supersession stand-in, and 1-hop associative link activation.
    """
    conn = _open_db()
    try:
        res = search_mod.surprise_weighted_search(
            conn,
            query=query,
            namespace=namespace,
            k=k,
            exclude_ids=_parse_exclude_ids(exclude_ids),
            lambda_=lambda_,
            min_content_chars=min_content_chars,
            index_only=index_only,
            snippet_chars=snippet_chars,
            budget_chars=budget_chars,
            decay=decay,
            full=full,
            caller=caller,
            caller_namespace=caller_namespace,
            include_private=include_private,
            include_superseded=include_superseded,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_supersede(
    stale_id: int,
    superseded_by: int,
    actor: str,
    reason: str,
    machine: bool = False,
) -> str:
    """Non-destructively mark `stale_id` superseded by `superseded_by` with a required reason."""
    conn = _open_db()
    try:
        res = store.memory_supersede(
            conn,
            stale_id=stale_id,
            superseded_by=superseded_by,
            actor=actor,
            reason=reason,
            machine=machine,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_unsupersede(memory_id: int, actor: str, reason: str) -> str:
    """Clear a supersession mark (or pending proposal) and log the unmark."""
    conn = _open_db()
    try:
        res = store.memory_unsupersede(conn, memory_id=memory_id, actor=actor, reason=reason)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_retire(
    memory_id: int,
    actor: str,
    reason: str,
    force: bool = False,
) -> str:
    """De-index a memory without deleting its row, links, embeddings, or history."""
    conn = _open_db()
    try:
        res = store.memory_retire(
            conn, memory_id=memory_id, actor=actor, reason=reason, force=force
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_unretire(memory_id: int, actor: str, reason: str) -> str:
    """Restore a retired memory back onto every search surface."""
    conn = _open_db()
    try:
        res = store.memory_unretire(conn, memory_id=memory_id, actor=actor, reason=reason)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_rewrite(
    memory_id: int,
    title: str,
    content: str,
    mem_type: str,
    actor: str,
    reason: str,
    force: bool = False,
) -> str:
    """Rewrite a memory in place while archiving the previous version in `memory_history`."""
    conn = _open_db()
    try:
        res = store.memory_rewrite(
            conn,
            memory_id=memory_id,
            title=title,
            content=content,
            mem_type=mem_type,
            actor=actor,
            reason=reason,
            force=force,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_restore(memory_id: int, history_id: int, actor: str) -> str:
    """Restore an archived version (or cleared `unresolved` flag) from `memory_history`."""
    conn = _open_db()
    try:
        res = store.memory_restore(
            conn, memory_id=memory_id, history_id=history_id, actor=actor
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_resolve(memory_id: int, actor: str, reason: str) -> str:
    """Clear a memory's `unresolved` flag and archive the cleared line in `memory_history`."""
    conn = _open_db()
    try:
        res = store.memory_resolve(conn, memory_id=memory_id, actor=actor, reason=reason)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_set_visibility(memory_id: int, visibility: str, actor: str) -> str:
    """Change a memory's courtesy visibility tier (`public` | `namespace` | `private`)."""
    conn = _open_db()
    try:
        res = store.memory_set_visibility(
            conn, memory_id=memory_id, visibility=visibility, actor=actor
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_fold(duplicate_id: int, held_id: int, actor: str, reason: str) -> str:
    """Fold a confirmed duplicate into an older held row without deleting either row."""
    conn = _open_db()
    try:
        res = store.memory_fold(
            conn, duplicate_id=duplicate_id, held_id=held_id, actor=actor, reason=reason
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_unfold(memory_id: int, actor: str, reason: str) -> str:
    """Unfold a duplicate row and record a permanent override against re-folding that pair."""
    conn = _open_db()
    try:
        res = store.memory_unfold(conn, memory_id=memory_id, actor=actor, reason=reason)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_delete(memory_id: int, actor: str | None = None) -> str:
    """Permanently delete a memory row, keeping only a metadata + SHA-256 deletion record."""
    conn = _open_db()
    try:
        res = store.memory_delete(conn, memory_id=memory_id, actor=actor)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


# ---------- Associative Link Graph Tools ----------


@mcp.tool()
def memory_link(
    from_id: int,
    to_id: int,
    caller: str,
    strength: float = 3.0,
    scope: str | None = None,
    caller_namespace: str | None = None,
    persists: bool = True,
    why: str | None = None,
) -> str:
    """Create or update a directed weighted link `from_id -> to_id` with an optional `why` explanation."""
    conn = _open_db()
    try:
        res = links.memory_link(
            conn,
            from_id=from_id,
            to_id=to_id,
            caller=caller,
            strength=strength,
            scope=scope,
            caller_namespace=caller_namespace,
            persists=persists,
            why=why,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_unlink(
    from_id: int,
    to_id: int,
    caller: str,
    scope: str | None = None,
    caller_namespace: str | None = None,
) -> str:
    """Remove a directed link `from_id -> to_id`."""
    conn = _open_db()
    try:
        res = links.memory_unlink(
            conn,
            from_id=from_id,
            to_id=to_id,
            caller=caller,
            scope=scope,
            caller_namespace=caller_namespace,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_links(
    memory_id: int,
    caller: str | None = None,
    caller_namespace: str | None = None,
    all_owners: bool = False,
    include_private: bool = False,
) -> str:
    """List outgoing and incoming associative links for a memory."""
    conn = _open_db()
    try:
        res = links.memory_links(
            conn,
            memory_id=memory_id,
            caller=caller,
            caller_namespace=caller_namespace,
            all_owners=all_owners,
            include_private=include_private,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_graph(min_strength: float = 0.0, owner: str | None = None) -> str:
    """Export the compact associative link graph `[from_id, to_id, strength, owner, persists, automatic, why]`."""
    conn = _open_db()
    try:
        res = links.memory_graph(conn, min_strength=min_strength, owner=owner)
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_link_queue(
    caller: str,
    caller_namespace: str | None = None,
    limit: int = 20,
) -> str:
    """Inspect pending associative link candidates queued at save time for `caller`."""
    conn = _open_db()
    try:
        res = links.list_link_queue(
            conn, caller=caller, caller_namespace=caller_namespace, limit=limit
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def memory_link_queue_settle(
    caller: str,
    decisions: list[dict],
    caller_namespace: str | None = None,
) -> str:
    """Settle pending link-queue pairs by creating directional links or dismissing them."""
    conn = _open_db()
    try:
        res = links.settle_link_queue(
            conn, caller=caller, decisions=decisions, caller_namespace=caller_namespace
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


# ---------- Calibrated Multi-Corpus Recall ----------


@mcp.tool()
def recall(
    query: str,
    caller: str | None = None,
    caller_namespace: str | None = None,
    k: int = 10,
    reach: str = "all",
    sources: list[str] | None = None,
    namespace: str | None = None,
    include_private: bool = False,
    include_superseded: bool = False,
    min_sim: float | None = None,
) -> str:
    """Per-scope nonsense-probe calibrated recall across memories and procedures.

    Ranks by raw cosine similarity (no multiplicative age/importance decay) and classifies
    every hit into explicit confidence bands (`strong` | `moderate` | `weak` | `none`)
    with full `searched` provenance.
    """
    conn = _open_db()
    try:
        res = recall_mod.recall(
            conn,
            query=query,
            caller=caller,
            caller_namespace=caller_namespace,
            k=k,
            reach=reach,
            sources=sources,
            namespace=namespace,
            include_private=include_private,
            include_superseded=include_superseded,
            min_sim=min_sim,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


# ---------- Procedural Memory Tools ----------


@mcp.tool()
def proc_save(
    author: str,
    title: str,
    content: str,
    type: str = "procedure",
    namespace: str | None = None,
    depends_on: str | None = None,
    retired_reason: str | None = None,
    verified_now: bool = True,
    host: str | None = None,
) -> str:
    """Save a procedure, constraint, or retired_constraint with 3-field freshness metadata."""
    conn = _open_db()
    try:
        res = procedures.proc_save(
            conn,
            author=author,
            title=title,
            content=content,
            type=type,
            namespace=namespace,
            depends_on=depends_on,
            retired_reason=retired_reason,
            verified_now=verified_now,
            host=host,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def proc_update(
    proc_id: int,
    content: str | None = None,
    depends_on: str | None = None,
    type: str | None = None,
    retired_reason: str | None = None,
) -> str:
    """Update a procedure's content, dependencies, or type without altering `verified_on`."""
    conn = _open_db()
    try:
        res = procedures.proc_update(
            conn,
            proc_id=proc_id,
            content=content,
            depends_on=depends_on,
            type=type,
            retired_reason=retired_reason,
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def proc_verify(
    proc_id: int,
    ok: bool = True,
    note: str | None = None,
    host: str | None = None,
) -> str:
    """Record an empirical verification (`ok=True` stamps `verified_on`; `ok=False` stamps `last_known_negative`)."""
    conn = _open_db()
    try:
        res = procedures.proc_verify(
            conn, proc_id=proc_id, ok=ok, note=note, host=host
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def proc_ask(
    query: str,
    k: int = 5,
    namespace: str | None = None,
    min_sim: float | None = None,
) -> str:
    """Query the procedural memory bag with read-time freshness notes and explicit loud misses."""
    conn = _open_db()
    try:
        res = procedures.proc_ask(
            conn, query=query, k=k, namespace=namespace, min_sim=min_sim
        )
        return json.dumps(res, indent=2)
    finally:
        conn.close()


@mcp.tool()
def proc_list(
    namespace: str | None = None,
    type: str | None = None,
    limit: int = 50,
) -> str:
    """List procedural memory entries newest-first with read-time freshness notes."""
    conn = _open_db()
    try:
        rows = procedures.proc_list(conn, namespace=namespace, type=type, limit=limit)
        return json.dumps({"count": len(rows), "procedures": rows}, indent=2)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="smart-memory-server",
        description="SMART (Synthetic Memory Activation and Retrieval Threading) MCP server",
    )
    parser.add_argument(
        "--db",
        default=None,
        help=f"Path to SQLite database (default: $SMART_MEMORY_DB or {db.DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--embedder",
        choices=("auto", "fastembed", "hash"),
        default=None,
        help="Embedding backend override (default: $SMART_MEMORY_EMBEDDER or auto)",
    )
    args = parser.parse_args(argv)
    configure(db_path=args.db, embedder_backend=args.embedder)
    mcp.run()


if __name__ == "__main__":
    main()
