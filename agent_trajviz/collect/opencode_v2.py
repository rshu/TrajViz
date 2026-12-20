"""Read-only collection of OpenCode 2 projected session records."""
from __future__ import annotations

import json
import sqlite3
from typing import Any


def _object(value: object) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return {}
    return value if isinstance(value, dict) else {}


def _session_parts(conn: sqlite3.Connection, session_id: str, warnings: list[str]) -> dict[str, list]:
    """Parts projected beside the message in OpenCode 2.4+.

    Older stores keep tool, text, and reasoning parts inside the message JSON.
    When ``session_part`` is absent, collection stays on that embedded content.
    """
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_part'"
    ).fetchone()
    if not exists:
        return {}
    grouped: dict[str, list] = {}
    rows = conn.execute(
        "SELECT message_id, data FROM session_part WHERE session_id = ? "
        "ORDER BY message_id, ordinal",
        (session_id,),
    )
    for message_id, data in rows:
        try:
            part = json.loads(data) if isinstance(data, str) else data
        except (TypeError, ValueError):
            part = None
        if not isinstance(part, dict):
            warnings.append(f"OpenCode session {session_id}: invalid part for message {message_id} skipped.")
            continue
        grouped.setdefault(str(message_id), []).append(part)
    return grouped


def export_v2_session(conn: sqlite3.Connection, session_id: str, max_depth: int = 10) -> dict[str, Any]:
    """Collect the selected session and direct DB parent relationships only.

    The authentication, account and credential tables are never queried.
    Session_message.data is the native v2 record minus its id and type.
    OpenCode 2.4 stores tool, text, and reasoning parts in session_part.
    Projected parts precede any content an older writer appended inline.
    """
    messages: list[dict] = []
    manifest: list[dict] = []
    warnings: list[str] = []
    visited: set[str] = set()

    def collect(identity: str, depth: int) -> dict:
        if depth >= max_depth:
            warnings.append(f"OpenCode collection depth limit reached at session {identity}.")
            return {}
        if identity in visited:
            return {}
        visited.add(identity)
        cursor = conn.execute("SELECT * FROM session_v2 WHERE id = ?", (identity,))
        row = cursor.fetchone()
        if row is None:
            raise ValueError(f"Session not found: {identity}")
        fields = dict(zip((column[0] for column in cursor.description or ()), row, strict=True))
        info = {"id": identity, "projectID": fields.get("project_id"),
                "parentID": fields.get("parent_id"), "title": fields.get("title"),
                "version": fields.get("version"), "slug": fields.get("slug"),
                "location": {"directory": fields.get("directory")},
                "time": {"created": fields.get("time_created"), "updated": fields.get("time_updated")},
                "model": _object(fields.get("model")),
                "summary": {key: fields["summary_" + key] for key in ("additions", "deletions", "files")
                            if fields.get("summary_" + key) is not None}}
        manifest.append({"depth": depth, "info": info})
        parts_by_message = _session_parts(conn, identity, warnings)
        rows = conn.execute("SELECT id, type, time_created, data FROM session_message "
                            "WHERE session_id = ? ORDER BY seq, id", (identity,)).fetchall()
        for message_id, kind, created, data in rows:
            try:
                record = json.loads(data) if isinstance(data, str) else data
            except (TypeError, ValueError):
                record = None
            if not isinstance(record, dict):
                warnings.append(f"OpenCode session {identity}: invalid message {message_id} skipped.")
                continue
            record = dict(record)
            record.update({"id": message_id, "type": kind, "sessionID": identity})
            time = record.get("time")
            if not isinstance(time, dict):
                time = {}
                record["time"] = time
            time.setdefault("created", created)
            content = record.get("content")
            if kind == "assistant" and (parts := parts_by_message.get(str(message_id))):
                record["content"] = [*parts, *content] if isinstance(content, list) else parts
            record.update({"isSubAgent": depth > 0, "parentSessionID": fields.get("parent_id") or "",
                           "sessionDepth": depth, "sessionTitle": fields.get("title") or ""})
            messages.append(record)
        for (child,) in conn.execute("SELECT id FROM session_v2 WHERE parent_id = ? ORDER BY time_created, id",
                                     (identity,)).fetchall():
            collect(child, depth + 1)
        return info

    # A live writer can commit new messages and parts between our queries.
    # A savepoint keeps one read snapshot without committing a caller's work.
    conn.execute("SAVEPOINT trajviz_opencode_export")
    try:
        info = collect(session_id, 0)
    finally:
        conn.execute("RELEASE SAVEPOINT trajviz_opencode_export")
    def _sort_created(item: dict) -> float:
        timestamp = item.get("time")
        created = timestamp.get("created") if isinstance(timestamp, dict) else None
        return created if isinstance(created, (int, float)) and not isinstance(created, bool) else 0

    messages.sort(key=lambda item: (_sort_created(item), str(item.get("id", ""))))
    result: dict[str, Any] = {"info": info, "messages": messages, "session_manifest": manifest,
                              "statistics": {"subagent_sessions": max(0, len(manifest) - 1)},
                              "export_metadata": {"source_format": "opencode_v2", "schema_version": 2}}
    if warnings:
        result["_load_warnings"] = warnings
    return result
