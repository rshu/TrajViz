"""Literal search with complete-population facets and generation-bound pages."""
from __future__ import annotations

import base64
from collections.abc import Mapping
import json
import sqlite3
import time
from typing import TYPE_CHECKING, Any

from ._models import LibraryError, SearchPage

if TYPE_CHECKING:
    from ._index import SessionLibrary

_FACETS = ("format", "model", "provider", "agent", "project", "status")
_FILTERS = {*_FACETS, "state", "root_id", "started_after", "started_before", "indexed_after",
            "indexed_before", "include_inherited"}


def _filters(value: Mapping[str, Any] | None) -> dict[str, Any]:
    from ._index import _timestamp

    if value is not None and not isinstance(value, Mapping):
        raise LibraryError("Filters must be a mapping.")
    filters = dict(value or {})
    if filters.keys() - _FILTERS:
        raise LibraryError("An unsupported library search filter was supplied.")
    if "state" in filters:
        if "status" in filters:
            raise LibraryError("Use either status or state, not both.")
        filters["status"] = filters.pop("state")
    for key, item in list(filters.items()):
        if key == "include_inherited":
            if type(item) is not bool:
                raise LibraryError("include_inherited must be a boolean.")
        elif key.endswith(("_after", "_before")):
            parsed = _timestamp(item) if isinstance(item, str) else None
            if parsed is None:
                raise LibraryError("Time filters require an aware ISO timestamp.")
            filters[key] = parsed
        else:
            values = [item] if isinstance(item, str) else item
            if not isinstance(values, (list, tuple)) or not values or len(values) > 100 or any(
                    not isinstance(text, str) or not text or len(text) > 512 for text in values):
                raise LibraryError("Facet filters require bounded text values.")
            filters[key] = sorted(set(values))
    return filters


def _encode(value: dict[str, Any]) -> str:
    return base64.urlsafe_b64encode(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")


def _decode(value: str) -> dict[str, Any]:
    try:
        if not isinstance(value, str) or len(value) > 2048:
            raise ValueError
        decoded = json.loads(base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True))
        if not isinstance(decoded, dict) or set(decoded) != {"generation", "query_hash", "last_id"}:
            raise ValueError
        return decoded
    except (ValueError, TypeError, UnicodeError) as exc:
        raise LibraryError("The search cursor is invalid.", code="invalid_cursor") from exc


def _where(filters: dict[str, Any]) -> tuple[list[str], list[Any]]:
    clauses, parameters = ["e.status != 'family_member'"], []
    for key, values in filters.items():
        if key == "include_inherited":
            continue
        if key in {"status", "root_id"}:
            column = "status" if key == "status" else "root_id"
            clauses.append(f"e.{column} IN ({','.join('?' for _ in values)})")
            parameters.extend(values)
        elif key.endswith(("_after", "_before")):
            operator = ">=" if key.endswith("_after") else "<="
            if key.startswith("indexed_"):
                clauses.append(f"e.indexed_at {operator} ?")
                parameters.append(values)
            else:
                clauses.append(f"EXISTS (SELECT 1 FROM facets t WHERE t.entry_id=e.id AND t.name='started_at' AND t.value {operator} ?)")
                parameters.append(values)
        else:
            present = [item for item in values if item != "__unknown__"]
            choices = []
            if present:
                choices.append(f"EXISTS (SELECT 1 FROM facets f WHERE f.entry_id=e.id AND f.name=? AND f.value IN ({','.join('?' for _ in present)}))")
                parameters.extend([key, *present])
            if "__unknown__" in values:
                choices.append("NOT EXISTS (SELECT 1 FROM facets f WHERE f.entry_id=e.id AND f.name=?)")
                parameters.append(key)
            clauses.append("(" + " OR ".join(choices) + ")")
    return clauses, parameters


def search(library: SessionLibrary, query: str, *, filters: Mapping[str, Any] | None,
           limit: int, cursor: str | None, include_stale: bool) -> SearchPage:
    from ._index import _digest, normalized_text

    if not isinstance(query, str) or len(query) > 512 or type(limit) is not int or not 1 <= limit <= 100:
        raise LibraryError("Search requires a text query up to 512 characters and a limit from 1 to 100.")
    if type(include_stale) is not bool:
        raise LibraryError("include_stale must be a boolean.")
    selected = _filters(filters)
    text = normalized_text(query)
    query_hash = _digest({"query": text, "filters": selected, "include_stale": include_stale})
    deadline = time.monotonic() + 3
    with library._connection() as connection:
        generation = library._generation(connection)
        position = _decode(cursor) if cursor is not None else None
        if position is not None and (position["generation"] != generation or position["query_hash"] != query_hash):
            raise LibraryError("The search changed; start again from the first page.", code="stale_cursor")
        mode = connection.execute("SELECT value FROM meta WHERE key='search_mode'").fetchone()[0]
        effective = "fts5_trigram" if text and len(text) >= 3 and "\x00" not in text and mode == "fts5_trigram" else "bounded_literal"
        clauses, parameters = _where(selected)
        if not include_stale and "status" not in selected:
            # An explicit status (or state) filter already names the states to
            # select; adding ready-only here would make every other state empty.
            clauses.append("e.status='ready'")
        inherited = bool(selected.get("include_inherited", False))
        chunk_conditions, chunk_parameters = ["instr(c.text,?)>0"], [text]
        if not inherited:
            chunk_conditions.append("c.inherited=0")
        if effective == "fts5_trigram":
            chunk_conditions.append("c.id IN (SELECT rowid FROM text_fts WHERE text_fts MATCH ?)")
            chunk_parameters.append('"' + text.replace('"', '""') + '"')
        if text:
            clauses.append("e.id IN (SELECT c.entry_id FROM documents c WHERE " + " AND ".join(chunk_conditions) + ")")
            parameters.extend(chunk_parameters)
        predicate = " AND ".join(clauses)
        base = f"SELECT e.id FROM entries e WHERE {predicate}"
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 2000)
        try:
            ids = [row[0] for row in connection.execute(base + " ORDER BY e.indexed_at DESC,e.id", parameters)]
            start = 0
            if position is not None:
                if position["last_id"] not in ids:
                    raise LibraryError("The search cursor does not belong to these results.", code="invalid_cursor")
                start = ids.index(position["last_id"]) + 1
            page_ids = ids[start:start + limit]
            facets: dict[str, list[dict[str, Any]]] = {}
            for facet in _FACETS:
                if facet == "status":
                    values = connection.execute(f"SELECT e.status,COUNT(*) FROM entries e WHERE {predicate} GROUP BY e.status ORDER BY e.status", parameters).fetchall()
                    facets[facet] = [{"value": row[0], "count": row[1]} for row in values]
                else:
                    values = connection.execute(f"SELECT f.value,COUNT(DISTINCT f.entry_id) FROM facets f WHERE f.name=? AND f.entry_id IN ({base}) GROUP BY f.value ORDER BY f.value", [facet, *parameters]).fetchall()
                    facets[facet] = [{"value": row[0], "count": row[1]} for row in values]
                    known = connection.execute(f"SELECT COUNT(DISTINCT f.entry_id) FROM facets f WHERE f.name=? AND f.entry_id IN ({base})", [facet, *parameters]).fetchone()[0]
                    if known < len(ids):
                        facets[facet].append({"value": None, "count": len(ids) - known})
            items: list[dict[str, Any]] = []
            for identity in page_ids:
                if time.monotonic() >= deadline:
                    raise sqlite3.OperationalError("interrupted")
                row = connection.execute("SELECT * FROM entries WHERE id=?", (identity,)).fetchone()
                entry = library._entry(row)
                hits = []
                if text:
                    # Literal verification gives consistent CJK and punctuation
                    # semantics; source text is always returned as inert data.
                    hit_rows = connection.execute("SELECT c.* FROM documents c WHERE c.entry_id=? AND " + " AND ".join(chunk_conditions) + " ORDER BY c.step_position,c.part_index,c.id LIMIT 5", [identity, *chunk_parameters]).fetchall()
                    for hit in hit_rows:
                        body = hit["body"]
                        offset = normalized_text(body).find(text)
                        excerpt = body[:400]
                        if offset >= 0:
                            # Case folding can change offsets. Never relabel a
                            # normalized offset as an exact original-text span.
                            original = body.find(query)
                            if original >= 0:
                                excerpt = body[max(0, original - 100):original + len(query) + 200]
                            else:
                                # Locate a conservative original-text window;
                                # no normalized offset becomes a highlight.
                                low, high = 0, len(body)
                                while low < high:
                                    if time.monotonic() >= deadline:
                                        raise sqlite3.OperationalError("interrupted")
                                    middle = (low + high) // 2
                                    if len(normalized_text(body[:middle])) <= offset:
                                        low = middle + 1
                                    else:
                                        high = middle
                                excerpt = body[max(0, low - 104):low + len(query) * 3 + 204]
                        hits.append({"step_position": hit["step_position"], "part_index": hit["part_index"],
                                     "source_ref": json.loads(hit["source_ref"]), "excerpt": excerpt})
                items.append({"entry": entry, "entry_id": identity, "revision": entry["revision"],
                              "status": entry["status"], "hits": hits})
            next_cursor = _encode({"generation": generation, "query_hash": query_hash, "last_id": page_ids[-1]}) if page_ids and start + limit < len(ids) else None
            coverage = {"eligible_entries": connection.execute("SELECT COUNT(*) FROM entries WHERE status!='family_member'").fetchone()[0],
                        "metadata_only_entries": connection.execute("SELECT COUNT(*) FROM entries WHERE id NOT IN (SELECT DISTINCT entry_id FROM chunks) AND status!='family_member'").fetchone()[0],
                        "text_scope": "visible_messages", "include_inherited": inherited,
                        "freshness": "last_explicit_refresh; open revalidates source bytes"}
            return {"schema_version": 1, "generation": generation,
                    "query": {"text": query, "filters": selected, "hash": query_hash, "effective_mode": effective},
                    "complete": True, "total_matches": len(ids), "facets": facets, "items": items,
                    "next_cursor": next_cursor, "coverage": coverage}
        except sqlite3.OperationalError as exc:
            if "interrupt" not in str(exc).lower():
                raise
            return {"schema_version": 1, "generation": generation,
                    "query": {"text": query, "filters": selected, "hash": query_hash, "effective_mode": effective},
                    "complete": False, "total_matches": None, "facets": {}, "items": [], "next_cursor": None,
                    "coverage": {"reason": "query_budget", "text_scope": "visible_messages"}}
        finally:
            connection.set_progress_handler(None, 0)
