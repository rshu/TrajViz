"""Reviewed pinned selections and explicit trial metadata; no statistics."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast
import uuid

from .._fileio import ensure_output_does_not_overwrite, write_json_atomic
from .._json_contracts import copy_json
from ._models import CohortManifest, LibraryEntry, LibraryError, MATCH_FIELDS, checked_limits

if TYPE_CHECKING:
    from ._index import SessionLibrary

_MAX_MEMBERS = 500
_MAX_MANIFEST = 8 * 1024 * 1024


def _selection(value: Any) -> list[dict[str, str]]:
    if isinstance(value, Mapping):
        value = [{"entry_id": key, "revision": revision} for key, revision in value.items()]
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= _MAX_MEMBERS:
        raise LibraryError("Select between 1 and 500 pinned library entries.", code="size_limit")
    seen = set()
    result = []
    for item in value:
        if (not isinstance(item, Mapping) or set(item) != {"entry_id", "revision"}
                or not isinstance(item["entry_id"], str) or not isinstance(item["revision"], str)
                or len(item["entry_id"]) > 128 or len(item["revision"]) != 64):
            raise LibraryError("Cohort members require an entry ID and exact revision.")
        if item["entry_id"] in seen:
            raise LibraryError("A cohort cannot contain the same entry twice.", code="duplicate_member")
        seen.add(item["entry_id"])
        result.append(dict(item))
    return result


def _portable_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    return {"physical_digest": receipt["physical_digest"], "selector": receipt.get("selector"),
            "selected": {key: receipt["selected"].get(key) for key in ("kind", "sha256", "byte_size")},
            "consumed": [{key: member[key] for key in ("relative_path", "sha256", "byte_size")}
                         for member in receipt["consumed"]], "adapter": receipt.get("adapter", {})}


def _matching(members: list[dict[str, Any]], fields: list[str]) -> dict[str, Any]:
    from ._index import _digest
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing = []
    conflicts = []
    duplicate_receipts: dict[str, list[str]] = defaultdict(list)
    for member in members:
        metadata = member["metadata"]
        absent = [key for key in fields if not metadata.get(key)]
        receipt = member["source_receipt"]
        duplicate_key = _digest({"selector": receipt["selector"], "selected": receipt["selected"],
                                 "contents": sorted((item["sha256"], item["byte_size"]) for item in receipt["consumed"])})
        duplicate_receipts[duplicate_key].append(member["entry_id"])
        if absent:
            missing.append({"entry_id": member["entry_id"], "missing_fields": absent})
            continue
        key = json.dumps({key: metadata[key] for key in fields if key != "variant_id"}, sort_keys=True)
        grouped[key].append(member)
    groups = []
    matched = 0
    for key, rows in sorted(grouped.items()):
        variants: dict[str, list[str]] = defaultdict(list)
        for member in rows:
            variants[member["metadata"].get("variant_id", "")].append(member["entry_id"])
        if "variant_id" in fields:
            for variant, identities in variants.items():
                if len(identities) > 1:
                    conflicts.append({"keys": json.loads(key), "variant_id": variant, "entry_ids": identities})
            paired = len(variants) >= 2 and not any(len(ids) > 1 for ids in variants.values())
        else:
            paired = len(rows) >= 2
        if paired:
            matched += len(rows)
        groups.append({"keys": json.loads(key), "entry_ids": [row["entry_id"] for row in rows],
                       "variant_counts": {variant: len(identities) for variant, identities in variants.items()},
                       "matched": paired})
    return {"eligible": len(members), "matched": matched, "unmatched": len(members) - matched,
            "missing_metadata": missing, "conflicts": conflicts, "groups": groups,
            "possible_duplicates": [identities for identities in duplicate_receipts.values() if len(identities) > 1],
            "unknown_outcomes": len(members),
            "basis": "Explicit matching metadata and pinned recordings; no outcome or independence is inferred."}


def save_cohort(library: SessionLibrary, name: str, *, entry_revisions: Any,
                query: str | None, filters: Mapping[str, Any] | None,
                match_fields: Sequence[str] | None) -> CohortManifest:
    from ._index import _json

    if not isinstance(name, str) or not name.strip() or len(name) > 512:
        raise LibraryError("A cohort name must contain 1 to 512 characters.")
    if entry_revisions is not None and query is not None:
        raise LibraryError("Select explicit members or a query, not both.")
    if entry_revisions is not None and filters:
        raise LibraryError("Filters apply only to a query selection.")
    fields = list(match_fields) if match_fields is not None else ["dataset", "task_id", "repo_revision", "experiment_id", "variant_id", "trial_id"]
    if (not fields or len(fields) != len(set(fields)) or set(fields) - MATCH_FIELDS):
        raise LibraryError("Choose unique supported cohort match fields.")
    saved_query: dict[str, Any] = {}
    expected_generation = None
    if query is not None:
        from ._search import _filters

        if set(_filters(filters).get("status", ["ready"])) != {"ready"}:
            # Only ready revisions can be pinned, and an explicit state filter
            # now selects those states rather than an empty ready-only subset.
            raise LibraryError("A cohort query selects ready entries only; "
                               "remove other source states from its filters.")
        members = []
        cursor = None
        while True:
            page = library.search(query, filters=filters, limit=100, cursor=cursor)
            if not page["complete"] or page["total_matches"] is None or page["total_matches"] > _MAX_MEMBERS:
                raise LibraryError("The complete query must contain at most 500 members.", code="incomplete_selection")
            expected_generation = page["generation"]
            members.extend({"entry_id": item["entry_id"], "revision": item["revision"]} for item in page["items"])
            saved_query = page["query"]
            cursor = page["next_cursor"]
            if cursor is None:
                break
        selection = _selection(members)
    else:
        selection = _selection(entry_revisions)
    with library._connection(write=True) as connection:
        generation = library._generation(connection)
        if expected_generation is not None and generation != expected_generation:
            raise LibraryError("The index changed while selecting the cohort.", code="stale_cursor")
        manifest = _assemble(library, connection, name, selection, fields, saved_query, generation)
        connection.execute("INSERT INTO cohorts VALUES(?,?)", (manifest["id"], _json(manifest)))
        return manifest


def _assemble(library: SessionLibrary, connection: Any, name: str, selection: list[dict[str, str]],
              fields: list[str], saved_query: dict[str, Any], generation: int) -> CohortManifest:
    from ._index import _now

    members = []
    for item in selection:
        row = connection.execute("SELECT * FROM entries WHERE id=?", (item["entry_id"],)).fetchone()
        if row is None or row["status"] != "ready" or row["revision"] != item["revision"]:
            raise LibraryError("A selected member is missing, unavailable or changed.", code="stale_revision")
        root = connection.execute("SELECT * FROM roots WHERE id=?", (row["root_id"],)).fetchone()
        if root is None:
            raise LibraryError("A selected source scope is unavailable.", code="source_unavailable")
        metadata = json.loads(row["match_metadata"])
        members.append({"entry_id": row["id"], "root_id": row["root_id"], "revision": row["revision"], "locator": row["relative_source"],
                        "selector": row["selector"] or None, "root_label": root["label"],
                        "include_family": bool(json.loads(row["indexing"]).get("include_family", root["include_family"])), "metadata": metadata,
                        "metadata_basis": {key: "user_declared" for key in metadata},
                        "source_receipt": _portable_receipt(json.loads(row["receipt"]))})
    manifest: CohortManifest = {"type": "agent-trajviz.cohort", "schema_version": 1, "id": str(uuid.uuid4()),
        "name": name.strip(), "created_at": _now(), "index_generation": generation,
        "query": saved_query, "match_fields": fields, "members": members,
        "matching": _matching(members, fields), "coverage": {"query_complete": True, "pinned": True}}
    if manifest["matching"]["conflicts"]:
        raise LibraryError("Conflicting task/variant/trial slots require a reviewed selection.", code="conflicting_trials")
    _bounded_manifest(manifest)
    return manifest


def get_cohort(library: SessionLibrary, cohort_id: str) -> CohortManifest:
    with library._connection() as connection:
        row = connection.execute("SELECT manifest FROM cohorts WHERE id=?", (cohort_id,)).fetchone()
        if row is None:
            raise LibraryError("The saved cohort was not found.", code="not_found")
        return cast(CohortManifest, json.loads(row[0]))


def _bounded_manifest(value: Any) -> dict[str, Any]:
    try:
        copied = copy_json(value, name="cohort manifest", max_depth=32, max_nodes=100_000, max_bytes=_MAX_MANIFEST)
    except (ValueError, TypeError) as exc:
        raise LibraryError("The cohort manifest exceeds supported JSON bounds.", code="invalid_manifest") from exc
    if not isinstance(copied, dict):
        raise LibraryError("The cohort manifest must be an object.", code="invalid_manifest")
    from ._models import library_schema, validate_schema
    validate_schema(copied, library_schema("library_cohort_manifest"))
    from ._search import _filters
    _filters(copied["query"].get("filters"))
    for member in copied["members"]:
        path = PurePosixPath(member["locator"])
        if path.is_absolute() or ".." in path.parts or "\\" in member["locator"] or not path.parts:
            raise LibraryError("A cohort locator must stay inside a newly selected root.", code="invalid_manifest")
    identities = [member["entry_id"] for member in copied["members"]]
    locators = [(member.get("root_id", member["root_label"]), member["locator"], member["selector"]) for member in copied["members"]]
    if len(set(identities)) != len(identities) or len(set(locators)) != len(locators):
        raise LibraryError("A cohort cannot contain duplicate members or source locators.", code="duplicate_member")
    return cast(dict[str, Any], copied)


def export_cohort(library: SessionLibrary, cohort_id: str, destination: str | os.PathLike[str]) -> Path:
    manifest = get_cohort(library, cohort_id)
    with library._connection() as connection:
        sources = []
        for row in connection.execute("SELECT source,receipt FROM entries"):
            sources.append(row[0])
            if row[1]:
                sources.extend(member["path"] for member in json.loads(row[1]).get("consumed", []))
    path = Path(destination).expanduser().resolve()
    ensure_output_does_not_overwrite(path, [*library._exclusions(), *sources], exc=LibraryError)
    if not path.parent.is_dir():
        raise LibraryError("Select an existing output directory.", code="not_found")
    write_json_atomic(path, manifest)
    return path


def validate_cohort(library: SessionLibrary, cohort_id: str, *, verify_sources: bool) -> dict[str, Any]:
    if type(verify_sources) is not bool:
        raise LibraryError("verify_sources must be a boolean.")
    manifest = get_cohort(library, cohort_id)
    members = []
    for member in manifest["members"]:
        status = "ready"
        try:
            entry = library.get(member["entry_id"])
            if entry["revision"] != member["revision"] or entry["status"] != "ready":
                status = "stale_revision"
            elif verify_sources:
                library.open(member["entry_id"], expected_revision=member["revision"])
        except LibraryError as exc:
            status = exc.code
        members.append({"entry_id": member["entry_id"], "revision": member["revision"], "status": status})
    return {"schema_version": 1, "cohort_id": cohort_id, "available": all(item["status"] == "ready" for item in members),
            "verification": "current_source_bytes" if verify_sources else "catalog_snapshot", "members": members}


def import_cohort(library: SessionLibrary, manifest_or_path: Any, *, roots: Sequence[str | os.PathLike[str]] | Mapping[str, str | os.PathLike[str]]) -> CohortManifest:
    from ._index import _json, _source_path
    from ._sources import SourceError, broad_source_scope, load_source

    value = manifest_or_path
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if path.is_symlink():
            raise LibraryError("Select a real cohort manifest file.", code="invalid_manifest")
        try:
            with path.open("rb") as handle:
                data = handle.read(_MAX_MANIFEST + 1)
            if len(data) > _MAX_MANIFEST:
                raise ValueError
            value = json.loads(data)
        except (OSError, ValueError, UnicodeError) as exc:
            raise LibraryError("The cohort manifest could not be read.", code="invalid_manifest") from exc
    manifest = _bounded_manifest(value)
    if isinstance(roots, (str, bytes)) or not 1 <= len(roots) <= 16:
        raise LibraryError("Select between 1 and 16 roots for the cohort sources.")
    mapping = {key: _source_path(value) for key, value in roots.items()} if isinstance(roots, Mapping) else None
    if mapping is not None and any(not isinstance(key, str) or not key or len(key) > 512 for key in mapping):
        raise LibraryError("Root mappings require origin root IDs or labels.")
    approved = list(mapping.values()) if mapping is not None else [_source_path(path) for path in roots]
    if any(not path.is_dir() for path in approved):
        raise LibraryError("Cohort source roots must be existing directories.", code="scope_unavailable")
    if any(broad_source_scope(path) for path in approved):
        raise LibraryError("Select narrow cohort source directories, not filesystem or account roots.", code="scope_unavailable")
    # Resolve and validate every path before any member is opened or registered.
    resolved = []
    for member in manifest["members"]:
        candidates = []
        scoped = approved
        if mapping is not None:
            chosen = mapping.get(member.get("root_id", ""), mapping.get(member["root_label"]))
            if chosen is None:
                raise LibraryError("An origin root has no explicit destination mapping.", code="source_unavailable")
            scoped = [chosen]
        for root in scoped:
            relative = PurePosixPath(member["locator"])
            source = root.joinpath(*relative.parts)
            if source.is_symlink() or not source.resolve().is_relative_to(root):
                raise LibraryError("A cohort member escapes its selected root.", code="scope_unavailable")
            if source.exists():
                candidates.append((root, source))
        if not candidates:
            raise LibraryError("A cohort member is missing from the selected roots.", code="source_unavailable")
        resolved.append((member, candidates))
    exact = [(str(candidates[0][1]), member["selector"]) for member, candidates in resolved if len(candidates) == 1]
    if len(set(exact)) != len(exact):
        raise LibraryError("A cohort cannot resolve multiple members to one source.", code="duplicate_member")
    loaded = []
    remaining = checked_limits(None)["max_total_bytes"]
    for member, candidates in resolved:
        matching = []
        for root, source in candidates:
            try:
                run, receipt = load_source(source, approved_roots=[root], include_family=member["include_family"],
                    selector=member["selector"], remaining_bytes=remaining, excluded_paths=library._exclusions())
            except SourceError as exc:
                remaining -= exc.read_bytes
                if exc.code == "size_limit":
                    raise LibraryError(str(exc), code=exc.code) from exc
                continue
            remaining -= receipt["read_bytes"]
            if _portable_receipt(receipt) == member["source_receipt"]:
                matching.append((member, root, source, run, receipt))
        if not matching:
            raise LibraryError("A pinned cohort source changed; no replacement was imported.", code="stale_revision")
        if len(matching) > 1:
            raise LibraryError("Identical copies require an explicit origin-root destination mapping.", code="source_unavailable")
        loaded.append(matching[0])
    if len({(str(item[2]), item[0]["selector"]) for item in loaded}) != len(loaded):
        raise LibraryError("A cohort cannot resolve multiple members to one source.", code="duplicate_member")
    selection = []
    # Register each explicit destination root once, preserving an existing
    # user's text policy. Store the entire import and manifest atomically.
    with library._connection(write=True) as connection:
        registered_roots = {}
        for root in dict.fromkeys(item[1] for item in loaded):
            existing = connection.execute("SELECT * FROM roots WHERE path=? AND kind='directory'", (str(root),)).fetchone()
            if existing:
                registered = library._root(existing)
            else:
                if connection.execute("SELECT COUNT(*) FROM roots WHERE kind='directory'").fetchone()[0] >= 16:
                    raise LibraryError("At most 16 source directories may be registered.", code="size_limit")
                registered = {'id':str(uuid.uuid4()),'path':str(root),'kind':'directory','label':root.name,
                              'recursive':True,'index_text':False,'include_family':any(item[0]['include_family'] for item in loaded if item[1]==root)}
                connection.execute("INSERT INTO roots VALUES(?,?,?,?,?,?,?)",tuple(registered[key] for key in ('id','path','kind','label','recursive','index_text','include_family')))
            registered_roots[root] = registered
        generation = library._generation(connection, advance=True)
        for member, root, source, run, receipt in loaded:
            registered = {**registered_roots[root], 'include_family':member['include_family'], '_pinned_capture':True}
            identity, _changed = library._store(connection, registered, str(source), source.relative_to(root).as_posix(),
                member['selector'], run, receipt, checked_limits(None), generation)
            connection.execute("UPDATE entries SET match_metadata=? WHERE id=?", (_json(member['metadata']), identity))
            row = connection.execute("SELECT revision FROM entries WHERE id=?", (identity,)).fetchone()
            selection.append({'entry_id':identity,'revision':row[0]})
        imported = _assemble(library,connection,manifest['name'],selection,manifest['match_fields'],{},generation)
        connection.execute("INSERT INTO cohorts VALUES(?,?)",(imported['id'],_json(imported)))
    return imported


def relocate(library: SessionLibrary, entry_id: str, new_source: str | os.PathLike[str], *, expected_revision: str | None) -> LibraryEntry:
    from ._index import _source_path
    from ._sources import SourceError, load_source

    source = _source_path(new_source)
    entry = library.get(entry_id)
    if expected_revision is not None and entry["revision"] != expected_revision:
        raise LibraryError("The selected library revision changed.", code="stale_revision")
    roots = library.list_roots()
    matches = [root for root in roots if (source.is_relative_to(Path(root["path"])) if root["kind"] == "directory" else source == Path(root["path"]))]
    if not matches:
        raise LibraryError("Register the new source scope before relocating.", code="scope_unavailable")
    root = sorted(matches, key=lambda item: len(item["path"]), reverse=True)[0]
    with library._connection() as connection:
        row = connection.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
        if not row["receipt"]:
            raise LibraryError("An unparsed entry has no content identity to relocate.", code="source_unavailable")
        previous = json.loads(row["receipt"])
        duplicate = connection.execute("SELECT id FROM entries WHERE source=? AND selector=? AND id!=?", (str(source), row["selector"], entry_id)).fetchone()
        if duplicate:
            raise LibraryError("The new source already belongs to another entry.", code="duplicate_member")
    approved = [root["path"]] if root["kind"] == "directory" else ([str(source.parent)] if root["include_family"] else [])
    try:
        run, receipt = load_source(source, approved_roots=approved, include_family=root["include_family"],
                                   selector=row["selector"] or None, excluded_paths=library._exclusions())
    except SourceError as exc:
        raise LibraryError(str(exc), code=exc.code) from exc
    def content(value: dict[str, Any]) -> list[tuple[Any, Any]]:
        return sorted((member["sha256"], member["byte_size"]) for member in value["consumed"])
    if (content(previous) != content(receipt) or previous["selected"]["sha256"] != receipt["selected"]["sha256"]
            or previous["adapter"] != receipt["adapter"] or previous.get("origin_sha256") != receipt.get("origin_sha256")):
        raise LibraryError("The new source does not contain the same recorded content.", code="stale_revision")
    relative = source.relative_to(Path(root["path"])).as_posix() if root["kind"] == "directory" else source.name
    with library._connection(write=True) as connection:
        connection.execute("UPDATE entries SET source=?,root_id=?,relative_source=?,status='changed_since_index' WHERE id=?",
                           (str(source), root["id"], relative, entry_id))
        library._store(connection, root, str(source), relative, row["selector"] or None, run, receipt,
                       checked_limits(None), library._generation(connection, advance=True))
    return library.get(entry_id)
