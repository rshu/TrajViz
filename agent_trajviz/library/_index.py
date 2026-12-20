"""SQLite storage and explicit, bounded source refreshes."""
from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
from typing import Any, cast
import unicodedata
import uuid

from .._fileio import SourceReadError, final_source_path
from ..api import Trajectory
from ..model import SourceRef
from ._models import CohortManifest, IndexReport, LibraryEntry, LibraryError, MATCH_FIELDS, SearchPage, checked_limits

_APPLICATION_ID = 0x54564C42
_PROFILE_VERSION = "visible-messages-v2"
_ADAPTER_PROFILE = "library-import-v1"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def normalized_text(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _revision(receipt: dict[str, Any], root: dict[str, Any], limits: dict[str, int]) -> str:
    from .. import __version__

    return _digest({"physical_digest": receipt["physical_digest"], "adapter": receipt.get("adapter"),
                    "index_profile": _PROFILE_VERSION, "index_text": root["index_text"],
                    "include_family": root["include_family"],
                    "text_policy": root.get("_text_policy"),
                    "max_text_bytes": limits["max_text_bytes"], "max_chunk_bytes": limits["max_chunk_bytes"],
                    "parser_profile": _ADAPTER_PROFILE, "parser_revision": _parser_revision(),
                    "package_version": __version__})


def _path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser().absolute()
    for component in (path, *path.parents):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if component.is_symlink() or getattr(info, "st_file_attributes", 0) & 0x400:
            raise LibraryError("Select real paths without symbolic links or reparse points.", code="scope_unavailable")
    return Path(os.path.normpath(path))


def _source_path(value: str | os.PathLike[str]) -> Path:
    """A selected source as the filesystem spells it, so that it has one spelling.

    Roots and entries are compared as text by the name rules, family receipts
    and ownership. A missing source keeps its lexical path, which registration
    then reports as missing.
    """
    path = _path(value)
    try:
        return final_source_path(path)
    except SourceReadError as exc:
        if exc.code == "source_missing":
            return path
        raise LibraryError(str(exc), code=exc.code) from exc


@lru_cache(maxsize=1)
def _parser_revision() -> str:
    """Version incremental data against the installed source mapping code."""
    base = Path(__file__).resolve().parents[1]
    paths = [base / "api.py", base / "model.py", Path(__file__).resolve(), *(base / "insight" / name for name in
             ("loaders.py", "parser.py", "native_evidence.py", "import_report.py")),
             *sorted((base / "insight" / "formats").glob("*.py"))]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(base).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _text(value: Any, *, maximum: int = 512) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= maximum else None


def _timestamp(value: Any) -> str | None:
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return datetime.fromtimestamp(value / 1000, UTC).isoformat()
        if isinstance(value, str):
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.astimezone(UTC).isoformat() if parsed.tzinfo is not None else None
    except (ValueError, OverflowError, OSError):
        pass
    return None


def _metadata(run: Trajectory, source: Path, project: str, *, index_text: bool) -> dict[str, Any]:
    """Recorded fields only; never construct the expensive Analysis object."""
    from ..insight.native_evidence import is_copied_context

    models: set[str] = set()
    providers: set[str] = set()
    agents: set[str] = set()
    sessions: set[str] = set()
    times: list[str] = []
    runtime_steps, calls = 0, 0
    title = None
    fallback_title = None
    if index_text:
        info = run.raw.get("info")
        if isinstance(info, dict):
            title = _text(info.get("title"))
        metadata_dict = run.raw.get("metadata")
        if isinstance(metadata_dict, dict):
            title = title or _text(metadata_dict.get("title"))
    for step in run.steps:
        sid = _text(step.get("session_id"))
        if sid:
            sessions.add(sid)
        for key, found in (("model_id", models), ("provider_id", providers), ("agent", agents)):
            value = _text(step.get(key))
            if value:
                found.add(value)
        if index_text:
            step_title = _text(step.get("session_title"))
            if step_title:
                if not step.get("is_sub_agent"):
                    title = title or step_title
                else:
                    fallback_title = fallback_title or step_title
        if is_copied_context(dict(step)):
            continue
        runtime_steps += 1
        calls += len(step.get("tool_calls") or [])
        for key in ("time_created_ms", "time_completed_ms"):
            stamp = _timestamp(step.get(key))
            if stamp:
                times.append(stamp)
    metadata = run.raw.get("metadata")
    if isinstance(metadata, dict):
        if index_text:
            title = title or _text(metadata.get("title"))
        for key, found in (("model", models), ("provider", providers), ("agent", agents)):
            value = _text(metadata.get(key))
            if value:
                found.add(value)
    return {"format": run.format, "title": title or fallback_title or source.name, "models": sorted(models),
            "providers": sorted(providers), "agents": sorted(agents), "native_session_ids": sorted(sessions),
            "project": project, "source_time": {"started_at": min(times) if times else None,
                "finished_at": max(times) if times else None, "basis": "recorded" if times else "unknown"},
            "summary": {"steps": len(run.steps), "runtime_steps": runtime_steps, "tool_calls": calls},
            "warnings": ([str(note)[:2048] for note in run.warnings[:100]] if index_text else
                         (["The source adapter recorded import limitations."] if run.warnings else []))}


def _visible_message(value: Mapping[str, Any]) -> bool:
    """Honor visibility restrictions on both the message and its text parts."""
    for owner in (value, value.get("metadata"), value.get("_atif")):
        if not isinstance(owner, Mapping):
            continue
        if any(owner.get(flag) is not False and owner.get(flag) is not None
               for flag in ("hidden", "redacted", "encrypted")):
            return False
        if any(owner.get(key) not in (None, "visible", "recorded", "observed", "public")
               for key in ("visibility", "observability")):
            return False
    return True


def _chunks(run: Trajectory, enabled: bool, limits: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ..insight.native_evidence import is_copied_context

    chunks: list[dict[str, Any]] = []
    indexed, omitted, eligible, preview_only = 0, 0, 0, False
    for position, step in enumerate(run.steps):
        if step.get("role") not in {"user", "assistant", "system"} or not _visible_message(step):
            continue
        parts = step.get("parts") or []
        visible: list[tuple[int | None, str]] = [(part_index, part["text"]) for part_index, part in enumerate(parts)
                   if isinstance(part, dict) and part.get("type") in {"text", "message"}
                   and isinstance(part.get("text"), str) and _visible_message(part)]
        if not visible and not parts and isinstance(step.get("text_preview"), str):
            visible = [(None, step["text_preview"])]
            preview_only = preview_only or bool(step["text_preview"])
        for part_index, body in visible:
            encoded = body.encode("utf-8", errors="replace")
            eligible += len(encoded)
            if not enabled:
                continue
            budget = max(0, limits["max_text_bytes"] - indexed)
            retained = encoded[:budget].decode("utf-8", errors="ignore")
            retained_bytes = retained.encode("utf-8")
            omitted += len(encoded) - len(retained_bytes)
            offset = 0
            while retained_bytes:
                fragment = retained_bytes[:limits["max_chunk_bytes"]].decode("utf-8", errors="ignore")
                length = len(fragment.encode("utf-8"))
                if not length:
                    break
                facts: dict[str, Any] = dict(step.get("field_evidence", {}).get("text", {}))
                atif = step.get("_atif")
                recorded_refs = facts.get("source_refs", [])
                refs = []
                if isinstance(recorded_refs, list):
                    for item in recorded_refs[:20]:
                        if isinstance(item, dict) and all(key in SourceRef.__annotations__ and
                                (value is None or type(value) is int or isinstance(value, str) and len(value) <= 4096)
                                for key, value in item.items()):
                            refs.append(dict(item))
                ref = {"step_position": position, "workflow_index": step.get("index"), "part_index": part_index,
                       "text_offset": offset, "source_refs": refs,
                       "omitted_source_refs": max(0, len(recorded_refs) - len(refs)) if isinstance(recorded_refs, list) else 0}
                if isinstance(atif, dict):
                    ref["json_pointer"] = atif.get("step_pointer")
                    ref["trajectory_id"] = atif.get("trajectory_id")
                chunks.append({"body": fragment, "text": normalized_text(fragment), "step_position": position,
                               "part_index": part_index, "source_ref": ref,
                               "inherited": is_copied_context(dict(step))})
                retained_bytes = retained_bytes[length:]
                offset += len(fragment)
                indexed += length
    return chunks, {"enabled": enabled, "profile": _PROFILE_VERSION if enabled else "metadata-only-v1",
        "indexed_bytes": indexed, "eligible_bytes": eligible if enabled else None,
        "omitted_bytes": omitted if enabled else None,
        "text_complete": not omitted and not preview_only if enabled else False,
        "preview_only": preview_only if enabled else False, "chunks": len(chunks)}


def _fts_residue(connection: sqlite3.Connection) -> str:
    """What the full-text index may still hold of removed text.

    'none': nothing. 'stale': postings that re-indexing replaced with the same
    text, which the catalog still stores; the next purge drops them. 'purge':
    any other removed text, purged before its operation returns or raises; if
    that purge fails, the next write runs it. A catalog created before this
    record existed reads as 'stale', so its next deletion purges what older
    builds left.
    """
    row = connection.execute("SELECT value FROM meta WHERE key='fts_residue'").fetchone()
    return str(row[0]) if row else "stale"


def _set_fts_residue(connection: sqlite3.Connection, value: str) -> None:
    connection.execute("INSERT INTO meta VALUES('fts_residue',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (value,))


class SessionLibrary:
    """A local SQLite catalog; construction never discovers agent stores."""

    def __init__(self, db_path: str | os.PathLike[str], *, create: bool = False) -> None:
        self.path = _path(db_path)
        self._closed = False
        if not self.path.exists():
            if not create:
                raise LibraryError("The library does not exist; initialize it explicitly.", code="not_found")
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(descriptor)
            except OSError as exc:
                raise LibraryError("The library could not be created.", code="storage_error") from exc
            self._initialize()
        elif not self.path.is_file():
            raise LibraryError("Select a library database file.", code="invalid_database")
        try:
            with sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True) as connection:
                application = connection.execute("PRAGMA application_id").fetchone()[0]
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if application != _APPLICATION_ID or version != 1:
                    raise LibraryError("This is not a supported TrajViz session library.", code="invalid_database")
        except sqlite3.Error as exc:
            raise LibraryError("The library database could not be read.", code="invalid_database") from exc

    def _initialize(self) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.executescript("""
                PRAGMA application_id=1414941762;
                PRAGMA user_version=1;
                PRAGMA foreign_keys=ON;
                CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE roots(id TEXT PRIMARY KEY,path TEXT NOT NULL,kind TEXT NOT NULL,label TEXT NOT NULL,
                    recursive INTEGER NOT NULL,index_text INTEGER NOT NULL,include_family INTEGER NOT NULL,
                    UNIQUE(path,kind));
                CREATE TABLE entries(id TEXT PRIMARY KEY,root_id TEXT NOT NULL,source TEXT NOT NULL,
                    selector TEXT NOT NULL DEFAULT '',relative_source TEXT NOT NULL,status TEXT NOT NULL,
                    revision TEXT,receipt TEXT,metadata TEXT NOT NULL,indexing TEXT NOT NULL,
                    match_metadata TEXT NOT NULL DEFAULT '{}',indexed_at TEXT,seen INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(source,selector));
                CREATE TABLE chunks(id INTEGER PRIMARY KEY,entry_id TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
                    body TEXT NOT NULL,text TEXT NOT NULL,step_position INTEGER NOT NULL,part_index INTEGER,
                    source_ref TEXT NOT NULL,inherited INTEGER NOT NULL);
                CREATE INDEX chunks_entry ON chunks(entry_id);
                CREATE TABLE documents(id INTEGER PRIMARY KEY,entry_id TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
                    body TEXT NOT NULL,text TEXT NOT NULL,step_position INTEGER NOT NULL,part_index INTEGER,
                    source_ref TEXT NOT NULL,inherited INTEGER NOT NULL);
                CREATE INDEX documents_entry ON documents(entry_id);
                CREATE TABLE facets(entry_id TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,value TEXT NOT NULL,UNIQUE(entry_id,name,value));
                CREATE INDEX facet_values ON facets(name,value,entry_id);
                CREATE TABLE cohorts(id TEXT PRIMARY KEY,manifest TEXT NOT NULL);
            """)
            mode = "bounded_literal"
            try:
                connection.execute("CREATE VIRTUAL TABLE text_fts USING fts5(text,content='documents',content_rowid='id',tokenize='trigram case_sensitive 1')")
                mode = "fts5_trigram"
            except sqlite3.OperationalError:
                pass
            connection.executemany("INSERT INTO meta VALUES(?,?)", [
                ("id", str(uuid.uuid4())), ("generation", "0"), ("search_mode", mode), ("fts_residue", "none")])

    @contextmanager
    def _connection(self, *, write: bool = False, purge: bool = True) -> Iterator[sqlite3.Connection]:
        # A write runs any text purge that is due before it commits. With
        # ``purge=False`` the caller runs it once, through ``_deferred_purge``.
        if self._closed:
            raise LibraryError("The library has been closed.", code="closed")
        connection = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA secure_delete=ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield connection
            if write and purge and _fts_residue(connection) == "purge":
                # An FTS5 'delete' only appends markers: the removed trigrams stay
                # in older index segments until they merge. Merge them away once,
                # before commit, so secure_delete zeroes the pages that held them.
                connection.execute("INSERT INTO text_fts(text_fts) VALUES('optimize')")
                _set_fts_residue(connection, "none")
            connection.commit()
        except sqlite3.Error as exc:
            connection.rollback()
            code = "library_busy" if "locked" in str(exc).lower() else "storage_error"
            raise LibraryError("The library is busy." if code == "library_busy" else "The library operation could not complete.", code=code) from exc
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def __enter__(self) -> SessionLibrary:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release this handle; operations use independent short-lived connections."""
        self._closed = True

    def _purge_pending(self) -> None:
        """Run the text purge that earlier ``purge=False`` writes left due."""
        with self._connection(write=True):
            pass

    @contextmanager
    def _deferred_purge(self) -> Iterator[None]:
        """Run the purge that ``purge=False`` writes in the block leave due, once.

        It also runs when the block raises, so text that an earlier
        transaction already removed does not stay in the file. If that purge
        fails, the original error propagates and the next write purges.
        """
        try:
            yield
        except BaseException:
            with suppress(LibraryError, sqlite3.Error):
                self._purge_pending()
            raise
        self._purge_pending()

    @staticmethod
    def _generation(connection: sqlite3.Connection, *, advance: bool = False) -> int:
        value = int(connection.execute("SELECT value FROM meta WHERE key='generation'").fetchone()[0])
        if advance:
            value += 1
            connection.execute("UPDATE meta SET value=? WHERE key='generation'", (str(value),))
        return value

    @staticmethod
    def _root(row: sqlite3.Row) -> dict[str, Any]:
        return {**dict(row), "recursive": bool(row["recursive"]), "index_text": bool(row["index_text"]),
                "include_family": bool(row["include_family"])}

    def list_roots(self) -> list[dict[str, Any]]:
        """Return only explicitly registered roots and files."""
        with self._connection() as connection:
            return [self._root(row) for row in connection.execute("SELECT * FROM roots ORDER BY path,id")]

    def info(self) -> dict[str, Any]:
        """Catalog capabilities and counts, without message text or discovery."""
        with self._connection() as connection:
            meta = dict(connection.execute("SELECT key,value FROM meta"))
            return {"schema_version": 1, "id": meta["id"], "generation": int(meta["generation"]),
                    "capabilities": {"search_mode": meta["search_mode"], "literal_search": True,
                                     "text_opt_in": True, "source_retention": False},
                    "counts": {name: connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                               for name in ("roots", "entries", "chunks", "cohorts")}}

    def _register(self, path: Path, kind: str, *, recursive: bool, label: str | None,
                  index_text: bool, include_family: bool, purge: bool = True) -> dict[str, Any]:
        if any(type(value) is not bool for value in (recursive, index_text, include_family)):
            raise LibraryError("Source options must be booleans.")
        if label is not None and (not isinstance(label, str) or not label.strip() or len(label) > 512):
            raise LibraryError("A source label must contain 1 to 512 characters.")
        from ._sources import broad_source_scope

        if path == self.path or broad_source_scope(path):
            raise LibraryError("Select a specific session file or narrow source directory.", code="scope_unavailable")
        if not (path.is_dir() if kind == "directory" else path.is_file()):
            raise LibraryError("The selected source does not exist.", code="source_missing")
        with self._connection(write=True, purge=purge) as connection:
            existing = connection.execute("SELECT * FROM roots WHERE path=? AND kind=?", (str(path), kind)).fetchone()
            identity = existing["id"] if existing else str(uuid.uuid4())
            if kind == "directory" and not existing and connection.execute("SELECT COUNT(*) FROM roots WHERE kind='directory'").fetchone()[0] >= 16:
                raise LibraryError("At most 16 source directories may be registered.", code="size_limit")
            connection.execute("INSERT INTO roots VALUES(?,?,?,?,?,?,?) ON CONFLICT(path,kind) DO UPDATE SET label=excluded.label,recursive=excluded.recursive,index_text=excluded.index_text,include_family=excluded.include_family",
                (identity, str(path), kind, label or (existing["label"] if existing else path.name), recursive, index_text, include_family))
            self._apply_ownership(connection)
            if existing and (bool(existing["index_text"]) != index_text or bool(existing["include_family"]) != include_family or existing["label"] != label and label is not None):
                for row in connection.execute("SELECT * FROM entries WHERE root_id=?", (identity,)).fetchall():
                    if not index_text:
                        self._delete_text(connection, row["id"])
                        self._purge_message_metadata(connection, row)
                    connection.execute("UPDATE entries SET status='changed_since_index' WHERE id=?", (row["id"],))
            for row in connection.execute("SELECT * FROM entries WHERE root_id=?", (identity,)).fetchall():
                indexing = json.loads(row["indexing"])
                if indexing.get("capture_policy") == "pinned":
                    changed = indexing.get("include_family") != include_family
                    indexing.update(capture_policy="root", include_family=include_family)
                    connection.execute("UPDATE entries SET indexing=?,status=? WHERE id=?",
                        (_json(indexing), "changed_since_index" if changed else row["status"], row["id"]))
            self._generation(connection, advance=True)
            return self._root(connection.execute("SELECT * FROM roots WHERE id=?", (identity,)).fetchone())

    @staticmethod
    def _owner(source: str, roots: list[dict[str, Any]]) -> dict[str, Any] | None:
        selected = Path(source)
        matches = [root for root in roots if (selected == Path(root["path"]) if root["kind"] == "file"
                   else selected.is_relative_to(Path(root["path"])))]
        return max(matches, key=lambda root: (root["kind"] == "file", len(Path(root["path"]).parts), root["id"])) if matches else None

    def _apply_ownership(self, connection: sqlite3.Connection) -> None:
        roots = [self._root(row) for row in connection.execute("SELECT * FROM roots")]
        for row in connection.execute("SELECT * FROM entries").fetchall():
            owner = self._owner(row["source"], roots)
            if owner is None:
                continue
            indexing = json.loads(row["indexing"])
            receipt = json.loads(row["receipt"]) if row["receipt"] else None
            effective = self._effective_root(connection, owner, receipt) if receipt else owner
            if owner["id"] == row["root_id"] and (not receipt or indexing.get("text_policy") == effective.get("_text_policy")):
                continue
            # The new owner indexes text again only at the next refresh, from
            # the source as it is then, so removed text is purged now; stale
            # postings too where its policy no longer permits the text.
            self._delete_text(connection, row["id"], purge_stale=not effective.get("_effective_text", owner["index_text"]))
            self._purge_message_metadata(connection, row)
            metadata = json.loads(connection.execute("SELECT metadata FROM entries WHERE id=?", (row["id"],)).fetchone()[0])
            metadata["project"] = owner["label"]
            relative = Path(row["source"]).relative_to(Path(owner["path"])).as_posix() if owner["kind"] == "directory" else Path(row["source"]).name
            connection.execute("UPDATE entries SET root_id=?,relative_source=?,status='changed_since_index',metadata=? WHERE id=?",
                (owner["id"], relative, _json(metadata), row["id"]))
            connection.execute("DELETE FROM facets WHERE entry_id=? AND name='project'", (row["id"],))
            connection.execute("INSERT INTO facets VALUES(?,?,?)", (row["id"], "project", owner["label"]))

    def _effective_root(self, connection: sqlite3.Connection, root: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
        roots = [self._root(row) for row in connection.execute("SELECT * FROM roots")]
        policy = []
        enabled = root["index_text"]
        for member in receipt.get("consumed", []):
            owner = self._owner(member["path"], roots)
            permitted = bool(owner["index_text"]) if owner is not None else bool(root["index_text"])
            enabled = enabled and permitted
            policy.append((member["relative_path"], permitted))
        return {**root, "_text_policy": _digest(policy), "_effective_text": enabled}

    @staticmethod
    def _capture_root(root: dict[str, Any], row: sqlite3.Row) -> dict[str, Any]:
        indexing = json.loads(row["indexing"])
        return {**root, "include_family": indexing["include_family"], "_pinned_capture": True} if indexing.get("capture_policy") == "pinned" else root

    def add_root(self, path: str | os.PathLike[str], *, recursive: bool = True, label: str | None = None,
                 index_text: bool = False, include_family: bool = True) -> dict[str, Any]:
        """Register a narrow directory; no source content is read yet.

        The directory is stored as the filesystem spells it, which on Windows
        can differ from ``path`` in letter case or 8.3 short names.
        """
        return self._register(_source_path(path), "directory", recursive=recursive, label=label,
                              index_text=index_text, include_family=include_family)

    def add_files(self, paths: Sequence[str | os.PathLike[str]], *, label: str | None = None,
                  index_text: bool = False, include_family: bool = False) -> list[dict[str, Any]]:
        """Register exact files. Native family reads require explicit approval.

        Like a directory, each file is stored as the filesystem spells it.
        """
        if isinstance(paths, (str, bytes)) or len(paths) > 10_000:
            raise LibraryError("Pass a bounded list of selected source files.")
        # Text these registrations stop indexing is purged once, after the last
        # or when one fails.
        with self._deferred_purge():
            return [self._register(_source_path(path), "file", recursive=False, label=label, index_text=index_text,
                                   include_family=include_family, purge=False) for path in paths]

    @staticmethod
    def _entry(row: sqlite3.Row) -> LibraryEntry:
        metadata, indexing = json.loads(row["metadata"]), json.loads(row["indexing"])
        receipt = json.loads(row["receipt"]) if row["receipt"] else {}
        origin = receipt.get("origin_sha256")
        if not isinstance(origin, str) or len(origin) != 64 or any(char not in "0123456789abcdef" for char in origin):
            origin = None
        return cast(LibraryEntry, {"schema_version": 1, "id": row["id"], "root_id": row["root_id"],
            "relative_source": row["relative_source"], "selector": row["selector"] or None,
            "revision": row["revision"], "origin_sha256": origin,
            "source_sha256": receipt.get("selected", {}).get("sha256"), "physical_digest": receipt.get("physical_digest"),
            "status": row["status"], "format": metadata.get("format"), "title": metadata.get("title", ""),
            "models": metadata.get("models", []), "providers": metadata.get("providers", []),
            "agents": metadata.get("agents", []), "native_session_ids": metadata.get("native_session_ids", []),
            "project": metadata.get("project", ""),
            "source_time": metadata.get("source_time", {"started_at": None, "finished_at": None, "basis": "unknown"}),
            "indexed_at": row["indexed_at"], "indexing": indexing, "summary": metadata.get("summary", {}),
            "match_metadata": json.loads(row["match_metadata"]), "warnings": metadata.get("warnings", [])})

    def get(self, entry_id: str) -> LibraryEntry:
        """Return a catalog entry without reopening its source."""
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
            if row is None:
                raise LibraryError("The library entry was not found.", code="not_found")
            return self._entry(row)

    @staticmethod
    def _delete_text(connection: sqlite3.Connection, entry_id: str, *, kept: Collection[str] = (),
                     purge_stale: bool = True) -> None:
        """Remove an entry's text and purge it from the full-text index.

        The purge rewrites the whole index once per operation. It covers all
        removed text except ``kept``, the texts a re-index stores again in the
        same transaction, whose replaced postings stay 'stale'. ``purge_stale``
        also purges stale postings; a re-index turns it off, as do passes that
        repeat on every refresh without removing text.
        """
        mode = connection.execute("SELECT value FROM meta WHERE key='search_mode'").fetchone()[0]
        if mode == "fts5_trigram":
            rows = connection.execute("SELECT id,text FROM documents WHERE entry_id=?", (entry_id,)).fetchall()
            for row in rows:
                connection.execute("INSERT INTO text_fts(text_fts,rowid,text) VALUES('delete',?,?)", (row["id"], row["text"]))
            residue = _fts_residue(connection)
            if any(row["text"] not in kept for row in rows) or purge_stale and residue == "stale":
                _set_fts_residue(connection, "purge")
            elif rows and residue == "none":
                _set_fts_residue(connection, "stale")
        connection.execute("DELETE FROM chunks WHERE entry_id=?", (entry_id,))
        connection.execute("DELETE FROM documents WHERE entry_id=?", (entry_id,))

    @staticmethod
    def _purge_message_metadata(connection: sqlite3.Connection, row: sqlite3.Row) -> None:
        metadata, indexing = json.loads(row["metadata"]), json.loads(row["indexing"])
        metadata["title"] = Path(row["source"]).name
        metadata["warnings"] = ["The source adapter recorded import limitations."] if metadata.get("warnings") else []
        indexing.update(enabled=False, indexed_bytes=0, eligible_bytes=None, omitted_bytes=None, text_complete=False,
                        preview_only=False, chunks=0)
        connection.execute("UPDATE entries SET metadata=?,indexing=? WHERE id=?", (_json(metadata), _json(indexing), row["id"]))

    def _store(self, connection: sqlite3.Connection, root: dict[str, Any], source: str, relative: str,
               selector: str | None, run: Trajectory, receipt: dict[str, Any], limits: dict[str, int], generation: int) -> tuple[str, bool]:
        existing = connection.execute("SELECT * FROM entries WHERE source=? AND selector=?", (source, selector or "")).fetchone()
        current_root = connection.execute("SELECT * FROM roots WHERE id=?", (root["id"],)).fetchone()
        if current_root is None or bool(current_root["index_text"]) != root["index_text"]:
            raise LibraryError("The source policy changed during refresh; retry.", code="stale_policy")
        root = self._effective_root(connection, root, receipt)
        identity = existing["id"] if existing else str(uuid.uuid4())
        revision = _revision(receipt, root, limits)
        if existing and existing["revision"] == revision and existing["status"] == "ready":
            connection.execute("UPDATE entries SET seen=? WHERE id=?", (generation, identity))
            return identity, False
        metadata = _metadata(run, Path(source), root["label"], index_text=root["_effective_text"])
        chunks, indexing = _chunks(run, root["_effective_text"], limits)
        indexing["limits"] = {key: limits[key] for key in ("max_text_bytes", "max_chunk_bytes")}
        indexing["include_family"] = root["include_family"]
        indexing["capture_policy"] = "pinned" if root.get("_pinned_capture") else "root"
        indexing["text_policy"] = root["_text_policy"]
        indexing["policy_restriction"] = bool(root["index_text"] and not root["_effective_text"])
        grouped: dict[tuple[int, int | None], list[dict[str, Any]]] = {}
        for chunk in chunks:
            grouped.setdefault((chunk["step_position"], chunk["part_index"]), []).append(chunk)
        documents: list[tuple[dict[str, Any], str, str]] = []
        for pieces in grouped.values():
            # Normalize a complete retained part, not each storage chunk: this
            # preserves substring and NFC/casefold matches across boundaries.
            body = "".join(piece["body"] for piece in pieces)
            documents.append((pieces[0], body, normalized_text(body)))
        # Text the new documents drop (an edit, a hidden or redacted part, a
        # narrower policy or budget) is purged like a privacy deletion. Text
        # stored again keeps fast delete markers.
        self._delete_text(connection, identity, kept={text for _first, _body, text in documents}, purge_stale=False)
        connection.execute("INSERT INTO entries(id,root_id,source,selector,relative_source,status,revision,receipt,metadata,indexing,indexed_at,seen) VALUES(?,?,?,?,?,'ready',?,?,?,?,?,?) ON CONFLICT(source,selector) DO UPDATE SET root_id=excluded.root_id,relative_source=excluded.relative_source,status='ready',revision=excluded.revision,receipt=excluded.receipt,metadata=excluded.metadata,indexing=excluded.indexing,indexed_at=excluded.indexed_at,seen=excluded.seen",
            (identity, root["id"], source, selector or "", relative, revision, _json(receipt), _json(metadata), _json(indexing), _now(), generation))
        connection.execute("DELETE FROM facets WHERE entry_id=?", (identity,))
        for name, values in (("format", [run.format]), ("model", metadata["models"]),
                             ("provider", metadata["providers"]), ("agent", metadata["agents"]),
                             ("project", [root["label"]])):
            connection.executemany("INSERT INTO facets VALUES(?,?,?)", [(identity, name, value) for value in values])
        if metadata["source_time"]["started_at"]:
            connection.execute("INSERT INTO facets VALUES(?,?,?)", (identity, "started_at", metadata["source_time"]["started_at"]))
        mode = connection.execute("SELECT value FROM meta WHERE key='search_mode'").fetchone()[0]
        for chunk in chunks:
            connection.execute("INSERT INTO chunks(entry_id,body,text,step_position,part_index,source_ref,inherited) VALUES(?,?,?,?,?,?,?)",
                (identity, chunk["body"], chunk["text"], chunk["step_position"], chunk["part_index"],
                 _json(chunk["source_ref"]), chunk["inherited"]))
        for first, body, text in documents:
            cursor = connection.execute("INSERT INTO documents(entry_id,body,text,step_position,part_index,source_ref,inherited) VALUES(?,?,?,?,?,?,?)",
                (identity, body, text, first["step_position"], first["part_index"], _json(first["source_ref"]), first["inherited"]))
            if mode == "fts5_trigram":
                connection.execute("INSERT INTO text_fts(rowid,text) VALUES(?,?)", (cursor.lastrowid, text))
        return identity, True

    def _failure(self, connection: sqlite3.Connection, root: dict[str, Any], source: str, relative: str,
                 selector: str | None, code: str, generation: int) -> str:
        row = connection.execute("SELECT * FROM entries WHERE source=? AND selector=?", (source, selector or "")).fetchone()
        identity = row["id"] if row else str(uuid.uuid4())
        status = {"size_limit": "size_limited", "changed_during_read": "changed_since_index"}.get(code, code)
        if row:
            connection.execute("UPDATE entries SET status=?,seen=? WHERE id=?", (status, generation, identity))
            if status == "source_missing":
                # An entry already recorded as missing has no text left to
                # remove; only a newly missing one also purges stale postings.
                self._delete_text(connection, identity, purge_stale=row["status"] != "source_missing")
                self._purge_message_metadata(connection, row)
        else:
            connection.execute("INSERT INTO entries(id,root_id,source,selector,relative_source,status,metadata,indexing,seen) VALUES(?,?,?,?,?,?,?,?,?)",
                (identity, root["id"], source, selector or "", relative, status,
                 _json({"title": Path(source).name, "project": root["label"]}),
                 _json({"enabled": False, "profile": "metadata-only-v1", "indexed_bytes": 0,
                        "omitted_bytes": None, "text_complete": False}), generation))
        return identity

    def _exclusions(self) -> tuple[str, ...]:
        return tuple(str(self.path) + suffix for suffix in ("", "-journal", "-wal", "-shm"))

    def refresh(self, *, root_ids: Sequence[str] | None = None, verify_content: bool = True,
                limits: Mapping[str, Any] | None = None) -> IndexReport:
        """Refresh selected roots explicitly, with bounded current-byte receipts."""
        if verify_content is not True:
            raise LibraryError("Refresh verifies source content; stat-only freshness is unsupported.")
        budget = checked_limits(dict(limits) if limits is not None else None)
        roots = self.list_roots()
        all_roots = roots
        if root_ids is not None:
            selected = set(root_ids)
            if selected - {root["id"] for root in roots}:
                raise LibraryError("A selected source root was not found.", code="not_found")
            roots = [root for root in roots if root["id"] in selected]
        # Text removed for missing sources or a narrower policy is purged once,
        # when the refresh ends or stops early.
        with self._deferred_purge():
            report = self._refresh_roots(roots, all_roots, budget)
        with self._connection() as connection:
            report["generation"] = self._generation(connection)
        return report

    def _refresh_roots(self, roots: list[dict[str, Any]], all_roots: list[dict[str, Any]],
                       budget: dict[str, int]) -> IndexReport:
        from ._scan import scan_sources
        from ._sources import SourceError, list_source_sessions, load_source

        counts = dict.fromkeys(("enumerated", "ready", "unchanged", "updated", "missing", "skipped", "not_checked"), 0)
        with self._connection(write=True, purge=False) as connection:
            generation = self._generation(connection, advance=True)
        report: IndexReport = {"schema_version": 1, "generation": generation, "complete": True,
                              "counts": counts, "roots": [], "entries": [], "warnings": [], "limits": budget}
        remaining = budget["max_total_bytes"]
        owned: set[str] = set()
        for root in roots:
            scan_limits = {"scan_depth": budget["max_depth"], "candidate_files_per_refresh": budget["max_files"],
                           "visited_directories_per_refresh": budget["max_directories"],
                           "total_read_bytes_per_refresh": remaining}
            try:
                scan = scan_sources(root["path"], recursive=root["recursive"], excluded_paths=self._exclusions(), limits=scan_limits)
            except SourceError as exc:
                scan = {"candidates": [], "complete": False, "warnings": [str(exc)], "counts": {}}
            complete = bool(scan.get("complete"))
            report["complete"] = report["complete"] and complete
            report["warnings"].extend(str(note)[:2048] for note in scan.get("warnings", [])[:100])
            candidates = sorted(scan.get("candidates", []), key=lambda item: (len(Path(item["path"]).parts), item["path"]))
            for candidate in candidates:
                source = str(Path(candidate["path"]).absolute())
                owner = self._owner(source, all_roots)
                if owner is not None and owner["id"] != root["id"]:
                    continue
                if source in owned:
                    continue
                if remaining <= 0 or counts["enumerated"] >= budget["max_files"] or self.path.stat().st_size >= budget["max_db_bytes"]:
                    complete = False
                    report["complete"] = False
                    report["warnings"].append("Library refresh reached its size or candidate budget; unseen entries were not deleted.")
                    break
                counts["enumerated"] += 1
                relative = candidate.get("relative_source") or Path(source).name
                approved = [root["path"]] if root["kind"] == "directory" else ([str(Path(root["path"]).parent)] if root["include_family"] else [])
                selectors: list[str | None] = [None]
                try:
                    from ._sources import verify_source_receipt
                    with self._connection() as connection:
                        old_rows = connection.execute("SELECT * FROM entries WHERE source=? ORDER BY selector", (source,)).fetchall()
                    with self._connection() as connection:
                        row_roots = {row["id"]: self._effective_root(connection, self._capture_root(root, row), json.loads(row["receipt"])) for row in old_rows if row["receipt"]}
                    if old_rows and all(row["status"] == "ready" and row["receipt"]
                            and row["revision"] == _revision(json.loads(row["receipt"]), row_roots[row["id"]], budget) for row in old_rows):
                        all_unchanged = True
                        for row in old_rows:
                            old_receipt = json.loads(row["receipt"])
                            unchanged, read_bytes = verify_source_receipt(source, old_receipt,
                                approved_roots=approved, include_family=row_roots[row["id"]]["include_family"],
                                remaining_bytes=remaining, excluded_paths=self._exclusions())
                            remaining -= read_bytes
                            if not unchanged:
                                all_unchanged = False
                                break
                        if all_unchanged:
                            with self._connection(write=True, purge=False) as connection:
                                for row in old_rows:
                                    connection.execute("UPDATE entries SET seen=? WHERE id=?", (generation, row["id"]))
                                    old_receipt = json.loads(row["receipt"])
                                    owned.update(member["path"] for member in old_receipt["consumed"] if member["path"] != source and
                                                 (self._owner(member["path"], all_roots) or root)["id"] == root["id"])
                                    counts["ready"] += 1
                                    counts["unchanged"] += 1
                                    report["entries"].append({"entry_id": row["id"], "status": "ready", "changed": False})
                            continue
                    listed = list_source_sessions(source, approved_roots=approved, remaining_bytes=remaining,
                                                  excluded_paths=self._exclusions(), candidate_kind=candidate["kind"])
                    remaining -= listed.read_bytes
                    if listed.sidecar:
                        # Fold prior failed entries into the family on refresh.
                        owned.add(source)
                        continue
                    if listed:
                        selectors = [item["id"] for item in listed]
                    elif candidate.get("kind") == "otlp_directory":
                        raise SourceError("parse_failed")
                except SourceError as exc:
                    remaining -= exc.read_bytes
                    with self._connection(write=True, purge=False) as connection:
                        rows = connection.execute("SELECT * FROM entries WHERE source=?", (source,)).fetchall()
                        for item in rows or [None]:
                            identity = self._failure(connection, root, source, relative, item["selector"] or None if item else None, exc.code, generation)
                            counts["skipped"] += 1
                            report["entries"].append({"entry_id": identity, "status": exc.code})
                    complete = False
                    report["complete"] = False
                    continue
                for selector in selectors:
                    try:
                        matching_row = next((row for row in old_rows if (row["selector"] or None) == selector), None)
                        capture_root = self._capture_root(root, matching_row) if matching_row is not None else root
                        run, receipt = load_source(source, approved_roots=approved,
                            include_family=capture_root["include_family"], selector=selector, remaining_bytes=remaining,
                            excluded_paths=self._exclusions())
                        remaining -= int(receipt.get("read_bytes", 0))
                        with self._connection(write=True, purge=False) as connection:
                            identity, changed = self._store(connection, capture_root, source, relative, selector, run, receipt, budget, generation)
                            self._generation(connection, advance=True)
                        counts["ready"] += 1
                        counts["updated" if changed else "unchanged"] += 1
                        report["entries"].append({"entry_id": identity, "status": "ready", "changed": changed})
                        for member in receipt.get("consumed", []):
                            if member.get("path") != source and (self._owner(member["path"], all_roots) or root)["id"] == root["id"]:
                                owned.add(member["path"])
                    except SourceError as exc:
                        remaining -= exc.read_bytes
                        with self._connection(write=True, purge=False) as connection:
                            identity = self._failure(connection, root, source, relative, selector, exc.code, generation)
                        counts["skipped"] += 1
                        report["entries"].append({"entry_id": identity, "status": exc.code})
                        complete = False
                        report["complete"] = False
            unavailable = scan.get("unavailable_paths", [])
            with self._connection(write=True, purge=False) as connection:
                for row in connection.execute("SELECT * FROM entries WHERE root_id=? AND seen!=?", (root["id"], generation)).fetchall():
                    if row["source"] in owned:
                        # The owning session indexes this member's text instead,
                        # as it is now and within its own budget, so text left
                        # from the member's own entry is purged.
                        self._delete_text(connection, row["id"], purge_stale=False)
                        connection.execute("UPDATE entries SET status='family_member',seen=? WHERE id=?", (generation, row["id"]))
                    elif any(row["source"] == item["path"] or
                             item.get("directory", item.get("is_directory", False)) and Path(row["source"]).is_relative_to(Path(item["path"]))
                             for item in unavailable):
                        self._failure(connection, root, row["source"], row["relative_source"], row["selector"] or None, "scope_unavailable", generation)
                        counts["skipped"] += 1
                    elif complete:
                        self._failure(connection, root, row["source"], row["relative_source"], row["selector"] or None, "source_missing", generation)
                        counts["missing"] += 1
                    else:
                        connection.execute("UPDATE entries SET status='not_checked' WHERE id=?", (row["id"],))
                        counts["not_checked"] += 1
                self._generation(connection, advance=True)
            report["roots"].append({"root_id": root["id"], "complete": complete, "counts": scan.get("counts", {})})
        return report

    def open(self, entry_id: str, *, expected_revision: str | None = None) -> Trajectory:
        """Revalidate an exact indexed source revision before opening it."""
        from ._sources import SourceError, load_source

        with self._connection() as connection:
            row = connection.execute("SELECT * FROM entries WHERE id=?", (entry_id,)).fetchone()
            if row is None:
                raise LibraryError("The library entry was not found.", code="not_found")
            root_row = connection.execute("SELECT * FROM roots WHERE id=?", (row["root_id"],)).fetchone()
            if root_row is None or row["status"] != "ready":
                raise LibraryError("The source is unavailable or needs a refresh.", code="source_unavailable")
            if expected_revision is not None and expected_revision != row["revision"]:
                raise LibraryError("The selected library revision has changed.", code="stale_revision")
            root = self._root(root_row)
            receipt = json.loads(row["receipt"])
            indexing = json.loads(row["indexing"])
            root["include_family"] = indexing.get("include_family", root["include_family"])
            root = self._effective_root(connection, root, receipt)
            options = checked_limits(indexing.get("limits"))
            if row["revision"] != _revision(receipt, root, options):
                raise LibraryError("The index mapping or profile changed; refresh before opening it.", code="stale_revision")
        approved = [root["path"]] if root["kind"] == "directory" else ([str(Path(root["path"]).parent)] if root["include_family"] else [])
        try:
            run, current = load_source(row["source"], approved_roots=approved,
                include_family=root["include_family"], selector=row["selector"] or None, excluded_paths=self._exclusions())
        except SourceError as exc:
            with self._connection(write=True) as connection:
                self._failure(connection, root, row["source"], row["relative_source"], row["selector"] or None, exc.code,
                              self._generation(connection, advance=True))
            raise LibraryError(str(exc), code=exc.code) from exc
        if current["physical_digest"] != receipt["physical_digest"] or current.get("adapter") != receipt.get("adapter"):
            with self._connection(write=True) as connection:
                connection.execute("UPDATE entries SET status='changed_since_index' WHERE id=?", (entry_id,))
                self._generation(connection, advance=True)
            raise LibraryError("The source changed since indexing; refresh before opening it.", code="stale_revision")
        return cast(Trajectory, run)

    def search(self, query: str = "", *, filters: Mapping[str, Any] | None = None, limit: int = 50,
               cursor: str | None = None, include_stale: bool = False) -> SearchPage:
        """Search indexed text and facets, with generation-bound pagination.

        Only ready entries match unless ``include_stale`` is true or the
        filters name ``status`` (or ``state``) values, which select exactly
        those source states.
        """
        from ._search import search
        return search(self, query, filters=filters, limit=limit, cursor=cursor, include_stale=include_stale)

    def set_match_metadata(self, entry_id: str, **metadata: str | None) -> LibraryEntry:
        """Record supplied trial/task matching fields; None clears one field."""
        if metadata.keys() - MATCH_FIELDS or any(value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 512) for value in metadata.values()):
            raise LibraryError("Match metadata must use supported fields and bounded text values.")
        with self._connection(write=True) as connection:
            row = connection.execute("SELECT match_metadata FROM entries WHERE id=?", (entry_id,)).fetchone()
            if row is None:
                raise LibraryError("The library entry was not found.", code="not_found")
            current = json.loads(row[0])
            for key, value in metadata.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
            connection.execute("UPDATE entries SET match_metadata=? WHERE id=?", (_json(current), entry_id))
            self._generation(connection, advance=True)
        return self.get(entry_id)

    def forget(self, entry_ids: Sequence[str] | None = None, *, root_id: str | None = None) -> dict[str, int]:
        """Remove indexed entries/text only, preserving original source files.

        Removed text, and any older text that re-indexing replaced, is also
        merged out of the full-text index, so none of it remains in the
        catalog file.
        """
        if entry_ids is None and root_id is None:
            raise LibraryError("Choose entries or a registered root to forget.")
        with self._connection(write=True) as connection:
            ids = list(entry_ids) if entry_ids is not None else [row[0] for row in connection.execute("SELECT id FROM entries WHERE root_id=?", (root_id,))]
            if entry_ids is not None and root_id is not None:
                for identity in ids:
                    owner = connection.execute("SELECT root_id FROM entries WHERE id=?", (identity,)).fetchone()
                    if owner is None or owner[0] != root_id:
                        raise LibraryError("A selected entry is outside the registered root.", code="scope_unavailable")
            removed = self._forget_entries(connection, ids)
            self._generation(connection, advance=True)
            return {"removed": removed}

    def _forget_entries(self, connection: sqlite3.Connection, ids: Sequence[str]) -> int:
        removed = 0
        for identity in ids:
            self._delete_text(connection, identity)
            removed += connection.execute("DELETE FROM entries WHERE id=?", (identity,)).rowcount
        return removed

    def _retention_catalog(self) -> tuple[str, int, int]:
        try:
            path = _path(self.path)
            entry = path.stat(follow_symlinks=False)
        except OSError as exc:
            raise LibraryError("The catalog path is unavailable.", code="scope_unavailable") from exc
        if not stat.S_ISREG(entry.st_mode):
            raise LibraryError("The catalog path is unavailable.", code="scope_unavailable")
        return os.path.normcase(str(path)), entry.st_dev, entry.st_ino

    def prune_index(
        self, before: str, *, root_id: str | None = None, expected_plan: str | None = None,
    ) -> dict[str, str | int | None]:
        """Preview or apply retention for entries indexed before a zoned cutoff.

        The preview returns an exact plan token. Supply it for the same
        catalog, cutoff and scope to remove those entries and text atomically.
        The source files, registered roots and saved cohort definitions are
        preserved. A subsequent refresh may index the same sources again.
        """
        cutoff = _timestamp(before) if isinstance(before, str) else None
        if cutoff is None:
            raise LibraryError("Specify an ISO 8601 cutoff with a time zone.")
        if root_id is not None and (not isinstance(root_id, str) or not root_id):
            raise LibraryError("Select a registered root by its ID.")
        if expected_plan is not None and (
            not isinstance(expected_plan, str) or len(expected_plan) != 64
            or any(char not in "0123456789abcdef" for char in expected_plan)
        ):
            raise LibraryError("Supply the plan token printed by the retention preview.")
        catalog = self._retention_catalog()
        with self._connection(write=expected_plan is not None) as connection:
            if root_id is not None and connection.execute("SELECT 1 FROM roots WHERE id=?", (root_id,)).fetchone() is None:
                raise LibraryError("The selected root was not found.", code="not_found")
            # indexed_at is written by _now as a sortable UTC ISO timestamp.
            # A refresh can change a failed entry between generation updates.
            selected = [tuple(row) for row in connection.execute(
                "SELECT id,root_id,revision,indexed_at,status FROM entries "
                "WHERE indexed_at < ? AND (? IS NULL OR root_id = ?) ORDER BY id",
                (cutoff, root_id, root_id),
            )]
            generation = self._generation(connection)
            library_id = connection.execute("SELECT value FROM meta WHERE key='id'").fetchone()[0]
            plan = _digest(["index-retention-v2", catalog, library_id, generation, cutoff, root_id, selected])
            if catalog != self._retention_catalog() or (expected_plan is not None and plan != expected_plan):
                raise LibraryError("The retention plan changed. Preview the selection again.", code="stale_retention_plan")
            removed = 0
            if expected_plan is not None:
                removed = self._forget_entries(connection, [row[0] for row in selected])
                if removed:
                    self._generation(connection, advance=True)
            return {"schema_version": 1, "basis": "indexed_at", "before": cutoff,
                    "root_id": root_id, "matched": len(selected), "removed": removed, "plan": plan}

    def remove_root(self, root_id: str, *, forget: bool = True) -> dict[str, int]:
        """Unregister a scope; optionally retain only unavailable entry metadata."""
        if type(forget) is not bool:
            raise LibraryError("forget must be a boolean.")
        removed = self.forget(root_id=root_id)["removed"] if forget else 0
        with self._connection(write=True) as connection:
            for row in connection.execute("SELECT id FROM entries WHERE root_id=?", (root_id,)).fetchall():
                self._delete_text(connection, row[0])
                full_row = connection.execute("SELECT * FROM entries WHERE id=?", (row[0],)).fetchone()
                self._purge_message_metadata(connection, full_row)
            connection.execute("UPDATE entries SET status='scope_unavailable' WHERE root_id=?", (root_id,))
            connection.execute("DELETE FROM roots WHERE id=?", (root_id,))
            self._apply_ownership(connection)
            self._generation(connection, advance=True)
        return {"removed": removed}

    def clear(self) -> dict[str, int]:
        """Forget all indexed content and saved cohorts; never delete sources."""
        with self._connection(write=True) as connection:
            if connection.execute("SELECT value FROM meta WHERE key='search_mode'").fetchone()[0] == "fts5_trigram":
                # Drop every index segment, with any postings that re-indexing
                # replaced; secure_delete zeroes the pages that held them.
                connection.execute("INSERT INTO text_fts(text_fts) VALUES('delete-all')")
                _set_fts_residue(connection, "none")
            connection.execute("DELETE FROM chunks")
            connection.execute("DELETE FROM documents")
            removed = connection.execute("DELETE FROM entries").rowcount
            connection.execute("DELETE FROM roots")
            connection.execute("DELETE FROM cohorts")
            self._generation(connection, advance=True)
        return {"removed": removed}

    def save_cohort(self, name: str, *, entry_revisions: Any = None, query: str | None = None,
                    filters: Mapping[str, Any] | None = None, match_fields: Sequence[str] | None = None) -> CohortManifest:
        """Save reviewed entry revisions or a complete bounded search population."""
        from ._cohorts import save_cohort
        return save_cohort(self, name, entry_revisions=entry_revisions, query=query,
                           filters=filters, match_fields=match_fields)

    def get_cohort(self, cohort_id: str) -> CohortManifest:
        """Read a saved pinned manifest without reopening its source files."""
        from ._cohorts import get_cohort
        return get_cohort(self, cohort_id)

    def list_cohorts(self) -> list[dict[str, Any]]:
        """List saved manifests without source reads or implicit validation."""
        with self._connection() as connection:
            return [json.loads(row[0]) for row in connection.execute("SELECT manifest FROM cohorts ORDER BY id")]

    def export_cohort(self, cohort_id: str, destination: str | os.PathLike[str]) -> Path:
        """Export an inert portable manifest without copying source recordings."""
        from ._cohorts import export_cohort
        return export_cohort(self, cohort_id, destination)

    def validate_cohort(self, cohort_id: str, *, verify_sources: bool = False) -> dict[str, Any]:
        """Check pins against the catalog, optionally verifying current source bytes."""
        from ._cohorts import validate_cohort
        return validate_cohort(self, cohort_id, verify_sources=verify_sources)

    def compare_trials(self, cohort_id: str, *, baseline: str, candidate: str,
                       offset: int = 0, limit: int = 10) -> dict[str, Any]:
        """Compare one window of pinned pairs using the declared trial metadata."""
        from ._matched_trials import compare_trials
        return compare_trials(self, cohort_id, baseline=baseline, candidate=candidate, offset=offset, limit=limit)

    def inspect_trial_evidence(self, cohort_id: str, *, baseline: str, candidate: str, pair_index: int,
                               kind: str, offset: int = 0, limit: int = 10) -> dict[str, Any]:
        """Read one page of edit or test receipts from one exact pinned pair."""
        from ._trial_evidence import inspect_trial_evidence
        return inspect_trial_evidence(self, cohort_id, baseline=baseline, candidate=candidate,
                                      pair_index=pair_index, kind=kind, offset=offset, limit=limit)

    def measure_trial_group(self, cohort_id: str, *, baseline: str, candidate: str,
                            resample_tasks: bool = False) -> dict[str, Any]:
        """Measure pinned pairs, with optional empirical task-cluster intervals."""
        from ._matched_trials import measure_trial_group
        return measure_trial_group(self, cohort_id, baseline=baseline, candidate=candidate, resample_tasks=resample_tasks)

    def inspect_trial_strategy(self, cohort_id: str, *, baseline: str, candidate: str, pair_index: int,
                               offset: int = 0, limit: int = 10) -> dict[str, Any]:
        """Compare evidence and one ordered action page for an exact pinned pair."""
        from ._trial_strategy import inspect_trial_strategy
        return inspect_trial_strategy(self, cohort_id, baseline=baseline, candidate=candidate,
                                      pair_index=pair_index, offset=offset, limit=limit)

    def import_cohort(self, manifest_or_path: Any, *, roots: Sequence[str | os.PathLike[str]] | Mapping[str, str | os.PathLike[str]]) -> CohortManifest:
        """Import pinned sources only inside explicitly supplied directories.

        ``roots`` may map a manifest's origin ``root_id`` (or root label) to
        its destination directory. This resolves identical filenames/copies
        explicitly; their identity is never chosen from directory order.
        """
        from ._cohorts import import_cohort
        return import_cohort(self, manifest_or_path, roots=roots)

    def relocate(self, entry_id: str, new_source: str | os.PathLike[str], *, expected_revision: str | None = None) -> LibraryEntry:
        """Move a stable entry to a registered locator after verifying its content."""
        from ._cohorts import relocate
        return relocate(self, entry_id, new_source, expected_revision=expected_revision)
