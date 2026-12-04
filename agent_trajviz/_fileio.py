"""Shared output-safety helpers for the collect and labeling command-line tools.

One "output must not overwrite a source file" guard and one atomic JSON write,
shared by the collection tools (``collect.opencode``, ``collect.codearts``) and
the labeler. Each caller passes its own exception type and message wording.
"""

from __future__ import annotations

import json
import os
import tempfile
import contextvars
import hashlib
import io
import re
import stat
from pathlib import Path, PurePath
from typing import Any
from collections.abc import Iterable, Mapping

_PRIVATE_SOURCE_DIRECTORIES = frozenset({".git", ".hg", ".svn", ".aws", ".ssh", ".gnupg", ".config", ".venv", "venv", "node_modules", "__pycache__"})
_PRIVATE_SOURCE_STEMS = frozenset({"credential", "credentials", "secret", "secrets", "auth", "authentication",
                                  "settings", "config", "configuration", "api-key", "api-keys", "api_key",
                                  "api_keys", "apikey", "apikeys", "token", "tokens", "key", "keys"})
_PRIVATE_SOURCE_VARIANTS = frozenset({"local", "backup", "bak", "old", "new", "prod", "production", "dev",
                                     "development", "test", "staging", "private", "profiles", "storage", "store"})


def private_source_path(path: PurePath, *, directory: bool = False) -> bool:
    """Block actual private names without treating task keywords as secrets."""
    if any(part.lower() in _PRIVATE_SOURCE_DIRECTORIES or part.lower().startswith(".env") for part in path.parts):
        return True
    if directory:
        return False
    name = path.name.lower()
    if name.startswith(".") or name in {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"}:
        return True
    suffix = path.suffix.lower()
    if suffix in {".key", ".pem", ".p12", ".pfx", ".keystore"}:
        return True
    stem = name[:-len(suffix)] if suffix in {".json", ".jsonl", ".zip"} else name
    for private_stem in _PRIVATE_SOURCE_STEMS:
        if stem == private_stem:
            return True
        tail = stem[len(private_stem):] if stem.startswith(private_stem) else ""
        if tail.startswith((".", "_", "-")) and all(part in _PRIVATE_SOURCE_VARIANTS for part in re.split(r"[._-]", tail[1:])):
            return True
    return False


class SourceReadError(ValueError):
    """Safe, fixed-message failure at an explicitly selected source boundary."""

    _MESSAGES = {
        "scope_unavailable": "The selected source is outside the approved read scope or cannot be opened safely.",
        "changed_during_read": "The selected source changed during import; refresh it again.",
        "size_limit": "The selected source exceeds the bounded import budget.",
        "parse_failed": "The selected file is not a supported trajectory.",
        "source_missing": "The selected source is missing.",
        "source_unreadable": "The selected source could not be read.",
    }

    def __init__(self, code: str) -> None:
        self.code = code if code in self._MESSAGES else "source_unreadable"
        self.read_bytes = 0
        super().__init__(self._MESSAGES[self.code])


def lexical_path(path: str | Path) -> Path:
    """Absolute lexical path; source metadata never resolves or approves paths."""
    return Path(os.path.abspath(os.fspath(path)))


def final_source_path(path: str | Path) -> Path:
    """An existing local source as the filesystem spells it; elsewhere its lexical path.

    Windows also opens a path typed in another letter case or with 8.3 short
    names, which lexical comparisons and name rules would take for another
    source. There the kernel's spelling (long names, on-disk case) is returned
    after the component checks of a read. Raises SourceReadError, with
    ``source_missing`` for a path that does not exist.
    """
    target = lexical_path(path)
    if os.name != "nt":
        return target
    from ._fileio_windows import final_path

    return Path(final_path(target, directory=target.is_dir()))


def _source_descriptor(path: Path, *, directory: bool = False) -> int:
    """Pin every ancestor without following links before opening a leaf.

    Unsupported platforms fail closed instead of silently weakening the library
    boundary. Ordinary public trajectory imports do not use this private path.
    """
    if os.name == "nt":
        from ._fileio_windows import source_descriptor

        return source_descriptor(path, directory=directory)
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise SourceReadError("scope_unavailable")
    path = lexical_path(path)
    descriptors: list[int] = []
    try:
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        current = os.open(path.anchor, flags)
        descriptors.append(current)
        for part in path.parts[1:-1]:
            current = os.open(part, flags, dir_fd=current)
            descriptors.append(current)
        leaf_flags = flags if directory else (os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        descriptor = os.open(path.name or ".", leaf_flags, dir_fd=current)
        mode = os.fstat(descriptor).st_mode
        if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
            os.close(descriptor)
            raise SourceReadError("scope_unavailable")
        return descriptor
    except FileNotFoundError as exc:
        raise SourceReadError("source_missing") from exc
    except OSError as exc:
        raise SourceReadError("scope_unavailable") from exc
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def _stat_identity(value: os.stat_result) -> dict[str, int]:
    return {"device": value.st_dev, "inode": value.st_ino, "size": value.st_size,
            "mtime_ns": value.st_mtime_ns, "ctime_ns": value.st_ctime_ns}


class _SourceBuffer(io.BytesIO):
    def __init__(self, data: bytes, scope: SourceReadScope, path: Path) -> None:
        self._scope = scope
        self._path = path
        self._descriptor: int | None = None
        super().__init__(data)

    def fileno(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self._descriptor is None:
            try:
                descriptor = _source_descriptor(self._path)
            except SourceReadError:
                self._scope.fail("changed_during_read")
            if _stat_identity(os.fstat(descriptor)) != self._scope.files[self._path]["stat_identity"]:
                os.close(descriptor)
                self._scope.fail("changed_during_read")
            self._descriptor = descriptor
            self._scope.active_descriptors.add(descriptor)
        return self._descriptor

    def close(self) -> None:
        if self._descriptor is not None and self._descriptor in self._scope.active_descriptors:
            self._scope.active_descriptors.remove(self._descriptor)
            os.close(self._descriptor)
        self._descriptor = None
        super().close()

    def peek(self, size: int = 0) -> bytes:
        position = self.tell()
        data = self.read(size)
        self.seek(position)
        return data


_READ_SCOPE: contextvars.ContextVar[SourceReadScope | None] = contextvars.ContextVar("trajviz_read_scope", default=None)
MAX_RECEIPT_FILES = 1024
MAX_RECEIPT_DIRECTORIES = 4096


class SourceReadScope:
    """Private bounded, immutable physical snapshots for a library import.

    ``verify_cached=False`` checks a file against the disk only while it is
    first read. Later opens serve exactly those verified bytes, for a caller
    that publishes their own digest rather than a receipt of the current file.
    """

    def __init__(self, selected: str | Path, *, approved_roots: Iterable[str | Path] = (),
                 include_family: bool = False, remaining_bytes: int | None = None,
                 excluded_paths: Iterable[str | Path] = (), source_limit: int = 256 * 1024 * 1024,
                 verify_cached: bool = True, log_load_errors: bool = True) -> None:
        self.selected = lexical_path(selected)
        self.include_family = include_family
        self.verify_cached = verify_cached
        self.roots = tuple(lexical_path(path) for path in approved_roots)
        self.excluded = {lexical_path(path) for path in excluded_paths}
        self.source_limit = source_limit
        self.log_load_errors = log_load_errors
        self.remaining = 512 * 1024 * 1024 if remaining_bytes is None else remaining_bytes
        if type(self.remaining) is not int or self.remaining < 0:
            raise SourceReadError("size_limit")
        self.read_bytes = 0
        self.files: dict[Path, dict[str, Any]] = {}
        self.active_descriptors: set[int] = set()
        self.family_directories: set[Path] = set()
        self.directories: dict[Path, dict[str, int] | None] = {}
        self.failure: SourceReadError | None = None
        self._token: contextvars.Token[SourceReadScope | None] | None = None
        self.is_directory = self.selected.is_dir()
        if not self.roots:
            self.roots = (self.selected,) if self.is_directory else ()

    def fail(self, code: str) -> None:
        self.failure = self.failure or SourceReadError(code)
        raise self.failure

    def allowed(self, path: str | Path, *, directory: bool = False) -> bool:
        target = lexical_path(path)
        if private_source_path(target, directory=directory):
            return False
        if target in self.excluded:
            return False
        if target == self.selected:
            return True
        return any(target == root or target.is_relative_to(root) for root in self.roots)

    def family_directory(self, path: str | Path) -> bool:
        target = lexical_path(path)
        if not self.include_family or not self.allowed(target, directory=True):
            return False
        if target not in self.family_directories and len(self.family_directories) >= MAX_RECEIPT_DIRECTORIES:
            self.fail("size_limit")
        self.family_directories.add(target)
        # Missing directories are still dependencies: the next import discovers
        # newly created children. Existing directories must be pinned safely.
        try:
            descriptor = _source_descriptor(target, directory=True)
        except SourceReadError as exc:
            if exc.code == "source_missing":
                if target in self.directories and self.directories[target] is not None:
                    self.fail("changed_during_read")
                self.directories[target] = None
                return False
            self.fail(exc.code)
        else:
            identity = _stat_identity(os.fstat(descriptor))
            os.close(descriptor)
            if target in self.directories and self.directories[target] != identity:
                self.fail("changed_during_read")
            self.directories[target] = identity
        return True

    def _verify(self, path: Path, entry: Mapping[str, Any]) -> None:
        if "descriptor" in entry and _stat_identity(os.fstat(entry["descriptor"])) != entry["stat_identity"]:
            self.fail("changed_during_read")
        try:
            descriptor = _source_descriptor(path)
        except SourceReadError:
            self.fail("changed_during_read")
        try:
            if _stat_identity(os.fstat(descriptor)) != entry["stat_identity"]:
                self.fail("changed_during_read")
        finally:
            os.close(descriptor)

    def open(self, path: str | Path, *, max_bytes: int | None = None) -> _SourceBuffer:
        target = lexical_path(path)
        if not self.allowed(target):
            self.fail("scope_unavailable")
        limit = min(self.source_limit, max_bytes if max_bytes is not None else self.source_limit)
        if target not in self.files:
            if len(self.files) >= MAX_RECEIPT_FILES:
                self.fail("size_limit")
            try:
                descriptor = _source_descriptor(target)
            except SourceReadError as exc:
                self.fail(exc.code)
            try:
                before = _stat_identity(os.fstat(descriptor))
                for excluded in self.excluded:
                    try:
                        info = excluded.lstat()
                    except OSError:
                        continue
                    if (info.st_dev, info.st_ino) == (before["device"], before["inode"]):
                        self.fail("scope_unavailable")
                if before["size"] > limit or before["size"] > self.remaining:
                    self.fail("size_limit")
                chunks: list[bytes] = []
                size = 0
                while True:
                    chunk = os.read(descriptor, min(64 * 1024, limit + 1 - size, self.remaining + 1))
                    if not chunk:
                        break
                    size += len(chunk)
                    self.read_bytes += len(chunk)
                    self.remaining -= len(chunk)
                    if size > limit or self.remaining < 0:
                        self.fail("size_limit")
                    chunks.append(chunk)
                data = b"".join(chunks)
                if len(data) != before["size"]:
                    self.fail("changed_during_read")
                entry = {"descriptor": descriptor, "data": data, "sha256": hashlib.sha256(data).hexdigest(),
                         "byte_size": len(data), "stat_identity": before}
                self._verify(target, entry)
                del entry["descriptor"]
                self.files[target] = entry
            finally:
                os.close(descriptor)
        entry = self.files[target]
        if entry["byte_size"] > limit:
            self.fail("size_limit")
        if self.verify_cached:
            self._verify(target, entry)
        return _SourceBuffer(entry["data"], self, target)

    def __enter__(self) -> SourceReadScope:
        self._token = _READ_SCOPE.set(self)
        return self

    def verify(self) -> None:
        if self.failure is not None:
            raise self.failure
        if self.verify_cached:
            for path, entry in self.files.items():
                self._verify(path, entry)
        for path, identity in self.directories.items():
            try:
                descriptor = _source_descriptor(path, directory=True)
            except SourceReadError as error:
                if identity is None and error.code == "source_missing":
                    continue
                self.fail("changed_during_read")
            try:
                if identity != _stat_identity(os.fstat(descriptor)):
                    self.fail("changed_during_read")
            finally:
                os.close(descriptor)

    def __exit__(self, *exc: Any) -> None:
        try:
            if exc[0] is None:
                self.verify()
        finally:
            if self._token is not None:
                _READ_SCOPE.reset(self._token)
            for descriptor in self.active_descriptors:
                os.close(descriptor)
            self.active_descriptors.clear()


def source_read_scope() -> SourceReadScope | None:
    return _READ_SCOPE.get()


def open_source(path: str | Path, *, max_bytes: int | None = None) -> Any:
    """Use a scoped physical snapshot when active; retain normal public IO otherwise."""
    scope = source_read_scope()
    return scope.open(path, max_bytes=max_bytes) if scope is not None else open(path, "rb")


def allow_family_directory(path: str | Path) -> bool:
    scope = source_read_scope()
    return scope is None or scope.family_directory(path)


def source_directory_entries(path: str | Path, *, max_entries: int) -> list[tuple[str, os.stat_result]]:
    """Bounded nofollow directory metadata, with no file-content reads."""
    target = lexical_path(path)
    scope = source_read_scope()
    if scope is not None and not scope.allowed(target, directory=True):
        scope.fail("scope_unavailable")
    if os.name == "nt":
        from ._fileio_windows import directory_entries
        try:
            return directory_entries(target, max_entries=max_entries)
        except SourceReadError as error:
            if scope is not None:
                scope.fail(error.code)
            raise
    try:
        descriptor = _source_descriptor(target, directory=True)
    except SourceReadError as error:
        if scope is not None:
            scope.fail(error.code)
        raise
    result = []
    try:
        before = _stat_identity(os.fstat(descriptor))
        with os.scandir(descriptor) as iterator:
            for entry in iterator:
                if len(result) >= max_entries:
                    raise SourceReadError("size_limit")
                result.append((entry.name, entry.stat(follow_symlinks=False)))
        if before != _stat_identity(os.fstat(descriptor)):
            raise SourceReadError("changed_during_read")
    except SourceReadError as error:
        if scope is not None:
            scope.fail(error.code)
        raise
    finally:
        os.close(descriptor)
    return result


def walk_source_tree(path: str | Path, *, max_depth: int, max_directories: int,
                     max_entries: int = 1024) -> Iterable[tuple[str, list[str], list[str]]]:
    """Use pinned bounded metadata walks only inside the private read scope."""
    scope = source_read_scope()
    if scope is None:
        yield from os.walk(path, followlinks=False)
        return
    pending = [(lexical_path(path), 0)]
    visited = 0
    while pending:
        directory, depth = pending.pop(0)
        if not scope.family_directory(directory):
            continue
        visited += 1
        if visited > max_directories:
            scope.fail("size_limit")
        try:
            entries = source_directory_entries(directory, max_entries=max_entries)
        except SourceReadError as error:
            scope.fail(error.code)
        directories, files = [], []
        for name, info in sorted(entries):
            # Windows junctions are reparse points even when is_symlink=False.
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                continue
            if stat.S_ISDIR(info.st_mode):
                directories.append(name)
            elif stat.S_ISREG(info.st_mode):
                files.append(name)
        yield str(directory), directories, files
        if depth < max_depth:
            if visited + len(pending) + len(directories) > max_directories:
                scope.fail("size_limit")
            pending.extend((directory / name, depth + 1) for name in directories)
        elif directories:
            scope.fail("size_limit")


def input_sources(source: str | Path | None, raw: Mapping[str, Any]) -> list[str]:
    """Primary source and exact local files recorded by the loader as consumed."""
    paths = [str(source)] if source else []
    inputs = raw.get("_input_files")
    if isinstance(inputs, (list, tuple)):
        paths.extend(path for path in inputs if isinstance(path, str) and path)
    return list(dict.fromkeys(paths))


def ensure_output_does_not_overwrite(
    output_path: str | Path,
    source_paths: Iterable[str | Path],
    *,
    exc: type[Exception] = ValueError,
    message: str = "Output path would overwrite input source: {source}",
    allow_stdout_dash: bool = False,
) -> None:
    """Raise ``exc`` when ``output_path`` resolves to any of ``source_paths``.

    ``message`` may contain a ``{source}`` placeholder, filled with the
    offending resolved source path.  When ``allow_stdout_dash`` is true, an
    output path of ``"-"`` (stdout) is always allowed.
    """
    if allow_stdout_dash and str(output_path) == "-":
        return
    destination = Path(output_path).expanduser().resolve()
    for source_path in source_paths:
        source = Path(source_path).expanduser().resolve()
        same_file = destination == source
        if not same_file and destination.exists() and source.exists():
            try:
                same_file = os.path.samefile(destination, source)
            except OSError:
                # The resolved-path comparison above still protects the common
                # case when a locked source cannot be inspected further.
                same_file = False
        if same_file:
            raise exc(message.format(source=source))


def json_text(data: Any, *, indent: int | None = 2, **kwargs: Any) -> str:
    """JSON text that a strict UTF-8 writer can always encode.

    Non-ASCII text stays readable. A lone UTF-16 surrogate (what JavaScript
    tools write for a string cut through an emoji) cannot be encoded as UTF-8,
    so data holding one is written with ASCII escapes, which read back exactly.
    """
    text = json.dumps(data, indent=indent, ensure_ascii=False, **kwargs)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(data, indent=indent, ensure_ascii=True, **kwargs)
    return text


def write_json_atomic(output_path: str | Path, data: Any) -> None:
    """Replace ``output_path`` only after its complete JSON is durable.

    Dumps to a NamedTemporaryFile in the destination directory, fsyncs, then
    atomically renames over the target; the temporary file is removed on
    failure so an interrupted write can never leave a truncated output.
    """
    path = Path(output_path).expanduser().resolve()
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            try:
                json.dump(data, handle, indent=2, ensure_ascii=False)
            except UnicodeEncodeError:
                # A lone UTF-16 surrogate cannot be encoded as UTF-8; start
                # over with ASCII escapes, which read back exactly.
                handle.seek(0)
                handle.truncate()
                json.dump(data, handle, indent=2, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except OSError:
                pass


def write_text_atomic(output_path: str | Path, text: str) -> None:
    """Replace a text export only after its complete UTF-8 content is durable."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except OSError:
                pass
