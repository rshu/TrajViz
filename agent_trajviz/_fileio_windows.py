"""Windows handle confinement for explicitly selected local library files.

No source content is read here. Every path component is opened without reparse
processing, checked through the held handle, and kept pinned until validation
finishes. Only then is a file handle transferred to Python's bounded reader.

API basis: Microsoft's CreateFileW, GetFinalPathNameByHandleW,
GetFileInformationByHandle, GetFileType and _open_osfhandle documentation.
Ordinary local drive paths are supported; device namespaces, network shares,
alternate streams, aliases and reparse points fail closed.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib
import ntpath
import os
from pathlib import Path
from typing import Any, Never

_GENERIC_READ = 0x80000000
_READ_ATTRIBUTES = 0x80
_SHARE_READ = 0x1
_OPEN_EXISTING = 3
_BACKUP_SEMANTICS = 0x02000000
_OPEN_REPARSE_POINT = 0x00200000
_SEQUENTIAL_SCAN = 0x08000000
_DIRECTORY = 0x10
_REPARSE_POINT = 0x400
_DISK = 1
_INVALID_HANDLE = ctypes.c_void_p(-1).value
_MAX_PATH_CHARS = 32_768


class _FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


class _HandleInformation(ctypes.Structure):
    _fields_ = [("attributes", ctypes.c_uint32), ("created", _FileTime),
                ("accessed", _FileTime), ("written", _FileTime),
                ("volume", ctypes.c_uint32), ("size_high", ctypes.c_uint32),
                ("size_low", ctypes.c_uint32), ("links", ctypes.c_uint32),
                ("index_high", ctypes.c_uint32), ("index_low", ctypes.c_uint32)]


@dataclass(frozen=True)
class _FileInfo:
    attributes: int
    volume: int
    index: int
    size: int
    created: int
    written: int


def _fail(code: str) -> Never:
    # _fileio dispatches here lazily; importing the error at call time avoids
    # a platform-dependent import cycle and keeps this module core-only.
    from ._fileio import SourceReadError

    raise SourceReadError(code)


def _canonical(value: str) -> str:
    """Remove only the API's long-path prefix; do not resolve filesystem links."""
    if value.startswith("\\\\?\\"):
        value = value[4:]
    drive, tail = ntpath.splitdrive(value)
    if len(drive) != 2 or drive[1] != ":" or not drive[0].isascii() or not drive[0].isalpha():
        _fail("scope_unavailable")
    if not tail.startswith("\\"):
        _fail("scope_unavailable")
    return drive.upper() + (tail.rstrip("\\") or "\\")


def _prefixes(path: str | Path) -> list[str]:
    raw = os.fspath(path).replace("/", "\\")
    if not raw or "\x00" in raw or raw.startswith(("\\\\", "\\??\\")):
        _fail("scope_unavailable")
    drive, tail = ntpath.splitdrive(raw)
    if len(drive) != 2 or drive[1] != ":" or not drive[0].isascii() or not drive[0].isalpha() or not tail.startswith("\\"):
        _fail("scope_unavailable")
    parts = [part for part in tail.split("\\") if part]
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10)), "COM¹", "COM²", "COM³", "LPT¹", "LPT²", "LPT³"}
    if len(raw) > _MAX_PATH_CHARS or any(
        part in {".", ".."} or part.endswith((".", " ")) or any(ord(c) < 32 or c in '<>:"|?*' for c in part)
        or part.split(".", 1)[0].upper() in reserved for part in parts
    ):
        _fail("scope_unavailable")
    prefixes = [drive.upper() + "\\"]
    for part in parts:
        prefixes.append(ntpath.join(prefixes[-1], part))
    return prefixes


class _Kernel:
    def __init__(self) -> None:
        native_ctypes: Any = ctypes
        self.dll = native_ctypes.WinDLL("kernel32", use_last_error=True)
        handle, word = ctypes.c_void_p, ctypes.c_uint32
        self.dll.CreateFileW.argtypes = [ctypes.c_wchar_p, word, word, handle, word, word, handle]
        self.dll.CreateFileW.restype = handle
        self.dll.GetFileType.argtypes = [handle]
        self.dll.GetFileType.restype = word
        self.dll.GetFileInformationByHandle.argtypes = [handle, ctypes.POINTER(_HandleInformation)]
        self.dll.GetFileInformationByHandle.restype = ctypes.c_int
        self.dll.GetFinalPathNameByHandleW.argtypes = [handle, ctypes.c_wchar_p, word, word]
        self.dll.GetFinalPathNameByHandleW.restype = word
        self.dll.CloseHandle.argtypes = [handle]
        self.dll.CloseHandle.restype = ctypes.c_int

    def open(self, path: str, *, directory: bool) -> int:
        flags = _OPEN_REPARSE_POINT | (_BACKUP_SEMANTICS if directory else _SEQUENTIAL_SCAN)
        access = _READ_ATTRIBUTES if directory else _GENERIC_READ
        # Deny DELETE and WRITE while validating each component. In particular
        # a directory must not be turned into a reparse point after inspection.
        sharing = _SHARE_READ
        result = self.dll.CreateFileW("\\\\?\\" + path, access, sharing, None, _OPEN_EXISTING, flags, None)
        if result is None or result == _INVALID_HANDLE:
            native_ctypes: Any = ctypes
            error = native_ctypes.get_last_error()
            _fail("source_missing" if error in {2, 3} else "source_unreadable")
        return int(result)

    def close(self, handle: int) -> None:
        self.dll.CloseHandle(handle)

    def info(self, handle: int) -> _FileInfo:
        if self.dll.GetFileType(handle) != _DISK:
            _fail("scope_unavailable")
        value = _HandleInformation()
        if not self.dll.GetFileInformationByHandle(handle, ctypes.byref(value)):
            _fail("source_unreadable")
        return _FileInfo(value.attributes, value.volume, (value.index_high << 32) | value.index_low,
                         (value.size_high << 32) | value.size_low,
                         (value.created.high << 32) | value.created.low,
                         (value.written.high << 32) | value.written.low)

    def final_path(self, handle: int) -> str:
        needed = self.dll.GetFinalPathNameByHandleW(handle, None, 0, 0)
        if not 0 < needed <= _MAX_PATH_CHARS:
            _fail("scope_unavailable")
        buffer = ctypes.create_unicode_buffer(needed)
        written = self.dll.GetFinalPathNameByHandleW(handle, buffer, needed, 0)
        if not 0 < written < needed:
            _fail("changed_during_read")
        return _canonical(buffer.value)


def _kernel() -> _Kernel:
    if os.name != "nt":
        _fail("scope_unavailable")
    return _Kernel()


def _close_chain(kernel: _Kernel, chain: list[tuple[int, str, _FileInfo]]) -> None:
    for handle, _path, _info in reversed(chain):
        kernel.close(handle)


def _open_chain(path: str | Path, *, directory: bool) -> tuple[_Kernel, list[tuple[int, str, _FileInfo]]]:
    prefixes = _prefixes(path)
    kernel = _kernel()
    chain: list[tuple[int, str, _FileInfo]] = []
    try:
        for position, prefix in enumerate(prefixes):
            is_directory = directory or position < len(prefixes) - 1
            handle = kernel.open(prefix, directory=is_directory)
            try:
                info = kernel.info(handle)
                if (info.attributes & _REPARSE_POINT or bool(info.attributes & _DIRECTORY) != is_directory
                        or kernel.final_path(handle) != prefix):
                    _fail("scope_unavailable")
            except BaseException:
                kernel.close(handle)
                raise
            chain.append((handle, prefix, info))
        return kernel, chain
    except BaseException:
        _close_chain(kernel, chain)
        raise


def _verify_chain(kernel: _Kernel, chain: list[tuple[int, str, _FileInfo]], *, directory_contents: bool = False) -> None:
    for position, (handle, path, before) in enumerate(chain):
        after = kernel.info(handle)
        identity_before = (before.attributes, before.volume, before.index, before.created)
        identity_after = (after.attributes, after.volume, after.index, after.created)
        check_contents = not before.attributes & _DIRECTORY or directory_contents and position == len(chain) - 1
        if (identity_before != identity_after or check_contents and after != before
                or kernel.final_path(handle) != path):
            _fail("changed_during_read")


def _to_descriptor(handle: int) -> int:
    msvcrt: Any = importlib.import_module("msvcrt")

    return int(msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_NOINHERIT", 0)))


def _configure_descriptor(descriptor: int) -> None:
    msvcrt: Any = importlib.import_module("msvcrt")

    msvcrt.setmode(descriptor, getattr(os, "O_BINARY", 0))
    os.set_inheritable(descriptor, False)


def source_descriptor(path: Path, *, directory: bool = False) -> int:
    """Return a validated read-only descriptor; caller owns its lifetime.

    The caller must first check lexical containment in its explicit source
    scope. Exact final-handle path equality prevents junction/alias redirection.
    """
    kernel, chain = _open_chain(path, directory=directory)
    try:
        _verify_chain(kernel, chain)
        handle, _path, _info = chain[-1]
        descriptor = _to_descriptor(handle)
        chain.pop()  # The CRT descriptor now owns this handle.
        try:
            _configure_descriptor(descriptor)
        except BaseException:
            os.close(descriptor)
            raise
        return descriptor
    except OSError as exc:
        from ._fileio import SourceReadError

        raise SourceReadError("source_unreadable") from exc
    finally:
        _close_chain(kernel, chain)


def directory_entries(path: Path, *, max_entries: int) -> list[tuple[str, os.stat_result]]:
    """Bounded metadata-only listing while every directory ancestor is pinned."""
    if type(max_entries) is not int or max_entries < 1:
        _fail("size_limit")
    kernel, chain = _open_chain(path, directory=True)
    try:
        result: list[tuple[str, os.stat_result]] = []
        with os.scandir(path) as entries:
            for entry in entries:
                if len(result) >= max_entries:
                    _fail("size_limit")
                result.append((entry.name, entry.stat(follow_symlinks=False)))
        _verify_chain(kernel, chain, directory_contents=True)
        return result
    except OSError as exc:
        from ._fileio import SourceReadError

        raise SourceReadError("source_unreadable") from exc
    finally:
        _close_chain(kernel, chain)
