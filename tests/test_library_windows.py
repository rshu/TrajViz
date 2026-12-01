"""Windows handle contracts, with real NTFS integration on Windows CI.

The portable fake-handle tests verify that no descriptor can reach the content
reader until all components have passed validation. Real tests never use agent
stores or credentials; a junction points only at a generated temporary folder.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import PureWindowsPath
import stat
import subprocess

import pytest

from agent_trajviz import _fileio_windows as windows
from agent_trajviz._fileio import SourceReadError, SourceReadScope


class _FakeKernel:
    def __init__(self, *, reparse=None, redirect=None, changed=None, changed_identity=None, wrong_type=None):
        self.reparse, self.redirect, self.changed, self.wrong_type = reparse, redirect, changed, wrong_type
        self.changed_identity = changed_identity
        self.opened, self.closed, self.info_calls = [], [], {}

    def open(self, path, *, directory):
        self.opened.append((path, directory))
        return len(self.opened)

    def info(self, handle):
        self.info_calls[handle] = self.info_calls.get(handle, 0) + 1
        directory = self.opened[handle - 1][1]
        attributes = windows._DIRECTORY if directory else 0
        if handle == self.reparse:
            attributes |= windows._REPARSE_POINT
        if handle == self.wrong_type:
            attributes ^= windows._DIRECTORY
        size = int(handle == self.changed and self.info_calls[handle] > 1)
        identity = handle + int(handle == self.changed_identity and self.info_calls[handle] > 1)
        return windows._FileInfo(attributes, 1, identity, size, 1, 1)

    def final_path(self, handle):
        return r"C:\outside\aliased.json" if handle == self.redirect else self.opened[handle - 1][0]

    def close(self, handle):
        self.closed.append(handle)


def test_windows_structures_match_fixed_win32_widths():
    assert ctypes.sizeof(windows._FileTime) == 8
    assert ctypes.sizeof(windows._HandleInformation) == 52


@pytest.mark.parametrize("path", [r"C:\selected\one.json", r"c:\selected\one.json"])
def test_windows_prefixes_are_lexical_and_drive_normalized(path):
    assert windows._prefixes(path) == ["C:\\", r"C:\selected", r"C:\selected\one.json"]
    assert windows._canonical("\\\\?\\" + path) == r"C:\selected\one.json"


@pytest.mark.parametrize("path", [r"relative.json", r"C:relative.json", r"\selected\file.json",
    r"\\server\share\file.json", r"\\?\C:\selected\file.json", r"\\.\NUL",
    r"C:\selected\one.json:stream", r"C:\selected\NUL.json", r"C:\selected\COM1",
    r"C:\selected\LPT¹.json", r"C:\selected\..\outside.json", r"C:\selected\trailing.\x.json",
    "C:\\selected\\file.json\x00", "C:\\selected\\trailing \\x.json"])
def test_windows_unsafe_paths_are_rejected_without_opening_handles(path, monkeypatch):
    monkeypatch.setattr(windows, "_kernel", lambda: pytest.fail("unsafe path opened a handle"))
    with pytest.raises(SourceReadError, match="approved read scope"):
        windows.source_descriptor(PureWindowsPath(path) if "\x00" not in path else path)


def test_every_handle_validated_before_ownership_transfer(monkeypatch):
    kernel = _FakeKernel()
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    transferred = []
    monkeypatch.setattr(windows, "_to_descriptor", lambda handle: transferred.append(handle) or 123)
    monkeypatch.setattr(windows, "_configure_descriptor", lambda _fd: None)
    assert windows.source_descriptor(PureWindowsPath(r"C:\selected\one.json")) == 123
    assert transferred == [3]
    assert kernel.closed == [2, 1]
    assert kernel.info_calls == {1: 2, 2: 2, 3: 2}


@pytest.mark.parametrize("configuration,code", [
    ({"reparse": 1}, "scope_unavailable"), ({"reparse": 2}, "scope_unavailable"),
    ({"reparse": 3}, "scope_unavailable"), ({"redirect": 2}, "scope_unavailable"),
    ({"redirect": 3}, "scope_unavailable"), ({"wrong_type": 3}, "scope_unavailable"),
    ({"changed_identity": 2}, "changed_during_read"), ({"changed": 3}, "changed_during_read"),
])
def test_reparse_alias_type_or_mutation_never_reaches_content_reader(monkeypatch, configuration, code):
    kernel = _FakeKernel(**configuration)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _h: pytest.fail("invalid handle transferred"))
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(PureWindowsPath(r"C:\selected\one.json"))
    assert caught.value.code == code
    assert sorted(kernel.closed) == list(range(1, len(kernel.opened) + 1))


def test_descriptor_configuration_failure_does_not_double_close_handle(monkeypatch):
    kernel = _FakeKernel()
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _handle: 123)
    def broken(_descriptor):
        raise OSError("opaque internal error")
    monkeypatch.setattr(windows, "_configure_descriptor", broken)
    closed = []
    monkeypatch.setattr(windows.os, "close", closed.append)
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(PureWindowsPath(r"C:\selected\one.json"))
    assert caught.value.code == "source_unreadable"
    assert closed == [123] and kernel.closed == [2, 1]


def test_unrelated_ancestor_directory_content_change_is_not_source_mutation(monkeypatch):
    kernel = _FakeKernel(changed=2)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _handle: 123)
    monkeypatch.setattr(windows, "_configure_descriptor", lambda _descriptor: None)
    assert windows.source_descriptor(PureWindowsPath(r"C:\selected\one.json")) == 123
    assert kernel.closed == [2, 1]


def test_createfile_flags_never_enable_creation_following_write_or_delete_sharing():
    calls = []
    class DLL:
        def CreateFileW(self, *args):
            calls.append(args)
            return 19
    kernel = windows._Kernel.__new__(windows._Kernel)
    kernel.dll = DLL()
    for directory in (True, False):
        assert kernel.open(r"C:\selected", directory=directory) == 19
        path, access, sharing, security, creation, flags, template = calls[-1]
        assert path == r"\\?\C:\selected"
        assert creation == windows._OPEN_EXISTING and sharing == windows._SHARE_READ
        assert security is None and template is None
        assert flags & windows._OPEN_REPARSE_POINT
        assert bool(flags & windows._BACKUP_SEMANTICS) is directory
        assert access == (windows._READ_ATTRIBUTES if directory else windows._GENERIC_READ)


def test_directory_enumeration_budget_and_post_scan_identity(tmp_path, monkeypatch):
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")
    kernel = _FakeKernel()
    handle = kernel.open("C:\\", directory=True)
    info = kernel.info(handle)
    chain = [(handle, "C:\\", info)]
    monkeypatch.setattr(windows, "_open_chain", lambda *_a, **_k: (kernel, chain))
    with pytest.raises(SourceReadError) as caught:
        windows.directory_entries(tmp_path, max_entries=1)
    assert caught.value.code == "size_limit" and kernel.closed == [1]
    kernel.closed.clear()
    kernel.changed = 1
    with pytest.raises(SourceReadError) as caught:
        windows.directory_entries(tmp_path, max_entries=2)
    assert caught.value.code == "changed_during_read" and kernel.closed == [1]


WIN_ONLY = pytest.mark.skipif(os.name != "nt", reason="actual Windows handle and junction integration")


@WIN_ONLY
def test_real_windows_binary_source_and_directory_descriptor(tmp_path):
    source = tmp_path / "recording.json"
    content = b'line1\r\nline2\x1a\r\n'
    source.write_bytes(content)
    descriptor = windows.source_descriptor(source.resolve())
    try:
        assert os.read(descriptor, 100) == content
        assert not os.get_inheritable(descriptor)
        assert os.fstat(descriptor).st_size == len(content)
    finally:
        os.close(descriptor)
    descriptor = windows.source_descriptor(tmp_path.resolve(), directory=True)
    try:
        assert stat.S_ISDIR(os.fstat(descriptor).st_mode)
    finally:
        os.close(descriptor)
    assert windows.directory_entries(tmp_path.resolve(), max_entries=2)[0][0] == source.name
    with pytest.raises(SourceReadError) as caught, SourceReadScope(source.resolve(), source_limit=1) as scope:
        scope.open(source.resolve())
    assert caught.value.code == "size_limit" and scope.read_bytes == 0


@WIN_ONLY
def test_real_windows_junction_and_ancestor_rejected_before_read(tmp_path, monkeypatch):
    selected, outside = tmp_path / "selected", tmp_path / "outside"
    selected.mkdir()
    outside.mkdir()
    (outside / "private.json").write_text('{"inert":"generated outside source"}')
    junction = selected / "junction"
    result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(outside)],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    monkeypatch.setattr(os, "read", lambda *_a: pytest.fail("outside source read"))
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(junction / "private.json")
    assert caught.value.code == "scope_unavailable"
    with pytest.raises(SourceReadError):
        windows.directory_entries(junction, max_entries=10)
    with pytest.raises(SourceReadError):
        windows.directory_entries(junction / "child", max_entries=10)
