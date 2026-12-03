"""Windows handle contracts, with real NTFS integration on Windows CI.

The portable fake-handle tests verify that no descriptor can reach the content
reader until all components have passed validation. Real tests never use agent
stores or credentials; a junction points only at a generated temporary folder.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path, PureWindowsPath
import stat
import subprocess
from typing import Any

import pytest

from agent_trajviz import _fileio_windows as windows
from agent_trajviz._fileio import SourceReadError, SourceReadScope


class _FakeKernel:
    def __init__(self, *, reparse=None, redirect=None, changed=None, changed_identity=None, wrong_type=None):
        self.reparse, self.redirect, self.changed, self.wrong_type = reparse, redirect, changed, wrong_type
        self.changed_identity = changed_identity
        self.opened, self.closed, self.info_calls, self.attributes_only = [], [], {}, []
        self.short_calls = []

    def open(self, path, *, directory, attributes_only=False):
        self.opened.append((path, directory))
        self.attributes_only.append(attributes_only)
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

    def short_name(self, path):
        # GetShortPathNameW spells a whole path; a name without an 8.3 alias keeps its long form.
        self.short_calls.append(path)
        return path

    def close(self, handle):
        self.closed.append(handle)


class _SpellingKernel(_FakeKernel):
    """Report on-disk names, as GetFinalPathNameByHandleW does: long names in on-disk case.

    ``disk`` maps an opened spelling (matched case-insensitively, like NTFS) to
    the kernel's final path; ``short_names`` maps a final path to the short path
    GetShortPathNameW gives for it, or to None where that call fails.
    """

    def __init__(self, disk, *, short_names=None, **options):
        super().__init__(**options)
        self.disk = {key.lower(): value for key, value in disk.items()}
        self.short_names = short_names or {}

    def final_path(self, handle):
        if handle == self.redirect:
            return super().final_path(handle)
        opened = self.opened[handle - 1][0]
        return self.disk.get(opened.lower(), opened)

    def short_name(self, path):
        super().short_name(path)
        return self.short_names.get(path, path)


def _accept_transfer(monkeypatch, kernel):
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    transferred = []
    monkeypatch.setattr(windows, "_to_descriptor", lambda handle: transferred.append(handle) or 123)
    monkeypatch.setattr(windows, "_configure_descriptor", lambda _fd: None)
    return transferred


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


def test_other_letter_case_is_validated_by_kernel_identity(monkeypatch):
    # A root typed in lower case still names the same on-disk entries.
    kernel = _SpellingKernel({r"C:\selected": r"C:\Selected", r"C:\selected\one.json": r"C:\Selected\One.JSON"})
    transferred = _accept_transfer(monkeypatch, kernel)
    assert windows.source_descriptor(PureWindowsPath(r"c:\selected\one.json")) == 123
    assert transferred == [3] and kernel.closed == [2, 1]
    assert kernel.short_calls == []


@pytest.mark.parametrize("alias", ["LONGNA~1", "longna~1"])
def test_8dot3_alias_is_validated_by_kernel_identity(monkeypatch, alias):
    # %TEMP% often holds a profile directory in 8.3 form, such as C:\Users\LONGNA~1.
    # GetShortPathNameW spells the whole path; its last component is the alias.
    kernel = _SpellingKernel({"C:\\" + alias: r"C:\Long Name", "C:\\" + alias + r"\one.json": r"C:\Long Name\one.json"},
                             short_names={r"C:\Long Name": r"C:\LONGNA~1"})
    transferred = _accept_transfer(monkeypatch, kernel)
    assert windows.source_descriptor(PureWindowsPath("C:\\" + alias + r"\one.json")) == 123
    assert transferred == [3] and kernel.closed == [2, 1]
    assert kernel.short_calls == [r"C:\Long Name"]


@pytest.mark.parametrize("short_path", [None, r"C:\Long Name"])
def test_8dot3_spelling_without_that_alias_never_matches(monkeypatch, short_path):
    # GetShortPathNameW failed (None), or the entry has no 8.3 name: the typed
    # alias does not name the opened entry, whatever the API reports.
    kernel = _SpellingKernel({r"C:\LONGNA~1": r"C:\Long Name", r"C:\LONGNA~1\one.json": r"C:\Long Name\one.json"},
                             short_names={r"C:\Long Name": short_path})
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _h: pytest.fail("unmatched alias transferred"))
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(PureWindowsPath(r"C:\LONGNA~1\one.json"))
    assert caught.value.code == "scope_unavailable"
    assert kernel.short_calls == [r"C:\Long Name"] and kernel.closed == [2, 1]


@pytest.mark.parametrize("lexical,disk,short_names", [
    # The same name in another directory is not a child of the validated parent.
    (r"C:\selected\one.json", {r"C:\selected\one.json": r"C:\elsewhere\one.json"}, {}),
    # Another entry of the validated parent, such as a different hard-link name.
    (r"C:\selected\one.json", {r"C:\selected\one.json": r"C:\selected\two.json"}, {}),
    # An 8.3 spelling must be the alias of the entry that was actually opened.
    (r"C:\selected\ONE~1.JSO", {r"C:\selected\ONE~1.JSO": r"C:\selected\two.json"},
     {r"C:\selected\two.json": r"C:\selected\TWO~1.JSO"}),
    # A drive letter must name its own root, never a SUBST or mapped alias, even
    # though every later component is then a child of the validated alias root.
    (r"X:\selected\one.json", {"X:\\": r"C:\backing", r"X:\selected": r"C:\backing\selected",
                               r"X:\selected\one.json": r"C:\backing\selected\one.json"}, {}),
])
def test_spelling_naming_another_entry_never_reaches_content_reader(monkeypatch, lexical, disk, short_names):
    kernel = _SpellingKernel(disk, short_names=short_names)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _h: pytest.fail("invalid handle transferred"))
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(PureWindowsPath(lexical))
    assert caught.value.code == "scope_unavailable"
    assert sorted(kernel.closed) == list(range(1, len(kernel.opened) + 1))
    # Nor does such a spelling get a kernel spelling to be registered under.
    kernel = _SpellingKernel(disk, short_names=short_names)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    with pytest.raises(SourceReadError) as caught:
        windows.final_path(PureWindowsPath(lexical), directory=False)
    assert caught.value.code == "scope_unavailable"
    assert sorted(kernel.closed) == list(range(1, len(kernel.opened) + 1))


@pytest.mark.parametrize("lexical,disk,short_names,directory,expected", [
    (r"c:\selected", {r"C:\selected": r"C:\Selected"}, {}, True, r"C:\Selected"),
    # %TEMP% in 8.3 form, as a selected directory and as a selected file below it.
    (r"C:\LONGNA~1\runs", {r"C:\LONGNA~1": r"C:\Long Name", r"C:\LONGNA~1\runs": r"C:\Long Name\Runs"},
     {r"C:\Long Name": r"C:\LONGNA~1"}, True, r"C:\Long Name\Runs"),
    (r"C:\longna~1\one.json", {r"C:\LONGNA~1": r"C:\Long Name", r"C:\LONGNA~1\one.json": r"C:\Long Name\One.json"},
     {r"C:\Long Name": r"C:\LONGNA~1"}, False, r"C:\Long Name\One.json"),
])
def test_final_path_is_the_kernel_spelling_of_every_component(monkeypatch, lexical, disk, short_names, directory,
                                                              expected):
    kernel = _SpellingKernel(disk, short_names=short_names)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _h: pytest.fail("a handle was kept"))
    assert windows.final_path(PureWindowsPath(lexical), directory=directory) == expected
    # Only attributes are requested, so a program still writing the file is not refused.
    assert kernel.attributes_only == [True] * len(kernel.opened)
    assert kernel.closed == list(range(len(kernel.opened), 0, -1))


@pytest.mark.parametrize("configuration", [{"reparse": 2}, {"reparse": 3}, {"redirect": 3}, {"wrong_type": 3}])
def test_final_path_refuses_a_reparse_point_alias_or_wrong_type(monkeypatch, configuration):
    kernel = _FakeKernel(**configuration)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    with pytest.raises(SourceReadError) as caught:
        windows.final_path(PureWindowsPath(r"C:\selected\one.json"), directory=False)
    assert caught.value.code == "scope_unavailable"
    assert sorted(kernel.closed) == list(range(1, len(kernel.opened) + 1))


def test_verification_compares_the_kernel_paths_recorded_at_open(monkeypatch):
    kernel = _SpellingKernel({r"C:\selected": r"C:\Selected", r"C:\selected\one.json": r"C:\Selected\One.json"})
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    opened, chain = windows._open_chain(PureWindowsPath(r"c:\selected\one.json"), directory=False)
    try:
        assert [path for _handle, path, _info in chain] == ["C:\\", r"C:\Selected", r"C:\Selected\One.json"]
        windows._verify_chain(opened, chain)
        # Any later kernel spelling of a pinned component is a change, even in letter case only.
        kernel.disk[r"c:\selected"] = r"C:\SELECTED"
        with pytest.raises(SourceReadError) as caught:
            windows._verify_chain(opened, chain)
        assert caught.value.code == "changed_during_read"
    finally:
        windows._close_chain(opened, chain)
    assert kernel.closed == [3, 2, 1]


@pytest.mark.parametrize("lexical,disk,short_names,directory", [
    (r"C:\proj\GIT~1\one.json", {r"C:\proj\GIT~1": r"C:\proj\.git", r"C:\proj\GIT~1\one.json": r"C:\proj\.git\one.json"},
     {r"C:\proj\.git": r"C:\proj\GIT~1"}, False),
    (r"C:\proj\CREDEN~1.JSO", {r"C:\proj\CREDEN~1.JSO": r"C:\proj\credentials.json"},
     {r"C:\proj\credentials.json": r"C:\proj\CREDEN~1.JSO"}, False),
    (r"C:\Users\me\SSH~1", {r"C:\Users\me\SSH~1": r"C:\Users\me\.ssh"}, {r"C:\Users\me\.ssh": r"C:\Users\me\SSH~1"},
     True),
])
def test_8dot3_alias_cannot_hide_a_private_name(monkeypatch, lexical, disk, short_names, directory):
    # Callers check private names lexically; an alias must not hide the long name from them.
    kernel = _SpellingKernel(disk, short_names=short_names)
    monkeypatch.setattr(windows, "_kernel", lambda: kernel)
    monkeypatch.setattr(windows, "_to_descriptor", lambda _h: pytest.fail("private source transferred"))
    monkeypatch.setattr(windows.os, "scandir", lambda _p: pytest.fail("private directory listed"))
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(PureWindowsPath(lexical), directory=directory)
    assert caught.value.code == "scope_unavailable"
    assert sorted(kernel.closed) == list(range(1, len(kernel.opened) + 1))
    if directory:
        with pytest.raises(SourceReadError) as caught:
            windows.directory_entries(PureWindowsPath(lexical), max_entries=10)
        assert caught.value.code == "scope_unavailable"


def test_createfile_flags_never_enable_creation_following_write_or_delete_sharing():
    calls = []
    class DLL:
        def CreateFileW(self, *args):
            calls.append(args)
            return 19
    kernel = windows._Kernel.__new__(windows._Kernel)
    kernel.dll = DLL()
    for directory, attributes_only in ((True, False), (False, False), (False, True)):
        assert kernel.open(r"C:\selected", directory=directory, attributes_only=attributes_only) == 19
        path, access, sharing, security, creation, flags, template = calls[-1]
        assert path == r"\\?\C:\selected"
        assert creation == windows._OPEN_EXISTING and sharing == windows._SHARE_READ
        assert security is None and template is None
        assert flags & windows._OPEN_REPARSE_POINT
        # A file opened for its attributes alone is opened like a directory: no data access.
        metadata = directory or attributes_only
        assert bool(flags & windows._BACKUP_SEMANTICS) is metadata
        assert access == (windows._READ_ATTRIBUTES if metadata else windows._GENERIC_READ)


def test_short_name_reads_the_short_path_through_the_long_path_api():
    calls = []
    short = "\\\\?\\C:\\LONGNA~1\\ONE~1.JSO"
    class DLL:
        def __init__(self, *, needed=None, written=None):
            # GetShortPathNameW returns the size a buffer needs, then the length it wrote.
            self.needed = len(short) + 1 if needed is None else needed
            self.written = len(short) if written is None else written

        def GetShortPathNameW(self, path, buffer, size):
            calls.append((path, size))
            if buffer is None:
                return self.needed
            buffer.value = short[:size - 1]
            return self.written
    kernel = windows._Kernel.__new__(windows._Kernel)
    kernel.dll = DLL()
    assert kernel.short_name(r"C:\Long Name\one.json") == r"C:\LONGNA~1\ONE~1.JSO"
    assert calls == [(r"\\?\C:\Long Name\one.json", 0), (r"\\?\C:\Long Name\one.json", len(short) + 1)]
    # A failed call, an oversized result or one that no longer fits the buffer
    # gives no alias, which never matches a typed name.
    for dll in (DLL(needed=0), DLL(needed=windows._MAX_PATH_CHARS + 1), DLL(written=0), DLL(written=len(short) + 1),
                DLL(written=len(short) + 9)):
        kernel.dll = dll
        assert kernel.short_name(r"C:\Long Name\one.json") is None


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


def _short_path(path):
    """The Win32 8.3 spelling of an existing path; unchanged where no component has an alias.

    A failed call also leaves the path unchanged, so a test skips rather than
    fails, and never passes without an alias.
    """
    native_ctypes: Any = ctypes
    function = native_ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
    function.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    size = function(str(path), None, 0)
    if size == 0:
        return str(path)
    buffer = ctypes.create_unicode_buffer(size)
    return buffer.value if 0 < function(str(path), buffer, size) < size else str(path)


def _spelled(path, spelling):
    """``path`` typed as given, in lower case, or in 8.3 form; Windows opens all three."""
    if spelling == "exact":
        return str(path)
    if os.name != "nt":
        pytest.skip("Only Windows resolves another spelling of a path to the one on disk.")
    spelled = str(path).lower() if spelling == "letter_case" else _short_path(path)
    if spelled == str(path):
        # A volume can have 8.3 name creation turned off; then no alias exists
        # to type, and the test must skip rather than pass without one.
        pytest.skip("The temporary path is already in lower case." if spelling == "letter_case" else
                    "8.3 names are disabled on this volume")
    return spelled


_SYNTHETIC_ATIF = {
    "schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "windows-spelling",
    "agent": {"name": "synthetic-agent", "version": "1", "model_name": "recorded-model"},
    "steps": [{"step_id": 1, "source": "user", "message": "Synthetic question"},
              {"step_id": 2, "source": "agent", "message": "Synthetic answer"}],
}


def _claude_family(directory):
    """A synthetic Claude Code session with one sub-agent log in the modern layout."""
    def record(role, content, second, agent=""):
        message = {"role": role, "content": content}
        if role == "assistant":
            message.update(id=f"msg-{agent}-{second}", model="recorded-model", stop_reason="end_turn",
                           usage={"input_tokens": 3, "output_tokens": 2})
        return {"type": role, "sessionId": "session-1", "uuid": f"uuid-{agent}-{role}-{second}", "parentUuid": None,
                "timestamp": f"2026-01-01T00:00:{second:02d}Z", "cwd": "/workspace", "message": message,
                **({"agentId": agent, "isSidechain": True} if agent else {})}
    logs = {
        directory / "session-1.jsonl": [
            record("user", "Synthetic question", 0),
            record("assistant", [{"type": "tool_use", "id": "spawn-a", "name": "Agent",
                                  "input": {"prompt": "Synthetic task", "subagent_type": "Explore"}}], 1),
            {**record("user", [{"type": "tool_result", "tool_use_id": "spawn-a", "content": "Synthetic finding"}], 4),
             "toolUseResult": {"agentId": "a", "description": "Synthetic task"}},
            record("assistant", [{"type": "text", "text": "Synthetic answer"}], 5),
        ],
        directory / "session-1" / "subagents" / "agent-a.jsonl": [
            record("user", "Synthetic task", 2, "a"),
            record("assistant", [{"type": "text", "text": "Synthetic finding"}], 3, "a"),
        ],
    }
    for path, events in logs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")


@WIN_ONLY
@pytest.mark.parametrize("spelling", ["letter_case", "short_name"])
def test_real_windows_root_in_other_case_or_8dot3_form_scans_and_opens(tmp_path, spelling):
    from agent_trajviz.library import SessionLibrary

    selected = tmp_path.resolve() / "Selected Sessions"
    selected.mkdir()
    source = selected / "native.json"
    content = json.dumps(_SYNTHETIC_ATIF).encode("utf-8")
    source.write_bytes(content)
    root = _spelled(selected, spelling)
    descriptor = windows.source_descriptor(Path(root) / source.name)
    try:
        assert os.read(descriptor, len(content) + 1) == content
    finally:
        os.close(descriptor)
    assert [name for name, _info in windows.directory_entries(Path(root), max_entries=10)] == [source.name]
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_root(root, index_text=True)
        library.add_files([Path(root) / source.name], index_text=True)
        # Each source keeps one spelling, the one the kernel reports.
        assert sorted(registered["path"] for registered in library.list_roots()) == [str(selected), str(source)]
        report = library.refresh()
        assert report["complete"] and report["counts"]["ready"] == 1, report
        [item] = library.search("Synthetic answer")["items"]
        assert len(library.open(item["entry_id"], expected_revision=item["revision"]).steps) == 2


@pytest.mark.parametrize("spelling", ["exact", "letter_case", "short_name"])
def test_claude_family_under_any_root_spelling_is_indexed_once(tmp_path, spelling):
    from agent_trajviz.library import SessionLibrary

    selected = tmp_path.resolve() / "Selected Sessions"
    _claude_family(selected)
    root = _spelled(selected, spelling)
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_root(root)
        report = library.refresh()
        # The sub-agent log belongs to its parent's family, not to an entry of its own.
        assert report["complete"] and report["counts"]["ready"] == 1, report
        [item] = library.search()["items"]
        assert item["entry"]["relative_source"] == "session-1.jsonl"
        run = library.open(item["entry_id"], expected_revision=item["revision"])
        assert {step["agent"] for step in run.steps} == {"", "a"} and not run.warnings
        assert [registered["path"] for registered in library.list_roots()] == [str(selected)]


@pytest.mark.parametrize("spelling", ["exact", "letter_case", "short_name"])
def test_cohort_imports_into_any_root_spelling(tmp_path, spelling):
    from agent_trajviz.library import SessionLibrary

    selected = tmp_path.resolve() / "Selected Sessions"
    _claude_family(selected)
    root = _spelled(selected, spelling)
    with SessionLibrary(tmp_path / "original.sqlite", create=True) as original:
        original.add_root(selected)
        original.refresh()
        [item] = original.search()["items"]
        cohort = original.save_cohort("Synthetic group", entry_revisions={item["entry_id"]: item["revision"]})
    with SessionLibrary(tmp_path / "imported.sqlite", create=True) as library:
        member = library.import_cohort(cohort, roots=[root])["members"][0]
        assert {step["agent"] for step in library.open(member["entry_id"]).steps} == {"", "a"}
        assert [registered["path"] for registered in library.list_roots()] == [str(selected)]


@WIN_ONLY
@pytest.mark.parametrize("name,directory", [(".sessions", True), ("notes.zipx", False)])
def test_real_windows_8dot3_spelling_cannot_pass_the_name_rules(tmp_path, name, directory):
    # SESSIO~1 would pass as a visible directory and NOTES~1.ZIP as a .zip source.
    from agent_trajviz.library import SessionLibrary

    selected = tmp_path.resolve() / name
    if directory:
        selected.mkdir()
        (selected / "native.json").write_text(json.dumps(_SYNTHETIC_ATIF), encoding="utf-8")
    else:
        selected.write_text(json.dumps(_SYNTHETIC_ATIF), encoding="utf-8")
    spelled = _spelled(selected, "short_name")
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        if directory:
            library.add_root(spelled)
        else:
            library.add_files([spelled])
        assert [registered["path"] for registered in library.list_roots()] == [str(selected)]
        report = library.refresh()
        assert report["counts"]["enumerated"] == 0 and report["counts"]["ready"] == 0, report


@WIN_ONLY
def test_real_windows_home_in_8dot3_form_is_refused(tmp_path, monkeypatch):
    from agent_trajviz.library import LibraryError, SessionLibrary
    from agent_trajviz.library._scan import scan_sources

    home = tmp_path.resolve() / "Long Home Name"
    home.mkdir()
    spelled = _spelled(home, "short_name")
    monkeypatch.setenv("USERPROFILE", str(home))
    with pytest.raises(SourceReadError) as caught:
        scan_sources(spelled)
    assert caught.value.code == "scope_unavailable"
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        with pytest.raises(LibraryError) as refused:
            library.add_root(spelled)
        assert refused.value.code == "scope_unavailable" and library.list_roots() == []


@WIN_ONLY
def test_real_windows_8dot3_spelling_cannot_hide_a_private_directory(tmp_path):
    private = tmp_path.resolve() / ".git"
    private.mkdir()
    (private / "one.json").write_text("{}", encoding="utf-8")
    spelled = _spelled(private / "one.json", "short_name")
    with pytest.raises(SourceReadError) as caught:
        windows.source_descriptor(Path(spelled))
    assert caught.value.code == "scope_unavailable"
