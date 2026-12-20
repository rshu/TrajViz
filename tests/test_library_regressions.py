"""Regression controls from independent source/privacy/cohort review."""
import copy
import dataclasses
import json
import os
from pathlib import Path
import shutil
import uuid
from unittest.mock import patch
import pytest
import agent_trajviz as tv
from agent_trajviz._fileio import SourceReadError
from agent_trajviz.insight.formats import claude_files
from agent_trajviz.library import SessionLibrary, LibraryError
from agent_trajviz.library import _index as library_index
from agent_trajviz.library._scan import scan_sources
from tests.test_claude_native import make_tree
from tests.test_otlp_api import _write, _session
MARKER = 'CONTROLLED_AUDIT_VISIBLE_TEXT'

def portable(path, title=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    run = tv.Trajectory.from_steps([{'role': 'user', 'parts': [{'type': 'text', 'text': MARKER}], **({'session_title': title} if title else {})}], format='opencode')
    if title:
        run = dataclasses.replace(run, warnings=(title,))
    path.write_text(json.dumps(run.to_dict(include_raw=True)))
    return path

def pin(lib, name='Controlled audit'):
    entry = lib.search()['items'][0]['entry']
    return (entry, lib.save_cohort(name, entry_revisions={entry['id']: entry['revision']}))

def clean_state(lib):
    return (lib.list_roots(), lib.search(include_stale=True)['total_matches'], lib.list_cohorts(), lib.info()['generation'])

def test_overlap_optout(tmp_path):
    broad = tmp_path / 'selected'
    narrow = broad / 'nested'
    portable(narrow / 'session.json')
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(broad, index_text=False)
    try:
        lib.add_root(narrow, index_text=True)
    except LibraryError as exc:
        assert exc.code in {'scope_unavailable', 'conflicting_scope'}
        return
    lib.refresh()
    lib.add_root(narrow, index_text=False)
    assert lib.search(MARKER)['total_matches'] == 0, 'text survives revocation of the last text-enabled root'

def test_remove_root_metadata(tmp_path):
    selected = portable(tmp_path / 'selected/session.json', MARKER)
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    root = lib.add_root(selected.parent, index_text=True)
    lib.refresh()
    entry, _ = pin(lib)
    lib.remove_root(root['id'], forget=False)
    assert MARKER not in json.dumps(lib.get(entry['id'])), 'auto-title/warning text survives scope removal'

def test_broad_home_import(tmp_path):
    source = portable(tmp_path / 'selected/session.json')
    original = SessionLibrary(tmp_path / 'original.sqlite', create=True)
    original.add_files([source])
    original.refresh()
    _, manifest = pin(original)
    dest = SessionLibrary(tmp_path / 'destination.sqlite', create=True)
    before = clean_state(dest)
    try:
        with patch('agent_trajviz.library._sources.load_source', side_effect=AssertionError('No member read before narrow root validation')):
            dest.import_cohort(manifest, roots=[Path.home()])
    except LibraryError as exc:
        assert exc.code == 'scope_unavailable'
    else:
        raise AssertionError('entire home registered by cohort import')
    assert clean_state(dest) == before

def case_insensitive(directory):
    """Whether names open in any letter case here, as on Windows and default macOS volumes."""
    probe = directory / 'Case-Probe'
    probe.mkdir()
    try:
        return (directory / 'CASE-PROBE').is_dir()
    finally:
        probe.rmdir()

@pytest.mark.parametrize('operation', ['add_root', 'scan', 'import_cohort'])
def test_home_in_another_spelling_is_refused(tmp_path, monkeypatch, operation):
    # Home typed in another letter case (on Windows also by its 8.3 alias) is
    # still home; a comparison of spellings let it through as a narrow root.
    if not case_insensitive(tmp_path):
        pytest.skip('One directory has a second spelling only on a case-insensitive filesystem.')
    source = portable(tmp_path / 'selected/session.json')
    home = tmp_path / 'Home'
    home.mkdir()
    shutil.copy(source, home / source.name)
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    spelled = tmp_path / 'HOME'
    if operation == 'scan':
        with pytest.raises(SourceReadError) as caught:
            scan_sources(spelled)
        assert caught.value.code == 'scope_unavailable'
        return
    original = SessionLibrary(tmp_path / 'original.sqlite', create=True)
    original.add_files([source])
    original.refresh()
    _, manifest = pin(original)
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    before = clean_state(lib)
    with pytest.raises(LibraryError) as caught, patch('agent_trajviz.library._sources.load_source',
                                                      side_effect=AssertionError('home read as a cohort root')):
        if operation == 'add_root':
            lib.add_root(spelled)
        else:
            lib.import_cohort(manifest, roots=[spelled])
    assert caught.value.code == 'scope_unavailable'
    assert clean_state(lib) == before

def kernel_spelling(base, aliases=None):
    """Emulate a Windows final path below ``base``: each name as stored, found by letter case or 8.3 alias."""
    aliases = {alias.lower(): name for alias, name in (aliases or {}).items()}

    def spell(path):
        path = Path(os.path.abspath(path))
        if not path.is_relative_to(base):
            return path
        current = base
        for part in path.relative_to(base).parts:
            names = os.listdir(current) if current.is_dir() else []
            current /= aliases.get(part.lower()) or next((name for name in names if name.lower() == part.lower()), part)
        return current
    return spell

@pytest.mark.skipif(os.name == 'nt', reason='test_library_windows.py runs this on the Windows kernel itself.')
def test_claude_family_under_another_root_spelling_is_indexed_once(tmp_path, monkeypatch):
    # Emulates Windows, where Path.resolve() gives a family member's spelling on disk while
    # a root kept the spelling it was typed in, so scope and ownership never matched.
    if not case_insensitive(tmp_path):
        pytest.skip('One directory has a second spelling only on a case-insensitive filesystem.')
    parent, _ = make_tree(tmp_path / 'Selected Root')
    spell = kernel_spelling(tmp_path)

    class OnDiskPath(type(Path())):
        def resolve(self, strict=False):
            return OnDiskPath(spell(super().resolve(strict=strict)))
    monkeypatch.setattr(claude_files, 'Path', OnDiskPath)
    monkeypatch.setattr(library_index, 'final_source_path', spell)
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(tmp_path / 'selected root')
    report = lib.refresh()
    items = lib.search()['items']
    assert report['counts']['ready'] == 1 and [item['entry']['relative_source'] for item in items] == [parent.name]
    run = lib.open(items[0]['entry_id'], expected_revision=items[0]['revision'])
    assert {step['agent'] for step in run.steps} == {'', 'a'}
    assert [root['path'] for root in lib.list_roots()] == [str(parent.parent)]

def test_sources_register_in_the_spelling_the_kernel_reports(tmp_path, monkeypatch):
    # Sources are compared as text, so each is stored as its final path spells it,
    # not by an 8.3 alias that Windows would also open.
    first, second = tmp_path / 'First Sessions', tmp_path / 'Second Sessions'
    source = portable(first / 'session.json')
    shutil.copytree(first, second)
    monkeypatch.setattr(library_index, 'final_source_path', kernel_spelling(tmp_path, {
        'FIRSTS~1': first.name, 'SECOND~1': second.name, 'SESSIO~1.JSO': source.name}))
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    assert lib.add_files([tmp_path / 'FIRSTS~1/SESSIO~1.JSO'])[0]['path'] == str(source)
    lib.refresh()
    entry, cohort = pin(lib)
    assert lib.add_root(tmp_path / 'SECOND~1')['path'] == str(second)
    lib.relocate(entry['id'], tmp_path / 'SECOND~1/SESSIO~1.JSO', expected_revision=entry['revision'])
    with lib._connection() as connection:
        assert connection.execute('SELECT source FROM entries WHERE id=?', (entry['id'],)).fetchone()[0] == str(second / source.name)
    imported = SessionLibrary(tmp_path / 'imported.sqlite', create=True)
    imported.import_cohort(cohort, roots=[tmp_path / 'FIRSTS~1'])
    assert [root['path'] for root in imported.list_roots()] == [str(first)]

@pytest.mark.parametrize('alias,name', [('SESSIO~1', '.sessions'), ('NOTES~1.ZIP', 'notes.zipx')])
def test_name_rules_see_the_long_name_behind_an_alias(tmp_path, monkeypatch, alias, name):
    # As typed, SESSIO~1 would pass as a visible directory and NOTES~1.ZIP as a .zip source.
    selected = tmp_path / name
    portable(selected / 'session.json' if name.startswith('.') else selected)
    monkeypatch.setattr(library_index, 'final_source_path', kernel_spelling(tmp_path, {alias: name}))
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    if selected.is_dir():
        lib.add_root(tmp_path / alias)
    else:
        lib.add_files([tmp_path / alias])
    assert [root['path'] for root in lib.list_roots()] == [str(selected)]
    report = lib.refresh()
    assert report['counts']['enumerated'] == 0 and lib.search()['total_matches'] == 0

def test_duplicate_import(tmp_path):
    source = portable(tmp_path / 'selected/session.json')
    original = SessionLibrary(tmp_path / 'original.sqlite', create=True)
    original.add_root(source.parent)
    original.refresh()
    _, manifest = pin(original)
    dup = copy.deepcopy(manifest['members'][0])
    dup['entry_id'] = str(uuid.uuid4())
    manifest['members'].append(dup)
    dest = SessionLibrary(tmp_path / 'destination.sqlite', create=True)
    before = clean_state(dest)
    try:
        dest.import_cohort(manifest, roots=[source.parent])
    except LibraryError as exc:
        assert exc.code in {'duplicate_member', 'invalid_manifest'}
    else:
        raise AssertionError('duplicate resolved source counted twice')
    assert clean_state(dest) == before

def test_child_export_overwrite(tmp_path):
    parent, child = make_tree(tmp_path / 'selected')
    before = child.read_bytes()
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(parent.parent)
    lib.refresh()
    _, cohort = pin(lib)
    try:
        lib.export_cohort(cohort['id'], child)
    except LibraryError:
        pass
    else:
        raise AssertionError('cohort export overwrote a consumed native child')
    assert child.read_bytes() == before

def test_swap_relocation(tmp_path):
    left = tmp_path / 'left'
    right = tmp_path / 'right'
    parent, a = make_tree(left)
    b = a.with_name('agent-b.jsonl')
    b.write_bytes(a.read_bytes().replace(b'"agentId": "a"', b'"agentId": "b"').replace(b'Inspect parsing', b'Inspect rendering'))
    shutil.copytree(left, right)
    ra = right / a.relative_to(left)
    rb = right / b.relative_to(left)
    aa, bb = (ra.read_bytes(), rb.read_bytes())
    ra.write_bytes(bb)
    rb.write_bytes(aa)
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(left)
    lib.refresh()
    entry, _ = pin(lib)
    lib.add_root(right)
    try:
        lib.relocate(entry['id'], right / parent.name, expected_revision=entry['revision'])
    except LibraryError as exc:
        assert exc.code == 'stale_revision'
    else:
        raise AssertionError('rewired child family accepted as relocation')

def test_valid_relocation(tmp_path):
    left = tmp_path / 'left'
    right = tmp_path / 'right'
    parent, _ = make_tree(left)
    shutil.copytree(left, right)
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(left)
    lib.refresh()
    entry, _ = pin(lib)
    lib.add_root(right)
    moved = lib.relocate(entry['id'], right / parent.name, expected_revision=entry['revision'])
    assert moved['id'] == entry['id'] and len(lib.open(moved['id']).steps) == 6

def test_imported_profile(tmp_path):
    original = tmp_path / 'original'
    moved = tmp_path / 'moved'
    parent, _ = make_tree(original)
    shutil.copytree(original, moved)
    first = SessionLibrary(tmp_path / 'first.sqlite', create=True)
    first.add_root(original, include_family=True)
    first.refresh()
    _, cohort = pin(first)
    second = SessionLibrary(tmp_path / 'second.sqlite', create=True)
    second.add_root(moved, include_family=False)
    try:
        imported = second.import_cohort(cohort, roots=[moved])
    except LibraryError as exc:
        assert exc.code in {'scope_unavailable', 'conflicting_scope', 'conflicting_policy'}
        return
    member = imported['members'][0]
    before = second.get(member['entry_id'])
    assert len(second.open(member['entry_id']).steps) == 6
    second.refresh()
    after = second.get(member['entry_id'])
    assert after['revision'] == before['revision'] and after['indexing']['include_family'] is True
    assert len(second.open(member['entry_id']).steps) == 6

def test_otlp_budget_state(tmp_path):
    selected = tmp_path / 'selected'
    selected.mkdir()
    source = _write(selected, _session(1), _session(2))
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(selected)
    lib.refresh()
    prior = lib.search()['items']
    report = lib.refresh(limits={'max_total_bytes': 1})
    assert source.exists() and report['complete'] is False, 'capture budget exhaustion reported complete'
    assert report['counts']['missing'] == 0
    assert all(lib.get(row['entry_id'])['status'] != 'source_missing' for row in prior)

def test_missing_member_atomic(tmp_path):
    source = portable(tmp_path / 'selected/session.json')
    first = SessionLibrary(tmp_path / 'first.sqlite', create=True)
    first.add_root(source.parent)
    first.refresh()
    _, manifest = pin(first)
    missing = copy.deepcopy(manifest['members'][0])
    missing['entry_id'] = str(uuid.uuid4())
    missing['locator'] = 'absent-session.json'
    manifest['members'].append(missing)
    second = SessionLibrary(tmp_path / 'second.sqlite', create=True)
    before = clean_state(second)
    try:
        with patch('agent_trajviz.library._sources.load_source', side_effect=AssertionError('read before all paths validated')):
            second.import_cohort(manifest, roots=[source.parent])
    except LibraryError:
        pass
    else:
        raise AssertionError('missing member accepted')
    assert clean_state(second) == before

def test_store_failure_atomic(tmp_path):
    root = tmp_path / 'selected'
    portable(root / 'one.json')
    portable(root / 'two.json')
    first = SessionLibrary(tmp_path / 'first.sqlite', create=True)
    first.add_root(root)
    first.refresh()
    items = first.search()['items']
    manifest = first.save_cohort('Two controlled fixtures', entry_revisions={row['entry_id']: row['revision'] for row in items})
    second = SessionLibrary(tmp_path / 'second.sqlite', create=True)
    before = clean_state(second)
    original = second._store
    counter = 0

    def fail_second(*args, **kwargs):
        nonlocal counter
        counter += 1
        if counter == 2:
            raise LibraryError('Controlled store failure', code='size_limit')
        return original(*args, **kwargs)
    try:
        with patch.object(second, '_store', side_effect=fail_second):
            second.import_cohort(manifest, roots=[root])
    except LibraryError as exc:
        assert exc.code == 'size_limit'
    else:
        raise AssertionError('second store did not fail')
    assert clean_state(second) == before, 'failed multi-member import left partial roots/entries/cohort/generation'

def test_tool_output_scope(tmp_path):
    root = tmp_path / 'selected'
    root.mkdir()
    source = root / 'session.json'
    source.write_text(json.dumps(tv.Trajectory.from_steps([{'role': 'user', 'parts': [{'type': 'text', 'text': 'Visible user request'}]}, {'role': 'tool', 'parts': [{'type': 'text', 'text': MARKER}]}], format='opencode').to_dict()))
    lib = SessionLibrary(tmp_path / 'catalog.sqlite', create=True)
    lib.add_root(root, index_text=True)
    lib.refresh()
    assert lib.search(MARKER)['total_matches'] == 0, 'tool output persisted despite advertised message-only scope'
    assert lib.search('Visible user request')['total_matches'] == 1


def test_parser_revision_symlinked_install_prefix(tmp_path, monkeypatch):
    from agent_trajviz.library import _index

    real_file = Path(_index.__file__).resolve()
    link = tmp_path / 'symlinked-pkg'
    try:
        link.symlink_to(real_file.parents[1], target_is_directory=True)
    except OSError as exc:
        pytest.skip(f'Symlinks unavailable: {exc}')
    _index._parser_revision.cache_clear()
    expected = _index._parser_revision()
    monkeypatch.setattr(_index, '__file__', str(link / 'library' / '_index.py'))
    _index._parser_revision.cache_clear()
    try:
        assert _index._parser_revision() == expected
    finally:
        _index._parser_revision.cache_clear()


def test_metadata_prefers_root_session_title_over_subagent_step_title(tmp_path):
    from agent_trajviz.library._index import _metadata

    run = tv.Trajectory.from_steps(
        [
            {'role': 'user', 'session_id': 'root-1', 'is_sub_agent': False, 'session_title': ''},
            {'role': 'assistant', 'session_id': 'child-1', 'is_sub_agent': True, 'session_title': 'Subagent review'},
        ],
        format='dsh',
    )
    run.raw['info'] = {'title': 'Fix calculator bugs'}
    meta = _metadata(run, tmp_path / 'session.v4.jsonl', 'demo', index_text=True)
    assert meta['title'] == 'Fix calculator bugs'
