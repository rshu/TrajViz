"""Regression controls from independent source/privacy/cohort review."""
import copy
import dataclasses
import json
from pathlib import Path
import shutil
import uuid
from unittest.mock import patch
import agent_trajviz as tv
from agent_trajviz.library import SessionLibrary, LibraryError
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
