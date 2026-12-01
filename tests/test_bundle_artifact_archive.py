"""The v2 physical ZIP contract is closed before member decompression."""

from __future__ import annotations

from hashlib import sha256
import io
from zipfile import ZipFile

import pytest

from agent_trajviz import _analysis_bundle_archive as archive
from test_analysis_bundle_archive import fixture, zip_bytes


def v2(*, notes=True):
    manifest, members = fixture(notes=notes)
    manifest.update(schema_version=2)
    manifest["selection"]["artifact_previews"] = True
    for marker in ("d", "a"):
        name = f"artifacts/{marker * 32}.txt"
        content = f"Recorded preview {marker}".encode()
        members[name] = content
        manifest["members"].append({
            "id": "artifact:" + marker * 32, "name": name, "role": "artifact_preview",
            "media_type": "text/plain", "byte_size": len(content), "sha256": sha256(content).hexdigest(),
            "document_type": "agent-trajviz-artifact-preview", "document_schema_version": 1,
            "source_binding": {"snapshot_sha256": "e" * 64, "step_count": 145, "step_position": 144},
            "derivative": {"transform": "masked_utf8_preview", "original_sha256": sha256(content).hexdigest(),
                           "original_byte_size": len(content), "text_truncated": False, "masked_matches": 0},
        })
    return manifest, members


def test_v2_physical_member_order_and_payload_bytes():
    manifest, members = v2()
    data = archive.build_bundle_archive(manifest, members)
    assert data == archive.build_bundle_archive(manifest, dict(reversed(list(members.items()))))
    with ZipFile(io.BytesIO(data)) as output:
        assert output.namelist() == ["manifest.json", "recording.json", "review-notes.json",
                                    f"artifacts/{'a' * 32}.txt", f"artifacts/{'d' * 32}.txt"]
    restored = archive.read_bundle_archive(data)
    assert dict(restored.manifest) == manifest
    assert dict(restored.members) == dict(members, **{"manifest.json": restored.members["manifest.json"]})


@pytest.mark.parametrize("name", ("artifacts/../no.txt", "artifacts/extra/report.txt", "artifacts/report.png",
                                  f"artifacts/{'a' * 32}.svg", f"artifacts/{'A' * 32}.txt"))
def test_physical_archive_rejects_unapproved_asset_name_before_decompression(name, monkeypatch):
    manifest, members = v2()
    members[name] = b"unrecognized member"
    source = zip_bytes(manifest, members)
    monkeypatch.setattr(archive, "_member", lambda *_: pytest.fail("member decompression began"))
    with pytest.raises(archive.BundleArchiveError) as error:
        archive.read_bundle_archive(source)
    assert error.value.code == "unsafe_member"


def test_physical_archive_rejects_aggregate_asset_limit_before_decompression(monkeypatch):
    manifest, members = v2()
    source = archive.build_bundle_archive(manifest, members)
    monkeypatch.setattr(archive, "MAX_ARTIFACT_PREVIEW_TOTAL_BYTES", 20)
    monkeypatch.setattr(archive, "_member", lambda *_: pytest.fail("member decompression began"))
    with pytest.raises(archive.BundleArchiveError) as error:
        archive.read_bundle_archive(source)
    assert error.value.code == "member_size_limit"


@pytest.mark.parametrize("change", (
    lambda manifest: manifest.update(schema_version=1),
    lambda manifest: manifest["selection"].update(artifact_previews=1),
    lambda manifest: manifest["members"][-1]["source_binding"].update(step_position=145),
    lambda manifest: manifest["members"][-1].update(id="artifact:" + "b" * 32),
    lambda manifest: manifest["members"][-1]["derivative"].update(original_byte_size=True),
    lambda manifest: manifest["members"][-1]["derivative"].update(transform="metadata_free_png"),
))
def test_manifest_rejects_dynamic_inconsistencies_even_when_physical_zip_is_clean(change):
    manifest, members = v2()
    change(manifest)
    with pytest.raises(archive.BundleArchiveError):
        archive.build_bundle_archive(manifest, members)
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(zip_bytes(manifest, members))
