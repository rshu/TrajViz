"""Installed v1/v2 manifests keep closed bounded derivative descriptions."""
from __future__ import annotations

import copy
import hashlib
from importlib.resources import files
import json

from jsonschema import Draft202012Validator
import pytest

from agent_trajviz._analysis_bundle_archive import analysis_bundle_manifest_schema
from tests.test_analysis_bundle_archive import fixture as v1_fixture


def asset(index=1, *, png=False):
    token = f"{index:032x}"
    body = b"controlled preview"
    return {"id": "artifact:" + token, "name": "artifacts/" + token + (".png" if png else ".txt"),
        "role": "artifact_preview", "media_type": "image/png" if png else "text/plain",
        "byte_size": len(body), "sha256": hashlib.sha256(body).hexdigest(),
        "document_type": "agent-trajviz-artifact-preview", "document_schema_version": 1,
        "source_binding": {"snapshot_sha256": "a" * 64, "step_count": 145, "step_position": 144},
        "derivative": {"transform": "metadata_free_png" if png else "masked_utf8_preview",
            "original_sha256": "b" * 64, "original_byte_size": 100,
            "text_truncated": False, "masked_matches": 0}}


def fixture(*, count=1, notes=False, png=False):
    manifest, _members = v1_fixture(notes=notes)
    manifest["schema_version"] = 2
    manifest["selection"]["artifact_previews"] = True
    manifest["members"].extend(asset(index + 1, png=png) for index in range(count))
    return manifest


@pytest.fixture(scope="module")
def validator():
    schema = json.loads(files("agent_trajviz").joinpath(
        "schemas", "bundles", "analysis_bundle_manifest.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def test_installed_resource_matches_public_accessor_and_is_defensive(validator):
    assert validator.schema == analysis_bundle_manifest_schema()
    one = analysis_bundle_manifest_schema()
    one["properties"]["schema_version"]["enum"].append(99)
    assert analysis_bundle_manifest_schema() == validator.schema


@pytest.mark.parametrize("notes", [False, True])
def test_v1_manifests_remain_valid_without_artifact_fields(validator, notes):
    manifest, _ = v1_fixture(notes=notes)
    validator.validate(manifest)


@pytest.mark.parametrize("notes", [False, True])
@pytest.mark.parametrize("png", [False, True])
@pytest.mark.parametrize("count", [1, 8])
def test_supported_v2_members_validate_with_optional_notes(validator, notes, png, count):
    validator.validate(fixture(count=count, notes=notes, png=png))


def test_text_manifest_accepts_a_bounded_control_picture_count(validator):
    manifest = fixture(count=1)
    manifest["members"][-1]["derivative"]["control_characters_shown"] = 2
    validator.validate(manifest)
    manifest["members"][-1]["derivative"]["control_characters_shown"] = 1_048_577
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("version", [0, 3, True, "2", None])
def test_unknown_manifest_versions_are_invalid(validator, version):
    manifest = fixture()
    manifest["schema_version"] = version
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("change", ["v1_asset", "v1_flag", "v2_no_flag", "v2_false_flag", "v2_no_assets", "too_many_assets"])
def test_version_controls_the_exact_asset_population(validator, change):
    manifest = fixture()
    if change == "v1_asset":
        manifest["schema_version"] = 1
        del manifest["selection"]["artifact_previews"]
    elif change == "v1_flag":
        manifest["schema_version"] = 1
        manifest["members"].pop()
    elif change == "v2_no_flag":
        del manifest["selection"]["artifact_previews"]
    elif change == "v2_false_flag":
        manifest["selection"]["artifact_previews"] = False
    elif change == "v2_no_assets":
        manifest["members"].pop()
    else:
        manifest = fixture(count=9)
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field", list(asset()))
def test_each_derivative_member_field_is_required(validator, field):
    manifest = fixture()
    del manifest["members"][-1][field]
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field", ["snapshot_sha256", "step_count", "step_position"])
def test_source_binding_fields_are_required(validator, field):
    manifest = fixture()
    del manifest["members"][-1]["source_binding"][field]
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field", ["transform", "original_sha256", "original_byte_size", "text_truncated", "masked_matches"])
def test_derivative_transform_fields_are_required(validator, field):
    manifest = fixture()
    del manifest["members"][-1]["derivative"][field]
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("container", ["root", "selection", "member", "source_binding", "derivative"])
def test_unknown_fields_are_rejected_at_every_new_boundary(validator, container):
    manifest = fixture()
    targets = {"root": manifest, "selection": manifest["selection"], "member": manifest["members"][-1],
               "source_binding": manifest["members"][-1]["source_binding"],
               "derivative": manifest["members"][-1]["derivative"]}
    targets[container]["unrecognized"] = "literal"
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("name", ["artifacts/../preview.txt", "artifacts/" + "A" * 32 + ".txt",
    "artifacts/" + "a" * 32 + ".svg", "/artifacts/" + "a" * 32 + ".txt",
    "artifacts\\" + "a" * 32 + ".txt", "artifacts/" + "a" * 32 + ".txt\n",
    "artifacts/" + "a" * 31 + ".txt", "artifacts/" + "a" * 33 + ".txt"])
def test_member_names_cannot_declare_generic_paths_or_active_formats(validator, name):
    manifest = fixture()
    manifest["members"][-1]["name"] = name
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("identifier", ["artifact:" + "A" * 32, "artifact:" + "a" * 31,
    "artifact:" + "a" * 33, "artifact:" + "a" * 32 + "\n", "other:" + "a" * 32])
def test_artifact_ids_have_a_fixed_safe_identity_namespace(validator, identifier):
    manifest = fixture()
    manifest["members"][-1]["id"] = identifier
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field,value", [("byte_size", -1), ("byte_size", 4194305), ("byte_size", True),
    ("sha256", "a" * 63), ("sha256", "A" * 64), ("role", "raw_artifact"),
    ("media_type", "image/jpeg"), ("document_type", "unrecognized"), ("document_schema_version", 2)])
def test_asset_contract_has_bounded_known_scalar_fields(validator, field, value):
    manifest = fixture()
    manifest["members"][-1][field] = value
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field,value", [("step_count", 0), ("step_count", 100001), ("step_count", True),
    ("step_position", -1), ("step_position", 100000), ("step_position", True),
    ("snapshot_sha256", "A" * 64)])
def test_source_binding_scalar_bounds_remain_explicit(validator, field, value):
    manifest = fixture()
    manifest["members"][-1]["source_binding"][field] = value
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field,value", [("original_byte_size", -1), ("original_byte_size", 8388609),
    ("original_byte_size", True), ("masked_matches", -1), ("masked_matches", True),
    ("masked_matches", 9007199254740992), ("text_truncated", 0),
    ("original_sha256", "not-a-sha"), ("transform", "unrecognized")])
def test_derivative_metadata_is_closed_bounded_and_typed(validator, field, value):
    manifest = fixture()
    manifest["members"][-1]["derivative"][field] = value
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("png", [False, True])
def test_transform_must_match_fixed_media_type_and_extension(validator, png):
    manifest = fixture(png=png)
    original = copy.deepcopy(manifest)
    manifest["members"][-1]["media_type"] = "text/plain" if png else "image/png"
    assert not validator.is_valid(manifest)
    manifest = original
    manifest["members"][-1]["name"] = manifest["members"][-1]["name"][:-3] + ("txt" if png else "png")
    assert not validator.is_valid(manifest)


@pytest.mark.parametrize("field,value", [("text_truncated", True), ("masked_matches", 1)])
def test_png_derivatives_do_not_claim_text_masking(validator, field, value):
    manifest = fixture(png=True)
    manifest["members"][-1]["derivative"][field] = value
    assert not validator.is_valid(manifest)


def test_v2_does_not_introduce_an_artifact_omission_component(validator):
    manifest = fixture()
    manifest["omissions"].append({"component": "artifact_previews", "reason": "not_selected"})
    assert not validator.is_valid(manifest)
