"""Prepare and replay bounded offline snapshots with explicit component selection.

Member hashes verify byte consistency, not authorship. The privacy preview
reports retained data classes and heuristic counts; it never rewrites source
facts or certifies that a recording is safe to share.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from os import PathLike
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .api import SCHEMA_VERSION, TRAJECTORY_TYPE, Trajectory
from .errors import TrajVizError
from .insight.artifact_preview import ArtifactPreview
from .insight.review_notes import ReviewNotes, _ReadReviewNotes, review_snapshot_sha256, validate_review_notes
from ._json_contracts import copy_json
from ._redact import redact

if TYPE_CHECKING:
    from ._analysis_bundle_archive import ArchiveRead

MAX_STEPS = 100_000
MAX_SCAN_CHARACTERS = 4_194_304
MAX_SCAN_NODES = 200_000
MAX_FIELD_SCAN = 65_536
MAX_PRIVACY_PATHS = 4
MAX_MATCH_FIELDS = 32
_MAX_RECORDING = 134_217_728
_MAX_NOTES = 1_048_576
_RUN_TASK_PATHS = frozenset({"/recording/raw/input", "/recording/raw/output"})
_KNOWN_FORMATS = frozenset({"custom", "opencode", "claude_code", "codex", "pi", "atif", "otlp", "codearts", "codeagent", "cursor", "cursor_cli", "dsh", "icode"})
_SAFE_KEYS = frozenset({"type", "schema_version", "format", "format_label", "source", "sha256", "warnings", "tokens_estimated",
    "import_report", "steps", "raw", "telemetry", "metadata", "info", "parts", "text", "text_preview", "reasoning", "content",
    "tool_calls", "tool_name", "tool_id", "tool_call_count", "input", "output", "status", "error", "error_type", "tokens", "total",
    "cache_read", "cache_write", "duration", "duration_ms", "time_created_ms", "time_completed_ms", "session_id", "thread_id",
    "message_id", "model_id", "provider_id", "agent", "is_sub_agent", "parent_id", "parent_agent_id", "parent_session_id", "index",
    "raw_index", "field_evidence", "source_refs", "basis", "reason", "step_position", "workflow_index", "member_id", "part_index",
    "tool_call_index", "json_pointer", "trajectory_id", "cwd", "root", "path", "file_path", "source_path", "locator", "command", "cmd",
    "request_capture", "wait_capture", "charge_evidence", "recorded_session_duration_s", "requests", "body", "parameters", "system",
    "tools", "messages", "review_id", "notes", "anchor", "kind", "revisions", "revision", "parent_sha256", "state", "reviewer",
    "timestamp", "tags", "snapshot_sha256", "step_count", "media_type", "url", "uri", "cost", "amount_decimal", "currency"})


class BundleError(TrajVizError, ValueError):
    """Fixed-safe bundle failure with a content-free machine-readable code."""

    def __init__(self, code: str = "invalid_analysis_bundle") -> None:
        self.code = code
        super().__init__("The portable analysis bundle could not be prepared or loaded.")


def _check(condition: bool, code: str = "invalid_analysis_bundle") -> None:
    if not condition:
        raise BundleError(code)


def _json_bytes(value: Any, *, maximum: int, sort_keys: bool = True) -> bytes:
    try:
        owned = copy_json(value, name="analysis bundle", max_bytes=maximum, max_nodes=8_000_000, max_depth=64)
        result = json.dumps(owned, ensure_ascii=False, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError, UnicodeError):
        raise BundleError("bundle_json_limit_or_invalid") from None
    _check(len(result) <= maximum, "bundle_json_limit_or_invalid")
    return result


def _decode(data: bytes, *, maximum: int) -> dict[str, Any]:
    from ._analysis_bundle_archive import decode_bundle_json
    result = decode_bundle_json(data, max_bytes=maximum, max_nodes=8_000_000, max_depth=64)
    _check(isinstance(result, dict))
    return cast("dict[str, Any]", result)


def _check_source_identity(recording: Mapping[str, Any]) -> None:
    # Trajectory.from_dict keeps these unchecked and the dashboard formats them as text.
    _check(all(recording.get(key) is None or isinstance(recording[key], str) for key in ("source", "sha256")),
           "unsupported_recording")


def _digest(value: Any) -> str:
    return sha256(_json_bytes(value, maximum=1_048_576)).hexdigest()


def _key_segment(key: str) -> str:
    if key in _SAFE_KEYS:
        return key
    digest = sha256()
    for start in range(0, len(key), 4096):
        digest.update(key[start:start + 4096].encode("utf-8"))
    return "<key:" + digest.hexdigest()[:12] + ">"


def _privacy(recording: Mapping[str, Any], notes: Mapping[str, Any] | None) -> dict[str, Any]:
    classes: dict[str, dict[str, Any]] = {}
    matches: list[dict[str, Any]] = []
    match_fields = candidate_matches = visited = scanned = total = 0
    character_omission = False
    def category(identity: str, path: str) -> None:
        item = classes.setdefault(identity, {"id": identity, "fields": 0, "paths": [], "paths_truncated": 0})
        item["fields"] += 1
        if len(item["paths"]) < MAX_PRIVACY_PATHS:
            item["paths"].append(path)
        item["paths_truncated"] = item["fields"] - len(item["paths"])
    def children(value: Any, path: str) -> Iterator[tuple[Any, str, str, str | None]]:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = path + "/" + _key_segment(key)
                yield key, child_path, "object_key", None
                yield child, child_path, "value", key
        else:
            for index, child in enumerate(value):
                yield child, path + "/" + str(index), "value", None
    # Selected notes are small and bounded, so scan them completely before the
    # recording can spend the node or character budget.
    roots: list[tuple[Any, str, str, str | None]] = [] if notes is None else [(notes, "/review_notes", "value", None)]
    roots.append((recording, "/recording", "value", None))
    stack: list[Iterator[tuple[Any, str, str, str | None]]] = [iter(roots)]
    while stack and visited < MAX_SCAN_NODES:
        try:
            value, path, kind, key = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        visited += 1
        if kind == "value":
            if key in {"text_preview", "text", "reasoning", "messages", "system", "content"}:
                category("recorded_text", path)
            # Token counters reuse these names, and native loaders keep the run's
            # task prompt and outcome summary at raw input/output (still counted as
            # native metadata). Only retained content elsewhere is tool data.
            if key in {"input", "output"} and isinstance(value, (str, dict, list)) and path not in _RUN_TASK_PATHS:
                category("tool_io", path)
            if key in {"source", "source_path", "cwd", "root", "path", "file_path", "locator"}:
                category("recorded_paths_and_source_labels", path)
            if path == "/recording/raw":
                category("native_raw_metadata", path)
            if path == "/recording/request_capture":
                category("captured_client_requests", path)
            if path == "/recording/wait_capture":
                category("attached_timing", path)
            if key in {"charge_evidence", "cost", "amount_decimal", "currency"}:
                category("recorded_charges", path)
            if path.startswith("/review_notes/") and key in {"body", "reviewer", "timestamp"}:
                category("review_note_history_and_aliases", path)
            if key in {"session_id", "thread_id", "message_id", "model_id", "provider_id", "agent"}:
                category("recorded_identifiers", path)
            if key == "media_type" or key == "type" and value in ("image", "audio", "video", "file"):
                category("media_references", path)
        if isinstance(value, str):
            if kind == "value":
                category("retained_text_fields", path)
            total += len(value)
            count = min(len(value), MAX_FIELD_SCAN, max(0, MAX_SCAN_CHARACTERS - scanned))
            character_omission |= count < len(value)
            scanned += count
            _masked, found = redact(value[:count])
            if found:
                candidate_matches += found
                match_fields += 1
                if len(matches) < MAX_MATCH_FIELDS:
                    matches.append({"path": path, "kind": kind, "count": found})
        elif isinstance(value, (dict, list)):
            stack.append(iter(children(value, path)))
    # Exhausted iterator frames do not imply unseen data. Peek only once per
    # depth, without walking beyond the node budget or exposing any value.
    unseen = False
    while stack:
        try:
            next(stack[-1])
            unseen = True
            break
        except StopIteration:
            stack.pop()
    # Order the bounded preview samples independently of the source maps.
    for item in classes.values():
        item["paths"].sort()
    note_counts = None
    if notes is not None:
        note_counts = {"total_notes": len(notes["notes"]),
            "current_notes": sum(note["revisions"][-1]["state"] == "current" for note in notes["notes"]),
            "withdrawn_notes": sum(note["revisions"][-1]["state"] == "withdrawn" for note in notes["notes"]),
            "total_revisions": sum(len(note["revisions"]) for note in notes["notes"]),
            "retained_bodies": sum("body" in revision for note in notes["notes"] for revision in note["revisions"]),
            "history_retained": True}
    return {"profile": "bounded_heuristic_v1", "redaction": "component_omission_only", "classes": list(classes.values()),
        "scan": {"complete": not unseen and not character_omission, "scanned_characters": scanned,
                 "total_characters": None if unseen else total, "omitted_characters": None if unseen else total - scanned,
                 "visited_nodes": visited, "candidate_matches": candidate_matches, "match_fields": matches,
                 "match_fields_truncated": match_fields - len(matches), "max_characters": MAX_SCAN_CHARACTERS, "max_nodes": MAX_SCAN_NODES},
        "notes": note_counts}


def _preview(manifest: Mapping[str, Any], run: Trajectory, recording: Mapping[str, Any], notes: Mapping[str, Any] | None,
             archive_bytes: bytes) -> dict[str, Any]:
    pin = review_snapshot_sha256(run)
    members = [{key: member[key] for key in ("id", "name", "role", "byte_size", "sha256")} for member in manifest["members"]]
    selection = dict(manifest["selection"])
    assets = [{"id": member["id"], "media_type": member["media_type"],
               "step_position": member["source_binding"]["step_position"], **member["derivative"]}
              for member in manifest["members"] if member["role"] == "artifact_preview"]
    artifact_preview = {"artifact_previews": assets} if assets else {}
    origin = run.sha256
    origin = origin if isinstance(origin, str) and len(origin) == 64 and all(c in "0123456789abcdef" for c in origin) else None
    return {"schema_version": manifest["schema_version"], "source": {"snapshot_sha256": pin, "format": run.format if run.format in _KNOWN_FORMATS else "custom",
            "step_count": len(run.steps), "origin_sha256": origin}, "selection": selection,
        "selection_sha256": _digest({"selection": selection, "snapshot": pin, "members": members,
                                    "omissions": manifest["omissions"], **artifact_preview}), "members": members,
        "archive": {"sha256": sha256(archive_bytes).hexdigest(), "byte_size": len(archive_bytes)},
        "replay": {"profile": selection["profile"], "native_metadata": "included" if selection["raw"] else "omitted",
                   "guarantee": "selected_components_same_version" if selection["raw"] else "canonical_without_native_metadata"},
        "privacy": _privacy(recording, notes), "omissions": [dict(value) for value in manifest["omissions"]], **artifact_preview,
        "limitations": ["credential_scan_is_heuristic", "retained_text_tool_io_paths_and_charges_may_be_private",
                        "component_omission_does_not_remove_matching_recorded_text", "withdrawal_keeps_prior_note_revisions",
                        "hash_consistency_is_not_authentication", "field_rewriting_is_not_applied"]}


@dataclass(frozen=True, init=False)
class BundlePlan:
    """Prepared owned bytes and the exact privacy preview they describe."""
    _archive_bytes: bytes = field(repr=False)
    _manifest_bytes: bytes = field(repr=False)
    _preview_bytes: bytes = field(repr=False)
    source_snapshot_sha256: str
    selection_sha256: str

    def __init__(self) -> None:
        raise BundleError("bundle_factory_required")

    @staticmethod
    def _owned(archive: bytes, manifest: bytes, preview: bytes, source_pin: str, selection_pin: str) -> BundlePlan:
        result = object.__new__(BundlePlan)
        for key, value in (("_archive_bytes", archive), ("_manifest_bytes", manifest), ("_preview_bytes", preview),
                           ("source_snapshot_sha256", source_pin), ("selection_sha256", selection_pin)):
            object.__setattr__(result, key, value)
        return result

    def to_zip_bytes(self) -> bytes:
        """Return the prepared archive, without reading or writing a path."""
        return self._archive_bytes

    def preview(self) -> dict[str, Any]:
        """Return independent JSON containing no recorded text or alias values."""
        return cast("dict[str, Any]", json.loads(self._preview_bytes))

    @property
    def manifest(self) -> dict[str, Any]:
        """Return the closed member manifest, independently of caller changes."""
        return cast("dict[str, Any]", json.loads(self._manifest_bytes))


@dataclass(frozen=True)
class _BundleArtifacts:
    previews: Mapping[str, ArtifactPreview] = field(repr=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> _BundleArtifacts:
        return self


@dataclass(frozen=True, init=False)
class AnalysisBundle:
    """Verified portable recording with selected notes and artifact previews."""
    _recording_bytes: bytes = field(repr=False)
    _manifest_bytes: bytes = field(repr=False)
    _preview_bytes: bytes = field(repr=False)
    _physical_bytes: bytes = field(repr=False)
    notes: ReviewNotes | None = field(repr=False)
    _artifacts: _BundleArtifacts = field(repr=False)
    _input_sources: tuple[str, ...] = field(default=(), repr=False)

    def __init__(self) -> None:
        raise BundleError("bundle_factory_required")

    @staticmethod
    def _owned(recording: bytes, manifest: bytes, preview: bytes, physical: bytes, notes: ReviewNotes | None,
               input_sources: tuple[str, ...], artifacts: Mapping[str, ArtifactPreview]) -> AnalysisBundle:
        result = object.__new__(AnalysisBundle)
        for key, value in (("_recording_bytes", recording), ("_manifest_bytes", manifest), ("_preview_bytes", preview),
                           ("_physical_bytes", physical), ("notes", notes), ("_input_sources", input_sources),
                           ("_artifacts", _BundleArtifacts(MappingProxyType(dict(artifacts))))):
            object.__setattr__(result, key, value)
        return result

    @property
    def run(self) -> Trajectory:
        """Return a fresh replay; mutating it cannot alter the verified bundle."""
        result = Trajectory.from_dict(_decode(self._recording_bytes, maximum=_MAX_RECORDING))
        object.__setattr__(result, "_artifact_input_sources", self._input_sources)
        return result

    @property
    def manifest(self) -> dict[str, Any]:
        """Return independent validated member metadata."""
        return cast("dict[str, Any]", json.loads(self._manifest_bytes))

    @property
    def physical_report(self) -> dict[str, Any]:
        """Report actual archive/member hashes separately from origin claims."""
        return cast("dict[str, Any]", json.loads(self._physical_bytes))

    def preview(self) -> dict[str, Any]:
        """Return the bounded, value-free retained-content privacy preview."""
        return cast("dict[str, Any]", json.loads(self._preview_bytes))

    def artifact(self, reference_id: str) -> ArtifactPreview | None:
        """Return the verified derivative for an exact bundled reference ID."""
        if not isinstance(reference_id, str):
            raise TypeError("artifact reference ID must be a string")
        return self._artifacts.previews.get(reference_id)


def prepare_analysis_bundle(
    run: Trajectory, *, profile: str = "canonical", notes: ReviewNotes | Mapping[str, Any] | None = None,
    include_request_capture: bool = False, include_wait_capture: bool = False,
    artifacts: Mapping[str, bytes] | None = None,
) -> BundlePlan:
    """Prepare exact selected components and inspect their retained data classes.

    Canonical mode omits native raw evidence. Recorded mode includes it. Saved
    client requests, qualified timing and reviewer notes require explicit
    selection in either profile. Supply artifact bytes explicitly by recorded
    reference ID to include sanitized previews. Artifacts never resolve a
    recorded locator. This function performs no filesystem I/O.
    """
    from . import __version__
    from ._analysis_bundle_archive import BundleArchiveError, build_bundle_archive
    from ._bundle_artifacts import prepare_bundle_artifacts
    _check(isinstance(run, Trajectory) and isinstance(profile, str) and profile in {"canonical", "recorded"}, "invalid_bundle_selection")
    _check(type(include_request_capture) is bool and type(include_wait_capture) is bool, "invalid_bundle_selection")
    _check(len(run.steps) <= MAX_STEPS, "bundle_step_limit")
    try:
        chosen = run if include_request_capture else run.with_request_capture(None)
        chosen = chosen if include_wait_capture else chosen.with_wait_capture(None)
        recording = chosen.to_dict(include_raw=profile == "recorded")
        # Keep native Pi prompt sections and structured tool output in
        # source order. Sorting changes prompt hashes and evidence excerpts.
        recording_bytes = _json_bytes(recording, maximum=_MAX_RECORDING, sort_keys=False)
        recording = _decode(recording_bytes, maximum=_MAX_RECORDING)
        _check_source_identity(recording)
        replay = Trajectory.from_dict(recording)
        note_value = None if notes is None else validate_review_notes(run, notes)
        note_value = None if note_value is None else validate_review_notes(replay, note_value)
        note_data = note_value.to_dict() if note_value is not None else None
        selection = {"profile": profile, "raw": profile == "recorded", "request_capture": replay.request_capture is not None,
                     "wait_capture": replay.wait_capture is not None, "review_notes": note_value is not None}
        members = {"recording.json": recording_bytes}
        descriptors = [{"id": "recording", "name": "recording.json", "role": "canonical_trajectory", "media_type": "application/json",
            "byte_size": len(recording_bytes), "sha256": sha256(recording_bytes).hexdigest(),
            "document_type": TRAJECTORY_TYPE, "document_schema_version": SCHEMA_VERSION}]
        if note_value is not None:
            assert note_data is not None
            body = _json_bytes(note_data, maximum=_MAX_NOTES)
            note_data = _decode(body, maximum=_MAX_NOTES)
            members["review-notes.json"] = body
            descriptors.append({"id": "review_notes", "name": "review-notes.json", "role": "review_notes", "media_type": "application/json",
                "byte_size": len(body), "sha256": sha256(body).hexdigest(), "document_type": "agent-trajviz-review-notes", "document_schema_version": 1,
                "source_binding": dict(note_data["source"])})
        asset_bytes, asset_descriptors = prepare_bundle_artifacts(run, replay, artifacts)
        if asset_descriptors:
            selection["artifact_previews"] = True
            descriptors.extend(asset_descriptors)
            members.update(asset_bytes)
        omissions = []
        for component in ("raw", "request_capture", "wait_capture", "review_notes"):
            if not selection[component]:
                requested = include_request_capture if component == "request_capture" else include_wait_capture if component == "wait_capture" else False
                omissions.append({"component": component, "reason": "profile_omission" if component == "raw" else "not_available" if requested else "not_selected"})
        manifest = {"type": "agent-trajviz-analysis-bundle", "schema_version": 2 if asset_descriptors else 1,
            "producer": {"name": "agent-trajviz", "version": __version__},
            "primary_member": "recording", "members": descriptors, "selection": selection, "omissions": omissions}
        archive = build_bundle_archive(manifest, members)
        preview = _preview(manifest, replay, recording, note_data, archive)
        return BundlePlan._owned(archive, _json_bytes(manifest, maximum=262_144), _json_bytes(preview, maximum=1_048_576),
                                preview["source"]["snapshot_sha256"], preview["selection_sha256"])
    except BundleError:
        raise
    except (BundleArchiveError, ValueError, TypeError, OverflowError, RecursionError, UnicodeError) as exc:
        raise BundleError(getattr(exc, "code", "invalid_bundle_components")) from None


def _verified_bundle(archive: ArchiveRead) -> tuple[dict[str, Any], dict[str, Any], Trajectory,
                                                    dict[str, Any] | None, ReviewNotes | None, _BundleArtifacts]:
    """Decode and check the components of one verified archive, once."""
    from ._bundle_artifacts import read_bundle_artifacts

    manifest = copy_json(archive.manifest, name="bundle manifest", max_bytes=262_144, max_nodes=10_000, max_depth=16)
    recording = _decode(archive.members["recording.json"], maximum=_MAX_RECORDING)
    _check(recording.get("type") == TRAJECTORY_TYPE and type(recording.get("schema_version")) is int
           and recording["schema_version"] == SCHEMA_VERSION, "unsupported_recording")
    _check_source_identity(recording)
    _check(isinstance(recording.get("steps"), list) and len(recording["steps"]) <= MAX_STEPS, "bundle_step_limit")
    run = Trajectory.from_dict(recording)
    selection = manifest["selection"]
    _check(("raw" in recording) == selection["raw"] and isinstance(recording.get("raw", {}), dict), "bundle_selection_mismatch")
    _check(not ({"request_capture", "wait_capture"} & set(recording.get("raw", {}))), "bundle_selection_mismatch")
    _check((run.request_capture is not None) == selection["request_capture"]
           and (run.wait_capture is not None) == selection["wait_capture"], "bundle_selection_mismatch")
    _check(("review-notes.json" in archive.members) == selection["review_notes"], "bundle_selection_mismatch")
    note_data = _decode(archive.members["review-notes.json"], maximum=_MAX_NOTES) if selection["review_notes"] else None
    notes = None if note_data is None else validate_review_notes(run, _ReadReviewNotes(note_data, archive.input_sources))
    if notes is not None:
        assert note_data is not None
        descriptor = next(member for member in manifest["members"] if member["id"] == "review_notes")
        _check(descriptor["source_binding"] == note_data["source"], "bundle_notes_binding_mismatch")
    descriptors = [member for member in manifest["members"] if member["role"] == "artifact_preview"]
    artifacts = _BundleArtifacts(MappingProxyType(read_bundle_artifacts(run, descriptors, archive.members)))
    return manifest, recording, run, note_data, notes, artifacts


def read_analysis_bundle(source: bytes | str | PathLike[str]) -> AnalysisBundle:
    """Verify one selected archive atomically, without following any references."""
    from ._analysis_bundle_archive import BundleArchiveError, read_bundle_archive
    try:
        archive = read_bundle_archive(source)
        manifest, recording, run, note_data, notes, artifacts = _verified_bundle(archive)
        preview = _preview(manifest, run, recording, note_data, b"")
        preview["archive"] = {"sha256": archive.sha256, "byte_size": archive.byte_size}
        physical = {"sha256": archive.sha256, "byte_size": archive.byte_size, "integrity": "verified",
                    "authentication": "not_established", "members": preview["members"]}
        return AnalysisBundle._owned(archive.members["recording.json"], _json_bytes(manifest, maximum=262_144),
                                     _json_bytes(preview, maximum=1_048_576), _json_bytes(physical, maximum=262_144),
                                     notes, archive.input_sources, artifacts.previews)
    except BundleError:
        raise
    except (BundleArchiveError, ValueError, TypeError, KeyError, OverflowError, RecursionError, UnicodeError) as exc:
        raise BundleError(getattr(exc, "code", "invalid_bundle_components")) from None


def _open_verified_bundle(source: bytes | str | PathLike[str], *, archive_sha256: str) -> tuple[
    Trajectory, ReviewNotes | None, _BundleArtifacts,
]:
    """Replay the archive bytes a preview verified, without building that preview again.

    The selected file is read and hashed again. Other bytes raise
    ``source_changed`` before the recording is decoded.
    """
    from ._analysis_bundle_archive import BundleArchiveError, read_bundle_archive
    try:
        archive = read_bundle_archive(source)
        _check(archive.sha256 == archive_sha256, "source_changed")
        _manifest, _recording, run, _note_data, notes, artifacts = _verified_bundle(archive)
    except BundleError:
        raise
    except (BundleArchiveError, ValueError, TypeError, KeyError, OverflowError, RecursionError, UnicodeError) as exc:
        raise BundleError(getattr(exc, "code", "invalid_bundle_components")) from None
    object.__setattr__(run, "_artifact_input_sources", archive.input_sources)
    return run, notes, artifacts
