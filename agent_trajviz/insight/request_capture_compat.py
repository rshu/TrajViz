"""Recover the OpenCode request-capture pin before local source coordinates."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..api import Trajectory

_FOREGROUND_MARKERS = ("opencode_v2_foreground_subagent", "opencode_v2_foreground_subagent_resume")


class LegacyRequestCoordinatesError(ValueError):
    """The current recording cannot establish unambiguous legacy coordinates."""


def _require(condition: bool) -> None:
    if not condition:
        raise LegacyRequestCoordinatesError("Ambiguous legacy OpenCode source coordinates.")


def _refs(field: Any) -> Sequence[Any]:
    value = field.get("source_refs") if isinstance(field, Mapping) else None
    return value if isinstance(value, (tuple, list)) else []


def _field_ref(fields: Any, name: str) -> Mapping[str, Any]:
    refs = _refs(fields.get(name)) if isinstance(fields, Mapping) else []
    _require(len(refs) == 1 and isinstance(refs[0], Mapping))
    return refs[0]


def _project_fields(fields: Mapping, ref: Mapping, legacy: dict[str, Any]) -> dict:
    projected = {}
    for name, fact in fields.items():
        refs = _refs(fact)
        _require(len(refs) == 1 and refs[0] == ref)
        previous = {key: value for key, value in ref.items() if key != "json_pointer"}
        previous.update(legacy)
        projected[name] = {**fact, "source_refs": [previous]}
    return projected


def _previous_member(step: Mapping, member: Mapping) -> str | None:
    """Use the same unique path or session match as the pre-coordinate parser."""
    source = step.get("source_path")
    if isinstance(source, str) and source:
        name = source.split("!/", 1)[-1].replace("\\", "/")
        if name == member["name"]:
            return member["id"]
    session = step.get("session_id")
    return member["id"] if isinstance(session, str) and session and session == member["session_id"] else None


def _project_tool(
    call: Mapping, call_index: int, part_index: int, row_ref: Mapping, previous: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    metadata = call.get("metadata")
    tool_id = call.get("tool_id") or call.get("id")
    _require(isinstance(metadata, Mapping) and isinstance(tool_id, str) and bool(tool_id))
    fields = metadata.get("field_evidence")
    ref = _field_ref(fields, "tool_inputs")
    _require(all(ref.get(key) == row_ref.get(key) for key in
                 ("step_position", "workflow_index", "raw_index", "session_id", "message_id", "member_id")))
    _require(ref.get("tool_call_index") == call_index and ref.get("call_id") == tool_id)
    pointer, native_part = ref.get("json_pointer"), ref.get("part_index")
    row_pointer = row_ref["json_pointer"]
    shell = native_part is None and isinstance(metadata.get("opencode_v2_shell"), Mapping) and pointer == row_pointer
    _require(shell or (type(native_part) is int and native_part >= 0 and pointer in {
        f"{row_pointer}/content/{native_part}", f"{row_pointer}/parts/{native_part}",
    }))
    projected = dict(metadata)
    for marker in _FOREGROUND_MARKERS:
        if marker in projected:
            _require(projected[marker] is True and isinstance(metadata.get("opencode_v2_tool"), Mapping))
            del projected[marker]
    projected["field_evidence"] = _project_fields(fields, ref, {**previous, "part_index": part_index})
    return {**call, "metadata": projected}, pointer


def project_pre_coordinate_steps(run: Trajectory) -> Iterator[Mapping[str, Any]]:
    """Yield an exact legacy digest projection without modifying loaded evidence.

    This only undoes coordinates the new parser generated for an unambiguous
    local OpenCode recording. The caller must still match the complete legacy
    digest, salted with the source hash, to the attachment's declared pin.
    """
    _require(run.format == "opencode" and isinstance(run.sha256, str) and bool(run.sha256))
    members = [member for member in run.import_report.get("members", ())
               if isinstance(member, Mapping) and member.get("status") == "included" and member.get("role") != "container"]
    _require(len(members) == 1)
    member = members[0]
    _require(member.get("sha256") == run.sha256)
    used_rows: set[int] = set()
    for position, step in enumerate(run.steps):
        fields = step.get("field_evidence", {})
        refs = [ref for fact in fields.values() for ref in _refs(fact)] if isinstance(fields, Mapping) else []
        if not any(isinstance(ref, Mapping) and "json_pointer" in ref for ref in refs):
            _require("_opencode_legacy_raw_index" not in step and "_opencode_v2_native_parent" not in step)
            yield step
            continue

        raw_index = step.get("raw_index")
        legacy_index = step.get("_opencode_legacy_raw_index", raw_index)
        ref = _field_ref(fields, "text")
        _require(type(raw_index) is int and raw_index >= 0 and raw_index not in used_rows)
        _require(type(legacy_index) is int and legacy_index >= 0)
        _require(ref.get("step_position") == position and ref.get("raw_index") == raw_index and
                 ref.get("member_id") == member["id"] and ref.get("json_pointer") == f"/messages/{raw_index}")
        used_rows.add(raw_index)

        previous = {"raw_index": legacy_index, "member_id": _previous_member(step, member)}
        projected = dict(step)
        projected.pop("_opencode_legacy_raw_index", None)
        native_parent = projected.pop("_opencode_v2_native_parent", None)
        if native_parent is not None:
            _require(isinstance(native_parent, str) and native_parent and native_parent == step.get("parent_session_id"))
        projected["raw_index"] = legacy_index
        projected["field_evidence"] = _project_fields(fields, ref, previous)
        original_parts = step["parts"]
        parts = list(original_parts)
        part_slots: dict[str, list[int]] = {}
        for index, part in enumerate(original_parts):
            identifiers = {item for item in (part.get("tool_id"), part.get("id")) if isinstance(item, str) and item}
            for identifier in identifiers:
                part_slots.setdefault(identifier, []).append(index)
        calls = []
        pointers = set()
        for call_index, call in enumerate(step["tool_calls"]):
            call_id = call.get("tool_id") or call.get("id")
            slots = part_slots.get(call_id, ()) if isinstance(call_id, str) else ()
            _require(len(slots) == 1 and original_parts[slots[0]] == call)
            slot = slots[0]
            entry, pointer = _project_tool(call, call_index, slot, ref, previous)
            _require(pointer not in pointers)
            pointers.add(pointer)
            parts[slot] = entry
            calls.append(entry)
        projected.update(parts=parts, tool_calls=calls)
        yield projected
    _require(bool(used_rows))
