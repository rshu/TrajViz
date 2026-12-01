"""Exact saved-client content counts, without transcript or provider inference."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .context_lifetime import _recorded_components, build_context_lifetime
from .prompt_components import _hash
from .request_capture import _plain

if TYPE_CHECKING:
    from ..api import Trajectory

_FIELDS = ("system", "tools", "messages")


def _empty() -> dict[str, Any]:
    return {
        "status": "unavailable", "comparison": [], "previous_position": None, "checkpoints": [],
        "total_checkpoints": 0, "checkpoint_status": "no_predecessor", "repeated": [],
        "cache_annotations": {
            "status": "unavailable", "present": None, "count": None,
            "protocol_support": "unknown", "reason": "capture_profile_has_no_cache_annotation_contract",
        },
    }


def recorded_context_content(
    run: Trajectory, detail: object, *, lifetime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize one inspector-selected, currently bound client request.

    Counts compare exact saved JSON values, including duplicate multiplicity,
    along the explicit predecessor only. Equal values do not establish stable
    component identity. Checkpoints retain the existing lifetime ownership
    qualification and its bounded preview; they do not establish semantic loss
    or a causal reason for a change.

    The selected request is read from the validated capture, never from the
    inspector's projected bodies or the trajectory transcript. Duplicate counts
    cover the full selected field within the capture's byte/node limits and
    emit at most three rows. The generic client profile does not declare cache
    annotation semantics, so neither absence nor provider support is inferred.

    ``lifetime`` is an internal result from the same fresh view, not imported
    evidence. Its selection must match the currently validated capture before
    it can replace a second lifetime computation.
    """
    result = _empty()
    if (not isinstance(detail, Mapping) or detail.get("capture_basis") != "recorded_client_json"
            or detail.get("evidence") != "captured"):
        return result
    identifier, position = detail.get("id"), detail.get("step_position")
    if not isinstance(identifier, str) or type(position) is not int:
        return result
    capture = run._bound_request_capture()
    if capture is None:
        return result
    selected = capture.by_id.get(identifier)
    if selected is None or selected["canonical_position"] != position:
        return result

    reference = lifetime.get("selected_request") if isinstance(lifetime, dict) else None
    if not (isinstance(reference, Mapping) and reference.get("request_id") == identifier
            and type(reference.get("step_position")) is int and reference["step_position"] == position):
        lifetime = build_context_lifetime(run, request_id=identifier)
    assert lifetime is not None
    previous = lifetime["previous_request"]
    repeated = []
    for field in _FIELDS:
        if capture.availability[identifier][field] != "recorded":
            continue
        # Do not use the lifetime component preview: it can omit duplicates
        # beyond its 200 displayed groups while preserving exact comparison.
        counts = Counter(_hash(_plain(value)) for value in _recorded_components(selected, field))
        groups = sum(copies > 1 for copies in counts.values())
        if groups:
            repeated.append({"field": field, "component_groups": groups,
                             "extra_copies": sum(copies - 1 for copies in counts.values() if copies > 1)})
    result.update(
        status="recorded", comparison=[dict(row) for row in lifetime["comparison"]],
        previous_position=previous["step_position"] if previous is not None else None,
        checkpoints=[row["step_position"] for row in lifetime["checkpoints"]],
        total_checkpoints=lifetime["total_checkpoints"], checkpoint_status=lifetime["checkpoint_status"],
        repeated=repeated,
    )
    return result
