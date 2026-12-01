"""Explicit redacted client JSON records bound to one canonical trajectory.

The profile preserves saved client body fields, not HTTP headers, credentials,
wire bytes, provider processing, or model attention. Omitted fields are unknown
and are never filled from a transcript. All data and references remain inert.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
import hashlib
from importlib.resources import files
import json
from os import PathLike
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .._json_contracts import SnapshotDigest, copy_json
from ..errors import TrajVizError
from .native_evidence import is_copied_context, is_deterministic_step

if TYPE_CHECKING:
    from ..api import Trajectory

PROFILE = "trajviz_client_json_v1"
CAPTURE_TYPE = "trajviz-client-json-capture"
MAX_BYTES = 8 * 1024 * 1024
MAX_NODES = 500_000
MAX_DEPTH = 32
MAX_REQUESTS = 10_000
MAX_STEPS = 100_000
BODY_FIELDS = ("system", "tools", "messages", "parameters")
_OPTIONAL = {"previous_request_id", "session_id", "agent_id", "branch_id", "model", "provider",
             "timestamp_ms", "response", "redacted_fields"}
_TRANSPORT_KEYS = {
    "headers", "httpheaders", "requestheaders", "authorization", "apikey", "xapikey",
    "accesstoken", "authtoken", "clientsecret", "cookie", "cookies", "authentication",
    "credentials", "auth", "password", "secret", "baseurl", "endpoint", "transport",
    "token", "secretkey", "accesskey", "authorizationheader",
}


class RequestCaptureError(TrajVizError, ValueError):
    """A fixed-message validation failure, without recorded body content."""

    def __init__(self, code: str = "invalid_request_capture"):
        self.code = code
        super().__init__("Invalid saved client request capture.")


def _check(condition: bool, code: str = "invalid_request_capture") -> None:
    if not condition:
        raise RequestCaptureError(code)


def _identifier(value: Any, maximum: int = 512) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= maximum and value == value.strip()
            and not any(ord(char) < 32 or ord(char) == 127 for char in value))


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _validate_unicode(value: Any) -> None:
    """Require Unicode scalar strings without rewriting recorded content.

    A valid escaped JSON surrogate pair is decoded into an astral scalar by
    the JSON reader. Remaining Python surrogate code points cannot be safely
    UTF-8 encoded and must not reach component hashes or dashboard output.
    The input is already copied/bounded JSON, so recursion is bounded too.
    """
    if isinstance(value, str):
        _check(not any(0xD800 <= ord(char) <= 0xDFFF for char in value), "invalid_unicode")
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_unicode(key)
            _validate_unicode(item)
    elif isinstance(value, list):
        for item in value:
            _validate_unicode(item)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _text(value: Any) -> str:
    return value if _identifier(value, 4096) else ""


def _context(step: Mapping[str, Any], position: int) -> tuple[Any, ...]:
    """Compare source contexts without converting malformed IDs to strings."""
    branch = _text(step.get("branch_id"))
    thread = _text(step.get("thread_id"))
    if thread:
        return "thread", thread, branch
    sid, parent = _text(step.get("session_id")), _text(step.get("parent_session_id"))
    parent_agent, agent = _text(step.get("parent_agent_id")), _text(step.get("agent"))
    path = _text(step.get("source_path"))
    child = step.get("is_sub_agent") is True or bool(parent_agent)
    if child and not agent and not (sid and parent and sid != parent):
        return "unknown_child", position
    return ("child" if child else "main", sid, parent_agent if child else "", agent if child else "", branch, path)


def _declared_lineage(row: dict[str, Any], step: Mapping[str, Any]) -> tuple[str, str, str]:
    actual = {"session_id": _text(step.get("session_id")), "branch_id": _text(step.get("branch_id")),
              "agent_id": _text(step.get("agent")) if step.get("is_sub_agent") is True or step.get("parent_agent_id") else ""}
    values = []
    for name, native in actual.items():
        declared = row.get(name)
        if declared is not None and native:
            _check(declared == native, "request_context_mismatch")
        values.append(declared if declared is not None else native)
    return values[0], values[1], values[2]


def request_capture_snapshot_sha256(run: Trajectory) -> str:
    """Hash canonical content without physical source labels or source I/O.

    The independent version namespace keeps this pin stable if another capture
    format evolves. Explicit attachments do not enter the canonical step hash.
    """
    if len(run.steps) > MAX_STEPS:
        raise RequestCaptureError("snapshot_limit")
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=RequestCaptureError)
    digest.add(["trajviz_request_capture_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in run.steps:
        _check(isinstance(step, Mapping), "invalid_snapshot")
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


@dataclass(frozen=True)
class RequestCapture:
    """Immutable validated document; direct construction validates too."""

    document: Mapping[str, Any] = field(repr=False)
    expected_snapshot_sha256: str
    steps: InitVar[Sequence[Mapping[str, Any]]]
    sha256: str = field(init=False)
    step_count: int = field(init=False)
    requests: tuple[Mapping[str, Any], ...] = field(init=False, repr=False)
    by_id: Mapping[str, Mapping[str, Any]] = field(init=False, repr=False)
    availability: Mapping[str, Mapping[str, str]] = field(init=False, repr=False)
    lineage_ids: Mapping[str, str] = field(init=False, repr=False)

    def __post_init__(self, steps: Sequence[Mapping[str, Any]]) -> None:
        try:
            _initialize(self, steps)
        except RequestCaptureError:
            raise
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            raise RequestCaptureError() from None

    @property
    def profile(self) -> str:
        return PROFILE

    @property
    def capture_id(self) -> str:
        return cast("str", self.document["capture_id"])

    def to_dict(self) -> dict[str, Any]:
        return cast("dict[str, Any]", _plain(self.document))


def _initialize(capture: RequestCapture, steps: Sequence[Mapping[str, Any]]) -> None:
    _check(_sha(capture.expected_snapshot_sha256), "invalid_snapshot_pin")
    _check(isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)) and 1 <= len(steps) <= MAX_STEPS)
    _check(isinstance(capture.document, Mapping))
    document = copy_json(capture.document, name="request capture", max_depth=MAX_DEPTH,
                         max_nodes=MAX_NODES, max_bytes=MAX_BYTES)
    _validate_unicode(document)
    _check(isinstance(document, dict) and set(document) == {
        "type", "schema_version", "profile", "capture_id", "source", "requests",
    })
    _check(document["type"] == CAPTURE_TYPE)
    _check(type(document["schema_version"]) is int and document["schema_version"] == 1
           and document["profile"] == PROFILE, "unsupported_request_capture_profile")
    _check(_identifier(document["capture_id"]))
    source = document["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(_sha(source["snapshot_sha256"]))
    _check(source["snapshot_sha256"] == capture.expected_snapshot_sha256, "capture_snapshot_mismatch")
    _check(type(source["step_count"]) is int and source["step_count"] == len(steps), "capture_step_count_mismatch")
    rows = document["requests"]
    _check(isinstance(rows, list) and 1 <= len(rows) <= MAX_REQUESTS)
    first_context: dict[tuple[Any, ...], int] = {}
    contexts: dict[int, tuple[Any, ...]] = {}
    for position, step in enumerate(steps):
        _check(isinstance(step, Mapping), "invalid_snapshot")
        context = _context(step, position)
        first_context.setdefault(context, position)
        contexts[position] = context
    seen: dict[str, dict[str, Any]] = {}
    identities: dict[str, tuple[Any, ...]] = {}
    availability: dict[str, dict[str, str]] = {}
    lineage_ids: dict[str, str] = {}
    for row in rows:
        _check(isinstance(row, dict) and {"request_id", "canonical_position", "body"} <= set(row)
               and not (set(row) - {"request_id", "canonical_position", "body"} - _OPTIONAL))
        request_id = row["request_id"]
        _check(_identifier(request_id))
        _check(request_id not in seen, "duplicate_request_id")
        position = row["canonical_position"]
        _check(type(position) is int and 0 <= position < len(steps), "invalid_request_position")
        step = steps[position]
        _check(step.get("role") == "assistant" and step.get("is_compaction_checkpoint") is not True
               and step.get("message_type") != "compaction" and not is_deterministic_step(dict(step))
               and not is_copied_context(dict(step)), "invalid_response_anchor")
        for name in ("previous_request_id", "session_id", "agent_id", "branch_id", "model", "provider"):
            if name in row:
                _check(_identifier(row[name], 4096 if name in {"session_id", "agent_id", "branch_id"} else 512))
        if "timestamp_ms" in row:
            _check(type(row["timestamp_ms"]) is int and 0 <= row["timestamp_ms"] <= 253_402_300_799_999)
        body = row["body"]
        _check(isinstance(body, dict) and not (set(body) - set(BODY_FIELDS)))
        redacted = row.get("redacted_fields", [])
        _check(isinstance(redacted, list) and len(redacted) <= 4
               and all(isinstance(name, str) and name in BODY_FIELDS for name in redacted))
        _check(len(set(redacted)) == len(redacted) and not (set(redacted) & set(body)), "conflicting_field_availability")
        if "system" in body:
            _check(isinstance(body["system"], str) or isinstance(body["system"], list)
                   and all(isinstance(block, dict) for block in body["system"]))
        for name in ("tools", "messages"):
            if name in body:
                _check(isinstance(body[name], list) and all(isinstance(value, dict) for value in body[name]))
        if "parameters" in body:
            params = body["parameters"]
            _check(isinstance(params, dict))
            _check(not any(key.strip().lower().replace("_", "").replace("-", "") in _TRANSPORT_KEYS for key in params),
                   "transport_metadata_not_allowed")
            if "model" in params and "model" in row:
                _check(params["model"] == row["model"], "conflicting_request_model")
        if "response" in row:
            response = row["response"]
            _check(isinstance(response, dict) and not (set(response) - {"response_id", "status_code", "finish_reason"}))
            for name in ("response_id", "finish_reason"):
                if name in response:
                    _check(_identifier(response[name]))
            if "status_code" in response:
                _check(type(response["status_code"]) is int and 100 <= response["status_code"] <= 599)
        identity = contexts[position], _declared_lineage(row, step)
        previous_id = row.get("previous_request_id")
        if previous_id is not None:
            _check(previous_id in seen, "unresolved_request_predecessor")
            _check(identities[previous_id] == identity, "cross_lineage_request_predecessor")
            _check(seen[previous_id]["canonical_position"] <= position, "future_request_predecessor")
        seen[request_id], identities[request_id] = row, identity
        availability[request_id] = {name: "recorded" if name in body else "redacted" if name in redacted else "unavailable"
                                    for name in BODY_FIELDS}
        context_identity = [capture.expected_snapshot_sha256, first_context[contexts[position]], identity[1]]
        lineage_ids[request_id] = "capture-context:" + hashlib.sha256(
            json.dumps(context_identity, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    frozen = _freeze(document)
    encoded = json.dumps(document, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    object.__setattr__(capture, "document", frozen)
    object.__setattr__(capture, "sha256", hashlib.sha256(encoded).hexdigest())
    object.__setattr__(capture, "step_count", len(steps))
    object.__setattr__(capture, "requests", frozen["requests"])
    object.__setattr__(capture, "by_id", MappingProxyType({row["request_id"]: row for row in frozen["requests"]}))
    object.__setattr__(capture, "availability", _freeze(availability))
    object.__setattr__(capture, "lineage_ids", MappingProxyType(lineage_ids))


def decode_request_capture(value: Mapping[str, Any], *, expected_snapshot_sha256: str,
                           steps: Sequence[Mapping[str, Any]]) -> RequestCapture:
    """Validate a copied saved document against exact canonical response rows."""
    return RequestCapture(value, expected_snapshot_sha256, steps)


def read_request_capture_file(source: str | PathLike[str]) -> Mapping[str, Any]:
    """Read one explicitly selected bounded local JSON document.

    URLs, directories, leaf symlinks, duplicate JSON keys and changing files
    fail with a fixed message. Reading does not attach or validate a capture;
    the caller must subsequently bind the document to its loaded snapshot.
    """
    from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes

    try:
        value = _decode_pricing_json(_load_local_bytes(source, max_bytes=MAX_BYTES))
    except PricingTermsError as exc:
        raise RequestCaptureError(exc.code) from None
    _check(isinstance(value, dict))
    _validate_unicode(value)
    return cast("dict[str, Any]", value)


def request_capture_schema() -> dict[str, Any]:
    """Read only the installed input schema, never a recorded source reference."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath(
        "schemas", "capture", "request_capture.schema.json").read_text(encoding="utf-8")))
