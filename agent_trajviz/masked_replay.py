"""A bounded canonical derivative of a trajectory with heuristic masking."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from ._redact import PLACEHOLDER, redact
from .errors import TrajVizError
from .insight.native_evidence import atif_metadata, field_evidence, get_field_evidence, is_copied_context, is_deterministic_step
from .insight.parser import _STEP_DEFAULTS, _TOOL_DEFAULTS
from .insight.request_capture import _URL_CREDENTIAL_KEYS, _URL_CREDENTIAL_SUFFIXES, _transport_name
from .review_extract import _owners, _restricted

if TYPE_CHECKING:
    from .api import Trajectory

FORMAT = "masked_replay"
MAX_STEPS = 10_000
MAX_NODES = 100_000
MAX_TEXT = 131_072
MAX_TEXT_TOTAL = 2_097_152
MAX_JSON_BYTES = 16_777_216
MAX_DEPTH = 24
_BASIS = "masked_canonical_replay"
_WARNINGS = (
    "This masked replay contains transformed text and local coordinates. Review the content before sharing.",
    "Recorded workflow clocks were rebased. Native captures, notes, artifacts, and source coordinates were omitted.",
)
_TOKEN_REQUIRED = ("total", "input", "output", "cache_read", "cache_write")
_TOKEN_OPTIONAL = ("reasoning", "context_window")
_TOKEN_LABELS = ("Total Tokens", "Input Tokens", "Output Tokens", "Cache Read", "Cache Write")
_TOOL_TIMES = ("time_start", "time_end", "time_created", "time_updated", "time_compacted")
_STEP_TIMES = ("time_created_ms", "time_completed_ms", "request_started_ms")
_LOCATOR_FIELDS = ("source_path", "cwd", "root")
_STEP_IDENTIFIERS = ("session_id", "parent_session_id", "thread_id", "agent", "parent_agent_id",
                     "message_id", "id", "parent_id", "model_id", "provider_id", "source_path", "cwd", "root")
_TOOL_IDENTIFIERS = ("tool_id", "part_id", "message_id", "session_id")
_VALUE_STATES = {"observed", "derived", "estimated", "partial"}
_ROLES = {"user", "assistant", "system", "tool", "compaction", "developer", "function", "unknown", "?"}
_KNOWN_TOOL_STATES = {"completed", "complete", "success", "succeeded", "error", "failure", "failed", "running",
                      "pending", "cancelled", "canceled", "interrupted", "unknown"}
_OMIT_KEYS = {
    "id", "source", "sourcepath", "sourceref", "sourcerefs", "provenance", "sha256", "origindigest", "sourcehash",
    "memberid", "jsonpointer", "rawindex", "toolcallindex", "stepindex", "sessionid", "parentsessionid", "threadid",
    "messageid", "agentid", "callid", "toolid", "traceid", "spanid", "requestid", "trajectoryid",
    "experimentid", "sourceid", "providerid", "modelid", "backendid", "cwd", "root", "directory",
    "path", "filepath", "absolutepath", "relativepath", "url", "uri", "file", "files", "media", "artifact", "artifacts",
    "attachment", "attachments", "artifactref", "artifacturi", "artifactpath", "audio", "video", "image", "images",
    "blob", "datauri", "dataurl",
    "raw", "capture", "requestcapture", "waitcapture", "reviewnotes", "importreport", "fieldevidence",
    "timestamp", "timestampticks", "timestampms", "timestampns", "timeunixnano", "starttimeunixnano", "endtimeunixnano",
    "createdat", "completedat", "updatedat", "timestart", "timeend", "timecreated", "timeupdated", "timecompacted",
    "timecreatedms", "timecompletedms", "requeststartedms",
}
_SECRET_KEYS = frozenset({
    "authorization", "proxyauthorization", "apikey", "token", "accesstoken", "refreshtoken", "authtoken",
    "bearertoken", "password", "passwd", "secret", "clientsecret", "privatekey", "accesskey", "credential",
    "credentials", "cookie", "setcookie",
})
_CONTROL = re.compile(r"[\ud800-\udfff]")
_NORMAL_KEY = re.compile(r"[._\-\s]+")
_ID_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:@\-]*")
_ID_SEGMENT = re.compile(r"[^.:@]+")
_ABSOLUTE_PATH = re.compile(
    r"""(?i)(?:\bfile://|\b[A-Z]:[\\/]|(?<![\w/])/(?:Users|home|tmp|private|var|Volumes|mnt|workspace|workspaces|root|opt|srv)/)[^\s<>"'\x60,;|()]+"""
)
_DATA_URI = re.compile(r"""(?i)\bdata:(?:image|audio|video|application)/[^\s<>"'\x60]+""")
_URL_PARAMETER = re.compile(r'''([?&#;]([A-Za-z0-9_.~%\-]{1,128})=)[^\s&#<>"'`\\]+''')
_MEDIA_TYPES = {
    "attachment", "audio", "document", "file", "image", "inputaudio", "inputfile", "inputimage",
    "outputaudio", "outputfile", "outputimage", "video",
}


class MaskedReplayError(TrajVizError, ValueError):
    """An export failed atomically without including original values in errors."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__("The masked replay could not be prepared.")


@dataclass(frozen=True)
class MaskedReplay:
    """Prepared in-memory bytes and body-free masking counts."""

    _payload: bytes = field(repr=False)
    step_count: int
    replacements: int
    omitted_fields: int

    def to_json_bytes(self) -> bytes:
        """Return the prepared canonical JSON bytes for saving or replay."""
        return self._payload


def _number(value: Any) -> bool:
    return type(value) in (float, int) and 0 <= value <= 2**53 - 1 and math.isfinite(value)


def _clock(value: Any) -> bool:
    return _number(value) and 0 < value <= 253_402_300_799_999


def _collection(value: Any) -> list:
    if not isinstance(value, list):
        return []
    if len(value) > MAX_NODES:
        raise MaskedReplayError("masked_replay_limit")
    return value


def _disallowed(owner: Mapping) -> bool:
    return any(_restricted(source) for source in _owners(owner))


def _inline_media(owner: Mapping) -> bool:
    kind = owner.get("type")
    if isinstance(kind, str) and _NORMAL_KEY.sub("", kind).casefold() in _MEDIA_TYPES:
        return True
    return any(isinstance(mime := owner.get(key), str) and mime.casefold().startswith(("image/", "audio/", "video/"))
               for key in ("mime_type", "mimeType", "media_type", "content_type"))


class _Mask:
    def __init__(self, run: Trajectory) -> None:
        self.replacements = 0
        self.omitted = 0
        self.characters = 0
        self.nodes = 0
        self.epoch: int | float | None = None
        self.identifiers: set[str] = set()
        self.lanes: dict[tuple[str, ...], int] = {}
        self.archive_members: dict[str, int] = {}
        locators: set[str] = set()
        locator_size = 0
        if isinstance(run.source, str) and 3 <= len(run.source) <= 4096:
            locators.add(run.source)
            locator_size = len(run.source)
        self._identifiers({"source_sha": run.sha256}, ("source_sha",))
        for step in run.steps:
            if not isinstance(step, dict):
                raise MaskedReplayError("invalid_masked_snapshot")
            self._identifiers(step, _STEP_IDENTIFIERS)
            for key in _LOCATOR_FIELDS:
                value = step.get(key)
                if (not isinstance(value, str) or not 3 <= len(value) <= 4096 or value in locators
                        or "/" not in value and "\\" not in value):
                    continue
                locator_size += len(value)
                if locator_size > MAX_TEXT:
                    raise MaskedReplayError("masked_replay_limit")
                locators.add(value)
            self._times(step, _STEP_TIMES)
            calls = _collection(step.get("tool_calls"))
            self._take(len(calls))
            for call in calls:
                if not isinstance(call, dict):
                    raise MaskedReplayError("invalid_masked_snapshot")
                self._identifiers(call, _TOOL_IDENTIFIERS)
                self._times(call, _TOOL_TIMES)
        self.locators = (re.compile("|".join(re.escape(locator) for locator in sorted(locators, key=lambda item: (-len(item), item))))
                         if locators else None)

    def _take(self, count: int = 1) -> None:
        self.nodes += count
        if self.nodes > MAX_NODES:
            raise MaskedReplayError("masked_replay_limit")

    def _identifiers(self, owner: Mapping, keys: tuple[str, ...]) -> None:
        for key in keys:
            value = owner.get(key)
            if isinstance(value, str) and 4 <= len(value) <= 512 and _ID_TOKEN.fullmatch(value):
                self.identifiers.add(value)

    def _times(self, owner: Mapping, keys: tuple[str, ...]) -> None:
        for key in keys:
            value = owner.get(key)
            if _clock(value) and (self.epoch is None or value < self.epoch):
                self.epoch = value

    def _text(self, value: str) -> str:
        if len(value) > MAX_TEXT or self.characters + len(value) > MAX_TEXT_TOTAL:
            raise MaskedReplayError("masked_replay_limit")
        if _CONTROL.search(value):
            raise MaskedReplayError("invalid_masked_snapshot")
        self.characters += len(value)
        for pattern, replacement in ((self.locators, "[REDACTED PATH]"), (_ABSOLUTE_PATH, "[REDACTED PATH]"),
                                     (_DATA_URI, "[REDACTED DATA URI]")):
            if pattern is not None:
                value, count = pattern.subn(replacement, value)
                self.replacements += count

        if self.identifiers:
            value = _ID_TOKEN.sub(self._identifier_text, value)
        value = _URL_PARAMETER.sub(self._url_parameter, value)
        value, count = redact(value)
        self.replacements += count
        if len(value) > MAX_TEXT:
            raise MaskedReplayError("masked_replay_limit")
        return value

    def _identifier_text(self, match: re.Match[str]) -> str:
        literal = match.group(0)
        candidate = literal.rstrip(".:@")
        if candidate in self.identifiers:
            self.replacements += 1
            return "[REDACTED ID]" + literal[len(candidate):]
        prefix, separator, suffix = candidate.partition(":")
        if separator and suffix in self.identifiers:
            self.replacements += 1
            return prefix + separator + "[REDACTED ID]" + literal[len(candidate):]

        def redact_segment(segment: re.Match[str]) -> str:
            token = segment.group(0)
            if token in self.identifiers:
                self.replacements += 1
                return "[REDACTED ID]"
            return token

        return _ID_SEGMENT.sub(redact_segment, literal) if any(char in literal for char in ".:@") else literal

    def _url_parameter(self, match: re.Match[str]) -> str:
        if _transport_name(unquote(match.group(2)), _URL_CREDENTIAL_KEYS, _URL_CREDENTIAL_SUFFIXES):
            self.replacements += 1
            return match.group(1) + PLACEHOLDER
        return match.group(0)

    def _tree(self, value: Any, depth: int = 0) -> Any:
        self._take()
        if depth > MAX_DEPTH:
            raise MaskedReplayError("masked_replay_limit")
        if isinstance(value, str):
            return self._text(value)
        if value is None or type(value) is bool:
            return value
        if type(value) in (float, int) and abs(value) <= 2**53 - 1 and math.isfinite(value):
            return value
        if isinstance(value, list):
            if len(value) > MAX_NODES - self.nodes:
                raise MaskedReplayError("masked_replay_limit")
            return [self._tree(item, depth + 1) for item in value]
        if isinstance(value, dict):
            if _disallowed(value) or _inline_media(value):
                self.omitted += 1
                return None
            if len(value) > MAX_NODES - self.nodes:
                raise MaskedReplayError("masked_replay_limit")
            output = {}
            for key, item in value.items():
                self._take()
                if not isinstance(key, str):
                    raise MaskedReplayError("invalid_masked_snapshot")
                if len(key) > MAX_TEXT:
                    raise MaskedReplayError("masked_replay_limit")
                keyword = _NORMAL_KEY.sub("", key).casefold()
                if keyword in _OMIT_KEYS:
                    self.omitted += 1
                    continue
                masked = self._text(key)
                if masked in output:
                    raise MaskedReplayError("masked_key_collision")
                if _transport_name(keyword, _SECRET_KEYS):
                    self.replacements += 1
                    output[masked] = PLACEHOLDER
                else:
                    output[masked] = self._tree(item, depth + 1)
            return output
        raise MaskedReplayError("invalid_masked_snapshot")

    def _clock_values(self, owner: Mapping, keys: tuple[str, ...]) -> dict:
        return {key: (owner[key] - self.epoch + 1 if self.epoch is not None and _clock(owner.get(key)) else None)
                for key in keys}

    def _tool(self, owner: dict, position: int, slot: int, *, withheld: bool) -> dict:
        hidden = withheld or _disallowed(owner)
        evidence = {}
        values = {}
        for fact, key in (("tool_inputs", "input"), ("tool_outputs", "output")):
            status = get_field_evidence(owner, fact, tool=True)["status"]
            value = owner.get(key)
            safe_value = (self._tree(value)
                          if not hidden and status in _VALUE_STATES and isinstance(value, (dict, list, str))
                          else None)
            if safe_value is not None:
                values[key] = safe_value
                evidence[fact] = field_evidence("partial", basis=_BASIS, reason="heuristically_masked_content")
            else:
                values[key] = {} if key == "input" else ""
                self.omitted += int(key in owner)
                evidence[fact] = _unavailable()
        duration_ms = owner.get("duration_ms")
        start, end = owner.get("time_start"), owner.get("time_end")
        if duration_ms is None and _clock(start) and _clock(end) and start <= end:
            duration_ms = end - start
        duration, evidence["duration"] = _numeric_field(owner, "duration", duration_ms, tool=True)
        status = owner.get("status")
        status = status if isinstance(status, str) and status in _KNOWN_TOOL_STATES else "unknown"
        observed = get_field_evidence(owner, "tool_outcomes", tool=True)["status"]
        evidence["tool_outcomes"] = (field_evidence(observed, basis=_BASIS)
                                     if status != "unknown" and observed in _VALUE_STATES else _unavailable())
        if evidence["tool_outcomes"]["status"] == "unavailable":
            status = "unknown"
        name = owner.get("tool_name")
        return {**_TOOL_DEFAULTS, "tool_name": self._text(name) if isinstance(name, str) else "Unknown tool",
                "tool_id": f"replay-call-{position}-{slot}", "type": "tool_call", "status": status,
                **values, **self._clock_values(owner, _TOOL_TIMES), "duration_ms": duration,
                "metadata": {"field_evidence": evidence}}

    def _text_parts(self, step: dict, *, withheld: bool) -> list[dict]:
        parts = _collection(step.get("parts"))
        self._take(len(parts))
        if withheld:
            self.omitted += len(parts)
            return []
        ready = []
        for part in parts:
            if (not isinstance(part, dict) or part.get("type") not in ("text", "reasoning", "compaction")
                    or not isinstance(part.get("text"), str) or _disallowed(part)):
                self.omitted += 1
                continue
            ready.append({"type": part["type"], "text": self._text(part["text"])})
        return ready

    def _lane(self, step: dict) -> int:
        marker = tuple(step[key] if isinstance(step.get(key), str) and len(step[key]) <= 4096 else ""
                       for key in ("session_id", "thread_id", "agent"))
        return self.lanes.setdefault(marker, len(self.lanes) + 1)

    def step(self, step: dict, position: int) -> dict:
        self._take()
        hidden = _disallowed(step)
        text = get_field_evidence(step, "text")
        # Legacy normalized snapshots have no field evidence; materialized
        # visibility flags still apply to each recorded part in that case.
        withheld = text["status"] not in _VALUE_STATES and text["basis"] != "unstamped_normalized_snapshot"
        parts = self._text_parts(step, withheld=hidden or withheld)
        calls = [self._tool(call, position, slot, withheld=hidden) for slot, call in enumerate(_collection(step.get("tool_calls")))]
        tokens = {}
        facts = {}
        source_tokens = step.get("tokens")
        for key in (*_TOKEN_REQUIRED, *_TOKEN_OPTIONAL):
            fact = "context" if key == "context_window" else f"tokens.{key}"
            original = source_tokens.get(key) if isinstance(source_tokens, dict) else None
            value, facts[fact] = _numeric_field(step, fact, original)
            if key in _TOKEN_REQUIRED or value is not None:
                tokens[key] = 0 if value is None else value
        duration, facts["duration"] = _numeric_field(step, "duration", step.get("duration"))
        facts["text"] = field_evidence("partial", basis=_BASIS, reason="heuristically_masked_content") if parts else _unavailable()
        lane = self._lane(step)
        role = step.get("role")
        if not isinstance(role, str):
            role = "?"
        elif role not in _ROLES:
            role = self._text(role)
        preview = next((part["text"][:500] for part in parts if part["type"] in ("text", "compaction")), "")
        copied, deterministic = is_copied_context(step), is_deterministic_step(step)
        record = {
            **_STEP_DEFAULTS, "index": position, "raw_index": position, "role": role,
            "id": f"replay-step-{position}", "session_id": f"replay-lane-{lane}",
            "agent": f"Replay lane {lane}", "is_sub_agent": step.get("is_sub_agent") is True,
            "parts": parts, "tool_calls": calls, "tool_call_count": len(calls),
            "error_count": sum(call["status"] in {"error", "failed", "failure"} for call in calls),
            "duration": duration, "tokens": tokens, "field_evidence": facts, "text_preview": preview,
            "_metrics_unavailable_fields": [label for key, label in zip(_TOKEN_REQUIRED, _TOKEN_LABELS, strict=True)
                                            if facts[f"tokens.{key}"]["status"] == "unavailable"],
            "_token_total_observed": facts["tokens.total"]["status"] in ("observed", "derived"),
            "has_reasoning": any(part["type"] == "reasoning" for part in parts),
            "is_compaction_checkpoint": step.get("is_compaction_checkpoint") is True,
            **self._clock_values(step, _STEP_TIMES),
        }
        if step.get("timing_source") == "model_request":
            record["timing_source"] = "model_request"
        # Keep usage exclusions and independent clocks with local aliases.
        member = atif_metadata(step).get("archive_member_id")
        atif: dict[str, Any] = {}
        if copied or deterministic:
            atif = {"is_copied_context": copied, **({"llm_call_count": 0} if deterministic else {})}
        if isinstance(member, str) and 0 < len(member) <= 4096:
            local = self.archive_members.setdefault(member, len(self.archive_members) + 1)
            atif["archive_member_id"] = f"replay-member-{local}"
        if atif:
            record["_atif"] = atif
        return record


def _unavailable() -> dict:
    return field_evidence("unavailable", basis=_BASIS, reason="omitted_or_not_recorded")


def _numeric_field(owner: dict, field: str, value: Any, *, tool: bool = False) -> tuple[Any, dict]:
    status = get_field_evidence(owner, field, tool=tool)["status"]
    if not _number(value) or status not in _VALUE_STATES:
        return None, _unavailable()
    return value, field_evidence(status, basis=_BASIS)


def prepare_masked_replay(run: Trajectory) -> MaskedReplay:
    """Return a canonical derivative for ordinary portable loading.

    Scan only bounded normalized structure. A collision or invalid retained
    value aborts before any bytes can be served. The derivative contains local
    steps and lane aliases, heuristic-masked content, and rebased time.
    """
    from .api import SCHEMA_VERSION, TRAJECTORY_TYPE, Trajectory

    if not isinstance(run, Trajectory) or not run.steps:
        raise MaskedReplayError("invalid_masked_snapshot")
    if len(run.steps) > MAX_STEPS:
        raise MaskedReplayError("masked_replay_limit")
    mask = _Mask(run)
    document = {
        "type": TRAJECTORY_TYPE, "schema_version": SCHEMA_VERSION, "format": FORMAT, "format_label": "Masked replay",
        "source": None, "sha256": None, "warnings": list(_WARNINGS), "tokens_estimated": bool(run.tokens_estimated),
        "steps": [mask.step(step, position) for position, step in enumerate(run.steps)],
    }
    payload = bytearray()
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for chunk in encoder.iterencode(document):
        payload.extend(chunk.encode("utf-8"))
        if len(payload) > MAX_JSON_BYTES:
            raise MaskedReplayError("masked_replay_limit")
    return MaskedReplay(bytes(payload), len(run.steps), mask.replacements, mask.omitted)
