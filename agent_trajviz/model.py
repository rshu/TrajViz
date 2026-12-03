"""Typed views of the records a loaded trajectory is made of.

These are ``TypedDict`` descriptions of the plain dicts every loader produces,
so they cost nothing at runtime and work with code that already treats steps
as dicts. Every format fills the same keys; a value a format does not record is
empty (``""``, ``0``, ``None`` or ``[]``) rather than missing, except where noted.
"""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict


class SourceRef(TypedDict, total=False):
    """Coordinates of recorded evidence in a loaded snapshot.

    ``step_position`` indexes the loaded rows. ``workflow_index`` is present
    only when that native Workflow identifier is unambiguous. Native message,
    call and member identities are optional; a reference never grants access
    to a local path or proves that source bytes still match the recording.
    """

    step_position: int
    workflow_index: int | None
    session_id: str | None
    thread_id: str
    message_id: str | None
    raw_index: int | None
    part_index: int | None
    tool_call_index: int | None
    call_id: str | None
    member_id: str | None
    #: Native document scope, independent of a reused or absent session id.
    trajectory_id: str | None
    #: RFC 6901 pointer into the saved JSON document; never a path to open.
    json_pointer: str


class FieldEvidence(TypedDict):
    """How a field is known, separately from its numeric or textual value.

    An observed zero differs from an unavailable field. Derived and estimated
    values describe computations, not direct observations. References point
    to the recording; ``basis`` and ``reason`` explain that distinction.
    """

    status: Literal["observed", "derived", "estimated", "partial", "unavailable", "unknown"]
    basis: str
    reason: str | None
    source_refs: list[SourceRef]


class AdapterInfo(TypedDict):
    """The adapter implementation and callback contract used at import time.

    ``version`` is the adapter's own revision, not the coding agent version.
    A legacy plugin without a declared revision reports ``None``.
    """

    id: str
    version: str | None
    api_version: int
    dialect: str | None


class ImportSource(TypedDict):
    """Identity retained from the loaded artifact, without a fresh disk check."""

    format: str
    sha256: str | None
    identity_basis: Literal["loaded_snapshot"]
    container: Literal["file", "archive", "memory"]


class ImportMember(TypedDict):
    """One included or explicitly skipped member of the selected import.

    ``name`` is a display name, never a path to open. Digests and byte counts
    describe the exact consumed buffers where retained; unknown values stay
    ``None``. ``records`` counts source records, not normalized steps.
    """

    id: str
    role: Literal["parent", "child", "manifest", "data", "container"]
    name: str
    sha256: str | None
    byte_size: int | None
    session_id: str | None
    parent_id: str | None
    records: int | None
    status: Literal["included", "skipped"]
    reason: str | None


class ImportRecordCounts(TypedDict):
    """Source counts and current loaded-row count; their difference is not loss.

    ``normalized`` counts the current snapshot's steps, including a deliberately
    selected subset. Saved source counts still describe the original import.
    """

    read: int | None
    normalized: int
    skipped: int | None


class AdapterDeclarations(TypedDict):
    """Inert plugin declarations, kept separate from measured evidence.

    Metadata and provenance contain finite JSON values. Capabilities do not
    authorize filesystem discovery, model calls or other runtime actions.
    """

    basis: Literal["adapter_declared", "unspecified"]
    capabilities: list[str]
    metadata: dict[str, Any]
    provenance: dict[str, Any]


class ImportReport(TypedDict):
    """Versioned provenance of one selected import and its adapter.

    The report survives a portable export without the original source files.
    It records known omissions and declarations; it does not certify capture
    completeness, exhaustive mapping or current filesystem integrity. A very
    large import lists every included member, up to 5,000, and at most 1,000
    skipped members, and counts any rows it leaves out in ``members_omitted``.
    """

    schema_version: int
    adapter: AdapterInfo
    source: ImportSource
    members: list[ImportMember]
    #: Present only when rows were left out: ``included`` and ``skipped`` counts.
    members_omitted: NotRequired[dict[str, int]]
    record_counts: ImportRecordCounts
    declarations: AdapterDeclarations
    warnings: list[str]
    unsupported_fields: list[str]
    capture_complete: None
    mapping_complete: None
    limitations: list[str]


class TokenUsage(TypedDict, total=False):
    """Token counts of one step, as the export reported them.

    Formats nest these differently (Codex counts cache reads inside ``input``;
    some models count ``reasoning`` inside ``output``). ``total`` is the step's
    reported total and every field is counted once in it.
    """

    total: int
    input: int
    output: int
    reasoning: int
    cache_read: int
    cache_write: int
    #: Explicit context-window occupancy, for formats that record it.
    context_window: int
    #: Largest single request of a step that merged several model responses.
    prompt_peak: int
    prompt_peak_cache_read: int


class ToolCall(TypedDict, total=False):
    """One tool invocation inside a step."""

    tool_name: str
    tool_id: str
    type: str
    title: str
    status: str
    input: dict[str, Any]
    output: str
    error: str | None
    error_type: str | None
    metadata: dict[str, Any]
    duration_ms: int | None
    time_start: int | None
    time_end: int | None
    time_created: int | None
    time_updated: int | None
    time_compacted: int | None
    message_id: str
    part_id: str
    session_id: str


class Step(TypedDict, total=False):
    """One normalized step (a user, assistant or tool-result message)."""

    index: int
    raw_index: int
    #: Source file (or archive member) that raw_index refers to, when recorded.
    source_path: str
    role: str
    text_preview: str
    parts: list[dict[str, Any]]
    tool_calls: list[ToolCall]
    tool_call_count: int
    error_count: int
    tokens: TokenUsage
    #: Source presence and derivation, independent of normalized placeholder values.
    field_evidence: dict[str, FieldEvidence]
    has_reasoning: bool
    finish: str
    duration: float | None
    #: Whether duration is an enclosing step interval or model generation only.
    timing_source: str
    time_created_ms: int | None
    time_completed_ms: int | float | None
    #: When the model request began, if earlier than the first saved block.
    request_started_ms: int | float
    model_id: str
    provider_id: str
    agent: str
    #: Adapter-scoped document lane when native session identifiers are reused.
    thread_id: str
    #: Whether this step belongs to a sub-agent.
    is_sub_agent: bool
    session_id: str
    parent_session_id: str
    #: Native Claude child identity; children can share their parent's session_id.
    parent_agent_id: str
    session_depth: int | None
    session_title: str
    message_id: str
    message_type: str
    id: str
    parent_id: str
    mode: str
    cwd: str
    root: str
    summary: bool | dict[str, Any]
    is_compaction_checkpoint: bool
    compaction_reason: str
    #: Original telemetry context and observed-field coverage, when imported.
    _otel: dict[str, Any]
    #: Bounded monetary observations carried from a named native source profile.
    _charge_evidence: dict[str, Any]
    #: Preserved evidence for model identity on a supported native assistant row.
    _pricing_identity: dict[str, Any]
