"""Versioned, JSON-ready contracts for the local session library."""
from __future__ import annotations

import copy
from datetime import datetime
import math
import re
from typing import Any, TypedDict

from ..errors import TrajVizError
from ..model import SourceRef


class LibraryError(TrajVizError, ValueError):
    """A library operation could not complete; ``code`` is machine readable."""

    def __init__(self, message: str, *, code: str = "invalid_input") -> None:
        super().__init__(message)
        self.code = code


class LibraryEntry(TypedDict):
    schema_version: int
    id: str
    root_id: str
    relative_source: str
    selector: str | None
    revision: str | None
    origin_sha256: str | None
    source_sha256: str | None
    physical_digest: str | None
    status: str
    format: str | None
    title: str
    models: list[str]
    providers: list[str]
    agents: list[str]
    native_session_ids: list[str]
    project: str
    source_time: dict[str, Any]
    indexed_at: str | None
    indexing: dict[str, Any]
    summary: dict[str, Any]
    match_metadata: dict[str, str]
    warnings: list[str]


class IndexReport(TypedDict):
    schema_version: int
    generation: int
    complete: bool
    counts: dict[str, int]
    roots: list[dict[str, Any]]
    entries: list[dict[str, Any]]
    warnings: list[str]
    limits: dict[str, int]


class SearchPage(TypedDict):
    schema_version: int
    generation: int
    query: dict[str, Any]
    complete: bool
    total_matches: int | None
    facets: dict[str, list[dict[str, Any]]]
    items: list[dict[str, Any]]
    next_cursor: str | None
    coverage: dict[str, Any]


class CohortManifest(TypedDict):
    type: str
    schema_version: int
    id: str
    name: str
    created_at: str
    index_generation: int
    query: dict[str, Any]
    match_fields: list[str]
    members: list[dict[str, Any]]
    matching: dict[str, Any]
    coverage: dict[str, Any]


MATCH_FIELDS = frozenset({"task_id", "dataset", "repo_revision", "experiment_id", "variant_id", "trial_id"})
TRIAL_MATCH_FIELDS = ("dataset", "task_id", "repo_revision", "experiment_id", "trial_id")
TRIAL_METRICS = ("tokens", "cached_input", "session_duration_ns")
TRIAL_REQUEST_LIMIT = 64
TRIAL_REQUEST_STATUSES = ("same_text", "changed_text", "text_unavailable", "baseline_only", "candidate_only")
TRIAL_WORK_FIELDS = {
    "repository": ("change_attempts", "fragment_pairs", "hunks"),
    "verification": ("test_runs", "matched_results", "revision_bound_runs"),
}
TRIAL_COMPARISON_LIMIT = 20
TRIAL_EVIDENCE_LIMIT = 10
TRIAL_STRATEGY_ACTION_LIMIT = 512
TRIAL_STRATEGY_PAGE_LIMIT = 40
DEFAULT_LIMITS = {
    "max_files": 10_000, "max_directories": 20_000, "max_depth": 12,
    "max_total_bytes": 512 * 1024 * 1024, "max_text_bytes": 2 * 1024 * 1024,
    "max_chunk_bytes": 16 * 1024, "max_db_bytes": 1024 * 1024 * 1024,
}


def checked_limits(value: dict[str, Any] | None) -> dict[str, int]:
    limits = dict(DEFAULT_LIMITS)
    for key, number in (value or {}).items():
        if key not in limits or type(number) is not int or number <= 0:
            raise LibraryError("Library limits must be known positive integer values.")
        limits[key] = number
    if limits["max_chunk_bytes"] < 4:
        raise LibraryError("max_chunk_bytes must be at least four bytes.")
    return limits


def library_schema(name: str) -> dict[str, Any]:
    """Return one independent standalone library JSON Schema."""
    if name not in _SCHEMAS:
        raise KeyError(name)
    return copy.deepcopy(_SCHEMAS[name])


def library_schemas() -> dict[str, dict[str, Any]]:
    """The collection schemas for indexing, cohorts, and matched comparisons."""
    return copy.deepcopy(_SCHEMAS)


def _schema(title: str, required: list[str], properties: dict[str, Any]) -> dict[str, Any]:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": title,
            "type": "object", "required": required, "properties": {
                "schema_version": {"const": 1}, **properties}, "additionalProperties": False}


_S = {"type": "string"}
_N = {"type": ["string", "null"]}
_O = {"type": "object"}
_A = {"type": "array", "items": {"type": "object"}}
_SS = {"type": "array", "items": _S}
_SCHEMAS = {
    "library_entry": _schema("Library entry", list(LibraryEntry.__required_keys__), {
        "id": _S, "root_id": _S, "relative_source": _S, "selector": _N, "revision": _N,
        "origin_sha256": _N, "source_sha256": _N, "physical_digest": _N,
        "status": _S, "format": _N, "title": _S, "models": _SS,
        "providers": _SS, "agents": _SS, "native_session_ids": _SS, "project": _S, "source_time": _O,
        "indexed_at": _N, "indexing": _O, "summary": _O, "match_metadata": _O, "warnings": _SS,
    }),
    "library_index_report": _schema("Library index report", list(IndexReport.__required_keys__), {
        "generation": {"type": "integer", "minimum": 0}, "complete": {"type": "boolean"},
        "counts": _O, "roots": _A, "entries": _A, "warnings": _SS, "limits": _O,
    }),
    "library_search_page": _schema("Library search page", list(SearchPage.__required_keys__), {
        "generation": {"type": "integer", "minimum": 0}, "query": _O, "complete": {"type": "boolean"},
        "total_matches": {"type": ["integer", "null"], "minimum": 0}, "facets": _O,
        "items": _A, "next_cursor": _N, "coverage": _O,
    }),
    "library_cohort_manifest": _schema("Pinned library cohort", list(CohortManifest.__required_keys__), {
        "type": {"const": "agent-trajviz.cohort"}, "id": _S, "name": _S, "created_at": _S,
        "index_generation": {"type": "integer", "minimum": 0}, "query": _O,
        "match_fields": _SS, "members": _A, "matching": _O, "coverage": _O,
    }),
}

# These standalone schemas validate collection contracts independently of the
# single-run view catalog. In particular, imported cohort data stays bounded
# data and never acquires authority through an unknown nested property.
_COUNT = {"type": "integer", "minimum": 0}
_DIGEST = {"type": "string", "pattern": "[0-9a-f]{64}"}
_UUID = {"type": "string", "pattern": "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"}
_SHORT = {"type": "string", "minLength": 1, "maxLength": 512}
_NULL_TIME = {"type": ["string", "null"], "format": "date-time"}


def _object(properties: dict[str, Any], required: list[str] | None = None,
            additional: bool | dict[str, Any] = False) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": sorted(required if required is not None else properties),
            "additionalProperties": additional}


def _array(items: dict[str, Any], maximum: int = 500) -> dict[str, Any]:
    return {"type": "array", "items": items, "maxItems": maximum}


_SOURCE_TIME = _object({"started_at": _NULL_TIME, "finished_at": _NULL_TIME,
                       "basis": {"enum": ["recorded", "unknown"]}})
_INDEXING = _object({"enabled": {"type": "boolean"}, "profile": _SHORT,
    "indexed_bytes": _COUNT, "eligible_bytes": {"type": ["integer", "null"], "minimum": 0},
    "omitted_bytes": {"type": ["integer", "null"], "minimum": 0}, "text_complete": {"type": "boolean"},
    "preview_only": {"type": "boolean"}, "chunks": _COUNT, "include_family": {"type": "boolean"},
    "capture_policy": {"enum": ["root", "pinned"]}, "text_policy": _DIGEST,
    "policy_restriction": {"type": "boolean"},
    "limits": _object({key: {"type": "integer", "minimum": 1} for key in ("max_text_bytes", "max_chunk_bytes")})},
    ["enabled", "profile", "indexed_bytes", "omitted_bytes", "text_complete"])
_MATCH_METADATA = _object({key: _SHORT for key in sorted(MATCH_FIELDS)}, [])
_ADAPTER = _object({key: {"type": ["string", "null"], "maxLength": 512}
                    for key in ("id", "version", "dialect")})
_FILE = _object({"relative_path": {"type": "string", "minLength": 1, "maxLength": 4096},
                 "sha256": _DIGEST, "byte_size": _COUNT})
_RECEIPT = _object({"physical_digest": _DIGEST, "selector": _N,
    "selected": _object({"kind": {"enum": ["file", "directory"]},
        "sha256": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"},
        "byte_size": {"type": ["integer", "null"], "minimum": 0}}),
    "consumed": _array(_FILE, 10000), "adapter": _ADAPTER})
_SOURCE_REF = _object({key: {"type": ["string", "integer", "null"]}
                       for key in SourceRef.__annotations__}, [])
_HIT_REF = _object({"step_position": _COUNT, "workflow_index": {"type": ["integer", "null"]},
    "part_index": {"type": ["integer", "null"], "minimum": 0}, "text_offset": _COUNT,
    "source_refs": _array(_SOURCE_REF, 1000), "json_pointer": _N, "trajectory_id": _N},
    ["step_position", "workflow_index", "part_index", "text_offset", "source_refs"])
_HIT_REF["properties"]["omitted_source_refs"] = _COUNT
_ENTRY_PROPERTIES = _SCHEMAS["library_entry"]["properties"]
_ENTRY_PROPERTIES.update({"id": _UUID, "root_id": _UUID,
    "revision": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"},
    "origin_sha256": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"},
    "source_sha256": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"},
    "physical_digest": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"},
    "status": {"enum": ["ready", "changed_since_index", "source_missing", "source_unreadable", "scope_unavailable",
                         "parse_failed", "size_limited", "not_checked", "family_member"]},
    "source_time": _SOURCE_TIME, "indexing": _INDEXING, "match_metadata": _MATCH_METADATA,
    "indexed_at": _NULL_TIME,
    "summary": _object({"steps": _COUNT, "runtime_steps": _COUNT, "tool_calls": _COUNT}, [])})
_MEMBER = _object({"entry_id": _UUID, "revision": _DIGEST,
    "locator": {"type": "string", "minLength": 1, "maxLength": 4096}, "selector": _N,
    "root_label": _SHORT, "include_family": {"type": "boolean"}, "metadata": _MATCH_METADATA,
    "metadata_basis": _object({key: {"enum": ["user_declared"]} for key in sorted(MATCH_FIELDS)}, []),
    "source_receipt": _RECEIPT})
_MEMBER["properties"]["root_id"] = _UUID
_QUERY = _object({"text": {"type": "string", "maxLength": 512}, "filters": _O,
                  "hash": _DIGEST, "effective_mode": {"enum": ["fts5_trigram", "bounded_literal"]}}, [])
_MATCHING = _object({"eligible": _COUNT, "matched": _COUNT, "unmatched": _COUNT,
    "missing_metadata": _array(_object({"entry_id": _UUID, "missing_fields": _array({"enum": sorted(MATCH_FIELDS)}, 6)})),
    "conflicts": _array(_object({"keys": _MATCH_METADATA, "variant_id": _S, "entry_ids": _array(_UUID)})),
    "groups": _array(_object({"keys": _MATCH_METADATA, "entry_ids": _array(_UUID),
        "variant_counts": _object({}, [], _COUNT), "matched": {"type": "boolean"}})),
    "possible_duplicates": _array(_array(_UUID)), "unknown_outcomes": _COUNT, "basis": _S})
_SCHEMAS["library_cohort_manifest"]["properties"].update({
    "id": _UUID, "name": _SHORT, "created_at": {"type": "string", "format": "date-time"},
    "query": _QUERY, "members": {**_array(_MEMBER), "minItems": 1},
    "match_fields": {**_array({"enum": sorted(MATCH_FIELDS)}, 6), "minItems": 1, "uniqueItems": True},
    "matching": _MATCHING, "coverage": _object({"query_complete": {"const": True}, "pinned": {"const": True}}),
})
_SCHEMAS["library_search_page"]["properties"].update({"query": _QUERY,
    "items": _array(_object({"entry": _SCHEMAS["library_entry"], "entry_id": _UUID,
        "revision": {"type": ["string", "null"], "pattern": "[0-9a-f]{64}"}, "status": _ENTRY_PROPERTIES["status"],
        "hits": _array(_object({"step_position": _COUNT, "part_index": {"type": ["integer", "null"], "minimum": 0},
            "source_ref": _HIT_REF, "excerpt": _S}), 5)}), 100),
    "facets": _object({key: _array(_object({"value": _N, "count": _COUNT}), 100000)
                        for key in ("format", "model", "provider", "agent", "project", "status")}, []),
    "coverage": _object({"eligible_entries": _COUNT, "metadata_only_entries": _COUNT, "text_scope": _S,
        "include_inherited": {"type": "boolean"}, "freshness": _S, "reason": _S}, ["text_scope"]),
})
_SCHEMAS["library_index_report"]["properties"].update({
    "counts": _object({key: _COUNT for key in ("enumerated", "ready", "unchanged", "updated", "missing", "skipped", "not_checked")}),
    "entries": _array(_object({"entry_id": _UUID, "status": _S, "changed": {"type": "boolean"}}, ["entry_id", "status"]), 100000),
    "limits": _object({key: {"type": "integer", "minimum": 1} for key in DEFAULT_LIMITS}),
})
_TRIAL_PIN = _object({"entry_id": _UUID, "revision": _DIGEST, "locator": _MEMBER["properties"]["locator"],
                      "include_family": {"type": "boolean"}})
_TRIAL_QUANTITY = _object({"value": {"type": ["number", "null"], "minimum": 0}, "basis": _S, "status": _S,
    "eligible": _COUNT, "known": _COUNT, "partial": _COUNT, "complete": {"type": "boolean"}})
_OUTCOME_UNKNOWN = {"const": "not_established"}
_TRIAL_RUN = _object({"format": _S, "steps": _COUNT, "copied_steps_excluded": _COUNT, "missing_child_captures": _COUNT,
    "measurements": _object({metric: _TRIAL_QUANTITY for metric in TRIAL_METRICS}),
    **{category: _object({key: _COUNT for key in keys}) for category, keys in TRIAL_WORK_FIELDS.items()},
    "official_outcome": _OUTCOME_UNKNOWN})
_TRIAL_SIDE = _object({"pin": _TRIAL_PIN, "status": _S, "recorded": {**_TRIAL_RUN, "type": ["object", "null"]}})
_TRIAL_NUMBER = {"type": ["number", "null"]}
_TRIAL_DELTA = _object({"value": _TRIAL_NUMBER, "known_subtotal_delta": _TRIAL_NUMBER,
    "status": {"enum": ["complete_recorded_pair", "source_unavailable", "unavailable", "mismatched_timing_basis",
                        "non_elapsed_timing_basis", "incomplete_coverage"]}})
_TRIAL_DISTRIBUTION = _object({
    "eligible": _COUNT, "included": _COUNT, "excluded": _COUNT,
    "minimum": _TRIAL_NUMBER, "median": _TRIAL_NUMBER, "maximum": _TRIAL_NUMBER,
    "direction_counts": _object({key: _COUNT for key in ("lower", "same", "higher")}),
    "median_without_one_pair": {
        **_object({"minimum": {"type": "number"}, "maximum": {"type": "number"}}),
        "type": ["object", "null"],
    },
}, ["eligible", "included", "excluded", "minimum", "median", "maximum"])
_TRIAL_EXCLUSION = _object({"pin": _TRIAL_PIN,
    "reason": {"enum": ["missing_metadata", "other_variant", "ambiguous_slot", "missing_peer", "possible_duplicate",
                        "mismatched_family_scope"]},
    "missing_fields": _array({"enum": sorted(MATCH_FIELDS)}, 6)})
_TRIAL_REQUEST_POSITION = {"type": ["integer", "null"], "minimum": 0}
_TRIAL_REQUEST_COMPARISON = _object({
    "baseline_count": _COUNT, "candidate_count": _COUNT, "omitted_rows": _COUNT,
    "counts": _object({status: _COUNT for status in TRIAL_REQUEST_STATUSES}),
    "rows": _array(_object({"baseline_position": _TRIAL_REQUEST_POSITION, "candidate_position": _TRIAL_REQUEST_POSITION,
                           "status": {"enum": list(TRIAL_REQUEST_STATUSES)}}), TRIAL_REQUEST_LIMIT),
})
_TRIAL_WORK_CHANGES = _object({
    category: _object({key: {"type": "integer"} for key in keys}) for category, keys in TRIAL_WORK_FIELDS.items()
})
_TRIAL_PAIR = _object({
    "keys": _object({key: _SHORT for key in TRIAL_MATCH_FIELDS}), "baseline": _TRIAL_SIDE, "candidate": _TRIAL_SIDE,
    "deltas": _object({metric: _TRIAL_DELTA for metric in TRIAL_METRICS}),
    "request_comparison": {**_TRIAL_REQUEST_COMPARISON, "type": ["object", "null"]},
    "recorded_work_changes": {**_TRIAL_WORK_CHANGES, "type": ["object", "null"]},
}, ["baseline", "candidate", "deltas", "keys"])
_TRIAL_PROPERTIES = {"cohort_id": _UUID, "cohort_name": _SHORT, "baseline": _SHORT, "candidate": _SHORT,
    "match_fields": {"const": list(TRIAL_MATCH_FIELDS)},
    "rows": _array(_TRIAL_PAIR, TRIAL_COMPARISON_LIMIT),
    "window": _object({"offset": _COUNT, "limit": {"type": "integer", "minimum": 1, "maximum": TRIAL_COMPARISON_LIMIT},
        "total_pairs": _COUNT, "returned": _COUNT, "next_offset": {"type": ["integer", "null"], "minimum": 0}}),
    "coverage": _object({"pinned_members": _COUNT, "eligible_pairs": _COUNT, "excluded_members": _array(_TRIAL_EXCLUSION)}),
    "distribution_scope": {"const": "current_window_complete_recorded_pairs"},
    "distributions": _object({metric: _TRIAL_DISTRIBUTION for metric in TRIAL_METRICS}),
    "limits": _object({key: _OUTCOME_UNKNOWN for key in ("statistical_independence", "causal_effect", "official_outcome")})}
_SCHEMAS["library_trial_comparison"] = _schema("Library matched trial comparison", ["schema_version", *_TRIAL_PROPERTIES], _TRIAL_PROPERTIES)
_EVIDENCE_COORDINATE = {"type": ["integer", "null"]}
_EVIDENCE_REF = {**_object({
    "step_position": _COUNT,
    **{key: _EVIDENCE_COORDINATE for key in ("workflow_index", "part_index", "tool_call_index", "raw_index")},
}), "type": ["object", "null"]}
_EVIDENCE_PATH = {"type": "string", "maxLength": 512}
_EVIDENCE_FRAGMENT = _object({
    "kind": {"enum": ["replace", "write", "patch_hunk"]},
    "path": {**_EVIDENCE_PATH, "type": ["string", "null"]},
    "complete": {"type": "boolean"}, "preview_truncated": {"type": "boolean"},
    **{key: {"type": ["string", "null"], "maxLength": 512} for key in ("old_text", "new_text")},
    **{key: _EVIDENCE_COORDINATE for key in ("old_start", "old_count", "new_start", "new_count")},
})
_EVIDENCE_EDIT = {**_object({
    "action": {"enum": ["edit", "write", "patch"]}, "status": {"enum": ["succeeded", "failed", "unknown"]},
    "paths": _array(_EVIDENCE_PATH, 32), "paths_truncated": {"type": "boolean"},
    "fragments": _array(_EVIDENCE_FRAGMENT, 4), "fragments_truncated": {"type": "boolean"},
}), "type": ["object", "null"]}
_EVIDENCE_COUNTS = {key: {"type": ["integer", "null"], "minimum": 0} for key in (
    "total", "executed", "passed", "failed", "skipped", "errors", "expected_failures", "unexpected_successes",
    "xfailed", "xpassed", "deselected", "warnings", "not_run",
)}
_EVIDENCE_TEST = {**_object({
    "command": {"type": "string", "maxLength": 1024}, "command_truncated": {"type": "boolean"},
    "exit_code": _EVIDENCE_COORDINATE, "process_status": {"enum": ["zero_exit", "nonzero_exit", "unknown"]},
    "summary_runner": {"enum": [None, "pytest", "unittest", "explicit_test_records"]},
    "summary_counts": {**_object(_EVIDENCE_COUNTS, []), "type": ["object", "null"]},
    "typed_complete": {"type": ["boolean", "null"]},
    "typed_tests": _array(_object({"test_id": {"type": "string", "maxLength": 512}, "id_truncated": {"type": "boolean"},
        "status": {"enum": ["passed", "failed", "skipped", "error", "not_run"]}}), 8),
    "additional_typed_tests": _COUNT,
}), "type": ["object", "null"]}
_EVIDENCE_ROW = _object({
    "source_ref": _EVIDENCE_REF, "result_source_ref": _EVIDENCE_REF, "edit": _EVIDENCE_EDIT, "test": _EVIDENCE_TEST,
    "peer": {**_object({"relation": {"enum": ["same_recorded_replacement", "different_recorded_replacement",
            "same_recorded_command"]}, "source_ref": {**_EVIDENCE_REF, "type": "object"}}), "type": ["object", "null"]},
})
_EVIDENCE_SIDE = _object({"pin": _TRIAL_PIN, "status": _S, "total": {"type": ["integer", "null"], "minimum": 0},
    "truncated": {"type": "boolean"}, "rows": _array(_EVIDENCE_ROW, TRIAL_EVIDENCE_LIMIT)})
_EVIDENCE_PROPERTIES = {"cohort_id": _UUID, "pair_index": _COUNT,
    "keys": _object({key: _SHORT for key in TRIAL_MATCH_FIELDS}), "kind": {"enum": ["edits", "tests"]},
    "status": {"enum": ["available", "source_unavailable"]}, "scope": {"const": "recorded_evidence_only"},
    "baseline": _EVIDENCE_SIDE, "candidate": _EVIDENCE_SIDE,
    "window": _object({"offset": _COUNT, "limit": {"type": "integer", "minimum": 1, "maximum": TRIAL_EVIDENCE_LIMIT},
                      "next_offset": {"type": ["integer", "null"], "minimum": 0}})}
_SCHEMAS["library_trial_evidence"] = _schema(
    "Library matched trial edit and test evidence", ["schema_version", *_EVIDENCE_PROPERTIES], _EVIDENCE_PROPERTIES)

_TRIAL_GROUP_DISTRIBUTION = _object({
    **_TRIAL_DISTRIBUTION["properties"],
    "pair_status_counts": _object({status: _COUNT for status in _TRIAL_DELTA["properties"]["status"]["enum"]}, []),
    "contributing_tasks": _COUNT,
    "median_without_one_task": _TRIAL_DISTRIBUTION["properties"]["median_without_one_pair"],
})
_TRIAL_GROUP_PROPERTIES = {
    "cohort_id": _UUID, "cohort_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
    "baseline": _SHORT, "candidate": _SHORT, "match_fields": {"const": list(TRIAL_MATCH_FIELDS)},
    "task_group_fields": {"const": ["dataset", "task_id"]},
    "coverage": _object({
        "pinned_members": _COUNT, "eligible_pairs": _COUNT, "recorded_pairs": _COUNT,
        "excluded_members_by_reason": _object({
            reason: _COUNT for reason in _TRIAL_EXCLUSION["properties"]["reason"]["enum"]
        }, []),
    }),
    "distribution_scope": {"const": "whole_group_complete_recorded_pairs"},
    "distributions": _object({metric: _TRIAL_GROUP_DISTRIBUTION for metric in TRIAL_METRICS}),
    "limits": _TRIAL_PROPERTIES["limits"],
}
_SCHEMAS["library_trial_group_measurement"] = _schema(
    "Library whole trial group measurement", ["schema_version", *_TRIAL_GROUP_PROPERTIES], _TRIAL_GROUP_PROPERTIES,
)
_TASK_RESAMPLING_METRIC = _object({
    "status": {"enum": ["available", "insufficient_task_groups"]},
    "task_count": _COUNT,
    "interval": {**_object({"lower": {"type": "number"}, "upper": {"type": "number"}}),
                 "type": ["object", "null"]},
})
_SCHEMAS["library_trial_group_measurement"]["properties"]["task_resampling"] = _object({
    "method": {"const": "paired_task_cluster_percentile_v1"},
    "central_fraction": {"const": 0.95}, "replicates": {"const": 1000}, "seed": {"const": 0},
    "target": {"const": "pair_weighted_median_delta"},
    "scope": {"const": "recorded_metric_population"},
    "metrics": _object({metric: _TASK_RESAMPLING_METRIC for metric in TRIAL_METRICS}),
})

_STRATEGY_RUN = _object({key: schema for key, schema in _TRIAL_RUN["properties"].items()
                         if key not in TRIAL_WORK_FIELDS})
_STRATEGY_SIDE = _object({"pin": _TRIAL_PIN, "status": _S,
                         "recorded": {**_STRATEGY_RUN, "type": ["object", "null"]}})
_STRATEGY_ACTION = _object({
    "ordinal": _COUNT, "source_ref": {**_EVIDENCE_REF, "type": "object"},
    "kind": {"enum": ["FILE_READ", "FILE_WRITE", "SEARCH", "COMMAND", "AGENT_SPAWN"]},
    "tool": {"type": "string", "maxLength": 256}, "target": {"type": ["string", "null"], "maxLength": 256},
    "target_truncated": {"type": "boolean"}, "matching_status": {"enum": ["eligible", "target_unavailable"]},
})
_STRATEGY_ACTION_ROW = _object({
    "baseline": {**_STRATEGY_ACTION, "type": ["object", "null"]},
    "candidate": {**_STRATEGY_ACTION, "type": ["object", "null"]},
    "relation": {"enum": ["matched", "baseline_only", "candidate_only"]},
})
_STRATEGY_ACTION_ROW["oneOf"] = [
    {"properties": {"relation": {"const": relation}, "baseline": {"type": baseline},
                    "candidate": {"type": candidate}}}
    for relation, baseline, candidate in (("matched", "object", "object"), ("baseline_only", "object", "null"),
                                         ("candidate_only", "null", "object"))
]
_STRATEGY_ACTIONS = _object({
    "status": {"enum": ["available", "no_comparable_actions", "action_limit", "operation_records_only"]},
    "basis": {"const": "converge_count_weighted_canonical_order"},
    "counts": {**_object({key: {"type": "integer", "minimum": 0, "maximum": TRIAL_STRATEGY_ACTION_LIMIT}
                         for key in ("baseline_observations", "candidate_observations", "baseline_eligible",
                                     "candidate_eligible", "matched")}), "type": ["object", "null"]},
    "window": _object({"offset": _COUNT, "limit": {"type": "integer", "minimum": 1, "maximum": TRIAL_STRATEGY_PAGE_LIMIT},
                       "total": {"type": ["integer", "null"], "minimum": 0},
                       "next_offset": {"type": ["integer", "null"], "minimum": 0}}),
    "rows": _array(_STRATEGY_ACTION_ROW, TRIAL_STRATEGY_PAGE_LIMIT),
})
_STRATEGY_EVIDENCE_PAGE = _object({
    "baseline": _EVIDENCE_SIDE, "candidate": _EVIDENCE_SIDE, "window": _EVIDENCE_PROPERTIES["window"],
})
_STRATEGY_PROPERTIES = {
    "cohort_id": _UUID, "pair_index": _COUNT, "keys": _EVIDENCE_PROPERTIES["keys"],
    "baseline": _STRATEGY_SIDE, "candidate": _STRATEGY_SIDE,
    "status": {"enum": ["available", "source_unavailable"]},
    "deltas": {**_object({metric: _TRIAL_DELTA for metric in TRIAL_METRICS}), "type": ["object", "null"]},
    "request_comparison": {**_TRIAL_REQUEST_COMPARISON, "type": ["object", "null"]},
    "actions": {**_STRATEGY_ACTIONS, "type": ["object", "null"]},
    "edits": {**_STRATEGY_EVIDENCE_PAGE, "type": ["object", "null"]},
    "tests": {**_STRATEGY_EVIDENCE_PAGE, "type": ["object", "null"]},
    "limits": _object({key: _OUTCOME_UNKNOWN for key in ("causal_effect", "official_outcome")}),
}
_SCHEMAS["library_trial_strategy"] = _schema(
    "Library matched trial strategy", ["schema_version", *_STRATEGY_PROPERTIES], _STRATEGY_PROPERTIES)
for _value in _SCHEMAS.values():
    _value["required"] = sorted(_value["required"])


def validate_schema(value: Any, schema: dict[str, Any]) -> None:
    """Validate the supported standalone contract vocabulary without extras."""
    def fail() -> None:
        raise LibraryError("The cohort manifest does not match its versioned contract.", code="invalid_manifest")

    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        fail()
    if "enum" in schema and value not in schema["enum"]:
        fail()
    expected = schema.get("type")
    types = expected if isinstance(expected, list) else [expected] if expected else []
    if types and not any({"object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "integer": type(value) is int, "number": type(value) in (int, float),
        "boolean": type(value) is bool, "null": value is None}.get(kind, False) for kind in types):
        fail()
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if set(schema.get("required", [])) - value.keys():
            fail()
        for key, item in value.items():
            if key in properties:
                validate_schema(item, properties[key])
            elif schema.get("additionalProperties") is False:
                fail()
            elif isinstance(schema.get("additionalProperties"), dict):
                validate_schema(item, schema["additionalProperties"])
    elif isinstance(value, list):
        if len(value) > schema.get("maxItems", len(value)) or len(value) < schema.get("minItems", 0):
            fail()
        if schema.get("uniqueItems") and len({repr(item) for item in value}) != len(value):
            fail()
        for item in value:
            validate_schema(item, schema.get("items", {}))
    elif isinstance(value, str):
        if len(value) > schema.get("maxLength", len(value)) or len(value) < schema.get("minLength", 0):
            fail()
        if "pattern" in schema and re.fullmatch(schema["pattern"], value) is None:
            fail()
        if schema.get("format") == "date-time":
            try:
                if datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is None:
                    fail()
            except ValueError:
                fail()
    elif type(value) in (int, float):
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value < schema.get("minimum", value) or value > schema.get("maximum", value):
            fail()
