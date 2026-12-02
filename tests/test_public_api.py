"""The public API: what ``import agent_trajviz`` promises, and that it keeps the promise.

``ApiSurfaceTests`` pins every public name and signature, so a change to the
API is a deliberate edit of this file rather than a side effect of a refactor.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import re
import tempfile
import unittest
from pathlib import Path
from datetime import UTC, datetime
from unittest.mock import patch

import agent_trajviz as tv

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CC = FIXTURES / "native_claude_code"
DJANGO = CC / "django__django-11477.jsonl"
ASTROPY = CC / "astropy__astropy-13033.jsonl"


class ApiSurfaceTests(unittest.TestCase):
    def test_the_public_names_are_the_pinned_ones(self):
        self.assertEqual(sorted(tv.__all__), sorted([
            "FORMATS", "SCHEMA_VERSION", "LoadError", "MissingExtraError", "ReportError", "Step",
            "TokenUsage", "ToolCall", "Trajectory", "TrajVizError", "compare", "load", "write_report",
            "VIEWS_SCHEMA_VERSION", "VIEW_CATALOG", "View", "comparison_views", "export_json",
            "compare_runs", "label_comparison_views", "label_views", "run_group_views",
            "Format", "PluginError", "load_plugins", "register_format", "register_view",
            "view_schema", "view_schemas", "list_sessions",
            "ADAPTER_API_VERSION", "AdapterDeclarations", "AdapterInfo", "FieldEvidence", "ImportMember",
            "ImportRecordCounts", "ImportReport", "ImportSource", "ParseResult", "SourceRef",
            "PricingPeriod", "PricingReceipt", "PricingRule", "PricingTerms", "PricingTermsError",
            "load_pricing_input", "load_pricing_terms", "pricing_schemas", "pricing_terms_schema",
            "wait_capture_schema", "RequestCaptureError", "request_capture_schema",
            "TaskDefinitionsError", "task_definitions_schema",
            "RecommendationExperimentError", "recommendation_experiment_receipt",
            "RecommendationValidationError", "recommendation_validation_links_schema",
            "ReviewNotes", "ReviewNotesError", "create_review_notes", "read_review_notes_file",
            "review_notes_schema", "revise_review_note", "validate_review_notes",
            "AnalysisBundle", "BundleError", "BundlePlan", "analysis_bundle_manifest_schema",
            "prepare_analysis_bundle", "read_analysis_bundle",
            "ReviewExtract", "ReviewExtractError", "prepare_review_extract", "review_extract_fields",
            "review_extract_schema", "MaskedReplay", "MaskedReplayError", "prepare_masked_replay",
            "TaskIntents", "TaskIntentsError", "build_task_intent_review", "create_task_intents", "read_task_intents",
            "remove_task_intent_segment", "save_task_intent_segment", "task_intents_schema", "validate_task_intents",
            "TaskReviewHistory", "TaskReviewHistoryError", "TaskReviewKind", "append_task_review_revision",
            "create_task_review_history", "read_task_review_history", "replay_task_review_revision",
            "restore_task_review_revision", "task_review_history_schema", "validate_task_review_history", "validate_task_review_history_import",
            "LabelReview", "LabelReviewError", "apply_label_review", "create_label_review", "label_review_baseline",
            "label_review_schema", "read_label_review", "revise_label_review", "validate_label_review", "validate_label_review_import",
            "EvaluatorReportError", "inspect_swebench_report", "link_swebench_report", "swebench_result_receipt_schema",
            "WorkflowBookmarks", "WorkflowBookmarksError", "create_workflow_bookmarks", "read_workflow_bookmarks",
            "remove_workflow_bookmark", "save_workflow_bookmark", "validate_workflow_bookmarks", "workflow_bookmarks_schema",
            "WorkflowFindingReviews", "WorkflowFindingReviewsError", "read_workflow_finding_reviews_file",
            "record_workflow_finding_review", "validate_workflow_finding_reviews", "workflow_finding_reviews_schema",
        ]))
        for name in tv.__all__:
            self.assertTrue(hasattr(tv, name), name)

    def test_the_function_signatures_are_the_pinned_ones(self):
        pinned = {
            "load": "(source: 'PathLike', *, format: 'str | None' = None, session_id: 'str | None' = None) -> 'Trajectory'",
            "list_sessions": "(source: 'PathLike', *, format: 'str | None' = None) -> 'list[dict[str, Any]]'",
            "compare": "(reference: 'Trajectory | PathLike', compared: 'Trajectory | PathLike', *, "
                       "fuzzy_commands: 'bool' = False, anchor_patch: 'PathLike | None' = None) "
                       "-> 'dict[str, Any]'",
            "write_report": "(source: 'Trajectory | PathLike', destination: 'PathLike | None' = None, *, "
                            "dark: 'bool' = False, inline_plotly: 'bool' = False) -> 'Path'",
            "export_json": "(source: 'Trajectory | Mapping[str, View]', directory: 'str | os.PathLike[str]', *, "
                           "only: 'Iterable[str] | None' = None, indent: 'int | None' = 2) -> 'list[Path]'",
            "comparison_views": "(report: 'Mapping[str, Any]') -> 'dict[str, View]'",
            "register_format": "(fmt: 'Format', *, replace: 'bool' = False) -> 'None'",
            "register_view": "(view_id: 'str', build: 'Callable[..., Any]', *, title: 'str', "
                             "kind: 'ViewKind' = 'table', description: 'str' = '', "
                             "options: 'Mapping[str, str] | None' = None, "
                             "schema: 'Mapping[str, Any] | None' = None, replace: 'bool' = False) -> 'None'",
            "view_schema": "(view_id: 'str') -> 'dict[str, Any]'",
            "view_schemas": "() -> 'dict[str, dict[str, Any]]'",
            "load_plugins": "() -> 'list[str]'",
            "request_capture_schema": "(*, profile: 'str' = 'trajviz_client_json_v1') -> 'dict[str, Any]'",
            "task_definitions_schema": "() -> 'dict[str, Any]'",
            "create_task_intents": "(run: 'Trajectory') -> 'TaskIntents'",
            "validate_task_intents": "(run: 'Trajectory', doc: 'TaskIntents | Mapping[str, Any]') -> 'TaskIntents'",
            "read_task_intents": "(run: 'Trajectory', data: 'bytes') -> 'TaskIntents'",
            "save_task_intent_segment": "(run: 'Trajectory', doc: 'TaskIntents | Mapping[str, Any]', *, "
                                        "prompt_position: 'int', step_positions: 'Sequence[int]', title: 'str', "
                                        "segment_id: 'str | None' = None) -> 'TaskIntents'",
            "remove_task_intent_segment": "(run: 'Trajectory', doc: 'TaskIntents | Mapping[str, Any]', *, "
                                           "segment_id: 'str') -> 'TaskIntents'",
            "build_task_intent_review": "(run: 'Trajectory', doc: 'TaskIntents | Mapping[str, Any]') -> 'dict[str, Any]'",
            "task_intents_schema": "() -> 'dict[str, Any]'",
            "label_review_baseline": "(run: 'Trajectory', labels: 'Mapping[str, Any]') -> 'dict[str, Any]'",
            "create_label_review": "(run: 'Trajectory', labels: 'Mapping[str, Any]') -> 'LabelReview'",
            "append_task_review_revision": "(run: 'Trajectory', doc: 'TaskReviewHistory | Mapping[str, Any]', "
                                           "*, result: 'Mapping[str, Any] | TaskIntents', reviewer: 'str', timestamp: 'str', reason: 'str', expected_document_sha256: 'str | None' = None) -> 'TaskReviewHistory'",
            "create_task_review_history": "(run: 'Trajectory', *, kind: 'TaskReviewKind', baseline: 'Mapping[str, Any] | TaskIntents | None' = None) -> 'TaskReviewHistory'",
            "read_task_review_history": "(run: 'Trajectory', data: 'bytes') -> 'TaskReviewHistory'",
            "replay_task_review_revision": "(run: 'Trajectory', doc: 'TaskReviewHistory | Mapping[str, Any]', *, revision: 'int | None' = None) -> 'dict[str, Any]'",
            "restore_task_review_revision": "(run: 'Trajectory', doc: 'TaskReviewHistory | Mapping[str, Any]', "
                                            "*, revision: 'int', reviewer: 'str', timestamp: 'str', reason: 'str', expected_document_sha256: 'str | None' = None) -> 'TaskReviewHistory'",
            "task_review_history_schema": "() -> 'dict[str, Any]'",
            "validate_task_review_history": "(run: 'Trajectory', doc: 'TaskReviewHistory | Mapping[str, Any]') -> 'TaskReviewHistory'",
            "validate_task_review_history_import": "(run: 'Trajectory', doc: 'TaskReviewHistory | Mapping[str, Any]', previous: 'TaskReviewHistory | Mapping[str, Any] | None' = None, "
                                                   "*, expected_kind: 'TaskReviewKind | None' = None) -> 'TaskReviewHistory'",
            "label_review_schema": "() -> 'dict[str, Any]'",
            "read_label_review": "(run: 'Trajectory', labels: 'Mapping[str, Any]', data: 'bytes') -> 'LabelReview'",
            "apply_label_review": "(run: 'Trajectory', labels: 'Mapping[str, Any]', doc: 'LabelReview | Mapping[str, Any]') -> 'dict[str, Any]'",
            "revise_label_review": "(run: 'Trajectory', labels: 'Mapping[str, Any]', doc: 'LabelReview | Mapping[str, Any]', *, "
                                   "step_position: 'int', reviewer: 'str', timestamp: 'str', phase: 'str | None' = None, "
                                   "action: 'str | None' = None, rationale: 'str | None' = None, withdraw: 'bool' = False, "
                                   "expected_document_sha256: 'str | None' = None) -> 'LabelReview'",
            "validate_label_review": "(run: 'Trajectory', labels: 'Mapping[str, Any]', doc: 'LabelReview | Mapping[str, Any]') -> 'LabelReview'",
            "validate_label_review_import": "(run: 'Trajectory', labels: 'Mapping[str, Any]', doc: 'LabelReview | Mapping[str, Any]', "
                                            "previous: 'LabelReview | Mapping[str, Any] | None' = None) -> 'LabelReview'",
            "inspect_swebench_report": "(data: 'bytes') -> 'dict[str, Any]'",
            "link_swebench_report": "(run: 'Trajectory', data: 'bytes') -> 'dict[str, Any]'",
            "swebench_result_receipt_schema": "() -> 'dict[str, Any]'",
            "recommendation_validation_links_schema": "() -> 'dict[str, Any]'",
            "review_notes_schema": "() -> 'dict[str, Any]'",
            "analysis_bundle_manifest_schema": "() -> 'dict[str, Any]'",
            "create_workflow_bookmarks": "(run: 'Trajectory') -> 'WorkflowBookmarks'",
            "read_workflow_bookmarks": "(run: 'Trajectory', data: 'bytes') -> 'WorkflowBookmarks'",
            "remove_workflow_bookmark": "(run: 'Trajectory', doc: 'WorkflowBookmarks | Mapping[str, Any]', *, "
                                        "bookmark_id: 'str') -> 'WorkflowBookmarks'",
            "save_workflow_bookmark": "(run: 'Trajectory', doc: 'WorkflowBookmarks | Mapping[str, Any]', *, "
                                      "step_position: 'int', title: 'str', bookmark_id: 'str | None' = None) -> 'WorkflowBookmarks'",
            "validate_workflow_bookmarks": "(run: 'Trajectory', value: 'WorkflowBookmarks | Mapping[str, Any]') "
                                           "-> 'WorkflowBookmarks'",
            "workflow_bookmarks_schema": "() -> 'dict[str, Any]'",
            "review_extract_schema": "() -> 'dict[str, Any]'",
            "prepare_masked_replay": "(run: 'Trajectory') -> 'MaskedReplay'",
            "prepare_review_extract": "(run: 'Trajectory', *, fields: 'Iterable[tuple[int, int]]') -> 'ReviewExtract'",
            "review_extract_fields": "(run: 'Trajectory', step_position: 'int', *, offset: 'int' = 0, limit: 'int' = 20) -> 'dict[str, Any]'",
        }
        for name, signature in pinned.items():
            self.assertEqual(str(inspect.signature(getattr(tv, name))), signature, name)
        methods = {
            "to_dict": "(self, *, include_raw: 'bool' = False) -> 'dict[str, Any]'",
            "from_dict": "(data: 'Mapping[str, Any]') -> 'Trajectory'",
            "with_request_capture": "(self, capture: 'Mapping[str, Any] | None') -> 'Trajectory'",
            "record_request_exchanges": "(self, *, profile: 'str', capture_id: 'str', "
                                        "exchanges: 'Sequence[Mapping[str, Any]]') -> 'dict[str, Any]'",
            "from_steps": "(steps: 'Iterable[Mapping[str, Any]]', *, format: 'str' = 'custom', "
                          "source: 'str | None' = None, sha256: 'str | None' = None, "
                          "warnings: 'Iterable[str]' = (), tokens_estimated: 'bool' = False) -> 'Trajectory'",
        }
        for name, signature in methods.items():
            self.assertEqual(str(inspect.signature(getattr(tv.Trajectory, name))), signature, name)
        self.assertEqual([f.name for f in dataclasses.fields(tv.Format)],
                         ["key", "label", "parse", "detect", "adapter_api_version", "adapter_version", "dialect", "capabilities"])

    def test_the_trajectory_fields_are_the_pinned_ones(self):
        self.assertEqual([f.name for f in dataclasses.fields(tv.Trajectory) if f.init],
                         ["format", "steps", "source", "sha256", "warnings", "tokens_estimated", "raw"])
        for member in ("format_label", "metrics", "health", "agents", "context_pressure", "views", "view",
                       "to_dict", "from_dict", "from_steps", "import_report", "wait_capture",
                       "wait_capture_snapshot_sha256", "with_wait_capture", "request_capture",
                       "request_capture_snapshot_sha256", "with_request_capture", "record_request_exchanges",
                       "task_definitions_snapshot_sha256"):
            self.assertTrue(hasattr(tv.Trajectory, member), member)

    def test_every_error_is_a_trajviz_error(self):
        for error in (tv.LoadError, tv.ReportError, tv.MissingExtraError, tv.PluginError, tv.RequestCaptureError,
                      tv.TaskDefinitionsError, tv.LabelReviewError):
            self.assertTrue(issubclass(error, tv.TrajVizError), error)
        self.assertTrue(issubclass(tv.MissingExtraError, ImportError))
        self.assertTrue(issubclass(tv.ReportError, ValueError))

    def test_formats_is_a_read_only_mapping_of_every_supported_format(self):
        self.assertEqual(set(tv.FORMATS), {"atif", "claude_code", "cursor", "codeagent", "codearts", "icode", "opencode", "codex", "pi", "dsh", "otlp"})
        with self.assertRaises(TypeError):
            tv.FORMATS["new"] = "New"  # type: ignore[index]


class LoadTests(unittest.TestCase):
    def test_load_returns_a_trajectory_with_provenance(self):
        run = tv.load(DJANGO)
        self.assertEqual((run.format, run.format_label), ("claude_code", "Claude Code"))
        self.assertGreater(len(run.steps), 0)
        self.assertEqual(run.source, str(DJANGO))
        self.assertEqual(run.sha256, hashlib.sha256(DJANGO.read_bytes()).hexdigest())
        self.assertEqual(run.warnings, ())
        self.assertFalse(run.tokens_estimated)

    def test_estimated_token_counts_are_flagged(self):
        self.assertTrue(tv.load(FIXTURES / "cursor_minimal.json").tokens_estimated)

    def test_a_trajectory_is_immutable_and_its_analyses_are_cached(self):
        run = tv.load(DJANGO)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            run.format = "codex"  # type: ignore[misc]
        self.assertIs(run.metrics, run.metrics)
        self.assertGreater(run.metrics["tokens"]["total"], 0)
        self.assertTrue(run.health)
        self.assertTrue(run.agents)

    def test_context_pressure_returns_stats_and_series(self):
        pressure = tv.load(DJANGO).context_pressure()
        self.assertEqual(set(pressure), {"stats", "series"})
        self.assertGreater(pressure["stats"]["peak_occupancy"], 0)

    def test_to_dict_is_json_and_versioned(self):
        doc = json.loads(json.dumps(tv.load(DJANGO).to_dict()))
        self.assertEqual(doc["schema_version"], tv.SCHEMA_VERSION)
        self.assertEqual(doc["format"], "claude_code")
        self.assertTrue(doc["steps"])

    def test_portable_restore_preserves_unrelated_text_part_metadata(self):
        run = tv.Trajectory.from_steps([{"role": "user", "parts": [{"type": "text", "text": "Inspect this"}]}])
        document = run.to_dict()
        metadata = {"_execution_evidence": "Literal recorder annotation"}
        document["steps"][0]["parts"][0]["metadata"] = metadata
        restored = tv.Trajectory.from_dict(document)
        self.assertEqual(restored.steps[0]["parts"][0]["metadata"], metadata)

    def test_lightweight_replay_preserves_the_recorded_session_envelope(self):
        run = tv.load(FIXTURES / "codex_current" / "root.jsonl")
        document = json.loads(json.dumps(run.to_dict()))
        self.assertNotIn("raw", document)
        self.assertEqual(document["recorded_session_duration_s"], 9)
        restored = tv.Trajectory.from_dict(document)
        self.assertEqual(restored.metrics["wall_clock"], run.metrics["wall_clock"])
        for invalid in (None, True, -1, 0, "9", float("inf")):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "invalid recorded session duration"):
                tv.Trajectory.from_dict({**document, "recorded_session_duration_s": invalid})

    def test_unreadable_and_unknown_files_raise_load_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            not_json = Path(tmp, "a.json")
            not_json.write_text("not json", encoding="utf-8")
            unknown = Path(tmp, "b.json")
            unknown.write_text('{"hello": "world"}', encoding="utf-8")
            for path, code in ((not_json, None), (unknown, "unknown_format"), (Path(tmp, "missing.json"), None)):
                with self.subTest(path=path.name), self.assertRaises(tv.LoadError) as caught:
                    tv.load(path)
                self.assertEqual(caught.exception.path, str(path))
                self.assertTrue(caught.exception.code)
                if code:
                    self.assertEqual(caught.exception.code, code)


    def test_a_format_mismatch_names_the_detected_format(self):
        with self.assertRaises(tv.LoadError) as caught:
            tv.load(FIXTURES / "codearts_minimal.json", format="claude_code")
        self.assertEqual((caught.exception.code, caught.exception.detected), ("mismatch", "codearts"))

    def test_an_undetectable_file_with_steps_is_not_guessed_at(self):
        # OpenCode-shaped messages without the export's markers: readable as
        # OpenCode when asked, but auto-detection must not pass them as "unknown".
        doc = {"messages": [{"info": {"role": "user"}, "parts": [{"type": "text", "text": "hi"}]},
                            {"info": {"role": "assistant"}, "parts": [{"type": "text", "text": "hello"}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "run.json")
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(tv.LoadError) as caught:
                tv.load(path)
            self.assertEqual(caught.exception.code, "unknown_format")
            run = tv.load(path, format="opencode")
            self.assertEqual(len(run.steps), 2)
            self.assertEqual((run.format, run.format_label), ("opencode", "OpenCode"))
            self.assertEqual(run.view("summary").data["format"], "opencode")
            from agent_trajviz.insight.loaders import detect_format
            self.assertEqual(detect_format(run.raw), "opencode")
            exported = Path(tmp) / "exported"
            tv.export_json(run, exported)
            restored = tv.load(exported / "trajectory.json")
            self.assertEqual(restored.format, "opencode")
            self.assertEqual({key: view.to_json() for key, view in restored.views().items()},
                             {key: view.to_json() for key, view in run.views().items()})


class CompareAndReportTests(unittest.TestCase):
    def test_compare_accepts_trajectories_and_paths_and_leaves_steps_alone(self):
        run = tv.load(DJANGO)
        before = copy.deepcopy(run.steps)
        report = tv.compare(run, ASTROPY)
        self.assertIn("alignment", report)
        self.assertIn("confidence", report)
        self.assertEqual(run.steps, before)

    def test_write_report_writes_html_for_a_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = tv.write_report(tv.load(DJANGO), tmp)
            self.assertTrue(path.is_file())
            self.assertIn("<html", path.read_text(encoding="utf-8")[:2000].lower())

    def test_write_report_works_for_a_trajectory_that_was_never_a_file(self):
        made = tv.Trajectory.from_steps([
            {"role": "user", "text_preview": "Fix the test"},
            {"role": "assistant", "tokens": {"input": 10, "output": 5},
             "tool_calls": [{"tool_name": "bash", "input": {"command": "pytest"}, "error": "exit 1"}]},
        ], format="myagent")
        with tempfile.TemporaryDirectory() as tmp:
            path = tv.write_report(made, tmp)
            self.assertEqual(path.name, "trajectory-trajviz-report.html")
            self.assertIn("<html", path.read_text(encoding="utf-8")[:2000].lower())

    def test_write_report_of_a_loaded_run_matches_the_file_report(self):
        run = tv.load(ASTROPY)
        # Generating the two reports may cross a minute boundary on a slow
        # runner. Freeze the header clock so the comparison still checks the
        # complete HTML rather than trying to strip presentation-dependent dates.
        with tempfile.TemporaryDirectory() as tmp, patch("agent_trajviz.insight.report.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=UTC)
            from_run = tv.write_report(run, Path(tmp, "a.html")).read_text(encoding="utf-8")
            from_file = tv.write_report(ASTROPY, Path(tmp, "b.html")).read_text(encoding="utf-8")
        # Plotly gives every chart a random div id.
        strip = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
        self.assertEqual(strip.sub("", from_run), strip.sub("", from_file))

    def test_write_report_refuses_an_empty_trajectory(self):
        run = tv.load(DJANGO)
        with self.assertRaises(tv.ReportError):
            tv.write_report(dataclasses.replace(run, steps=[]))


if __name__ == "__main__":
    unittest.main()
