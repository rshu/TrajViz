"""agent_trajviz (TrajViz): parse and analyze LLM agent trajectories.

    >>> import agent_trajviz as tv
    >>> run = tv.load("trajectory.json")
    >>> run.format_label, len(run.steps), run.metrics["tokens"]["total"]
    >>> run.view("tool_usage").data             # JSON-ready tool usage data
    >>> tv.export_json(run, "out/")             # one file per public view

The names below are the public API; the core needs only the standard
library. Optional modules: :mod:`agent_trajviz.figures` (Plotly figures,
``charts`` extra) and :mod:`agent_trajviz.dashboard` (Gradio, ``app`` extra).
The ``insight`` and ``converge`` subpackages are internal and may change.
"""

import logging

from .api import (
    FORMATS,
    SCHEMA_VERSION,
    Trajectory,
    compare,
    load,
    list_sessions,
    load_plugins,
    register_format,
    write_report,
)
from .errors import LoadError, MissingExtraError, PluginError, ReportError, TrajVizError
from ._analysis_bundle_archive import analysis_bundle_manifest_schema
from .analysis_bundle import AnalysisBundle, BundleError, BundlePlan, prepare_analysis_bundle, read_analysis_bundle
from .insight.pricing_receipts import PricingReceipt, load_pricing_input
from .insight.pricing_terms import (
    PricingPeriod, PricingRule, PricingTerms, PricingTermsError, load_pricing_terms, pricing_schemas, pricing_terms_schema,
)
from .insight.evaluator_report import EvaluatorReportError, inspect_swebench_report
from .insight.label_review import (
    LabelReview, LabelReviewError, apply_label_review, create_label_review, label_review_baseline,
    label_review_schema, read_label_review, revise_label_review, validate_label_review, validate_label_review_import,
)
from .insight.evaluator_results import link_swebench_report, swebench_result_receipt_schema
from .insight.recommendation_experiments import RecommendationExperimentError, recommendation_experiment_receipt
from .insight.recommendation_validation import RecommendationValidationError, recommendation_validation_links_schema
from .insight.request_capture import RequestCaptureError, request_capture_schema
from .insight.review_notes import (
    ReviewNotes, ReviewNotesError, create_review_notes, read_review_notes_file, review_notes_schema,
    revise_review_note, validate_review_notes,
)
from .insight.workflow_finding_reviews import (
    WorkflowFindingReviews, WorkflowFindingReviewsError, read_workflow_finding_reviews_file,
    record_workflow_finding_review, validate_workflow_finding_reviews, workflow_finding_reviews_schema,
)
from .insight.task_definitions import TaskDefinitionsError, task_definitions_schema
from .insight.wait_capture import wait_capture_schema
from .insight.task_intents import (
    TaskIntents, TaskIntentsError, build_task_intent_review, create_task_intents,
    read_task_intents, remove_task_intent_segment, save_task_intent_segment, task_intents_schema, validate_task_intents,
)
from .insight.task_review_history import (
    TaskReviewHistory, TaskReviewHistoryError, TaskReviewKind, append_task_review_revision,
    create_task_review_history, read_task_review_history, replay_task_review_revision, restore_task_review_revision,
    task_review_history_schema, validate_task_review_history, validate_task_review_history_import,
)
from .insight.workflow_bookmarks import (
    WorkflowBookmarks, WorkflowBookmarksError, create_workflow_bookmarks, read_workflow_bookmarks,
    remove_workflow_bookmark, save_workflow_bookmark, validate_workflow_bookmarks, workflow_bookmarks_schema,
)
from .masked_replay import MaskedReplay, MaskedReplayError, prepare_masked_replay
from .model import (
    AdapterDeclarations, AdapterInfo, FieldEvidence, ImportMember, ImportRecordCounts,
    ImportReport, ImportSource, SourceRef, Step, TokenUsage, ToolCall,
)
from .plugins import ADAPTER_API_VERSION, Format, ParseResult
from .review_extract import (
    ReviewExtract, ReviewExtractError, prepare_review_extract, review_extract_fields, review_extract_schema,
)
from .views import (
    VIEW_CATALOG,
    VIEWS_SCHEMA_VERSION,
    View,
    compare_runs,
    comparison_views,
    export_json,
    label_comparison_views,
    label_views,
    register_view,
    run_group_views,
    view_schema,
    view_schemas,
)

__version__ = "0.8.0"

# A library never configures logging for its host application.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "ADAPTER_API_VERSION",
    "AdapterDeclarations",
    "AdapterInfo",
    "FORMATS",
    "SCHEMA_VERSION",
    "VIEWS_SCHEMA_VERSION",
    "VIEW_CATALOG",
    "Format",
    "FieldEvidence",
    "ImportMember",
    "ImportRecordCounts",
    "ImportReport",
    "ImportSource",
    "LoadError",
    "MissingExtraError",
    "PluginError",
    "PricingPeriod",
    "PricingReceipt",
    "PricingRule",
    "PricingTerms",
    "PricingTermsError",
    "ParseResult",
    "ReportError",
    "RecommendationValidationError",
    "RequestCaptureError",
    "Step",
    "SourceRef",
    "TokenUsage",
    "ToolCall",
    "TaskDefinitionsError",
    "Trajectory",
    "TrajVizError",
    "View",
    "compare",
    "compare_runs",
    "comparison_views",
    "export_json",
    "label_comparison_views",
    "label_views",
    "load",
    "list_sessions",
    "load_plugins",
    "load_pricing_input",
    "load_pricing_terms",
    "pricing_schemas",
    "pricing_terms_schema",
    "register_format",
    "register_view",
    "RecommendationExperimentError",
    "recommendation_experiment_receipt",
    "recommendation_validation_links_schema",
    "request_capture_schema",
    "ReviewNotes",
    "ReviewNotesError",
    "create_review_notes",
    "read_review_notes_file",
    "review_notes_schema",
    "revise_review_note",
    "validate_review_notes",
    "WorkflowFindingReviews",
    "WorkflowFindingReviewsError",
    "read_workflow_finding_reviews_file",
    "record_workflow_finding_review",
    "validate_workflow_finding_reviews",
    "workflow_finding_reviews_schema",
    "AnalysisBundle",
    "BundleError",
    "BundlePlan",
    "analysis_bundle_manifest_schema",
    "prepare_analysis_bundle",
    "read_analysis_bundle",
    "ReviewExtract",
    "ReviewExtractError",
    "prepare_review_extract",
    "review_extract_fields",
    "review_extract_schema",
    "MaskedReplay",
    "MaskedReplayError",
    "prepare_masked_replay",
    "run_group_views",
    "task_definitions_schema",
    "view_schema",
    "view_schemas",
    "wait_capture_schema",
    "TaskIntents",
    "TaskIntentsError",
    "build_task_intent_review",
    "create_task_intents",
    "read_task_intents",
    "remove_task_intent_segment",
    "save_task_intent_segment",
    "task_intents_schema",
    "validate_task_intents",
    "TaskReviewHistory",
    "TaskReviewHistoryError",
    "TaskReviewKind",
    "append_task_review_revision",
    "create_task_review_history",
    "read_task_review_history",
    "replay_task_review_revision",
    "restore_task_review_revision",
    "task_review_history_schema",
    "validate_task_review_history",
    "validate_task_review_history_import",
    "LabelReview",
    "LabelReviewError",
    "apply_label_review",
    "create_label_review",
    "label_review_baseline",
    "label_review_schema",
    "read_label_review",
    "revise_label_review",
    "validate_label_review",
    "validate_label_review_import",
    "EvaluatorReportError",
    "inspect_swebench_report",
    "link_swebench_report",
    "swebench_result_receipt_schema",
    "WorkflowBookmarks",
    "WorkflowBookmarksError",
    "create_workflow_bookmarks",
    "read_workflow_bookmarks",
    "remove_workflow_bookmark",
    "save_workflow_bookmark",
    "validate_workflow_bookmarks",
    "workflow_bookmarks_schema",
    "write_report",
]
