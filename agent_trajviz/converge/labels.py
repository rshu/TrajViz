"""Human-readable Converge captions for stable report identifiers."""

import html

from ..i18n import text as ui_text

METRIC_LABELS = {
    "reference_recall": "Reference Recall",
    "behavioral_precision": "Behavioral Precision",
    "alignment_f1": "Alignment F1",
    "overhead_ratio": "Overhead Ratio",
    "harmful_ratio": "Harmful Ratio",
    "anchor_write_precision_ref": "Anchor Write Precision (Reference)",
    "anchor_write_precision_cmp": "Anchor Write Precision (Compared)",
    "anchor_write_recall_ref": "Anchor Write Recall (Reference)",
    "anchor_write_recall_cmp": "Anchor Write Recall (Compared)",
    "off_patch_write_ratio_ref": "Off-Patch Write Ratio (Reference)",
    "off_patch_write_ratio_cmp": "Off-Patch Write Ratio (Compared)",
}

FILE_CLASS_LABELS = {
    "source": "Source files",
    "test": "Test files",
    "fixture": "Test fixtures",
    "generated": "Generated files",
    "spec": "Specifications",
}

PATTERN_LABELS = {
    "reverted_and_rewritten": "reverted writes",
    "iterative_refinement": "iterative refinement",
    "broad_exploration": "broad exploration",
    "error_recovery_overhead": "error recovery",
    "redundant_search": "redundant search",
    "ordering_inefficiency": "reordered vs baseline",
    "dead_end_branch": "dead-end branch",
    "premature_validation": "premature validation",
    "write_retry": "write retry",
}


def label_html(value: object, labels: dict[str, str]) -> str:
    """Mark known captions as translatable and render unknown values literally."""
    key = str(value)
    return ui_text(labels[key]) if key in labels else html.escape(key)
