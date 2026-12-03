"""Source-linked observations for the selected Prompt Evolution boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .context_diagnostic_content import recorded_context_content
from .context_diagnostic_metrics import recorded_context_metrics

if TYPE_CHECKING:
    from ..api import Trajectory


def _diagnostics(run: Trajectory, prompt: dict[str, Any], *, lifetime: dict[str, Any] | None = None) -> dict[str, Any]:
    """Combine exact client-content facts and recorded usage at their own scope."""
    detail = prompt.get("selected_request")
    content = recorded_context_content(run, detail, lifetime=lifetime)
    metrics = recorded_context_metrics(run, prompt)
    selected, previous = metrics["selected"], metrics["previous"]
    findings: list[dict[str, Any]] = []

    if selected is not None and previous is not None:
        positions = [previous["step_position"], selected["step_position"]]
        for key, kind in (("prompt_delta", "recorded_prompt_size_change"), ("cache_read_delta", "recorded_cache_read_change")):
            if amount := metrics[key]:
                findings.append({"kind": kind, "positions": positions, "field": None, "amount": amount})

    if content["status"] == "recorded" and detail is not None:
        position = detail["step_position"]
        for row in content["repeated"]:
            findings.append({"kind": "exact_content_repeated", "positions": [position],
                             "field": row["field"], "amount": row["extra_copies"]})
        if content["checkpoints"]:
            checkpoint = content["checkpoints"] if content["total_checkpoints"] == 1 else []
            positions = [content["previous_position"], *checkpoint, position]
            for row in content["comparison"]:
                if amount := row["removed"]:
                    findings.append({"kind": "exact_content_removed_across_checkpoint",
                                     "positions": positions, "field": row["field"], "amount": amount})

    available = selected is not None or content["status"] == "recorded"
    source = "captured" if prompt.get("evidence_source") == "captured" else "trajectory"
    return {"available": available, "evidence_source": source,
            "metrics": metrics, "content": content, "findings": findings}
