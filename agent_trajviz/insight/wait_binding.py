"""Bind explicit monotonic timing evidence to one normalized recording."""
from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING, Any

from .._json_contracts import SnapshotDigest
from ..errors import TrajVizError
from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes

if TYPE_CHECKING:
    from ..api import Trajectory

class WaitCaptureBindingError(TrajVizError, ValueError):
    """Fixed-message read or fingerprint failure."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("The timing capture could not be bound to the selected recording.")


def wait_capture_snapshot_sha256(run: Trajectory) -> str:
    """Fingerprint the ordered canonical content, without paths or source I/O."""
    if len(run.steps) > 100_000:
        raise WaitCaptureBindingError("snapshot_limit")
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=WaitCaptureBindingError)
    digest.add(["trajviz_wait_capture_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in run.steps:
        # Source-path spelling can change on relocation. The task's own
        # text, tool inputs and evidence coordinates remain part of identity.
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


def read_wait_capture_file(source: str | PathLike[str]) -> Mapping[str, Any]:
    """Read one explicitly selected, bounded, duplicate-free local JSON file."""
    from .wait_capture import MAX_BYTES

    try:
        value = _decode_pricing_json(_load_local_bytes(source, max_bytes=MAX_BYTES))
    except PricingTermsError as exc:
        raise WaitCaptureBindingError(exc.code) from None
    if not isinstance(value, dict):
        raise WaitCaptureBindingError("invalid_capture")
    return value
