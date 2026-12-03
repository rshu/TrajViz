"""Explicit pricing selections pinned to a terms revision and usage snapshot."""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import TYPE_CHECKING, Any

from .._json_contracts import copy_json
from ..errors import TrajVizError

if TYPE_CHECKING:
    from .pricing_terms import PricingRule, PricingTerms

MAX_SELECTED_POSITIONS = 100_000
MAX_POSITION = 2**53 - 1
MAX_BINDINGS = 1000
_ID = re.compile(r"[^*?\x00-\x1f\x7f]{1,128}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")


class PricingBindingsError(TrajVizError, ValueError):
    """A malformed or stale binding receipt, without supplied text in errors."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("The pricing selections cannot be applied to this recording and terms revision.")


@dataclass(frozen=True)
class PricingSelection:
    rule_id: str
    positions: tuple[int, ...]
    allow_outside_period: bool = False


@dataclass(frozen=True)
class PricingBindings:
    """Frozen selections of canonical positions for one exact loaded run."""

    usage_snapshot_sha256: str
    pricing_id: str
    pricing_version: str
    terms_sha256: str
    selections: tuple[PricingSelection, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "usage_snapshot_sha256": self.usage_snapshot_sha256,
                "pricing_id": self.pricing_id, "pricing_version": self.pricing_version,
                "terms_sha256": self.terms_sha256, "selections": [
                    {"rule_id": entry.rule_id, "positions": list(entry.positions),
                     "allow_outside_period": entry.allow_outside_period}
                    for entry in self.selections
                ]}

    @property
    def sha256(self) -> str:
        content = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return sha256(content.encode()).hexdigest()


def _identifier(value: object) -> bool:
    return isinstance(value, str) and value == value.strip() and _ID.fullmatch(value) is not None


def validate_pricing_bindings(value: Mapping[str, Any]) -> PricingBindings:
    """Normalize a bounded JSON receipt without reading a source or terms file."""
    try:
        payload = copy_json(value, name="Pricing selections", max_depth=8,
                            max_nodes=MAX_SELECTED_POSITIONS + MAX_BINDINGS * 8 + 20, max_bytes=2_097_152)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise PricingBindingsError("invalid_bindings") from None
    if not isinstance(payload, dict) or set(payload) != {
        "schema_version", "usage_snapshot_sha256", "pricing_id", "pricing_version", "terms_sha256", "selections",
    }:
        raise PricingBindingsError("invalid_bindings")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise PricingBindingsError("unsupported_version")
    if not all(_identifier(payload[key]) for key in ("pricing_id", "pricing_version")):
        raise PricingBindingsError("invalid_pricing_revision")
    if not all(isinstance(payload[key], str) and _DIGEST.fullmatch(payload[key])
               for key in ("usage_snapshot_sha256", "terms_sha256")):
        raise PricingBindingsError("invalid_digest")
    entries = payload["selections"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_BINDINGS:
        raise PricingBindingsError("invalid_selections")
    positions_seen: set[int] = set()
    selections = []
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) - {"rule_id", "positions", "allow_outside_period"}
                or not _identifier(entry.get("rule_id"))):
            raise PricingBindingsError("invalid_selection")
        positions = entry.get("positions")
        allow_outside = entry.get("allow_outside_period", False)
        if not isinstance(positions, list) or not positions or type(allow_outside) is not bool:
            raise PricingBindingsError("invalid_selection")
        if len(positions_seen) + len(positions) > MAX_SELECTED_POSITIONS:
            raise PricingBindingsError("position_limit")
        if any(type(position) is not int or not 0 <= position <= MAX_POSITION for position in positions):
            raise PricingBindingsError("invalid_position")
        selected = set(positions)
        if len(selected) != len(positions) or positions_seen.intersection(selected):
            raise PricingBindingsError("conflicting_positions")
        positions_seen.update(selected)
        selections.append(PricingSelection(entry["rule_id"], tuple(sorted(positions)), allow_outside))
    return PricingBindings(payload["usage_snapshot_sha256"], payload["pricing_id"], payload["pricing_version"],
                           payload["terms_sha256"], tuple(sorted(selections, key=lambda entry: entry.positions[0])))


def resolve_pricing_bindings(
    bindings: PricingBindings | Mapping[str, Any], terms: PricingTerms, usage_snapshot_sha256: str,
    eligible_positions: Collection[int],
) -> dict[int, tuple[PricingRule, PricingSelection]]:
    """Resolve a receipt atomically. Scope, rule and revision errors price no rows."""
    receipt = validate_pricing_bindings(bindings.to_dict() if isinstance(bindings, PricingBindings) else bindings)
    if receipt.usage_snapshot_sha256 != usage_snapshot_sha256:
        raise PricingBindingsError("stale_usage_snapshot")
    if (receipt.pricing_id, receipt.pricing_version, receipt.terms_sha256) != (terms.pricing_id, terms.pricing_version, terms.sha256):
        raise PricingBindingsError("stale_terms_revision")
    resolved: dict[int, tuple[PricingRule, PricingSelection]] = {}
    eligible = set(eligible_positions)
    for selection in receipt.selections:
        rule = terms.rule(selection.rule_id)
        if rule is None:
            raise PricingBindingsError("unknown_rule")
        if not eligible.issuperset(selection.positions):
            raise PricingBindingsError("ineligible_position")
        for position in selection.positions:
            resolved[position] = rule, selection
    return resolved
