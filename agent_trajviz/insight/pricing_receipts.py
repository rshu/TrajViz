"""Reopenable assumptions for pricing one loaded recording."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
import re
from typing import Any

from .pricing_bindings import PricingBindings, PricingBindingsError, validate_pricing_bindings
from .pricing_terms import PricingTerms, _decode_pricing_json, _load_local_bytes, validate_pricing_terms

_RECEIPT_TYPE = "agent-trajviz-pricing-receipt"
_MAX_INPUT_BYTES = 3_250_000
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")


@dataclass(frozen=True)
class PricingReceipt:
    """Local terms and explicit selections pinned to a usage snapshot.

    The receipt contains pricing assumptions and canonical positions. It
    contains no trajectory text, provider configuration or connection keys.
    """

    usage_snapshot_sha256: str
    terms: PricingTerms
    bindings: PricingBindings | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.usage_snapshot_sha256, str) or not _SHA256.fullmatch(self.usage_snapshot_sha256)
                or not isinstance(self.terms, PricingTerms)):
            raise PricingBindingsError("invalid_pricing_receipt")
        if self.bindings is not None:
            if not isinstance(self.bindings, PricingBindings):
                raise PricingBindingsError("invalid_pricing_receipt")
            bindings = validate_pricing_bindings(self.bindings.to_dict())
            if (bindings.usage_snapshot_sha256 != self.usage_snapshot_sha256 or
                    (bindings.pricing_id, bindings.pricing_version, bindings.terms_sha256) !=
                    (self.terms.pricing_id, self.terms.pricing_version, self.terms.sha256)):
                raise PricingBindingsError("invalid_pricing_receipt")
            object.__setattr__(self, "bindings", bindings)

    def to_dict(self) -> dict[str, Any]:
        """Return the standalone, versioned receipt."""
        return {"type": _RECEIPT_TYPE, "schema_version": 1, "usage_snapshot_sha256": self.usage_snapshot_sha256,
                "terms": self.terms.to_dict(), "bindings": self.bindings.to_dict() if self.bindings else None}

    def to_json(self) -> str:
        """Serialize independently of the loaded recording."""
        return json.dumps(self.to_dict(), ensure_ascii=True, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PricingReceipt:
        """Validate the receipt without opening any source or reference."""
        if (not isinstance(value, Mapping) or set(value) != {"type", "schema_version", "usage_snapshot_sha256", "terms", "bindings"}
                or value["type"] != _RECEIPT_TYPE or type(value["schema_version"]) is not int or value["schema_version"] != 1):
            raise PricingBindingsError("invalid_pricing_receipt")
        terms = validate_pricing_terms(value["terms"])
        bindings = validate_pricing_bindings(value["bindings"]) if value["bindings"] is not None else None
        return cls(value["usage_snapshot_sha256"], terms, bindings)


def load_pricing_input(source: str | os.PathLike[str]) -> PricingTerms | PricingReceipt:
    """Open one explicit local JSON file and distinguish terms from receipts."""
    value = _decode_pricing_json(_load_local_bytes(source, max_bytes=_MAX_INPUT_BYTES))
    if isinstance(value, dict) and value.get("type") == _RECEIPT_TYPE:
        return PricingReceipt.from_dict(value)
    return validate_pricing_terms(value)
