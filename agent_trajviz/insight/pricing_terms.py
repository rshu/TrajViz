"""Explicit, versioned local flat-token pricing terms.

Validation and matching are pure. Only ``load_pricing_terms`` opens an explicitly
selected local regular file; paths/URLs inside a document are inert text. Rates
are canonical decimal strings, not floats. No prices, currency registry, dates,
credentials or provider configuration are discovered implicitly.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
import hashlib
from importlib import resources
import json
import os
import re
import stat
from types import MappingProxyType
from typing import Any, cast

from .._json_contracts import copy_json
from ..errors import TrajVizError

MAX_BYTES = 1_048_576
MAX_DEPTH = 32
MAX_RULES = 1000
# The node budget counts JSON values and admits every document within the rule
# limit. A rule has at most 14: its object, three identifiers, the metering
# object and two modes, the rates object and five rates, and display_decimals.
# The rest has at most 42: the root, four scalars, the effective period and its
# two bounds, the rules array, and the provenance object with 32 values.
_RULE_NODES = 14
_DOCUMENT_NODES = 42
MAX_NODES = _DOCUMENT_NODES + MAX_RULES * _RULE_NODES
MAX_ID_LENGTH = 512
MAX_RATE_INTEGRAL_DIGITS = 24
MAX_RATE_SCALE = 18
DEFAULT_DISPLAY_DECIMALS = 6
INPUT_MODES = frozenset({"uniform", "includes_cache", "excludes_cache", "includes_cache_read"})
OUTPUT_MODES = frozenset({"uniform", "includes_reasoning", "excludes_reasoning"})
_RATE = re.compile(r"(?:0|[1-9][0-9]{0,23})(?:\.[0-9]{1,18})?\Z")
_CURRENCY = re.compile(r"[A-Z]{3}\Z")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})\Z")
_URI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
_MESSAGES = {
    "invalid_terms": "Pricing terms do not match the versioned contract.",
    "unsupported_version": "The pricing terms schema version is not supported.",
    "invalid_rate": "Pricing rates must be bounded nonnegative plain-decimal strings.",
    "invalid_metering": "Pricing metering modes or rate categories are not supported.",
    "invalid_period": "Pricing periods require valid aware timestamps and an increasing end-exclusive range.",
    "duplicate_rule": "Pricing rule identifiers must be unique.",
    "duplicate_identity": "Each exact provider and model pair can have only one pricing rule.",
    "duplicate_key": "Pricing JSON object keys must be unique.",
    "invalid_json": "The selected pricing file must contain UTF-8 JSON.",
    "size_limit": "Pricing terms exceed the bounded document limits.",
    "not_local_path": "Pricing terms must be loaded from an explicit local regular file.",
    "source_unavailable": "The selected pricing file could not be read safely.",
    "source_changed": "The selected pricing file changed during loading.",
    "revision_conflict": "Different pricing content cannot share the same pricing identifier and version.",
}


class PricingTermsError(TrajVizError, ValueError):
    """A fixed-message pricing failure with a machine-readable ``code``."""

    def __init__(self, code: str = "invalid_terms") -> None:
        self.code = code if code in _MESSAGES else "invalid_terms"
        super().__init__(_MESSAGES[self.code])


def _require(condition: bool, code: str = "invalid_terms") -> None:
    if not condition:
        raise PricingTermsError(code)


def _bounded(value: Any) -> Any:
    try:
        return copy_json(value, name="Pricing terms", max_depth=MAX_DEPTH, max_nodes=MAX_NODES, max_bytes=MAX_BYTES)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        code = "size_limit" if "exceeds" in str(exc) else "invalid_terms"
        raise PricingTermsError(code) from None


def _identifier(value: Any, *, maximum: int = MAX_ID_LENGTH) -> str:
    _require(isinstance(value, str) and 1 <= len(value) <= maximum)
    _require(value == value.strip() and not any(ord(character) < 32 or ord(character) == 127 for character in value))
    _require("*" not in value and "?" not in value)
    return cast("str", value)


def canonical_rate(value: object) -> str:
    """A plain finite nonnegative rate, normalized without Decimal rounding.

    At most 24 integral and 18 fractional digits are supported. Leading zeroes
    other than ``0`` are rejected; trailing fractional zeroes are removed.
    Missing categories are handled by the rule and never converted to zero.
    """
    _require(isinstance(value, str) and len(value) <= 43 and _RATE.fullmatch(value) is not None, "invalid_rate")
    integer, separator, fraction = cast("str", value).partition(".")
    fraction = fraction.rstrip("0")
    return integer + ("." + fraction if separator and fraction else "")


def _aware(value: object) -> datetime:
    _require(isinstance(value, str) and len(value) <= 64 and _TIMESTAMP.fullmatch(value) is not None, "invalid_period")
    timestamp = cast("str", value)
    # ``datetime.fromisoformat`` normalizes e.g. +01:60 to +02:00. Such an
    # offset is not a valid declared instant. RFC3339's -00:00 denotes an
    # unknown local offset, which also cannot establish an effective instant.
    if not timestamp.endswith("Z"):
        _require(timestamp[-6:] != "-00:00" and int(timestamp[-5:-3]) < 24 and int(timestamp[-2:]) < 60,
                 "invalid_period")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        _require(parsed.tzinfo is not None and parsed.utcoffset() is not None, "invalid_period")
        return parsed.astimezone(UTC)
    except (TypeError, ValueError, OverflowError):
        raise PricingTermsError("invalid_period") from None


def _time_text(value: datetime) -> str:
    text = value.isoformat(timespec="microseconds" if value.microsecond else "seconds")
    if value.microsecond:
        head, offset = text.rsplit("+", 1)
        text = head.rstrip("0").rstrip(".") + "+" + offset
    return text.removesuffix("+00:00") + "Z"


@dataclass(frozen=True)
class PricingPeriod:
    """Optional UTC-normalized aware bounds; ``end`` is exclusive.

    Version 1 supports second through microsecond precision and no current-date
    lookup. A period must have at least one non-null bound.
    """

    start: str | None = None
    end: str | None = None

    def __post_init__(self) -> None:
        _require(self.start is not None or self.end is not None, "invalid_period")
        start = _aware(self.start) if self.start is not None else None
        end = _aware(self.end) if self.end is not None else None
        _require(start is None or end is None or start < end, "invalid_period")
        object.__setattr__(self, "start", _time_text(start) if start is not None else None)
        object.__setattr__(self, "end", _time_text(end) if end is not None else None)

    def to_dict(self) -> dict[str, str | None]:
        """Return independent JSON data for the canonical period."""
        return {"start": self.start, "end": self.end}

    def contains(self, timestamp: str | datetime) -> bool:
        """Test an explicit aware instant, never the current system time."""
        if isinstance(timestamp, datetime):
            _require(timestamp.tzinfo is not None and timestamp.utcoffset() is not None, "invalid_period")
            try:
                instant = timestamp.astimezone(UTC)
            except (ValueError, OverflowError):
                raise PricingTermsError("invalid_period") from None
        else:
            instant = _aware(timestamp)
        return (self.start is None or _aware(self.start) <= instant) and (self.end is None or instant < _aware(self.end))


@dataclass(frozen=True)
class PricingRule:
    """One exact identity and a supported declared linear metering convention."""

    rule_id: str
    provider_id: str
    model_id: str
    metering: Mapping[str, str]
    rates_per_million: Mapping[str, str]
    display_decimals: int = DEFAULT_DISPLAY_DECIMALS

    def __post_init__(self) -> None:
        _identifier(self.rule_id, maximum=128)
        _identifier(self.provider_id)
        _identifier(self.model_id)
        metering = _bounded(self.metering)
        rates = _bounded(self.rates_per_million)
        _require(isinstance(metering, dict) and set(metering) == {"input", "output"}, "invalid_metering")
        _require(isinstance(metering["input"], str) and isinstance(metering["output"], str)
                 and metering["input"] in INPUT_MODES and metering["output"] in OUTPUT_MODES, "invalid_metering")
        if metering["input"] == "uniform":
            allowed = {"input"}
        elif metering["input"] == "includes_cache_read":
            allowed = {"fresh_input", "cache_read"}  # The source has no cache-write meter.
        else:
            allowed = {"fresh_input", "cache_read", "cache_write"}
        allowed |= {"output"} if metering["output"] == "uniform" else {"output", "reasoning"}
        _require(isinstance(rates, dict) and not (set(rates) - allowed), "invalid_metering")
        normalized = {key: canonical_rate(value) for key, value in sorted(rates.items())}
        _require(type(self.display_decimals) is int and 0 <= self.display_decimals <= 8)
        object.__setattr__(self, "metering", MappingProxyType(dict(metering)))
        object.__setattr__(self, "rates_per_million", MappingProxyType(normalized))

    def to_dict(self) -> dict[str, Any]:
        """Return canonical rule data; absent rates stay absent."""
        return {"rule_id": self.rule_id, "provider_id": self.provider_id, "model_id": self.model_id,
                "metering": dict(self.metering), "rates_per_million": dict(self.rates_per_million),
                "display_decimals": self.display_decimals}

    def __hash__(self) -> int:
        return hash((self.rule_id, self.provider_id, self.model_id, tuple(sorted(self.metering.items())),
                     tuple(sorted(self.rates_per_million.items())), self.display_decimals))


@dataclass(frozen=True)
class PricingTerms:
    """Frozen validated local terms, identified by canonical content SHA-256."""

    pricing_id: str
    pricing_version: str
    currency: str
    rules: tuple[PricingRule, ...]
    effective_period: PricingPeriod | None = None
    provenance: Mapping[str, str] = field(default_factory=dict)
    schema_version: int = field(default=1, init=False)
    sha256: str = field(init=False)
    _canonical_json: str = field(init=False, repr=False, compare=False)
    _by_id: Mapping[str, PricingRule] = field(init=False, repr=False, compare=False)
    _by_identity: Mapping[tuple[str, str], PricingRule] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.pricing_id, maximum=128)
        _identifier(self.pricing_version, maximum=128)
        _require(isinstance(self.currency, str) and _CURRENCY.fullmatch(self.currency) is not None)
        _require(self.effective_period is None or isinstance(self.effective_period, PricingPeriod), "invalid_period")
        _require(isinstance(self.rules, (tuple, list)) and 1 <= len(self.rules) <= MAX_RULES)
        _require(all(isinstance(rule, PricingRule) for rule in self.rules))
        rules = tuple(sorted(self.rules, key=lambda rule: (rule.provider_id, rule.model_id, rule.rule_id)))
        by_id: dict[str, PricingRule] = {}
        by_identity: dict[tuple[str, str], PricingRule] = {}
        for rule in rules:
            _require(rule.rule_id not in by_id, "duplicate_rule")
            _require((rule.provider_id, rule.model_id) not in by_identity, "duplicate_identity")
            by_id[rule.rule_id] = rule
            by_identity[rule.provider_id, rule.model_id] = rule
        provenance = _bounded(self.provenance)
        _require(isinstance(provenance, dict) and len(provenance) <= 32)
        for key, value in provenance.items():
            _identifier(key, maximum=64)
            _require(isinstance(value, str) and len(value) <= 4096)
        object.__setattr__(self, "rules", rules)
        object.__setattr__(self, "provenance", MappingProxyType(dict(provenance)))
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))
        object.__setattr__(self, "_by_identity", MappingProxyType(by_identity))
        snapshot = _bounded(self.to_dict())
        canonical = json.dumps(snapshot, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "_canonical_json", canonical)
        object.__setattr__(self, "sha256", hashlib.sha256(canonical.encode("ascii")).hexdigest())

    def to_dict(self) -> dict[str, Any]:
        """Independent canonical JSON data; source paths and digests are excluded."""
        return {"schema_version": 1, "pricing_id": self.pricing_id, "pricing_version": self.pricing_version,
                "currency": self.currency, "effective_period": self.effective_period.to_dict() if self.effective_period else None,
                "rules": [rule.to_dict() for rule in self.rules], "provenance": dict(self.provenance)}

    def to_json(self, *, indent: int | None = None) -> str:
        """Canonical JSON by default, or a bounded pretty-print for export."""
        _require(indent is None or type(indent) is int and 0 <= indent <= 8)
        return self._canonical_json if indent is None else json.dumps(self.to_dict(), ensure_ascii=True, sort_keys=True, indent=indent, allow_nan=False)

    def rule(self, rule_id: str) -> PricingRule | None:
        """Return one exact rule ID, with no aliases or fallback selection."""
        return self._by_id.get(rule_id) if isinstance(rule_id, str) else None

    def match(self, provider_id: str, model_id: str) -> PricingRule | None:
        """Return one exact case-sensitive provider/model pair, or ``None``."""
        return self._by_identity.get((provider_id, model_id)) if isinstance(provider_id, str) and isinstance(model_id, str) else None

    def __hash__(self) -> int:
        return hash(self.sha256)


def validate_pricing_terms(value: Mapping[str, Any]) -> PricingTerms:
    """Validate a JSON mapping without opening any referenced resource."""
    _require(isinstance(value, Mapping))
    data = _bounded(value)
    _require(isinstance(data, dict))
    _require(type(data.get("schema_version")) is int and data["schema_version"] == 1, "unsupported_version")
    required = {"schema_version", "pricing_id", "pricing_version", "currency", "rules"}
    _require(required <= set(data) and not (set(data) - required - {"effective_period", "provenance"}))
    _require(isinstance(data["rules"], list) and 1 <= len(data["rules"]) <= MAX_RULES)
    period = data.get("effective_period")
    if period is not None:
        _require(isinstance(period, dict) and not (set(period) - {"start", "end"}), "invalid_period")
        period = PricingPeriod(period.get("start"), period.get("end"))
    rules = []
    rule_keys = {"rule_id", "provider_id", "model_id", "metering", "rates_per_million"}
    for rule in data["rules"]:
        _require(isinstance(rule, dict) and rule_keys <= set(rule) and not (set(rule) - rule_keys - {"display_decimals"}))
        rules.append(PricingRule(rule["rule_id"], rule["provider_id"], rule["model_id"], rule["metering"],
                                 rule["rates_per_million"], rule.get("display_decimals", DEFAULT_DISPLAY_DECIMALS)))
    return PricingTerms(data["pricing_id"], data["pricing_version"], data["currency"], tuple(rules), period, data.get("provenance", {}))


def ensure_pricing_revision_compatible(existing: PricingTerms, incoming: PricingTerms) -> None:
    """Reject conflicting content under the same explicit ID and version.

    There is no process-wide registry. Callers apply this check when combining
    or replacing explicitly selected documents in their own session.
    """
    _require(isinstance(existing, PricingTerms) and isinstance(incoming, PricingTerms))
    if (existing.pricing_id, existing.pricing_version) == (incoming.pricing_id, incoming.pricing_version):
        _require(existing.to_json() == incoming.to_json(), "revision_conflict")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_key")
        result[key] = value
    return result


def _check_json_depth(text: str) -> None:
    depth = 0
    quoted = escaped = False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            _require(depth <= MAX_DEPTH + 1, "size_limit")
        elif character in "]}":
            depth -= 1


def _load_local_bytes(source: str | os.PathLike[str], *, max_bytes: int = MAX_BYTES) -> bytes:
    try:
        name = os.fspath(source)
    except TypeError:
        raise PricingTermsError("not_local_path") from None
    _require(isinstance(name, str) and bool(name) and "\x00" not in name, "not_local_path")
    drive = os.name == "nt" and re.match(r"[A-Za-z]:[\\/]", name)
    _require(not name.startswith(("//", "\\\\")) and (not _URI.match(name) or bool(drive)), "not_local_path")
    descriptor = None
    try:
        prior = os.lstat(name)
        _require(not stat.S_ISLNK(prior.st_mode) and stat.S_ISREG(prior.st_mode), "not_local_path")
        _require(prior.st_size <= max_bytes, "size_limit")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        descriptor = os.open(name, flags)
        before = os.fstat(descriptor)
        _require(stat.S_ISREG(before.st_mode), "not_local_path")
        _require((prior.st_dev, prior.st_ino) == (before.st_dev, before.st_ino), "source_changed")
        _require(before.st_size <= max_bytes, "size_limit")
        data = bytearray()
        while len(data) <= max_bytes:
            block = os.read(descriptor, min(65536, max_bytes + 1 - len(data)))
            if not block:
                break
            data.extend(block)
        _require(len(data) <= max_bytes, "size_limit")
        after = os.fstat(descriptor)
        def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns
        _require(identity(before) == identity(after) and len(data) == after.st_size, "source_changed")
        return bytes(data)
    except OSError:
        raise PricingTermsError("source_unavailable") from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _decode_pricing_json(data: bytes) -> Any:
    try:
        text = data.decode("utf-8-sig")
        _check_json_depth(text)
        return json.loads(text, object_pairs_hook=_unique_object,
                          parse_constant=lambda _value: (_ for _ in ()).throw(PricingTermsError("invalid_json")))
    except PricingTermsError:
        raise
    except (UnicodeError, ValueError, RecursionError, OverflowError):
        raise PricingTermsError("invalid_json") from None


def load_pricing_terms(source: Mapping[str, Any] | str | os.PathLike[str]) -> PricingTerms:
    """Load an explicit JSON mapping or a bounded local regular file.

    JSON duplicate keys, invalid UTF-8, cycles, unknown fields and resource
    overflows fail closed. A URL, archive, directory or document reference is
    never fetched or followed.
    """
    return validate_pricing_terms(source if isinstance(source, Mapping) else _decode_pricing_json(_load_local_bytes(source)))


def pricing_terms_schema() -> dict[str, Any]:
    """Return the bundled standalone input schema, separate from View schemas."""
    return _pricing_schema("pricing_terms")


def _pricing_schema(name: str) -> dict[str, Any]:
    folder = resources.files("agent_trajviz").joinpath("schemas").joinpath("pricing")
    return cast("dict[str, Any]", json.loads(folder.joinpath(name + ".schema.json").read_text(encoding="utf-8")))


def pricing_schemas() -> dict[str, dict[str, Any]]:
    """Return the standalone schemas for terms and explicit rule selections."""
    return {name: _pricing_schema(name) for name in ("pricing_terms", "pricing_bindings")}
