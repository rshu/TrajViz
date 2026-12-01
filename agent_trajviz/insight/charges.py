"""Frozen recorded money and conditional local estimates, without resource I/O."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Context, Decimal, Inexact, Rounded, localcontext
import hashlib
import math
from typing import TYPE_CHECKING, Any, TypedDict, cast
from weakref import ref as weakref_ref

from ..errors import TrajVizError
from .execution_evidence import _freeze, _plain, _safe_reference, build_execution_index
from .native_evidence import get_field_evidence
from .pricing_bindings import PricingBindings, resolve_pricing_bindings, validate_pricing_bindings
from .pricing_capture import validate_charge_evidence
from .pricing_identity import validate_pricing_identity
from .pricing_metering import meter_tokens
from .pricing_terms import PricingTerms, validate_pricing_terms
from .usage_latency import build_usage_latency_index

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_STEPS = 100_000
MAX_OBSERVATIONS = 200_000
MAX_WINDOW = 200
MAX_REFS = 4
MAX_CALCULATIONS = 4
MAX_HASH_BYTES = 268_435_456
MAX_HASH_NODES = 8_000_000
_MONEY_CONTEXT = Context(prec=1200, traps=[Inexact, Rounded])
_FIELDS = ("total", "input", "output", "reasoning", "cache_read", "cache_write")
REASON_CODES = (
    "pricing_terms_not_supplied", "identity_not_source_qualified", "pricing_rule_not_found",
    "timestamp_not_qualified", "outside_terms_period", "explicit_historical_scenario",
    "incomplete_metering", "invalid_metering_source", "recorded_currency_unknown",
    "recorded_amount_unavailable", "recorded_alias_overlap", "duplicate_recorded_location",
    "recorded_reference_scope", "copied_context_charge", "partial_recorded_charge",
    "recorded_includes_children", "unsupported_charge_evidence", "charge_capture_truncated",
    "modeled_charge_incomplete", "recorded_charge_coverage_incomplete", "recorded_currency_mismatch",
    "recorded_scope_not_comparable", "multiple_recorded_currencies", "no_eligible_usage",
    "charge_snapshot_limit",
)


class ChargesError(TrajVizError, ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__("Charges cannot be projected for the supplied recording or options.")


class ChargesData(TypedDict):
    schema_version: int
    scope: dict[str, Any]
    terms: dict[str, Any] | None
    bindings: dict[str, Any] | None
    recorded: dict[str, Any]
    modeled: dict[str, Any]
    comparison: dict[str, Any]
    reconciliation: dict[str, Any]
    binding_discovery: dict[str, Any]
    rows: list[dict[str, Any]]
    window: dict[str, Any]
    findings: list[dict[str, Any]]


@dataclass(frozen=True)
class ChargesIndex:
    owner_ref: Any
    sha256: str
    eligible_positions: frozenset[int]
    atoms: tuple[Mapping[str, Any], ...]
    groups: Mapping[str, tuple[Mapping[str, Any], ...]]
    observations: tuple[Mapping[str, Any], ...]
    scope: Mapping[str, Any]
    observations_by_position: Mapping[int, tuple[Mapping[str, Any], ...]]
    capture_issues: Mapping[str, int]

    @property
    def usage_snapshot_sha256(self) -> str:
        return self.sha256


def _text(value: object, maximum: int = 4096) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= maximum else None


def _refs(values: Sequence[Any]) -> list[dict[str, Any]]:
    result = []
    for value in values:
        if not isinstance(value, Mapping):
            continue
        ref = _safe_reference(dict(value))
        if ref and ref not in result:
            result.append(ref)
        if len(result) == MAX_REFS:
            break
    return result


def _money(value: Decimal | None) -> str | None:
    if value is None:
        return None
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _sum(values: Sequence[str | None]) -> str | None:
    numbers = [Decimal(value) for value in values if value is not None]
    with localcontext(_MONEY_CONTEXT):
        return _money(sum(numbers, Decimal(0))) if numbers else None


class _Digest:
    """Length-framed incremental hashing avoids duplicating transcript bodies."""

    def __init__(self) -> None:
        self.hash = hashlib.sha256()
        self.bytes = 0
        self.nodes = 0
        self.active: set[int] = set()

    def write(self, value: bytes) -> None:
        self.bytes += len(value)
        if self.bytes > MAX_HASH_BYTES:
            raise ChargesError("snapshot_limit")
        self.hash.update(value)

    def add(self, value: Any, depth: int = 0) -> None:
        self.nodes += 1
        if self.nodes > MAX_HASH_NODES or depth > 64:
            raise ChargesError("snapshot_limit")
        if value is None:
            self.write(b"N;")
        elif type(value) is bool:
            self.write(b"T;" if value else b"F;")
        elif type(value) is int:
            size = max(1, (value.bit_length() + 7) // 8)
            if size > MAX_HASH_BYTES - self.bytes:
                raise ChargesError("snapshot_limit")
            self.write(b"I" + str(size).encode() + (b"-" if value < 0 else b"+"))
            self.write(abs(value).to_bytes(size, "big"))
        elif type(value) is float:
            self.write(b"D" + (value.hex() if math.isfinite(value) else "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf").encode() + b";")
        elif isinstance(value, str):
            if len(value) > MAX_HASH_BYTES - self.bytes:
                raise ChargesError("snapshot_limit")
            self.write(b"S" + str(len(value)).encode() + b":")
            for start in range(0, len(value), 4096):
                self.write(value[start:start + 4096].encode("utf-8", "surrogatepass"))
        elif isinstance(value, (Mapping, list, tuple)):
            identity = id(value)
            if identity in self.active:
                raise ChargesError("invalid_snapshot")
            self.active.add(identity)
            try:
                self.write((b"M" if isinstance(value, Mapping) else b"L") + str(len(value)).encode() + b":")
                if isinstance(value, Mapping):
                    if any(not isinstance(key, str) for key in value):
                        raise ChargesError("invalid_snapshot")
                    for key in sorted(value):
                        self.add(key, depth + 1)
                        self.add(value[key], depth + 1)
                else:
                    for item in value:
                        self.add(item, depth + 1)
            finally:
                self.active.remove(identity)
        else:
            raise ChargesError("invalid_snapshot")


def _identity(step: Mapping[str, Any], reference: Mapping[str, Any], format_id: str) -> dict[str, Any]:
    candidate = step.get("_pricing_identity")
    try:
        validated = validate_pricing_identity(candidate, format_id)
    except ValueError:
        validated = None
    if validated is not None:
        candidate = validated
        return {"provider_id": _text(candidate.get("provider_id")), "model_id": _text(candidate.get("model_id")),
                "origin_quality": candidate["origin_quality"], "basis": candidate["basis"],
                "source_refs": _refs([*candidate.get("source_refs", ()), reference]),
                "timestamp": _text(candidate.get("timestamp"), 64), "timestamp_basis": candidate["timestamp_basis"]}
    return {"provider_id": _text(step.get("provider_id")), "model_id": _text(step.get("model_id")),
            "origin_quality": "unknown", "basis": "unqualified_normalized_identity", "source_refs": _refs([reference]),
            "timestamp": None, "timestamp_basis": "unknown"}


def _stable_ref(reference: Mapping[str, Any], member_hashes: Mapping[str, str]) -> dict[str, Any]:
    result = {key: value for key, value in reference.items() if key not in {"member_id", "step_position", "workflow_index"}}
    if reference.get("member_id") in member_hashes:
        result["member_content_sha256"] = member_hashes[reference["member_id"]]
    return result


def _content(step: Mapping[str, Any]) -> dict[str, Any]:
    result = {key: step.get(key) for key in ("role", "text_preview", "finish", "id", "message_id", "parent_id", "session_id", "thread_id")}
    result["parts"] = [{key: part[key] for key in ("type", "text", "thinking", "summary", "reason", "content") if key in part}
                       for part in step.get("parts", ()) if isinstance(part, Mapping)]
    result["tools"] = [{key: call.get(key) for key in ("tool_name", "tool_id", "input", "output", "status", "error")}
                       for call in step.get("tool_calls", ()) if isinstance(call, Mapping)]
    return result


def _capture(value: Any, owner: int | None, reference: Mapping[str, Any] | None, copied: bool,
             issues: Counter[str], format_id: str) -> list[dict[str, Any]]:
    if value is None:
        return []
    try:
        evidence = validate_charge_evidence(value)
        if evidence["producer"] != format_id:
            raise ValueError("Invalid recorded charge format.")
    except ValueError:
        issues["unsupported_charge_evidence"] += 1
        return []
    issues["charge_capture_truncated"] += evidence["truncated_facts"]
    result = []
    for source in evidence["facts"]:
        fact = dict(source)
        if owner is not None and reference is not None:
            refs = [{**dict(reference), **native, "step_position": owner,
                     "workflow_index": reference.get("workflow_index")} for native in fact["source_refs"]]
            fact["source_refs"] = _refs(refs or [dict(reference)])
        fact["owner_position"] = owner
        reasons = []
        if copied or fact["copied_context"]:
            reasons.append("copied_context_charge")
        elif owner is None or fact["accounting_scope"] != "loaded_row" or fact["kind"] == "source_aggregate" or not fact["participates_in_current_recording"]:
            reasons.append("recorded_reference_scope")
        if fact["amount_decimal"] is None:
            reasons.append("recorded_amount_unavailable")
        if fact["currency"] is None:
            reasons.append("recorded_currency_unknown")
        if fact["status"] not in {"observed", "derived"} and fact["amount_decimal"] is not None:
            reasons.append("partial_recorded_charge")
        if fact["includes_children"] is True:
            reasons.append("recorded_includes_children")
        fact["reason_codes"] = sorted(reasons)
        fact["aggregation_status"] = "reference_only" if "recorded_reference_scope" in reasons else "excluded" if reasons else "included"
        result.append(fact)
    return result


def _classify_observations(observations: list[dict[str, Any]], member_hashes: Mapping[str, str]) -> None:
    overlap: dict[str, list[int]] = defaultdict(list)
    locations: dict[str, list[int]] = defaultdict(list)
    for number, fact in enumerate(observations):
        if (fact["owner_position"] is None or fact["accounting_scope"] != "loaded_row"
                or "copied_context_charge" in fact["reason_codes"]):
            continue
        if fact["overlap_group"]:
            overlap[fact["overlap_group"]].append(number)
        # A native monetary location, not a displayed amount or a reused ID.
        refs = [_stable_ref(ref, member_hashes) for ref in fact["source_refs"]]
        if refs and any(ref.get("json_pointer") is not None or ref.get("raw_index") is not None for ref in refs):
            digest = _Digest()
            digest.add([fact["basis"], fact["scope_identity"], refs])
            locations[digest.hash.hexdigest()].append(number)
    for code, families in (("recorded_alias_overlap", overlap), ("duplicate_recorded_location", locations)):
        for indices in families.values():
            if len(indices) < 2 or code == "recorded_alias_overlap" and all(observations[index]["alias_status"] == "distinct" for index in indices):
                continue
            for index in indices:
                fact = observations[index]
                fact["reason_codes"] = sorted({*fact["reason_codes"], code})
                if fact["aggregation_status"] != "reference_only":
                    fact["aggregation_status"] = "excluded"


def build_charges_index(run: Trajectory) -> ChargesIndex:
    """Pin counters, identities, content and monetary observations together."""
    if len(run.steps) > MAX_STEPS:
        raise ChargesError("snapshot_limit")
    # Charges pin current normalized rows coherently, even when another view
    # cached an older usage/execution generation. No source body is reloaded.
    usage = build_usage_latency_index(run, execution_index=build_execution_index(run))
    if len(usage.atoms) != len(run.steps):
        raise ChargesError("snapshot_limit")
    members = run.import_report.get("members", ())
    member_hashes: dict[str, str] = {member["id"]: cast("str", member["sha256"]) for member in members
                     if isinstance(member, Mapping) and isinstance(member.get("id"), str) and isinstance(member.get("sha256"), str)}
    digest = _Digest()
    digest.add("charges_usage_snapshot_v1")
    atoms = []
    observations = []
    issues: Counter[str] = Counter()
    eligible = set()
    for position, source in enumerate(usage.atoms):
        step = dict(run.steps[position])
        reference = dict(source["source_ref"])
        identity = _identity(step, reference, run.format)
        counts = dict(source["snapshot"]["tokens"])
        for key in _FIELDS:
            if source["invalid"][key] or get_field_evidence(step, "tokens." + key).get("reason") == "invalid_source_value":
                counts[key] = False  # A rejected source value must not become a free unknown meter.
        is_eligible = bool(sum(source["ledger"][key] for key in ("observed", "partial", "missing"))) and not source["copied"] and not source["deterministic"]
        if is_eligible:
            eligible.add(position)
        atom = {"position": position, "counts": counts, "fields": dict(source["fields"]), "ledger": dict(source["ledger"]),
                "identity": identity, "source_ref": reference, "eligible": is_eligible, "copied": source["copied"]}
        atoms.append(atom)
        facts = _capture(step.get("_charge_evidence"), position, reference, bool(source["copied"]), issues, run.format)
        observations.extend(facts)
        if len(observations) > MAX_OBSERVATIONS:
            raise ChargesError("snapshot_limit")
        stable_identity = {**identity, "source_refs": [_stable_ref(ref, member_hashes) for ref in identity["source_refs"]]}
        digest.add([position, counts, atom["fields"], atom["ledger"], stable_identity,
                    _stable_ref(reference, member_hashes), atom["copied"], _content(step)])
    observations.extend(_capture(run.raw.get("_charge_evidence"), None, None, False, issues, run.format))
    if len(observations) > MAX_OBSERVATIONS:
        raise ChargesError("snapshot_limit")
    _classify_observations(observations, member_hashes)
    for fact in observations:
        stable = {key: value for key, value in fact.items() if key not in {"source_refs", "id"}}
        stable["source_refs"] = [_stable_ref(ref, member_hashes) for ref in fact["source_refs"]]
        digest.add(stable)
    groups = {axis: [_plain(descriptor) for descriptor in usage.groups[axis]] for axis in ("task", "context", "operation")}
    represented: set[int] = set()
    for descriptor in groups["operation"]:
        owned = descriptor.get("usage_positions", ()) if descriptor.get("operation_kind") == "step" else ()
        descriptor["charge_positions"] = list(owned)
        represented.update(owned)
    for position, atom in enumerate(atoms):
        if position not in represented:
            groups["operation"].append({"id": f"charge-step:{position}", "group": "operation", "label": "Recorded step",
                "positions": [position], "usage_positions": [position], "charge_positions": [position], "source_ref": atom["source_ref"],
                "source_ref_basis": "exact_step", "task_id": None, "context_id": usage.position_context.get(position),
                "operation_kind": "step", "native_span": None, "participates_in_runtime": not atom["copied"]})
    for axis in ("task", "context"):
        for descriptor in groups[axis]:
            descriptor["charge_positions"] = list(descriptor["positions"])
    digest.add({axis: [[descriptor["id"], descriptor["charge_positions"]] for descriptor in descriptors] for axis, descriptors in groups.items()})
    digest.add({code: count for code, count in issues.items() if count})
    by_position: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fact in observations:
        if fact["owner_position"] is not None:
            by_position[fact["owner_position"]].append(fact)
    sha = digest.hash.hexdigest()
    return ChargesIndex(weakref_ref(run), sha, frozenset(eligible), _freeze(atoms), _freeze(groups), _freeze(observations),
        _freeze({"identity_scope": "loaded_snapshot", "usage_snapshot_sha256": sha, "total_source_steps": len(atoms),
                 "eligible_usage_rows": len(eligible), "copied_steps_excluded": sum(atom["copied"] for atom in atoms),
                 "capture_complete": None, "index_complete": not any(issues.values())}),
        _freeze(dict(by_position)), _freeze({code: count for code, count in issues.items() if count}))


def _recorded(observations: Sequence[Mapping[str, Any]], eligible: frozenset[int], *, limit: int) -> dict[str, Any]:
    included = [fact for fact in observations if fact["aggregation_status"] == "included"]
    currencies = sorted({fact["currency"] for fact in included})
    totals = [{"currency": currency, "amount_decimal": _sum([fact["amount_decimal"] for fact in included if fact["currency"] == currency]),
               "observations": sum(fact["currency"] == currency for fact in included),
               "source_refs": _refs([ref for fact in included if fact["currency"] == currency for ref in fact["source_refs"]])} for currency in currencies]
    recorded_positions = {fact["owner_position"] for fact in observations
                          if fact["amount_decimal"] is not None} & eligible
    subtotal_positions = {fact["owner_position"] for fact in included} & eligible
    excluded = sum(fact["aggregation_status"] == "excluded" for fact in observations)
    refs = sum(fact["aggregation_status"] == "reference_only" for fact in observations)
    ordered = sorted(observations, key=lambda fact: fact["aggregation_status"] != "reference_only")
    status = ("available" if included and not excluded and subtotal_positions == eligible else
              "partial" if any(fact["amount_decimal"] is not None for fact in observations) else "unavailable")
    return {"status": status,
            "known_subtotals": totals, "observations": [_plain(fact) for fact in ordered[:limit]],
            "observation_count": len(observations), "returned_observations": min(len(observations), limit),
            "observations_truncated": len(observations) > limit,
            "coverage": {"eligible_rows": len(eligible), "rows_with_recorded_amount": len(recorded_positions),
                         "rows_missing_recorded_amount": len(eligible - recorded_positions), "included_observations": len(included),
                         "excluded_observations": excluded, "reference_observations": refs},
            "reason_codes": sorted({reason for fact in observations for reason in fact["reason_codes"]})}


def _decision(atom: Mapping[str, Any], terms: PricingTerms | None, selection: Any = None) -> dict[str, Any]:
    identity = atom["identity"]
    rule = selection[0] if selection else None
    basis = "explicit_user_binding" if selection else "unmatched"
    reasons = []
    period_basis = "not_restricted"
    if terms is None:
        reasons.append("pricing_terms_not_supplied")
    elif rule is None:
        if identity["origin_quality"] != "source_explicit" or not identity["provider_id"] or not identity["model_id"]:
            reasons.append("identity_not_source_qualified")
        else:
            rule = terms.match(identity["provider_id"], identity["model_id"])
            basis = "recorded_identity" if rule else "unmatched"
            if rule is None:
                reasons.append("pricing_rule_not_found")
    if rule is not None and terms is not None and terms.effective_period is not None:
        inside = False
        if identity["timestamp_basis"] == "recorded_utc" and identity["timestamp"]:
            try:
                inside = terms.effective_period.contains(identity["timestamp"])
            except ValueError:
                pass
        if inside:
            period_basis = "recorded_in_period"
        elif selection and selection[1].allow_outside_period:
            period_basis = "explicit_historical_scenario"
            reasons.append("explicit_historical_scenario")
        else:
            reasons.append("outside_terms_period" if identity["timestamp_basis"] == "recorded_utc" and identity["timestamp"] else "timestamp_not_qualified")
    blocked = any(reason in {"outside_terms_period", "timestamp_not_qualified"} for reason in reasons)
    calculation = None
    if rule is not None and not blocked:
        result = meter_tokens(metering=rule.metering, rates_per_million=rule.rates_per_million,
                              counts=atom["counts"], field_statuses=atom["fields"])
        if result["status"] != "complete":
            reasons.append("invalid_metering_source" if result["coverage"]["invalid_components"] else "incomplete_metering")
        calculation = {"step_position": atom["position"], "rule_id": rule.rule_id, "binding_basis": basis,
            "period_basis": period_basis, "recorded_identity": _plain(identity),
            "billing_identity": {"provider_id": rule.provider_id, "model_id": rule.model_id},
            "result": result, "source_refs": _refs([atom["source_ref"]])}
    return {"position": atom["position"], "identity": identity, "rule_id": rule.rule_id if rule else None,
            "match_basis": basis, "calculation": calculation, "reason_codes": reasons, "source_ref": atom["source_ref"]}


def _modeled(decisions: Sequence[Mapping[str, Any]], currency: str | None) -> dict[str, Any]:
    calculations = [decision["calculation"] for decision in decisions if decision["calculation"] is not None]
    complete = sum(calc["result"]["status"] == "complete" for calc in calculations)
    partial = sum(calc["result"]["status"] == "partial" for calc in calculations)
    subtotal = _sum([calc["result"]["known_subtotal"] for calc in calculations])
    done = bool(decisions) and complete == len(decisions)
    status = "complete" if done else "partial" if subtotal is not None else "unavailable"
    return {"currency": currency, "complete_amount": subtotal if done else None, "known_subtotal": subtotal,
            "status": status, "is_lower_bound": status == "partial" and len(calculations) == len(decisions)
                and all(calc["result"]["status"] == "complete" or calc["result"]["is_lower_bound"] for calc in calculations),
            "coverage": {"eligible_rows": len(decisions), "matched_rows": len(calculations), "complete_rows": complete,
                "partial_rows": partial, "unpriced_rows": len(decisions)-complete-partial,
                "invalid_rows": sum(bool(calc["result"]["coverage"]["invalid_components"]) for calc in calculations),
                "explicit_binding_rows": sum(calc["binding_basis"] == "explicit_user_binding" for calc in calculations),
                "automatic_match_rows": sum(calc["binding_basis"] == "recorded_identity" for calc in calculations)},
            "reason_codes": sorted({reason for decision in decisions for reason in decision["reason_codes"]}
                                   | ({"no_eligible_usage"} if not decisions else set())),
            "calculations": [_plain(calc) for calc in calculations[:MAX_CALCULATIONS]], "calculation_count": len(calculations),
            "calculations_truncated": len(calculations) > MAX_CALCULATIONS}


def _comparison(recorded: Mapping[str, Any], modeled: Mapping[str, Any], observations: Sequence[Mapping[str, Any]], eligible: frozenset[int], *, capture_complete: bool = True) -> dict[str, Any]:
    reasons = []
    if not capture_complete:
        reasons.append("recorded_scope_not_comparable")
    if modeled["complete_amount"] is None:
        reasons.append("modeled_charge_incomplete")
    included = [fact for fact in observations if fact["aggregation_status"] == "included"]
    owners = Counter(fact["owner_position"] for fact in included)
    if set(owners) != set(eligible) or any(count != 1 for count in owners.values()) or not eligible:
        reasons.append("recorded_charge_coverage_incomplete")
    if (any(fact["kind"] != "source_step_charge" or fact["status"] not in {"observed", "derived"} for fact in included)
            or recorded["coverage"]["excluded_observations"]):
        reasons.append("recorded_scope_not_comparable")
    totals = recorded["known_subtotals"]
    if len(totals) != 1:
        reasons.append("multiple_recorded_currencies" if len(totals)>1 else "recorded_charge_coverage_incomplete")
    elif totals[0]["currency"] != modeled["currency"]:
        reasons.append("recorded_currency_mismatch")
    comparable = not reasons
    recorded_amount = totals[0]["amount_decimal"] if comparable else None
    modeled_amount = modeled["complete_amount"] if comparable else None
    with localcontext(_MONEY_CONTEXT):
        difference = _money(Decimal(str(modeled_amount))-Decimal(str(recorded_amount))) if comparable else None
    return {"status": "comparable" if comparable else "not_comparable", "currency": modeled["currency"] if comparable else None,
            "recorded_amount": recorded_amount, "modeled_amount": modeled_amount, "difference": difference, "reason_codes": sorted(set(reasons))}


def _check(field: str, currency: str, session: str | None, partitions: Sequence[str | None]) -> dict[str, Any]:
    partitioned = _sum(partitions)
    with localcontext(_MONEY_CONTEXT):
        difference = _money(Decimal(partitioned)-Decimal(session)) if partitioned is not None and session is not None else None
    return {"field": field, "currency": currency, "session_amount": session, "partitioned_amount": partitioned,
            "difference": difference, "status": "reconciled" if difference == "0" else "mismatch" if difference is not None else "unavailable"}


def unavailable_charges(run: Trajectory, *, group_by: str, limit: int) -> ChargesData:
    """Keep a collection of views exportable when charge indexing reaches its budget."""
    reason = "charge_snapshot_limit"
    recorded = _recorded((), frozenset(), limit=0)
    modeled = _modeled((), None)
    recorded["reason_codes"] = modeled["reason_codes"] = [reason]
    comparison = _comparison(recorded, modeled, (), frozenset(), capture_complete=False)
    return {"schema_version": 1, "scope": {"identity_scope": "loaded_snapshot", "usage_snapshot_sha256": None,
        "total_source_steps": len(run.steps), "eligible_usage_rows": None, "copied_steps_excluded": None,
        "capture_complete": None, "index_complete": False}, "terms": None, "bindings": None,
        "recorded": recorded, "modeled": modeled, "comparison": comparison,
        "reconciliation": {"status": "unavailable", "task": [], "context": [], "operation": []},
        "binding_discovery": {"eligible_rows": 0, "explicit_binding_rows": 0, "automatic_match_rows": 0,
            "needs_binding_rows": 0, "returned_rows": 0, "truncated": True, "rows": []}, "rows": [],
        "window": {"group_by": group_by, "offset": 0, "limit": limit, "returned": 0, "total": 0, "has_more": False},
        "findings": [{"code": reason, "count": 1, "source_refs": []}]}


def build_charges(
    run: Trajectory, *, group_by: str = "task", offset: int = 0, limit: int = 100,
    terms: PricingTerms | Mapping[str, Any] | None = None, bindings: PricingBindings | Mapping[str, Any] | None = None,
    index: ChargesIndex | None = None,
) -> ChargesData:
    """Project captured observations and explicitly selected local flat terms."""
    if not isinstance(group_by, str) or group_by not in {"task", "context", "operation"}:
        raise ChargesError("invalid_group_by")
    if type(offset) is not int or offset < 0:
        raise ChargesError("invalid_offset")
    if type(limit) is not int or not 1 <= limit <= MAX_WINDOW:
        raise ChargesError("invalid_limit")
    try:
        selected = index if index is not None else run._charges_index
    except ChargesError as exc:
        if exc.code != "snapshot_limit" or terms is not None or bindings is not None:
            raise
        return unavailable_charges(run, group_by=group_by, limit=limit)
    if not isinstance(selected, ChargesIndex) or selected.owner_ref() is not run:
        raise ChargesError("mismatched_index")
    if terms is not None:
        terms = validate_pricing_terms(terms.to_dict() if isinstance(terms, PricingTerms) else terms)
    if bindings is not None and terms is None:
        raise ChargesError("bindings_without_terms")
    receipt = validate_pricing_bindings(bindings.to_dict() if isinstance(bindings, PricingBindings) else bindings) if bindings is not None else None
    resolved = resolve_pricing_bindings(receipt, terms, selected.sha256, selected.eligible_positions) if receipt is not None and terms is not None else {}
    decisions = {position: _decision(selected.atoms[position], terms, resolved.get(position)) for position in sorted(selected.eligible_positions)}
    currency = terms.currency if terms is not None else None
    modeled = _modeled(list(decisions.values()), currency)
    recorded = _recorded(selected.observations, selected.eligible_positions, limit=200)
    comparison = _comparison(recorded, modeled, selected.observations, selected.eligible_positions)
    if selected.capture_issues:
        recorded["reason_codes"] = sorted(set(recorded["reason_codes"]) | {code for code, count in selected.capture_issues.items() if count})
        if recorded["status"] == "available":
            recorded["status"] = "partial"
        comparison = {**comparison, "status": "not_comparable", "currency": None, "recorded_amount": None,
                      "modeled_amount": None, "difference": None,
                      "reason_codes": sorted({*comparison["reason_codes"], "recorded_scope_not_comparable"})}
    safe_by_position: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for fact in selected.observations:
        if fact["aggregation_status"] == "included":
            safe_by_position[fact["owner_position"]][fact["currency"]].append(fact["amount_decimal"])
    checks = {}
    for axis, descriptors in selected.groups.items():
        rows = []
        if currency is not None:
            partitions = [_sum([decisions[position]["calculation"]["result"]["known_subtotal"] for position in descriptor["charge_positions"]
                                if position in decisions and decisions[position]["calculation"] is not None]) for descriptor in descriptors]
            rows.append(_check("modeled_known_subtotal", currency, modeled["known_subtotal"], partitions))
        for total in recorded["known_subtotals"]:
            partitions = [_sum([amount for position in descriptor["charge_positions"] for amount in safe_by_position.get(position, {}).get(total["currency"], ())]) for descriptor in descriptors]
            rows.append(_check("recorded_known_subtotal", total["currency"], total["amount_decimal"], partitions))
        checks[axis] = rows
    actual_checks = [check for rows in checks.values() for check in rows if check["status"] != "unavailable"]
    reconciliation = {"status": "mismatch" if any(check["status"] == "mismatch" for check in actual_checks) else "reconciled" if actual_checks else "unavailable", **checks}
    descriptors = selected.groups[group_by]
    start = min(offset, len(descriptors))
    rows = []
    for descriptor in descriptors[start:start+limit]:
        positions = descriptor["charge_positions"]
        own_eligible = frozenset(position for position in positions if position in decisions)
        own_observations = [fact for position in positions for fact in selected.observations_by_position.get(position, ())]
        own_recorded = _recorded(own_observations, own_eligible, limit=16)
        own_modeled = _modeled([decisions[position] for position in sorted(own_eligible)], currency)
        if selected.capture_issues:
            own_recorded["reason_codes"] = sorted(set(own_recorded["reason_codes"]) | set(selected.capture_issues))
            if own_recorded["status"] == "available":
                own_recorded["status"] = "partial"
        row = {key: _plain(descriptor.get(key)) for key in ("id", "group", "label", "source_ref", "source_ref_basis", "task_id", "context_id", "operation_kind", "native_span", "participates_in_runtime")}
        row.update(source_refs=_refs([selected.atoms[position]["source_ref"] for position in positions]),
                   eligible_usage_rows=len(own_eligible), recorded=own_recorded, modeled=own_modeled,
                   comparison=_comparison(own_recorded, own_modeled, own_observations, own_eligible, capture_complete=not bool(selected.capture_issues)),
                   identity=_plain(selected.atoms[positions[0]]["identity"]) if len(positions)==1 else None)
        rows.append(row)
    discovery = []
    for decision in sorted(decisions.values(), key=lambda item: item["calculation"] is not None)[:200]:
        identity = decision["identity"]
        discovery.append({"step_position": decision["position"], "source_ref": _plain(decision["source_ref"]),
            "provider_id": identity["provider_id"], "model_id": identity["model_id"], "origin_quality": identity["origin_quality"],
            "identity_basis": identity["basis"], "timestamp": identity["timestamp"], "timestamp_basis": identity["timestamp_basis"],
            "rule_id": decision["rule_id"], "match_basis": decision["match_basis"], "reason_codes": decision["reason_codes"]})
    reasons = Counter(reason for decision in decisions.values() for reason in decision["reason_codes"])
    reasons.update(reason for fact in selected.observations for reason in fact["reason_codes"])
    reasons.update({key: count for key, count in selected.capture_issues.items() if count})
    return {"schema_version": 1, "scope": _plain(selected.scope),
        "terms": {"pricing_id": terms.pricing_id, "pricing_version": terms.pricing_version, "terms_sha256": terms.sha256,
                  "currency": terms.currency, "effective_period": terms.effective_period.to_dict() if terms.effective_period else None} if terms else None,
        "bindings": {"bindings_sha256": receipt.sha256, "usage_snapshot_sha256": receipt.usage_snapshot_sha256,
                     "terms_sha256": receipt.terms_sha256, "selection_count": len(receipt.selections)} if receipt else None,
        "recorded": recorded, "modeled": modeled, "comparison": comparison, "reconciliation": reconciliation,
        "binding_discovery": {"eligible_rows": len(decisions), "explicit_binding_rows": modeled["coverage"]["explicit_binding_rows"],
            "automatic_match_rows": modeled["coverage"]["automatic_match_rows"],
            "needs_binding_rows": sum(decision["calculation"] is None for decision in decisions.values()),
            "returned_rows": len(discovery), "truncated": len(decisions)>len(discovery), "rows": discovery},
        "rows": rows, "window": {"group_by": group_by, "offset": start, "limit": limit, "returned": len(rows),
                                 "total": len(descriptors), "has_more": start+len(rows)<len(descriptors)},
        "findings": [{"code": code, "count": count, "source_refs": []} for code, count in sorted(reasons.items()) if count][:50]}
