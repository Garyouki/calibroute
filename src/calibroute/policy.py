"""Fit and apply auditable accept/review/abstain policies."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .bounds import clopper_pearson_upper
from .costs import ActionCosts
from .groups import check_group_by, count_groups, group_keys
from .models import Action, Decision, PredictionRecord
from .shift import calibrate_js_threshold, confidence_histogram, js_divergence


@dataclass(frozen=True)
class GatePolicy:
    """A portable decision policy fitted only on labeled validation data."""

    accept_threshold: float
    review_threshold: float
    max_validation_risk: float
    validation_coverage: float
    reference_histogram: list[float]
    histogram_bins: int = 10
    max_js_divergence: float | None = None
    declared_risk_limit: float | None = None
    risk_upper_bound: float | None = None
    risk_method: str = "empirical"
    confidence_level: float = 0.95
    shift_confidence_level: float = 0.95
    shift_resamples: int = 500
    shift_min_batch_size: int = 20
    shift_effect_floor: float = 0.02
    shift_seed: int = 0
    objective: str = "max_coverage"
    costs: dict[str, float] | None = None
    validation_expected_cost: float | None = None
    validation_all_human_cost: float | None = None
    accept_disabled: bool = False
    infeasibility: dict[str, object] | None = None
    schema_version: str = "1.3"
    label_version: str | None = None
    group_by: str | None = None
    validation_accepted_groups: int | None = None
    validation_group_errors: int | None = None

    def __post_init__(self) -> None:
        if self.schema_version == "1.5" and self.group_by is None:
            raise ValueError("schema 1.5 requires group_by. Reload the original policy.")
        if self.group_by is not None:
            check_group_by(self.group_by)
        if self.schema_version == "1.4" and self.label_version is None:
            raise ValueError("schema 1.4 requires label_version. Reload the original policy.")
        if self.label_version is not None and (
            not isinstance(self.label_version, str)
            or not self.label_version
            or self.label_version != self.label_version.strip()
        ):
            raise ValueError("label_version must be a nonempty string without outer whitespace")
        if not 0 <= self.review_threshold <= self.accept_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= review <= accept <= 1")
        if not 0 <= self.max_validation_risk <= 1:
            raise ValueError("max_validation_risk must be between 0 and 1")
        if not isinstance(self.accept_disabled, bool):
            raise TypeError("accept_disabled must be a boolean")
        if self.accept_disabled:
            if self.validation_coverage != 0:
                raise ValueError("an all-human policy must have zero validation_coverage")
        elif not 0 < self.validation_coverage <= 1:
            raise ValueError("validation_coverage must be in (0, 1]")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}")
        if self.costs is not None:
            ActionCosts.from_dict(self.costs)
        if self.histogram_bins != len(self.reference_histogram):
            raise ValueError("histogram_bins must match reference_histogram length")
        if (
            self.histogram_bins < 2
            or any(not math.isfinite(value) or value < 0 for value in self.reference_histogram)
            or sum(self.reference_histogram) <= 0
        ):
            raise ValueError("reference_histogram requires finite nonnegative positive mass")
        if self.risk_method not in {"empirical", "clopper_pearson"}:
            raise ValueError("risk_method must be empirical or clopper_pearson")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be in (0, 1)")
        if self.shift_min_batch_size < 1:
            raise ValueError("shift_min_batch_size must be positive")
        if not 0 <= self.shift_effect_floor <= 1:
            raise ValueError("shift_effect_floor must be between 0 and 1")
        if self.shift_resamples < 20:
            raise ValueError("shift_resamples must be at least 20")
        if not 0 < self.shift_confidence_level < 1:
            raise ValueError("shift_confidence_level must be in (0, 1)")
        if self.max_js_divergence is not None and (
            not math.isfinite(self.max_js_divergence) or self.max_js_divergence < 0
        ):
            raise ValueError("max_js_divergence must be non-negative")
        for value, name in (
            (self.declared_risk_limit, "declared_risk_limit"),
            (self.risk_upper_bound, "risk_upper_bound"),
        ):
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def check_label_version(self, current: str | None) -> None:
        """Require an explicit match whenever either side declares a label definition."""
        if current != self.label_version:
            raise ValueError(
                f"label version mismatch (policy={self.label_version!r}, batch={current!r}). "
                "Check the batch version. If definitions changed, refit and revalidate."
            )

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        if self.label_version is None:
            del data["label_version"]
        if self.group_by is None:
            for name in ("group_by", "validation_accepted_groups", "validation_group_errors"):
                del data[name]
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> GatePolicy:
        risk_method = str(payload.get("risk_method", "empirical"))
        risk_upper_bound = payload.get("risk_upper_bound")
        return cls(
            accept_threshold=float(payload["accept_threshold"]),
            review_threshold=float(payload["review_threshold"]),
            max_validation_risk=float(payload["max_validation_risk"]),
            validation_coverage=float(payload["validation_coverage"]),
            reference_histogram=[float(value) for value in payload["reference_histogram"]],
            histogram_bins=int(payload.get("histogram_bins", 10)),
            max_js_divergence=(
                None
                if payload.get("max_js_divergence") is None
                else float(payload["max_js_divergence"])
            ),
            declared_risk_limit=(
                None
                if payload.get("declared_risk_limit") is None
                else float(payload["declared_risk_limit"])
            ),
            risk_upper_bound=(
                float(risk_upper_bound)
                if risk_method == "clopper_pearson" and risk_upper_bound is not None
                else None
            ),
            risk_method=risk_method,
            confidence_level=float(payload.get("confidence_level", 0.95)),
            shift_confidence_level=float(payload.get("shift_confidence_level", 0.95)),
            shift_resamples=int(payload.get("shift_resamples", 500)),
            shift_min_batch_size=int(payload.get("shift_min_batch_size", 20)),
            shift_effect_floor=float(payload.get("shift_effect_floor", 0.02)),
            shift_seed=int(payload.get("shift_seed", 0)),
            objective=str(payload.get("objective", "max_coverage")),
            costs=(
                None
                if payload.get("costs") is None
                else ActionCosts.from_dict(payload["costs"]).as_dict()
            ),
            validation_expected_cost=_optional_float(payload.get("validation_expected_cost")),
            validation_all_human_cost=_optional_float(payload.get("validation_all_human_cost")),
            accept_disabled=payload.get("accept_disabled", False),
            infeasibility=payload.get("infeasibility"),
            schema_version=str(payload.get("schema_version", "1.0")),
            label_version=payload.get("label_version"),
            group_by=payload.get("group_by"),
            validation_accepted_groups=payload.get("validation_accepted_groups"),
            validation_group_errors=payload.get("validation_group_errors"),
        )


OBJECTIVES = {"max_coverage", "min_cost", "all_human_fallback"}
ON_INFEASIBLE = {"raise", "all_human"}


def _drop(counts: Counter[str], key: str) -> None:
    counts[key] -= 1
    if not counts[key]:
        del counts[key]


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


class InfeasiblePolicyError(ValueError):
    """No acceptance threshold satisfies the declared constraints.

    ``report`` is a JSON-serializable diagnosis with the closest attainable
    operating points, so callers can decide whether to improve the model,
    collect more validation data, or relax constraints explicitly.
    """

    def __init__(self, message: str, report: dict[str, object]):
        super().__init__(message)
        self.report = report


def fit_policy(
    validation_records: Iterable[PredictionRecord],
    *,
    max_risk: float | None = None,
    min_coverage: float = 0.10,
    review_margin: float = 0.15,
    costs: ActionCosts | None = None,
    on_infeasible: str = "raise",
    histogram_bins: int = 10,
    max_js_divergence: float | None = None,
    risk_method: str = "clopper_pearson",
    confidence_level: float = 0.95,
    shift_confidence_level: float = 0.95,
    shift_resamples: int = 500,
    shift_min_batch_size: int = 20,
    shift_effect_floor: float = 0.02,
    shift_seed: int = 0,
    label_version: str | None = None,
    group_by: str | None = None,
) -> GatePolicy:
    """Fit an acceptance threshold on labeled validation data.

    Without ``costs`` the objective is coverage: choose the highest-coverage
    attainable threshold whose accepted-error criterion satisfies ``max_risk``.
    With ``costs`` the objective is cost: choose the threshold with the lowest
    total declared cost on these records, where records below the acceptance
    threshold are charged as review (within ``review_margin``) or abstention.
    ``max_risk``, when also given, remains a hard constraint in cost mode.

    By default the risk criterion is a one-sided exact binomial upper bound;
    ``empirical`` is available for exploratory analyses with small samples.
    Bounds used during threshold search are pointwise diagnostics, not
    selection-adjusted guarantees. Evaluate the frozen threshold with
    validate_policy on an independent IID holdout.

    ``group_by`` names a metadata column that marks related records, such as
    frames of one trajectory. The risk criterion then counts groups: a group is
    wrong if any of its accepted records is wrong. The observed error rate over
    accepted records must also satisfy ``max_risk``, because a few large groups
    can hold most of the errors. Coverage and costs still count records.

    If no threshold is feasible, ``on_infeasible="raise"`` raises
    InfeasiblePolicyError with a structured report; ``"all_human"`` returns a
    policy that routes every record to human review and stores the report.
    """

    if max_risk is None and costs is None:
        raise ValueError("declare max_risk, costs, or both")
    if max_risk is not None and not 0 <= max_risk < 1:
        raise ValueError("max_risk must be in [0, 1)")
    if on_infeasible not in ON_INFEASIBLE:
        raise ValueError(f"on_infeasible must be one of {sorted(ON_INFEASIBLE)}")
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if not 0 <= review_margin <= 1:
        raise ValueError("review_margin must be between 0 and 1")
    if risk_method not in {"empirical", "clopper_pearson"}:
        raise ValueError("risk_method must be empirical or clopper_pearson")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")

    rows = list(validation_records)
    if not rows or any(row.correct is None for row in rows):
        raise ValueError("labeled validation records are required")
    ranked = sorted(rows, key=lambda row: row.confidence)
    keys = None if group_by is None else group_keys(ranked, group_by)
    total = len(ranked)
    minimum = max(1, int(min_coverage * total + 0.999999))
    ascending = [row.confidence for row in ranked]

    def cost_at(kept: int, errors: int, threshold: float) -> float:
        assert costs is not None
        review_threshold = max(0.0, threshold - review_margin)
        at_or_above_review = total - bisect_left(ascending, review_threshold)
        review = at_or_above_review - kept
        abstain = total - at_or_above_review
        return (
            errors * costs.accept_error
            + (kept - errors) * costs.accept_correct
            + review * costs.human_review
            + abstain * costs.abstain_cost
        )

    errors = sum(not row.correct for row in ranked)
    if keys is not None:
        group_records, group_wrong = count_groups(keys, (not row.correct for row in ranked))
    best: tuple[int, float, float, float | None, float | None] | None = None
    best_groups: tuple[int, int] | None = None
    closest: dict[str, object] | None = None
    largest_below_minimum: dict[str, object] | None = None
    # Visit the highest coverage first. At index i the accepted set is ranked[i:].
    # A threshold can only start at the first member of a tie group.
    for i, row in enumerate(ranked):
        if i:
            errors -= int(not ranked[i - 1].correct)
            if keys is not None:
                _drop(group_records, keys[i - 1])
                if not ranked[i - 1].correct:
                    _drop(group_wrong, keys[i - 1])
            if ranked[i - 1].confidence == row.confidence:
                continue
        kept = total - i
        risk = errors / kept
        units, unit_errors = kept, errors
        if keys is not None:
            units, unit_errors = len(group_records), len(group_wrong)
        criterion = None
        if max_risk is not None:
            criterion = (
                clopper_pearson_upper(unit_errors, units, confidence_level)
                if risk_method == "clopper_pearson"
                else unit_errors / units
            )
        risk_ok = criterion is None or criterion <= max_risk
        if keys is not None and max_risk is not None:
            risk_ok = risk_ok and risk <= max_risk
        point = {
            "accepted": kept,
            "coverage": kept / total,
            "accept_threshold": row.confidence,
            "observed_risk": risk,
            "risk_criterion": criterion,
        }
        if keys is not None:
            point.update(accepted_groups=units, group_errors=unit_errors)
        if kept < minimum:
            if risk_ok and criterion is not None and largest_below_minimum is None:
                largest_below_minimum = point
            continue
        if criterion is not None and (closest is None or criterion <= closest["risk_criterion"]):
            closest = point
        if not risk_ok:
            continue
        if costs is None:
            best = kept, row.confidence, risk, criterion, None
            best_groups = units, unit_errors
            break
        cost = cost_at(kept, errors, row.confidence)
        # Keep the higher coverage when two costs tie.
        if best is None or cost < best[4]:
            best = kept, row.confidence, risk, criterion, cost
            best_groups = units, unit_errors

    all_human_cost = None if costs is None else costs.human_review
    shared = {
        "label_version": label_version,
        "schema_version": (
            "1.5" if group_by is not None else "1.4" if label_version is not None else "1.3"
        ),
        "group_by": group_by,
        "reference_histogram": confidence_histogram(
            (row.confidence for row in rows), bins=histogram_bins
        ),
        "histogram_bins": histogram_bins,
        "max_js_divergence": max_js_divergence,
        "declared_risk_limit": max_risk,
        "risk_method": risk_method,
        "confidence_level": confidence_level,
        "shift_confidence_level": shift_confidence_level,
        "shift_resamples": shift_resamples,
        "shift_min_batch_size": shift_min_batch_size,
        "shift_effect_floor": shift_effect_floor,
        "shift_seed": shift_seed,
        "costs": None if costs is None else costs.as_dict(),
        "validation_all_human_cost": all_human_cost,
    }

    # In cost mode, accepting nothing is always an option. A threshold that costs
    # more than routing everything to review is dominated and must not be returned.
    dominated = (
        best is not None
        and costs is not None
        and best[4] is not None
        and best[4] > all_human_cost * total
    )
    if best is None or dominated:
        cheapest = None
        if dominated:
            kept, threshold, risk, criterion, cost = best
            cheapest = {
                "accepted": kept,
                "coverage": kept / total,
                "accept_threshold": threshold,
                "observed_risk": risk,
                "risk_criterion": criterion,
                "cost_per_record": cost / total,
                "all_human_cost_per_record": all_human_cost,
            }
        report = {
            "status": "all_human_is_cheaper" if dominated else "no_feasible_policy",
            "cheapest_threshold": cheapest,
            "validation_count": total,
            "validation_errors": sum(not row.correct for row in ranked),
            "declared_risk_limit": max_risk,
            "min_coverage": min_coverage,
            "min_accepted": minimum,
            "risk_method": risk_method,
            "confidence_level": confidence_level,
            "closest_at_or_above_min_coverage": closest,
            "largest_feasible_below_min_coverage": largest_below_minimum,
            "options": [
                "improve the model or its confidence signal",
                "collect more labeled validation data; bounds tighten with sample size",
                "relax max_risk or min_coverage explicitly and record the change",
                "route every record to human review with on_infeasible='all_human'",
            ],
        }
        if keys is not None:
            report["group_by"] = group_by
            report["validation_groups"] = len(set(keys))
        if on_infeasible == "raise":
            message = (
                "every feasible threshold costs more than routing all records to human "
                "review under the declared costs; improve the model or revisit the costs"
                if dominated
                else "no validation operating point satisfies max_risk and min_coverage; "
                "improve the model or relax the declared constraints"
            )
            raise InfeasiblePolicyError(message, report)
        return GatePolicy(
            accept_threshold=1.0,
            review_threshold=0.0,
            max_validation_risk=0.0,
            validation_coverage=0.0,
            risk_upper_bound=None,
            objective="all_human_fallback",
            validation_expected_cost=all_human_cost,
            accept_disabled=True,
            infeasibility=report,
            **shared,
        )

    kept, threshold, achieved_risk, criterion, cost = best
    return GatePolicy(
        accept_threshold=threshold,
        review_threshold=max(0.0, threshold - review_margin),
        max_validation_risk=achieved_risk,
        validation_coverage=kept / total,
        risk_upper_bound=criterion if risk_method == "clopper_pearson" else None,
        objective="max_coverage" if costs is None else "min_cost",
        validation_expected_cost=None if cost is None else cost / total,
        validation_accepted_groups=None if keys is None else best_groups[0],
        validation_group_errors=None if keys is None else best_groups[1],
        **shared,
    )


def _batch_shift(rows: list[PredictionRecord], policy: GatePolicy) -> dict[str, object]:
    observed_histogram = confidence_histogram(
        (row.confidence for row in rows), bins=policy.histogram_bins
    )
    shift_score = js_divergence(policy.reference_histogram, observed_histogram)
    shift_evaluable = len(rows) >= policy.shift_min_batch_size
    effective_threshold = policy.max_js_divergence
    if shift_evaluable and effective_threshold is None:
        effective_threshold = max(
            policy.shift_effect_floor,
            calibrate_js_threshold(
                policy.reference_histogram,
                len(rows),
                confidence_level=policy.shift_confidence_level,
                resamples=policy.shift_resamples,
                seed=policy.shift_seed,
            ),
        )
    severe_shift = bool(
        shift_evaluable and effective_threshold is not None and shift_score > effective_threshold
    )
    return {
        "count": len(rows),
        "shift_score": shift_score,
        "shift_evaluable": shift_evaluable,
        "shift_status": (
            "severe_shift"
            if severe_shift
            else "within_reference_range"
            if shift_evaluable
            else "insufficient_batch"
        ),
        "max_js_divergence": effective_threshold,
        "severe_shift": severe_shift,
    }


def route_batch(
    records: Iterable[PredictionRecord], policy: GatePolicy, *, label_version: str | None = None
) -> tuple[list[Decision], dict[str, object]]:
    """Route a batch using shift-first, prediction-second decision control."""

    policy.check_label_version(label_version)
    rows = list(records)
    if not rows:
        raise ValueError("at least one record is required")
    summary = _batch_shift(rows, policy)
    severe_shift = summary["severe_shift"]
    shift_score = summary["shift_score"]
    decisions = []
    for row in rows:
        if policy.accept_disabled:
            action = Action.HUMAN_REVIEW
            reason = "all_human_fallback_no_feasible_policy"
        elif severe_shift:
            action = Action.HUMAN_REVIEW
            reason = "batch_distribution_shift"
        elif row.confidence >= policy.accept_threshold:
            action = Action.ACCEPT
            reason = "confidence_at_or_above_accept_threshold"
        elif row.confidence >= policy.review_threshold:
            action = Action.HUMAN_REVIEW
            reason = "confidence_in_review_band"
        else:
            action = Action.ABSTAIN
            reason = "confidence_below_review_threshold"
        decisions.append(
            Decision(
                record_id=row.record_id,
                confidence=row.confidence,
                action=action,
                reason=reason,
                shift_score=shift_score,
            )
        )
    counts = {action.value: 0 for action in Action}
    for decision in decisions:
        counts[decision.action.value] += 1
    summary["actions"] = counts
    if label_version is not None:
        summary["label_version"] = label_version
    return decisions, summary
