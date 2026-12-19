"""Check realized errors on the items actually accepted in one logged batch."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

from .models import Action, PredictionRecord
from .policy import GatePolicy, _batch_shift


def monitor_outcomes(
    decisions: Iterable[tuple[str, str]],
    labels: Iterable[tuple[str, bool]],
    *,
    max_risk: float,
) -> dict[str, object]:
    """Join by stable ID. Omit pending labels. No assumption about why labels are missing."""
    if not 0 <= max_risk < 1:
        raise ValueError("max_risk must be in [0, 1)")
    actions = {}
    for raw_id, action in decisions:
        key = raw_id.strip()
        if not key or key in actions:
            raise ValueError("decision IDs must be nonblank and unique")
        actions[key] = Action(action)
    if not actions:
        raise ValueError("a nonempty batch of decisions is required")

    accepted = sum(a == Action.ACCEPT for a in actions.values())
    seen = set()
    labeled = errors = 0
    for raw_id, correct in labels:
        key = raw_id.strip()
        if key not in actions:
            raise ValueError("label ID does not match this decision batch")
        if key in seen:
            raise ValueError("duplicate label ID")
        if not isinstance(correct, bool):
            raise TypeError("each supplied label must be boolean")
        seen.add(key)
        if actions[key] == Action.ACCEPT:
            labeled += 1
            errors += int(not correct)

    missing = accepted - labeled
    lower = upper = None
    verdict = "no_accepted"
    if accepted:
        lower = errors / accepted
        upper = (errors + missing) / accepted
        if lower > max_risk:
            verdict = "over_limit"
        elif upper <= max_risk:
            verdict = "within_limit"
        else:
            verdict = "unresolved"
    return {
        "scope": "logged_batch_actual_acceptances",
        "count": len(actions),
        "accepted": accepted,
        "labeled_accepted": labeled,
        "pending_accepted": missing,
        "observed_errors": errors,
        "labeled_fraction": labeled / accepted if accepted else None,
        "labeled_error_rate": errors / labeled if labeled else None,
        "min_batch_error_rate": lower,
        "max_batch_error_rate": upper,
        "max_risk": max_risk,
        "verdict": verdict,
        "note": "Range over missing labels for this batch only. Future risk is unknown.",
    }


def monitor_windows(
    events: Iterable[tuple[datetime, PredictionRecord, str]],
    policy: GatePolicy,
    *,
    window: timedelta,
    max_risk: float,
    label_version: str | None = None,
) -> list[dict[str, object]]:
    """Summarize nonempty UTC windows using logged actions and optional labels."""
    policy.check_label_version(label_version)
    if window <= timedelta(0):
        raise ValueError("window must be positive")
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    groups = defaultdict(list)
    seen = set()
    for timestamp, row, action in events:
        if timestamp.utcoffset() is None:
            raise ValueError("timestamps must include a UTC offset")
        key = row.record_id.strip()
        if key in seen:
            raise ValueError("duplicate decision ID across events")
        seen.add(key)
        start = epoch + ((timestamp - epoch) // window) * window
        groups[start].append((row, action))
    if not groups:
        raise ValueError("at least one event is required")

    reports = []
    for start, batch in sorted(groups.items()):
        outcomes = monitor_outcomes(
            ((row.record_id, action) for row, action in batch),
            ((row.record_id, row.correct) for row, _ in batch if row.correct is not None),
            max_risk=max_risk,
        )
        reports.append(
            {
                "start": start.isoformat(),
                "end": (start + window).isoformat(),
                "shift": _batch_shift([row for row, _ in batch], policy),
                "outcomes": outcomes,
            }
        )
    return reports
