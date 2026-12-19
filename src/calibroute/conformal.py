"""Split conformal prediction sets for binary correctness."""

from collections.abc import Iterable
from fractions import Fraction
from math import ceil

from .models import PredictionRecord


def conformal_sets(
    calibration: Iterable[PredictionRecord],
    records: Iterable[PredictionRecord],
    *,
    alpha: float = 0.1,
) -> dict[str, object]:
    """Predict sets of possible correctness outcomes for a fixed scoring model.

    Exchangeable calibration and future scores give marginal coverage of
    at least 1 - alpha. This does not bound error among accepted predictions.
    Input labels are optional and used only to measure empirical coverage.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    seen = set()

    def register(row: PredictionRecord) -> None:
        key = row.record_id.strip()
        if not key or key in seen:
            raise ValueError("IDs must be nonblank and unique across calibration and input")
        seen.add(key)

    scores = []
    for row in calibration:
        register(row)
        if row.correct is None:
            raise ValueError("calibration requires labeled predictions")
        scores.append(1 - row.confidence if row.correct else row.confidence)
    if not scores:
        raise ValueError("calibration requires at least one record")

    # Decimal alpha avoids rounding an integral rank up by one.
    rank = ceil((len(scores) + 1) * (1 - Fraction(str(alpha))))
    # All candidate scores are bounded by one, including the unseen order statistic.
    threshold = sorted(scores)[rank - 1] if rank <= len(scores) else 1.0

    predictions = []
    labeled = covered = 0
    sizes = [0, 0, 0]
    for row in records:
        register(row)
        outcomes = []
        if row.confidence <= threshold:
            outcomes.append("incorrect")
        if 1 - row.confidence <= threshold:
            outcomes.append("correct")
        predictions.append({"id": row.record_id, "set": outcomes})
        sizes[len(outcomes)] += 1
        if row.correct is not None:
            labeled += 1
            truth = "correct" if row.correct else "incorrect"
            covered += int(truth in outcomes)
    if not predictions:
        raise ValueError("at least one input record is required")

    return {
        "method": "split_conformal_correctness",
        "alpha": alpha,
        "calibration_count": len(scores),
        "rank": rank,
        "threshold": threshold,
        "summary": {
            "count": len(predictions),
            "empty": sizes[0],
            "singleton": sizes[1],
            "both": sizes[2],
            "mean_set_size": (sizes[1] + 2 * sizes[2]) / len(predictions),
            "labeled": labeled,
            "covered": covered,
            "labeled_coverage": covered / labeled if labeled else None,
        },
        "predictions": predictions,
    }
