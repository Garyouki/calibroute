"""Compare two frozen review thresholds on Inspect AI scores."""

from dataclasses import replace

from ..bounds import clopper_pearson_upper
from ..models import PredictionRecord
from ..policy import fit_policy
from ..validation import validate_policy


def _read_scores(path: str, confidence_scorer: str, correctness_scorer: str, epoch: int):
    try:
        from inspect_ai.log import read_eval_log
    except ModuleNotFoundError as exc:
        if exc.name != "inspect_ai":
            raise
        raise ValueError("Install 'calibroute-ai[inspect]' on Python 3.11+ to read logs.") from exc

    log = read_eval_log(path)
    if log.status != "success":
        raise ValueError(f"Expected a successful Inspect log, got {log.status}")
    ids = set()
    selected = set()
    rows = []
    counts = {"other_epoch": 0, "errored": 0, "missing": 0, "invalid": 0}
    for sample in log.samples or []:
        key = str(sample.id).strip()
        if not key:
            raise ValueError("Blank Inspect sample ID")
        ids.add(key)
        if sample.epoch != epoch:
            counts["other_epoch"] += 1
            continue
        if key in selected:
            raise ValueError("Duplicate Inspect sample ID within the selected epoch")
        selected.add(key)
        if sample.error is not None:
            counts["errored"] += 1
            continue
        scores = sample.scores or {}
        if confidence_scorer not in scores or correctness_scorer not in scores:
            counts["missing"] += 1
            continue
        confidence = scores[confidence_scorer].value
        label = scores[correctness_scorer].value
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (float, int))
            or not 0 <= confidence <= 1
            or label not in ("C", "I", 0, 1)
        ):
            counts["invalid"] += 1
            continue
        rows.append(PredictionRecord(key, float(confidence), label in ("C", 1)))
    counts["used"] = len(rows)
    if not rows:
        raise ValueError(f"No usable score pairs in {path} for epoch {epoch} ({counts})")
    return rows, ids, counts


def compare_inspect(
    development: str,
    holdout: str,
    *,
    confidence_scorer: str,
    correctness_scorer: str,
    epoch: int,
    max_risk: float,
    fixed_threshold: float,
) -> dict:
    """Fit on development only and assess each cutoff on one epoch of independent data."""
    if confidence_scorer == correctness_scorer:
        raise ValueError("Choose distinct confidence and correctness scorers")
    if epoch < 1:
        raise ValueError("Epoch must be positive")
    dev, dev_ids, dev_counts = _read_scores(
        development, confidence_scorer, correctness_scorer, epoch
    )
    test, test_ids, test_counts = _read_scores(
        holdout, confidence_scorer, correctness_scorer, epoch
    )
    if not dev_ids.isdisjoint(test_ids):
        raise ValueError("Sample IDs overlap across Inspect logs")
    policy = fit_policy(dev, max_risk=max_risk, review_margin=1.0)
    report = {
        "confidence_scorer": confidence_scorer,
        "correctness_scorer": correctness_scorer,
        "epoch": epoch,
        "development": dev_counts,
        "holdout": test_counts,
    }
    for name, rule in (
        ("fixed", replace(policy, accept_threshold=fixed_threshold)),
        ("fitted", policy),
    ):
        result = validate_policy(test, rule)
        accepted = result["accepted"]
        result["human_review"] = len(test) - accepted
        result["too_few_accepted_even_if_error_free"] = (
            accepted == 0 or clopper_pearson_upper(0, accepted, rule.confidence_level) > max_risk
        )
        report[name] = result
    return report
