"""Offline first run using synthetic document extraction predictions."""

import random
from dataclasses import replace

from .comparison import compare_policies
from .models import PredictionRecord
from .monitor import monitor_outcomes
from .policy import fit_policy, route_batch
from .validation import validate_policy


def _sample(seed: int) -> list[PredictionRecord]:
    rng = random.Random(seed)
    # Some high-scoring extractions are much less reliable than their scores suggest.
    groups = [(0.98, 0.98), (0.92, 0.52), (0.60, 0.38)]
    rows = []
    for i in range(500):
        score, accuracy = rng.choices(groups, weights=[6, 2, 2])[0]
        rows.append(PredictionRecord(f"{seed}-{i}", score, rng.random() < accuracy))
    return rows


def run_demo() -> int:
    """Run a fixed example without files, external services or production actions."""
    print("Synthetic document extraction | 500 development and 500 holdout predictions")
    print("Goal: keep errors among automatically accepted predictions at or below 10%.")
    policy = fit_policy(_sample(13), max_risk=0.10)
    holdout = _sample(42)
    check = validate_policy(holdout, policy)
    print(f"Frozen threshold {policy.accept_threshold:.2f} | holdout verdict: {check['verdict']}")
    if not check["passed"]:
        print("Stopped before routing. The holdout did not establish the risk target.")
        return 1
    print(
        f"One-sided 95% upper bound before the batch shift check: {check['risk_upper_bound']:.2%}"
    )
    print("Assumes independent, identically distributed holdout predictions.")
    print()
    print("Rule             Accepted    Errors     Risk    Review   Abstain")
    report = compare_policies(holdout, policy, fixed_threshold=0.90)
    names = {
        "accept_all": "Accept all",
        "fixed_threshold": "Fixed 0.90",
        "calibroute": "CalibRoute",
    }
    for key, label in names.items():
        row = report["overall"][key]
        risk = "n/a" if row["accepted_risk"] is None else f"{row['accepted_risk']:.2%}"
        print(
            f"{label:<15} {row['accepted']:>9} {row['accepted_errors']:>9} {risk:>8}"
            f" {row['human_review']:>9} {row['abstain']:>9}"
        )
    print("Review sends the suggestion to a person. Abstain discards the suggestion.")
    print()
    print("Stress test | same scores, more wrong answers")
    changed = [replace(r, correct=False) if i % 3 == 0 else r for i, r in enumerate(holdout)]
    decisions, shift = route_batch(holdout, policy)
    after = monitor_outcomes(
        ((d.record_id, d.action) for d in decisions),
        ((r.record_id, r.correct) for r in changed),
        max_risk=0.10,
    )
    print(f"Score check: {shift['shift_status']}")
    print(f"Errors among accepted predictions: {after['observed_errors']}/{after['accepted']}.")
    print(f"Batch verdict after labels arrive: {after['verdict']}")
    print("A score monitor cannot see this change. Sample accepted predictions for fresh labels.")
    print()
    print("Next: prepare separate dev.csv and holdout.csv files with id,confidence,correct.")
    print("Run 'calibroute fit --help' to choose your risk limit.")
    return 0
