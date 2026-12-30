"""Compare record and group bounds on synthetic data with a known error rate.

Each simulated holdout has 40 groups of 25 records. Within a group, records are either
all right or all wrong, which is the strongest dependence possible. The true error rate
is 15%, above the 10% limit, so every pass is a false pass.
"""

import random

from calibroute import PredictionRecord, fit_policy, validate_policy

GROUPS, SIZE, TRUE_RISK, LIMIT, RUNS = 40, 25, 0.15, 0.10, 500


def holdout(rng):
    rows = []
    for group in range(GROUPS):
        correct = rng.random() >= TRUE_RISK
        for member in range(SIZE):
            rows.append(
                PredictionRecord(f"{group}-{member}", 0.9, correct, metadata={"run": str(group)})
            )
    return rows


def main():
    rng = random.Random(0)
    policy = fit_policy([PredictionRecord(str(i), 0.9, True) for i in range(100)], max_risk=LIMIT)
    passes = {None: 0, "run": 0}
    for _ in range(RUNS):
        rows = holdout(rng)
        for group_by in passes:
            passes[group_by] += validate_policy(rows, policy, group_by=group_by)["passed"]
    print(f"true error rate {TRUE_RISK:.0%}, limit {LIMIT:.0%}, {RUNS} simulated holdouts")
    print(f"false passes counting records: {passes[None]} ({passes[None] / RUNS:.1%})")
    print(f"false passes counting groups:  {passes['run']} ({passes['run'] / RUNS:.1%})")


if __name__ == "__main__":
    main()
