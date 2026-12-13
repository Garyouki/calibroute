"""Cross-version fit comparisons on tied, untied and infeasible samples."""

import itertools
import json
import random

from calibroute import ActionCosts, InfeasiblePolicyError, PredictionRecord, fit_policy

rng = random.Random(42)
for j in range(96):
    n = rng.randrange(2, 26)
    rows = [
        PredictionRecord(
            str(i),
            rng.choice([0.25, 0.6, 0.8, 0.95]) if j % 2 else rng.random(),
            rng.random() < 0.7,
        )
        for i in range(n)
    ]
    for limit, cost, method in itertools.product(
        [0, 0.15, 0.45, 0.95],
        [None, ActionCosts(5, 1), ActionCosts(2, 1, abstain=0.3)],
        ["clopper_pearson", "empirical"],
    ):
        try:
            policy = fit_policy(
                rows,
                max_risk=limit,
                costs=cost,
                min_coverage=rng.choice([0.1, 0.25, 0.8, 1.0]),
                risk_method=method,
            )
            out = policy.as_dict()
        except InfeasiblePolicyError as err:
            out = err.report
        print(json.dumps(out, sort_keys=True))
