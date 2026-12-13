"""Replay stored classifier scores with the candidate CalibRoute package.
Use the isolated 0.8.0 environment with pinned NumPy.
No raw narratives are read or exported here.
"""

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

import calibroute as cr

world, seed = sys.argv[1:3]
key = world + seed
old_version, new_version = {"chicago": ("2010", "2018"), "osha": ("v2", "v3")}[world]
assert cr.__version__.startswith("0.8.")
limit = 1 - 0.9  # Match neighbors.py's fit argument exactly.


def load(stage):
    with np.load(f"{key}-{stage}.npz") as a:
        return a["conf"], a["ok"]


def predictions(conf, stage, ok=None):
    return [
        cr.PredictionRecord(f"{stage}-{i}", float(c), None if ok is None else bool(ok[i]))
        for i, c in enumerate(conf)
    ]


cal, target = load("cal")
started = time.perf_counter()
policy = cr.fit_policy(predictions(cal, "cal", target), max_risk=limit, label_version=old_version)
report = {
    "world": world,
    "seed": int(seed),
    "package": cr.__version__,
    "threshold": policy.accept_threshold,
    "fit_seconds": time.perf_counter() - started,
}
print("fit", report, flush=True)
for stage in ("hold", "post"):
    conf, ok = load(stage)
    rows = predictions(conf, stage)
    if stage == "post":
        try:
            cr.route_batch(rows[:250], policy, label_version=new_version)
        except ValueError as exc:
            assert "label version mismatch" in str(exc)
            report["version_mismatch_stopped"] = True
        else:
            raise AssertionError("known change did not stop routing")
    # Counterfactual: the source does not expose its version change.
    # These decisions are separate from the explicit mismatch check above.
    verdicts = Counter()
    checkpoints = {str(pct): Counter() for pct in (5, 10, 15, 20)}
    flags = accepted = errors = 0
    buckets = {}
    for start in range(0, len(rows), 250):
        block = rows[start : start + 250]
        decisions, summary = cr.route_batch(block, policy, label_version=old_version)
        flags += int(summary["severe_shift"])
        actions = [(d.record_id, d.action) for d in decisions]
        labels = [(d.record_id, bool(ok[start + j])) for j, d in enumerate(decisions)]
        batch = cr.monitor_outcomes(actions, labels, max_risk=0.10)
        verdicts[batch["verdict"]] += 1
        accepted += batch["accepted"]
        errors += batch["observed_errors"]
        feedback = [
            label for label, (_, action) in zip(labels, actions) if action == cr.Action.ACCEPT
        ]
        prefixes = {}
        for pct, counts in checkpoints.items():
            seen = math.ceil(len(feedback) * int(pct) / 100)
            partial = cr.monitor_outcomes(actions, feedback[:seen], max_risk=0.10)
            counts[partial["verdict"]] += 1
            prefixes[pct] = {"n": seen, "verdict": partial["verdict"]}
        if start == 0:
            first = {
                "accepted": len(feedback),
                "errors": batch["observed_errors"],
                "score_status": summary["shift_status"],
                "verdict": batch["verdict"],
                "feedback": prefixes,
            }
            first["first_conclusive_breach"] = next(
                (
                    i
                    for i in range(1, len(feedback) + 1)
                    if cr.monitor_outcomes(actions, feedback[:i], max_risk=0.1)["verdict"]
                    == "over_limit"
                ),
                None,
            )
        cut = str(max(c for c in [0, 1000, 5000, 20000] if c <= start))
        b = buckets.setdefault(cut, {"n": 0, "accepted": 0, "correct": 0, "flags": 0})
        b["n"] += len(block)
        b["accepted"] += batch["accepted"]
        b["correct"] += batch["accepted"] - batch["observed_errors"]
        b["flags"] += int(summary["severe_shift"])
    report[stage] = {
        "total": len(rows),
        "accepted": accepted,
        "errors": errors,
        "flagged": flags,
        "batches": sum(verdicts.values()),
        "verdicts": dict(verdicts),
        "prefix_verdicts": checkpoints,
        "first": first,
        "buckets": buckets,
    }
    print(stage, report[stage], flush=True)
Path(key + "-paired.json").write_text(json.dumps(report, indent=2) + "\n")
