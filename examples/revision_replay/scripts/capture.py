"""Run one pinned neighbors.py seed, logging the first scorer's arrays for paired replay."""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "kit")
import neighbors as n

name = sys.argv[1]
seed = sys.argv[2]
key = name + seed
original = n.Scorer.confidence
stages = iter(["cal", "hold", "post"])


def capture(self, rows):
    result = original(self, rows)
    stage = next(stages, None)
    if stage:
        np.savez(key + "-" + stage + ".npz", conf=result[0], ok=result[1])
        print(stage, len(rows), time.time(), flush=True)
    return result


n.Scorer.confidence = capture
orig_policy = n.calibroute_policy


def save_first(conf, ok):
    policy, note = orig_policy(conf, ok)
    if policy is not None:
        Path(key + "-policy.json").write_text(json.dumps(policy.as_dict()))
        print("policy", policy.accept_threshold, time.time(), flush=True)
    n.calibroute_policy = orig_policy
    return policy, note


n.calibroute_policy = save_first
sys.argv = [
    "neighbors.py",
    name + ".stream.jsonl.gz",
    "--world",
    name,
    "--seeds",
    seed,
    "--out",
    key + ".json",
    "--no-refit",
]
n.main()
