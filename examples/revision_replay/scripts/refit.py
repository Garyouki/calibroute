"""Repeat the seed-independent re-training arm for the first published bucket."""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, "kit")
import neighbors as n

name = sys.argv[1]
w = n.WORLDS[name]
n.TEXT, n.CATS = w["text"], w["cats"]
rows = []
with gzip.open(name + ".stream.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["form_version"] == w["boundary"] and w["slot"] in r["targets"]:
            rows.append(r)
            if len(rows) == 1001:
                break
# refit_points includes only milestones strictly below the provided length.
# Reading one more record preserves the original 1,000 boundary. Cutting
# at exactly 1,000 would insert extra refits at 550, 605, etc.
assert len(rows) == 1001
assert n.refit_points(len(rows))[:4] == [0, 250, 500, 1000]
a, y = n.refit_answers(rows, w["slot"])
summary = n.tally(a[:1000], y[:1000])[0]
print(summary)
Path(name + "-refit.json").write_text(json.dumps(summary))
