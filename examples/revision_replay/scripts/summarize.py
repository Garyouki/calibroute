"""Verify paired counts against the frozen reference and aggregate the five splits."""

import csv
import json
from pathlib import Path


def read(name):
    return json.loads(Path(name + ".json").read_text())


runs, summary = [], {}
for name in ("chicago", "osha"):
    raw = []
    for i in range(5):
        key = name + str(i)
        b = read(key)
        assert b["calibroute_ai"] == "0.4.0" and b["mapie"] == "1.6.0" and b["target"] == 0.9
        assert b["classifier"] == "lr"
        base = b["seeds"][str(i)]
        trial = read(key + "-paired")
        assert trial["package"] == "0.8.0"
        assert trial["seed"] == i and trial["world"] == name
        assert b["scikit_learn"] == "1.9.1"
        assert trial["hold"]["total"] == base["sizes"]["hold"]
        assert trial["post"]["total"] == b["after"]
        assert trial["version_mismatch_stopped"]
        assert base["notes"]["calibroute"] is None and base["notes"]["mapie"] is None
        assert trial["threshold"] == base["notes"]["accept_threshold"]
        assert trial["hold"]["flagged"] == base["notes"]["shift_check_flags_on_hold_out"]["flagged"]
        for a in base["arms"]["F-CRg"]:
            if a["lookups"]:
                c = trial["post"]["buckets"][str(a["from"])]
                assert (c["n"], c["accepted"], c["correct"], c["flags"]) == (
                    a["lookups"],
                    a["answered"],
                    a["correct"],
                    a["flagged_batches"],
                )
        first = trial["post"]["first"]
        row = {
            "stream": name,
            "seed": i,
            "pre_n": b["before"],
            "post_n": b["after"],
            "holdout_precision": base["hold_out"]["F-CR"]["precision"],
            "threshold": trial["threshold"],
            "bound_version_stopped": trial["version_mismatch_stopped"],
        }
        for arm in ["F-CR", "F-CRg", "F-MP"]:
            a = base["arms"][arm][0]
            row[arm + "_accepted_1000"] = a["answered"]
            row[arm + "_correct_1000"] = a["correct"]
        for stage in ["hold", "post"]:
            part = trial[stage]
            assert part["batches"] == (part["total"] + 249) // 250
            assert sum(part["verdicts"].values()) == part["batches"]
            assert "unresolved" not in part["verdicts"]
            assert part["accepted"] == sum(b["accepted"] for b in part["buckets"].values())
            assert part["accepted"] - part["errors"] == sum(
                b["correct"] for b in part["buckets"].values()
            )
            for item in ["batches", "flagged", "accepted", "errors"]:
                row[stage + "_" + item] = part[item]
            for verdict in ["within_limit", "over_limit", "no_accepted", "unresolved"]:
                row[stage + "_" + verdict] = part["verdicts"].get(verdict, 0)
            for pct, counts in part["prefix_verdicts"].items():
                assert sum(counts.values()) == part["batches"]
                row[f"{stage}_over_at_{pct}pct"] = counts.get("over_limit", 0)
        row["first_batch_accepted"] = first["accepted"]
        row["first_batch_errors"] = first["errors"]
        row["first_certainty_after_n_accepted_labels"] = first["first_conclusive_breach"]
        for pct, partial in first["feedback"].items():
            row["first_batch_" + pct + "pct"] = partial["verdict"]
        runs.append(row)
        raw.append(row)
    totals = {
        k: sum(x[k] for x in raw)
        for k in raw[0]
        if k.endswith("_1000") or k.startswith(("hold_", "post_"))
    }
    summary[name] = {"seeds": len(raw), "totals": totals, "first_1000": {}}
    for arm in ["F-CR", "F-CRg", "F-MP"]:
        a = totals[arm + "_accepted_1000"]
        c = totals[arm + "_correct_1000"]
        summary[name]["first_1000"][arm] = {
            "coverage": a / (len(raw) * 1000),
            "precision": c / a if a else None,
        }
    summary[name]["refit_first_1000"] = read(name + "-refit")
    print(name, "verified", len(raw), "splits")
Path("results.json").write_text(json.dumps(summary, indent=2) + "\n")
with Path("seeds.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(runs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(runs)
