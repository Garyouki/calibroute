# Monitoring delayed outcomes

Use Python 3.10 or newer in a separate environment.

```bash
python -m pip install calibroute-ai==0.8.0
calibroute demo
```

The synthetic demo holds the accepted set and all scores fixed. With updated
labels the same 289 accepted items have 97 errors, up from 3. The score check
still reports `within_reference_range`. The new outcome report says `over_limit`.
This checks a specific logged batch after feedback arrives. It cannot see an
unannounced label change before any informative feedback arrives.

## 1. When the label definition is known

Use an externally maintained codebook or rubric version. Read the current
version from the actual data source for each command. Copying the saved policy's
version onto an incompatible batch defeats the check. Keep one version per batch.

From the v0.8.0 repository root, this Bash example generates synthetic files and
checks an example policy. For your own inputs, assign stable, unique IDs before
splitting or routing and replace the illustrative risk limit.

```bash
(
set -e
python examples/document_review/run_demo.py
cd examples/output/document_review
calibroute fit --input development.csv --label-version form-v1 --max-risk 0.10 --output bound.json
calibroute validate --require-pass --input holdout.csv --policy bound.json --label-version form-v1 --output check.json
calibroute route --require-id --input production.csv --policy bound.json --label-version form-v1 --output logged.csv
)
```

An omitted or different version on a bound policy stops the operation with
exit 2. A version on an unbound policy also stops. Check the input metadata
and refit and validate on the new definition when it changed. Consume output
only on success. An earlier file may still exist after a failed command.

The Python functions `fit_policy`, `validate_policy`, `compare_policies` and
`route_batch` take the keyword `label_version`. A mismatch raises `ValueError`.
With no version on either side, existing behavior is unchanged. Use 0.8.0 or later
on both ends of a versioned workflow. Older clients ignore the new policy field.

## 2. When correctness labels arrive later

Use `route --require-id` to reject omitted or duplicate IDs before saving
decisions. Use the resulting decisions CSV and a separate CSV with the columns
`id,correct`. Supply 1 for a correct prediction and 0 for an error. Omit IDs
with pending labels. Include all the labels known so far on each run.
Do not use row numbers generated independently across files. A header-only
label file represents no feedback yet. Duplicate or unknown IDs are rejected.

Minimal reproducible example using a small projection of a decision log.
Save the following as `decisions.csv`.

```csv
id,action
a,accept
b,accept
c,human_review
d,abstain
```

Save the following as `labels.csv`.

```csv
id,correct
c,1
a,0
```

Run `calibroute monitor --decisions decisions.csv --labels labels.csv --max-risk 0.10 --output report.json`.
One confirmed error among two accepted items gives a possible error range of
50% to 100%. The review label contributes nothing to the accepted denominator.
This example deliberately returns 1 with an `over_limit` report.

For A accepted items, E confirmed errors and U pending accepted labels,
the possible error rates range from E/A to (E+U)/A. The endpoints represent
all pending items being correct or all being wrong. They assume the recorded
labels are accurate and the log contains the complete batch. Missingness may
be selective. The fraction wrong among labeled items alone can be biased.

| Verdict | Meaning for this logged batch | Exit |
|---|---|---:|
| `within_limit` | Even the maximum possible rate meets the limit | 0 |
| `over_limit` | Even the minimum exceeds the limit | 1 |
| `unresolved` | Pending outcomes can still change the answer | 1 |
| `no_accepted` | No accepted error rate exists | 1 |
| Input error | Check the files, IDs and limit | 2 |

For example, with 100 accepts and only 5 labels, even 5 observed errors cannot
prove a breach of a 10% batch limit. Continue collecting feedback. This report
does not estimate future risk, test for a change in population accuracy, pause
future batches, or certify a new policy. Use separate holdout validation before
deploying a refitted policy. Retain a representative audit sample of accepted
items as well as review outcomes.
