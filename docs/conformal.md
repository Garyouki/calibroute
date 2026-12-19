# Split conformal prediction for correctness

Given a fixed model score, which correctness outcomes are plausible for a
new prediction? CalibRoute builds sets over `correct` and `incorrect`. The
target is the correctness of the existing output, even when the underlying
task has many classes. Original task class probabilities are unnecessary.

## Run an offline example

From a source checkout with `python -m pip install -e .`, run

```bash
python examples/document_review/run_demo.py
calibroute conformal --calibration examples/output/document_review/development.csv \
  --input examples/output/document_review/holdout.csv --alpha 0.1 \
  --output examples/output/document_review/sets.json
```

The example uses the synthetic generator's fixed scores directly. With 300
calibration rows, the sets covered 282 of 300 holdout outcomes (94%). There
were 233 singletons and 67 sets containing both outcomes. Replace
`holdout.csv` with `production.csv` to try unlabeled data.

The Python API returns the same report.

```python
from calibroute import conformal_sets
from calibroute.io import read_records

calibration = read_records("calibration.csv", require_id=True)
batch = read_records("batch.jsonl", require_id=True)
report = conformal_sets(calibration, batch, alpha=0.1)
print(report["summary"])
```

Use separate, nonempty samples with explicit IDs unique across both files.
Calibration rows need `confidence` and `correct`. Input labels are optional.
The ID check can catch accidental overlap, but distinct IDs alone cannot
establish independence. Freeze the model, score definition and alpha before
calibration. Reserve fresh calibration data after tuning.

## Read the report

Each prediction has an ID and a set. A singleton retains one plausible
outcome. Both outcomes indicate ambiguity. An empty set means neither
candidate met the cutoff. Inspect these cases before acting. This command
does not issue routing decisions.

`labeled_coverage` is the fraction of labeled inputs whose sets contain the
observed outcome. It is null without labels. Selective feedback can bias
this fraction. Mean set size and the empty, singleton and both counts cover
all inputs. Always inspect size alongside coverage because returning both
outcomes for every row trivially achieves full coverage.

## Method and scope

For confidence `p`, score the correct outcome as `1 - p` and the incorrect
outcome as `p`. Compute each calibration score using its observed label.
For `n` calibration rows, take the one-based order statistic at
`ceil((n + 1) * (1 - alpha))`. Rank `n + 1` uses the maximum possible score
of one, retaining both outcomes. Include every candidate scoring at most
the threshold, including ties.

If calibration scores and the next true outcome's score are exchangeable,
the rank argument gives marginal coverage of at least `1 - alpha` over
calibration and a new observation. Ties can increase coverage. The guarantee
does not apply separately to a fixed calibration sample, subgroup, selected
singletons or each realized batch. It places no bound on errors among
automatically accepted predictions. Use independent policy validation for
that question. See [Angelopoulos and Bates, Section 1](https://arxiv.org/abs/2107.07511).

## Replay the Financial NER encoder

Run `python examples/financial_ner/run_conformal.py` from the checkout.
The script uses the [existing derived predictions](../examples/financial_ner/README.md)
with 150 FIN validation records for calibration and `alpha=0.1` throughout.

| Test domain | Covered | Coverage | Empty | Singleton | Both |
|---|---:|---:|---:|---:|---:|
| FIN | 249/299 | 83.28% | 43 | 256 | 0 |
| FiNER-ORD | 117/300 | 39.00% | 125 | 175 | 0 |
| TweetNER7 | 7/300 | 2.33% | 180 | 120 | 0 |

This historical replay illustrates how coverage can deteriorate across
domains. Even the FIN split fell below the nominal target in this run.
Exchangeability is unverified. Check fresh labeled examples from the
intended population before using the sets in a new domain.
