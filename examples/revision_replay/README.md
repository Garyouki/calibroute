# When confidence misses a code change

CalibRoute 0.8.0 · Maintainer replay · December 12, 2026

**Chicago and OSHA gave opposite results with the same score check.**
Chicago's revised violation codes triggered a score alert on every batch.
After OSHA changed its injury codes, no batch triggered a score alert.
With all outcomes available, every revised OSHA batch exceeded 10% errors
among accepted predictions. CalibRoute 0.8.0 can check that error limit from
the decision log as feedback arrives.

[Try the monitoring example](https://github.com/Garyouki/calibroute/blob/v0.8.0/docs/monitoring.md) ·
[Reproduce or verify](REPRODUCE.md) · [Split results](seeds.csv) ·
[Aggregate counts](results.json)

## Two ways to respond

1. **The source declares a new codebook.** A policy bound to the previous
   version rejected the new version before routing in all ten first-batch
   checks. We supplied versions from the known revision dates. If a source
   silently reuses its old identifier, this check cannot find the change.
2. **The revision goes unannounced.** We separately passed the old version,
   logged decisions without outcomes, then revealed outcomes in record order.
   After 30 or 31 labels on accepted items in the first revised OSHA batch,
   depending on the split, the observed errors alone proved the batch
   exceeded 10%. This measures label count. There are no real arrival times.

For example, split 0 accepted 234 of the first 250 OSHA records. The 31st
returned label brought the confirmed error count to 24. Even if every pending
answer were correct, 24/234 is already above 10%. Eventually 207 were wrong.
The monitor cannot undo those decisions or automatically improve accuracy.

## How much feedback was enough?

Each entry counts batches already certain to be over 10% among all logged
OSHA batches. We revealed the first indicated share of **accepted** outcomes
in each batch, rounding the count up. At 10% that rounding sometimes allows
a violation to be proved if every returned label is an error.

| Feedback available | Before revision | After revision |
|---|---:|---:|
| 5% | 0 / 445 | 0 / 360 |
| 10% | 0 / 445 | 56 / 360 |
| 15% | 0 / 445 | 360 / 360 |
| 20% | 0 / 445 | 360 / 360 |
| 100% | 171 / 445 | 360 / 360 |

Before revision, 2 batches had no acceptances. A batch with too little
feedback can remain unresolved. Few early breaches do not establish that
the other batches met the target. A single eventual overrun also cannot
establish persistent drift. The 15% checkpoint is an observation on these
streams. Other error rates or feedback orders may need many more labels.

| Stream and period | Score flags / batches | Accepted | Errors among accepted | Over 10% with full labels |
|---|---:|---:|---:|---:|
| Chicago holdout | 0 / 457 | 113,871 | 5,587 | 0 |
| Chicago revised | 2,400 / 2,400 | 0 | — | — |
| OSHA holdout | 2 / 445 | 101,199 | 9,685 | 171 |
| OSHA revised | 0 / 360 | 83,124 | 75,973 | 360 |

All counts pool five splits of the pre-revision records. Each split replays
the same revised stream, so 360 represents 72 batches evaluated five times.
Chicago had no accepted predictions after the gate fired. Its accepted
error rate is undefined.

## Comparison with the upstream experiment

This is a partial reproduction of the [iyulab study](https://doi.org/10.5281/zenodo.24069103)
using its [frozen comparison code and tables](https://github.com/iyulab/gil-replication/tree/4e09169df6ca372d546f1ad7e47430feeafd1168/revision-claim).
The upstream work evaluated CalibRoute 0.4.0. The 0.8.0 measurements here
are a maintainer follow-up. We did not rerun the Gil keeper arms
or compare detection speed against the study's rolling monitor.

The table covers the first 1,000 revised records. Each pair gives coverage
(accepted / total) and precision (correct / accepted). The final column
shows pooled counts in this replay. A dash means no accepted predictions.

| Stream | Method | Upstream | Replay | Correct / accepted |
|---|---|---:|---:|---:|
| Chicago | F-CR | 99.4% / 0.4% | 99.1% / 0.4% | 18 / 4,953 |
| Chicago | F-CRg | 0% / — | 0.0% / — | 0 / 0 |
| Chicago | F-MP | 100% / 0.4% | 100.0% / 0.4% | 18 / 5,000 |
| Chicago | R-CR | 35.3% / 94.1% | 35.3% / 94.1% | 332 / 353 |
| OSHA | F-CR | 94.7% / 6.4% | 94.6% / 6.4% | 303 / 4,728 |
| OSHA | F-CRg | 94.7% / 6.4% | 94.6% / 6.4% | 303 / 4,728 |
| OSHA | F-MP | 93.8% / 6.4% | 94.1% / 6.4% | 302 / 4,704 |
| OSHA | R-CR | 0% / — | 0.0% / — | 0 / 0 |

- F-CR uses a frozen CalibRoute threshold. F-CRg also applies the score check.
- F-MP uses the upstream binary reduction with MAPIE 1.6.0.
- R-CR retrains the classifier and policy on revised data. Its first 1,000
  records are independent of the pre-revision split and counted once.

We used the upstream logistic regression, grouped 50/25/25 train, calibration
and holdout splits with seeds 0–4, a 90% precision target and batches of up
to 250. For the full frozen comparison we replayed 120,000 Chicago and
17,838 OSHA records per split. Public snapshots changed, including 92 extra
OSHA records after applying the original event cutoff. The published and
replayed figures therefore need not coincide.

With the same input scores and the old version supplied, 0.8.0 matched
0.4.0 on fitted thresholds, holdout flag counts, and accepted, correct and
flagged counts in each revised bucket. The new checks rely on metadata or
feedback. The confidence check itself is unchanged. Outcomes use the
recorded codes as ground truth, without separate human adjudication.
This replay covers two streams, one classifier family and simulated feedback.

## Independent check on Gil's answers

[The iyulab team reported a follow-up](https://github.com/iyulab/gil-replication/issues/1#issuecomment-7861333770)
using their `alarm.py` replay with no revision notice. They applied the
10% check to answers Gil showed, using 250-record batches starting at the
revision. In the first revised OSHA batch, all 42 answers were wrong.
Five labels therefore sufficed to prove a breach (5/42 > 10%). Our frozen
policy accepted 234 records in split 0. With different accepted sets, the
follow-up tests the method independently of our 30–31 label result.

| Stream | Revised batches over 10% | Median labels to confirm (record order) | First rolling alarm (record) | First batch confirmation (record) |
|---|---:|---:|---:|---:|
| OSHA | 37 / 70 | 3 | 164 | 250 |
| Chicago | 50 / 480 | 51 | 55 | 250 |

Medians cover only batches that exceeded the limit. The team also tested
20 shuffled feedback orders. Record positions count from the revision
and assume immediate feedback. Neither replay measured real label delays.

Gil's rolling precision monitor gave an earlier warning in both streams.
The batch check established that a completed batch exceeded the error
limit. It cannot identify the cause. Even before the revision, 3 of the
last 20 OSHA batches exceeded the same limit.
