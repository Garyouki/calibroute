# When records are related

The risk bounds in `fit` and `validate` treat each row as independent. Pages of one
document, frames of one trajectory or repeated questions about one patient are not.
Counting them as separate evidence makes the bound too tight.

`--group-by` counts risk per group instead:

```bash
calibroute fit --input dev.csv --max-risk 0.10 --group-by document --output policy.json
calibroute validate --input holdout.csv --policy policy.json --output report.json
```

`document` is a column in your input. The policy stores the column name, so `validate`
uses it by default. You can also pass `--group-by` to `validate` with a policy fitted
without groups. In Python, use `group_by` in `fit_policy` and `validate_policy`.

## What is counted

A group counts if at least one of its records is accepted. It is wrong if **any** of its
accepted records is wrong. The bound applies to the share of such groups that are wrong.

This is not the error rate over records, and it can be higher or lower:

- One wrong page makes a whole document wrong, so the group rate is often higher.
- If one large group holds most of the errors, the group rate can be much lower.

For the second case, the observed error rate over accepted records must also be at or below
the limit. `fit` skips thresholds that miss it. `validate` returns `record_risk_above_limit`
and `passed: false`. This extra check uses the observed rate, not a bound.

Coverage, `--min-coverage` and costs still count records.

## Effect on synthetic data

[`run_demo.py`](../examples/grouped_records/run_demo.py) simulates 500 holdouts with 40
groups of 25 records each. Records in a group are all right or all wrong. The true error
rate is 15% and the limit is 10%, so every pass is a false pass.

| Bound counts | False passes |
|---|---:|
| Records | 63 / 500 (12.6%) |
| Groups | 0 / 500 (0.0%) |

This is the strongest possible dependence. Weaker dependence gives a smaller gap.

## Limits

- Groups must be independent of each other, and the holdout groups must come from the same
  population as future groups.
- Keep each group entirely in development or entirely in holdout. CalibRoute cannot detect
  a group that appears in both files.
- With no wrong groups, a 10% limit at 95% confidence needs at least 29 accepted groups.
- As with records, the bound reported by `fit` is a selection diagnostic. Use `validate`
  on an untouched holdout.
- Every row needs a nonempty group value. Rows without one raise an error.
- Grouped policies use schema 1.5. Version 0.11.0 and earlier ignore the group column
  and count records, so use a version with `--group-by` for the whole workflow.
