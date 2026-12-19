# Bootstrap intervals for audits

Run `calibroute audit --input labeled.csv --output audit.json --bootstrap 1000 --seed 42`
or use `audit_records(rows, bootstrap=1000, seed=42)`. Markdown reports also
show the intervals. Zero disables resampling by default.

Each draw samples the original number of labeled rows with replacement.
Overall ECE uses the audit bins. AUROC and AURC use the usual tied-score rules.
The report uses nearest-rank 2.5th and 97.5th percentiles. AUROC excludes
single-class draws, so its interval is conditional on both classes occurring.
Fewer than 40 valid draws yield null endpoints.

These approximate intervals describe sampling variability under independent,
representative observations. Clustered or time-dependent rows can make them
misleading. They provide no routing guarantee and do not enter policy fitting.
