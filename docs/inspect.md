# Compare human review thresholds on Inspect AI logs

Use `calibroute compare-inspect` to estimate how many predictions a cutoff
accepts, how many accepted answers are wrong and how many need review.
It reads existing logs with Inspect's public log reader. No model calls are required.

## Run a local example

Use Python 3.11+ and an empty working directory. The script writes two synthetic
Inspect logs with 100 samples each. You can also run
[the generator](../examples/inspect_logs/generate.py) from the v0.9.0 checkout.

```bash
python -m pip install 'calibroute-ai[inspect]==0.9.0'
curl -fsSLO https://raw.githubusercontent.com/Garyouki/calibroute/v0.9.0/examples/inspect_logs/generate.py
python generate.py
calibroute compare-inspect --development development.eval --holdout holdout.eval \
  --confidence-scorer confidence --correctness-scorer correctness \
  --max-risk 0.10 --fixed-threshold 0.90 --output report.json
python -m json.tool report.json
```

| Rule | Cutoff | Coverage | Accepted errors | Human review |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 0.90 | 60% | 0 of 60 | 40 |
| Fitted | 0.85 | 80% | 0 of 80 | 20 |

These numbers illustrate the constructed score distribution. They do not
estimate performance on a real task.

## Use your logs

- Choose a task with two distinct scalar scorers. Supply the exact score keys.
  Confidence must be a number from 0 to 1, higher for more confident answers.
  Correctness accepts Inspect's `C` and `I`, binary numbers and booleans.
- Use successful logs with stable, disjoint sample IDs. We compare trimmed
  string IDs across all epochs, including excluded samples. IDs that restart
  from 1 in each split must be replaced at dataset creation with stable IDs.
  Different IDs alone cannot establish independence.
- Pick one epoch in advance with `--epoch` (default 1). Repeated epochs never
  count as independent evidence. Duplicate IDs in the chosen epoch stop the run.
- Check the `development` and `holdout` counts for other epochs, sample errors,
  missing pairs and invalid values. Coverage applies only to usable pairs.
  Missing scores can bias estimates. No usable pairs stops the run.

Choose the risk limit, fixed cutoff and scorers before examining holdout labels.
CalibRoute fits for maximum development coverage with its default 10% minimum
coverage and one-sided 95% Clopper-Pearson criterion. An infeasible fit stops
the comparison. Each cutoff accepts scores at or above it and sends the rest
to review. This comparison evaluates thresholds before any batch shift gate.

Read `fixed` and `fitted` separately. Each has a holdout verdict and individual
95% one-sided bounds under independent, identically distributed sampling.
At a 10% risk limit, even zero errors require at least 29 accepted samples to
pass. Check `too_few_accepted_even_if_error_free` and `verdict`. An inconclusive
result leaves the limit unresolved. With zero accepted answers the risk is
undefined. Use a fresh holdout if you tune a rule after seeing these results.
