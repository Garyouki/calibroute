# CalibRoute

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24430274.svg)](https://doi.org/10.5281/zenodo.24430274)

**How much can you automate, and how often will the accepted predictions be wrong?**

CalibRoute compares your current confidence cutoff with a threshold fitted on
labeled predictions. See accepted errors, automation coverage and review workload
side by side. Route new predictions to `accept`, `human_review` or `abstain`.

Using Inspect AI? [Compare review thresholds on two evaluation logs](https://github.com/Garyouki/calibroute/blob/main/docs/inspect.md).

Building a tool-using agent? [Calibrate when it should stop](https://github.com/Garyouki/calibroute/blob/main/docs/stopping.md).

## Quick start

Run a synthetic document extraction example locally with Python 3.10 or newer.
The demo runs offline after installation and needs no API key, files or checkout.

```bash
python -m pip install --upgrade calibroute-ai
calibroute demo
```

On the demo's **500 holdout predictions**, the fitted threshold meets the
example's 10% accepted-error target by sending more items to review or fallback.

| Rule | Accepted | Errors among accepted | Review | Abstain |
|---|---:|---:|---:|---:|
| Accept all | 500 | 125 / 500 (25.00%) | 0 | 0 |
| Fixed cutoff 0.90 | 391 | 51 / 391 (13.04%) | 109 | 0 |
| CalibRoute | 289 | 3 / 289 (1.04%) | 102 | 109 |

The demo then changes outcomes while keeping the scores identical. Errors rise
to 97 of 289 accepted predictions without triggering a score alert. When
labels arrive, `calibroute monitor` reports `over_limit` for this batch.
These synthetic results do not predict performance on your data.

**What if the definition of a correct answer changes?** Bind a policy to a
codebook with `--label-version` to stop routing on a declared mismatch.
If a change goes unannounced, collect labels on accepted predictions.
[Check a logged batch with partial feedback](https://github.com/Garyouki/calibroute/blob/main/docs/monitoring.md)
or [see the Chicago and OSHA replay](https://github.com/Garyouki/calibroute/tree/main/examples/revision_replay).

[Try the 0.6.0 browser demo](https://huggingface.co/spaces/youkijiudai/calibroute-demo)
for Financial NER, ShiftGuard or a CSV processed locally with Pyodide.
[Use your own CSV](https://github.com/Garyouki/calibroute/tree/main/examples/your_data)
or [compare three rules](https://github.com/Garyouki/calibroute/blob/main/docs/comparison.md).

## Features

- Confidence calibration and error-ranking metrics
- Risk-coverage analysis
- [Split conformal prediction sets for correctness](https://github.com/Garyouki/calibroute/blob/main/docs/conformal.md)
- [Optional bootstrap intervals for audit metrics](https://github.com/Garyouki/calibroute/blob/main/docs/bootstrap.md)
- [Exact-match labels for structured JSON outputs](https://github.com/Garyouki/calibroute/blob/main/docs/structured.md)
- [Confidence shift and accepted errors by time window](https://github.com/Garyouki/calibroute/blob/main/docs/windows.md)
- [Stopping thresholds for tool-using agents, with risk counted per task](https://github.com/Garyouki/calibroute/blob/main/docs/stopping.md)
- [Risk counted per group of related records](https://github.com/Garyouki/calibroute/blob/main/docs/groups.md)
- Validation-only threshold fitting with a risk-limit or declared-cost objective
- Tie-aware threshold fitting and independent holdout risk assessment with
  `pass` / `inconclusive` / `fail` verdicts
- Structured no-feasible-policy reports and an opt-in all-human fallback
- Batch-size-aware confidence-shift detection
- Financial NER sentence- and entity-level output adapters
- ShiftGuard agent-replay adapter and offline confidence audit
- CSV and JSONL support
- Dependency-free Python API and CLI

## Install

Requires Python 3.10 or newer.

Install with `python -m pip install calibroute-ai`.

To obtain example scripts, clone the repository:

```bash
git clone https://github.com/Garyouki/calibroute.git
cd calibroute
```

Use the installed release for the walkthroughs. For source development, install
the checkout with `python -m pip install -e .`.

The distribution name is `calibroute-ai`; the Python import and command are
`calibroute`. No API key or model service is needed.

## Fit, validate and route

For a complete example, run these commands from the v0.8.0 repository root
with CalibRoute 0.8.0 installed. The first command generates all input files
locally, including the holdout. The Bash subshell stops the sequence if a step fails.

```bash
(
set -e
python examples/document_review/run_demo.py
data=examples/output/document_review
calibroute audit --input "$data/development.csv" --output "$data/audit.md"
calibroute fit --input "$data/development.csv" --max-risk 0.10 --output "$data/policy.json"
calibroute validate --require-pass --input "$data/holdout.csv" --policy "$data/policy.json" --output "$data/check.json"
calibroute route --input "$data/production.csv" --policy "$data/policy.json" --output "$data/decisions.csv" --summary "$data/routing-summary.json"
)
```

For your own task, choose a risk limit and baseline before inspecting holdout
labels. Give each prediction a stable ID, separate related records by group,
and keep development and holdout data disjoint. Fit on labeled development data
and validate the frozen threshold on an untouched, independent IID holdout.
Only proceed to production routing after the risk check passes. The standalone
`route` command does not read validation results or enforce this sequence.

See the [document walkthrough](https://github.com/Garyouki/calibroute/blob/main/examples/document_review/README.md),
[CSV column mapping](https://github.com/Garyouki/calibroute/blob/main/examples/your_data/README.md) and
[synthetic shift study](https://github.com/Garyouki/calibroute/blob/main/examples/shift_study/README.md) for details, including
false alarms, label-only accuracy losses and review workload.

## Choosing an objective: risk limit or costs

`--max-risk` answers "how much can I automate while keeping accepted errors
under a limit?" Declared costs answer "which threshold minimizes the total cost
of wrong acceptances, reviews, and abstentions?" They are different questions
and generally give different thresholds.

```bash
# Cost objective: a wrong acceptance costs 5 units, a review costs 1
calibroute fit --input dev.csv --cost-accept-error 5 --cost-review 1 --output policy.json

# Both: minimize cost subject to a 10% accepted-error bound
calibroute fit --input dev.csv --cost-accept-error 5 --cost-review 1 --max-risk 0.10 --output policy.json
```

`--cost-abstain` defaults to the review cost, since an abstained item usually
still has to be resolved. Cost units are your declared assumptions, not
measured savings. The three actions mean:

| Action | What the caller should do |
|---|---|
| `accept` | Use the model output automatically. |
| `human_review` | Send to a reviewer, with the model output shown as a suggestion. |
| `abstain` | Discard the model output; handle the item through the default non-AI path. |

If no threshold meets the constraints, `fit` exits 2 and prints a structured
report of the closest attainable operating points. Add
`--on-infeasible all-human` to save an explicit all-human policy instead.
See [design principles](https://github.com/Garyouki/calibroute/blob/main/docs/design.md) for details.

## Input format

| Field | Required | Description |
|---|---|---|
| `id` | required for `validate` | Unique prediction identifier. `record_id` is also accepted. |
| `confidence` | yes | Number between 0 and 1 |
| `correct` | `audit`, `fit`, `validate`, and `compare` | Boolean or `1`/`0` label |
| `domain` | no | Evaluation slice or deployment domain |

Additional columns are preserved as metadata.

Each row must be an independent prediction. If rows are related, such as pages of one
document, pass [`--group-by`](https://github.com/Garyouki/calibroute/blob/main/docs/groups.md)
to `fit` and `validate`. For the turns of an agent run, use
[`fit-stopping`](https://github.com/Garyouki/calibroute/blob/main/docs/stopping.md) instead of `fit`.

The default fit searches thresholds using pointwise 95% Clopper-Pearson bounds.
Threshold selection on the same labels does **not** provide a 95% guarantee for
the selected policy. Freeze the policy, then assess it on a separate IID holdout:

`calibroute validate --require-pass --input holdout.csv --policy policy.json --output holdout-report.json`

Provide an explicit, unique ID for each holdout prediction. Assign the ID to
the underlying prediction before combining exports so duplicates can be
detected. The bound assumes independent IID holdout units.
`validate` uses the confidence level saved in the policy unless you pass
`--confidence-level`. Empirical fitting reports observed risk and stores
`null` in `risk_upper_bound`.

Use `--require-pass` in scripts that require evidence for a risk limit.

| Validation verdict | Default exit | With `--require-pass` |
|---|---:|---:|
| `pass` | 0 | 0 |
| `fail`, `inconclusive` or `no_accepted` | 1 | 1 |
| `no_risk_limit` or `all_human_fallback` | 0 | 1 |
| Invalid input | 2 | 2 |

A cost-only policy can be assessed against a prespecified limit by passing
`--max-risk` to `validate`. Without a limit, a cost report cannot establish a
passing risk bound. The all-human fallback disables automatic acceptance.

The report's `verdict` distinguishes `fail` (the lower bound is above the
limit: evidence of a violation) from `inconclusive` (the bound is too wide to
tell). Policies fitted right at the limit are often `inconclusive` on a
holdout; fit with a stricter `--max-risk` than the limit you will validate
against, or collect a larger holdout.
After refitting, use a fresh holdout. Interpret results for its sampled distribution. See [statistical scope](https://github.com/Garyouki/calibroute/blob/main/docs/design.md).

## Python API

Run this in the document example's generated `examples/output/document_review`
directory, or supply your own disjoint development and holdout files.

```python
from calibroute import ActionCosts, PredictionRecord, fit_policy, route_batch, validate_policy
from calibroute.io import read_records

development = read_records("development.csv", require_id=True)
holdout = read_records("holdout.csv", require_id=True)
policy = fit_policy(development, max_risk=0.10)
report = validate_policy(holdout, policy)
if not report["passed"]:
    raise SystemExit(report["verdict_explanation"])

decisions, summary = route_batch([PredictionRecord("new", 0.74)], policy)

# Cost objective: a wrong acceptance costs 5, a review or abstention costs 1.
cost_policy = fit_policy(development, costs=ActionCosts(accept_error=5, human_review=1))
```

## Limitations

CalibRoute is an evaluation and routing tool, not a safety certification.
Thresholds should be revalidated after changes to the model, task, prompt, or
deployment distribution. See [design principles](https://github.com/Garyouki/calibroute/blob/main/docs/design.md) for details.

## Version compatibility

Release **0.12.0** adds `--group-by` to `fit` and `validate`. Calls without it are
unchanged. Versions 0.11.0 and earlier ignore the group column in a saved policy.

Release **0.11.0** adds `fit-stopping` and `check-stopping` for tool-using agents. Existing
commands and saved policies are unchanged.

Release **0.10.0** adds `conformal`, `audit --bootstrap`, the structured JSON
adapter and time-window monitoring. It rejects duplicate keys and headers,
extra CSV fields and a non-boolean `accept_disabled` in policy files.

Release **0.9.0** adds `compare-inspect` with the optional `inspect` extra (Python 3.11+).

Release **0.8.0** adds `monitor`, `route --require-id` and optional
`--label-version` checks. Use 0.8.0 or later throughout a versioned workflow.
Older clients ignore label versions. Unversioned policies retain their format.

Release **0.7.0** adds `calibroute demo` and `validate --require-pass`.

Release **0.6.0** adds declared action costs (`ActionCosts`, `--cost-*` flags)
to `fit`, `validate`, and `compare`; a `verdict` and lower bound in holdout
validation; and `InfeasiblePolicyError` reports with an opt-in all-human
fallback. Existing calls, saved policies, and exit codes keep their meaning.

Release **0.5.0** includes the 0.4.0 features below and hardens holdout
validation. When upgrading, give each holdout prediction a stable, unique ID.
Validation uses the policy's saved confidence level unless explicitly overridden.

Release **0.4.0** adds entity-level NER, ShiftGuard, and comparison reports to
the PyPI package. Upgrade with `python -m pip install --upgrade calibroute-ai`.

| Capability | PyPI 0.3.0 | PyPI 0.4.0 |
|---|---|---|
| `audit`, `fit`, `validate`, `route` | Available | Available |
| Three-rule comparison report: `compare` | Not included | Available |
| Tie-aware thresholds, holdout assessment, and confidence-shift routing | Available | Available |
| Financial NER sentence adapter: `convert-financial-ner` | Available | Available |
| Financial NER entity adapter: `convert-financial-ner-entities` | Not included | Available |
| ShiftGuard replay adapter: `convert-shiftguard` | Not included | Available |
| Document-review walkthrough | Compatible; obtain script from GitHub | Compatible; obtain script from GitHub |
| Financial NER sentence case study | Compatible; obtain script/data from GitHub | Compatible; obtain script/data from GitHub |
| ShiftGuard case study | Not compatible | Compatible; obtain script/data from GitHub |

For reproducible installation, use `python -m pip install calibroute-ai==0.12.0`.
Example scripts and data are available in the repository; installing the wheel
does not install the example folders. Check out tag `v0.12.0` for examples matching
this release; GitHub `main` may receive further development changes.

To check the active environment, run `python -m calibroute.cli --help` and
`python -m pip show calibroute-ai`. Check the listed commands and installation location; record
`git rev-parse HEAD` when reporting results from a source checkout.

## Development

`python -m unittest discover -s tests -v`

See [CONTRIBUTING.md](https://github.com/Garyouki/calibroute/blob/main/CONTRIBUTING.md) and [ROADMAP.md](https://github.com/Garyouki/calibroute/blob/main/ROADMAP.md).
Tried it on a task? Share a [usage report](https://github.com/Garyouki/calibroute/issues/new?template=usage-report.md),
including unsuccessful trials or integration difficulties.
Release preparation is documented in [releasing](https://github.com/Garyouki/calibroute/blob/main/docs/releasing.md).
The [Financial NER case study](https://github.com/Garyouki/calibroute/blob/main/examples/financial_ner/README.md) demonstrates
the adapter and cross-domain failure pattern on 2,098 derived prediction rows.
The [ShiftGuard agent example](https://github.com/Garyouki/calibroute/blob/main/examples/shiftguard/README.md) audits 384 frozen
proposals, keeps task templates separate, and reports when no confidence
threshold meets the declared empirical risk target. Use CalibRoute 0.4.0 or newer
for the `convert-shiftguard` command.

## Related work

CalibRoute builds on selective prediction and risk-controlled abstention.
Closely related work on cost-aware deferral for operational triage:

- Sachin Gupta. *Cost-Aware Abstention for LLM-Based IT Ticket Classification.*
  Accepted at IEEE ICTAI 2026. Project and artifact:
  [RouteGuard](https://github.com/sachinkg12/RouteGuard),
  [DOI 10.5281/zenodo.22609128](https://doi.org/10.5281/zenodo.22609128).

## License

MIT. See [LICENSE](https://github.com/Garyouki/calibroute/blob/main/LICENSE).
