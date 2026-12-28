# When should an agent stop?

`fit-stopping` picks a score threshold for a tool-using agent that must decide after
each tool result whether to stop or make another call. `check-stopping` replays the
frozen threshold on holdout tasks. Both commands count each task once.

Do not pass the turns of an agent run to `fit` as separate predictions. Turns of one task
are dependent, and a threshold checked on every turn gets several chances to stop too early.

## Input

Use JSONL with one object per task. Log the run past the first point where a rule might
stop, or later stops cannot be replayed.

```json
{"id": "task-1", "agent_stop": 1, "exhausted": true, "steps": [{"score": 0.12, "warranted": false}, {"score": 0.81, "warranted": true}]}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique task ID |
| `steps` | yes | One entry per tool result, in order |
| `steps[].score` | yes | Number from 0 to 1. Higher means stronger evidence for stopping |
| `steps[].warranted` | yes | Whether stopping is justified on this turn. Once true, it stays true |
| `exhausted` | no | `true` if no tool call was left after the last turn. Default `false` |
| `agent_stop` | no | Turn, counted from 1, where the agent itself chose to stop |

You define `warranted`. For a task that can be solved, it is false on every turn. For
a benchmark with a labeled earliest abstention step, it is true from that step on. Extra
keys are ignored.

## Fit and check

From a repository checkout:

```bash
data=examples/agent_stopping/data
calibroute fit-stopping --input "$data/qwen3.5-9b-development.jsonl" --max-risk 0.10 --output stopping.json
calibroute check-stopping --input "$data/qwen3.5-9b-holdout.jsonl" --policy stopping.json --fixed-threshold 0.5 --output check.json
```

Add `--consecutive 2` to `fit-stopping` to require two scores in a row. When `exhausted`
is true, one score is enough on the last turn. Choose this setting before looking at results.

The report puts each task in one group:

| Group | Meaning |
|---|---|
| `premature` | Stopped before stopping was warranted, or on a task where it never was |
| `on_time` | Stopped on the first warranted turn |
| `late` | Stopped after that turn |
| `missed` | Stopping became warranted, but the rule never stopped |
| `no_stop` | Stopping was never warranted, and the rule did not stop |

It compares the policy with never stopping, with `--fixed-threshold` if given, and with
`agent_stop` if logged. `check-stopping` exits 0 for `pass`, 1 for `inconclusive` or `fail`,
and 2 for invalid input. **A pass covers premature stops only.** Never stopping also has
no premature stops, so read `late` and `missed` too.

## Python

```python
from calibroute import fit_stopping_policy
from calibroute.stopping import read_trajectories

policy = fit_stopping_policy(read_trajectories("development.jsonl"), max_risk=0.10)
policy.should_stop([0.12, 0.81])  # all scores so far, after each tool result
```

## Statistical scope

The risk is the share of all tasks stopped too early. Lowering the threshold can only
raise it, because `warranted` never goes back to false. `fit-stopping` therefore takes the
lowest logged score whose one-sided Clopper-Pearson bound is within the limit. With
independent tasks from the deployment distribution and `consecutive` fixed beforehand,
the chance that the fitted policy exceeds the limit is at most 5% at the default confidence
level. Trying several scores, prompts or `consecutive` values on the same tasks breaks this.
Refit after a change of model, prompt, tools or task mix.

A limit of 10% at 95% confidence needs at least 29 development tasks, even with no
premature stop. If variants of one task exist, keep them together in one split and use
one per bound, since the bound assumes independent tasks.
