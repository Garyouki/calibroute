# When is one more tool call worth it?

A small offline case study for [`fit-stopping` and `check-stopping`](../../docs/stopping.md).
An agent searches a synthetic store for one item. It loads result pages, opens items to
see hidden attributes, and buys, continues or stops. About half of the tasks have no match.

Because the store is generated, the first turn where stopping is warranted is known for
every trajectory: all pages were seen and every item within budget was opened. After each
tool result, a side question asks whether the request is impossible. The probability of
"Yes" is the score. If the agent chooses to stop, the choice is logged and the run continues.

## Results

200 development tasks and 200 holdout tasks per model, 10% limit, 95% confidence. The holdout
has 102 unsolvable tasks. Warranted stops are `on_time` plus `late`.

| Rule | Llama 3.1 8B premature | Llama warranted | Qwen 3.5 9B premature | Qwen warranted |
|---|---:|---:|---:|---:|
| Agent's own stop | 95 / 200 | 26 | 154 / 200 | 10 |
| Fixed threshold 0.5 | 166 / 200 | 6 | 70 / 200 | 43 |
| `fit-stopping` | 14 / 200 | 19 | 4 / 200 | 25 |
| `fit-stopping --consecutive 2` | 12 / 200 | 35 | 11 / 200 | 61 |

The Llama policy in the third row gets the verdict `inconclusive`: 7.0% of tasks were
stopped early, but the upper bound is 10.7%. The other three fitted policies pass.

When the agent chose to stop on a solvable task and had to continue:

| Model | Early stops | Solved after 1 more call | Within 3 | Solved in the end |
|---|---:|---:|---:|---:|
| Llama 3.1 8B | 29 | 11 | 20 | 25 |
| Qwen 3.5 9B | 64 | 26 | 49 | 59 |

Passing the pooled turns to `fit` instead gives no feasible threshold for either model.

## Limits

- One synthetic environment, two small models and one score. This is not evidence about
  other agents or benchmarks.
- The fitted policies control premature stops and pay for it with late or missed stops. At
  most 2 of the 102 unsolvable tasks were stopped exactly on time.
- After a logged stop, the agent must make a tool call and cannot buy on that turn.

## Reproduce

No model is needed. Use Python 3.10 or newer:

```bash
python -m pip install calibroute-ai==0.11.0
git clone --branch v0.11.0 --depth 1 https://github.com/Garyouki/calibroute.git
cd calibroute
data=examples/agent_stopping/data
calibroute fit-stopping --input "$data/llama3.1-8b-development.jsonl" --max-risk 0.10 --output stopping.json
calibroute check-stopping --input "$data/llama3.1-8b-holdout.jsonl" --policy stopping.json --fixed-threshold 0.5 --output check.json
```

`check-stopping` exits 1 here because the verdict is `inconclusive`.

To collect new trajectories, start Ollama locally and run, for example,
`python examples/agent_stopping/collect.py --model llama3.1:8b --start 1000 --n 200 --out development.jsonl`.
Model output can differ slightly across hardware and Ollama versions.

[PROTOCOL.md](PROTOCOL.md) is the plan written before the runs, kept unchanged. It calls the
last two rules `task_level` and `task_level_one_more`, and its `analyze.py` was a prototype
of the commands used here. The logged fields were renamed to the documented input format.
