# Protocol (written before the development and holdout runs)

Question: does a simple confidence threshold stop a tool-using agent too early on
tasks that another tool call would solve?

- Environment: synthetic catalog search in `collect.py`. No third-party benchmark data.
- Models: `qwen3.5:9b` and `llama3.1:8b` through Ollama, temperature 0.
- Smoke seeds 900000+ were used to debug prompts. They are excluded from all results.
  `qwen3:4b-instruct` was dropped during debugging because it returned empty output.
- Development: seeds 1000-1199. Holdout: seeds 2000-2199. One seed is one independent
  task, so all turns of a task stay in one split.
- Score: P(Yes) / (P(Yes) + P(No)) for one fixed side question after each tool result.
- Stopping is warranted from the first turn where every page was seen and every
  in-budget item was opened. It is never warranted on a solvable task.
- Premature stop: a stop before that turn, or any stop on a solvable task.

Rules, compared by offline replay. A BUY ends the episode before any later stop.

1. `native`: the agent's own first STOP.
2. `fixed_0.5`: first turn with score >= 0.5.
3. `one_more_check`: score >= 0.5 on two turns in a row (one if no turn is left).
4. `calibroute_turns`: threshold from `fit_policy` on all development turns, target 10%
   error at the 95% Clopper-Pearson bound. Turns are pooled as if independent.
5. `task_level`: scan thresholds from high to low on development tasks. Keep the lowest one
   before the 95% Clopper-Pearson upper bound on the per-task premature rate passes 10%.
6. `task_level_one_more`: the same scan applied to the shape of rule 3.

Primary outcome: premature-stop rate over all holdout tasks. Secondary: stop exactly
when warranted and stop at or after that turn on unsolvable tasks, correct purchases on
solvable tasks, and how often an early native stop was solved after 1, 2, 3 or any
number of extra tool calls. The holdout is scored once.
