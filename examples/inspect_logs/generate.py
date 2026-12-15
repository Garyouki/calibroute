"""Write synthetic Inspect logs in the current directory without model calls."""

from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.scorer import Score

for split in ("development", "holdout"):
    samples = [
        EvalSample(
            id=f"{split}-{i}",
            epoch=1,
            input="Synthetic example",
            target="yes",
            scores={
                "confidence": Score(value=0.95 if i < 60 else 0.85 if i < 80 else 0.55),
                "correctness": Score(value="C" if i < 80 or i % 2 else "I"),
            },
        )
        for i in range(100)
    ]
    spec = EvalSpec(
        created="2026-12-15T00:00:00Z",
        task="review",
        model="mockllm/model",
        config=EvalConfig(),
        dataset=EvalDataset(name=split, samples=len(samples)),
    )
    write_eval_log(EvalLog(status="success", eval=spec, samples=samples), f"{split}.eval")
