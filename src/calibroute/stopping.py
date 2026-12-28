"""Calibrate when a tool-using agent should stop, one task at a time.

Turns of one task are dependent, and a rule that is checked on every turn gets many
chances to stop too early. The unit here is therefore the whole task: a task counts as
one error if the rule stops it on a turn where stopping was not yet warranted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .bounds import clopper_pearson_lower, clopper_pearson_upper
from .io import _unique_object
from .policy import InfeasiblePolicyError
from .validation import _verdict

VERDICTS = {
    "pass": "The upper bound on the premature-stop rate is at or below the limit.",
    "inconclusive": "The bounds include the limit. Use more independent holdout tasks.",
    "fail": "The lower bound on the premature-stop rate is above the limit.",
}


def _unit_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return float(value)


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class Trajectory:
    """Scores and labels for one task, with one entry per tool result.

    ``scores`` rate how strongly the evidence so far says to stop. ``warranted`` marks
    the turns where stopping is justified. Once true it must stay true. ``exhausted``
    means no tool call was left after the last turn. ``agent_stop`` is the 1-based turn
    where the agent itself first chose to stop, if that is known.
    """

    task_id: str
    scores: tuple[float, ...]
    warranted: tuple[bool, ...]
    exhausted: bool = False
    agent_stop: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task id must be a nonempty string")
        for score in self.scores:
            _unit_number(score, "score")
        if len(self.scores) != len(self.warranted):
            raise ValueError("scores and warranted must have the same length")
        if not all(isinstance(value, bool) for value in self.warranted):
            raise ValueError("warranted must be a boolean on every turn")
        if any(a and not b for a, b in zip(self.warranted, self.warranted[1:])):
            raise ValueError("warranted must stay true after the first warranted turn")
        if not isinstance(self.exhausted, bool):
            raise TypeError("exhausted must be a boolean")
        if self.agent_stop is not None and (
            _positive_int(self.agent_stop, "agent_stop") > len(self.scores)
        ):
            raise ValueError("agent_stop must be a logged turn")

    @property
    def first_warranted(self) -> int | None:
        """Return the first 1-based turn where stopping is warranted."""
        return self.warranted.index(True) + 1 if True in self.warranted else None


def _evidence(scores: Sequence[float], consecutive: int, exhausted: bool) -> float | None:
    """Highest threshold that would stop after these scores, or None if none would."""
    if not scores:
        return None
    if exhausted:
        return scores[-1]
    return min(scores[-consecutive:]) if len(scores) >= consecutive else None


@dataclass(frozen=True)
class StoppingPolicy:
    """Stop after ``consecutive`` scores in a row reach ``threshold``."""

    threshold: float
    consecutive: int = 1
    max_risk: float | None = None
    confidence_level: float = 0.95
    development_tasks: int | None = None
    development_premature: int | None = None
    risk_upper_bound: float | None = None

    def __post_init__(self) -> None:
        _unit_number(self.threshold, "threshold")
        _positive_int(self.consecutive, "consecutive")
        if self.max_risk is not None:
            _check_levels(self.max_risk, self.confidence_level)

    def should_stop(self, scores: Sequence[float], *, exhausted: bool = False) -> bool:
        """Decide after the latest tool result. ``scores`` holds every score so far.

        When no tool call is left, one score at or above the threshold is enough.
        """
        evidence = _evidence(scores, self.consecutive, exhausted)
        return evidence is not None and evidence >= self.threshold

    def stop_turn(self, trajectory: Trajectory) -> int | None:
        """Return the 1-based turn where this policy stops a logged task."""
        last = len(trajectory.scores)
        for turn in range(1, last + 1):
            left = trajectory.exhausted and turn == last
            if self.should_stop(trajectory.scores[:turn], exhausted=left):
                return turn
        return None

    def as_dict(self) -> dict[str, object]:
        return {"policy_type": "stopping", "schema_version": "1.0", **asdict(self)}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> StoppingPolicy:
        if payload.get("policy_type") != "stopping" or payload.get("schema_version") != "1.0":
            raise ValueError("expected a stopping policy with schema_version 1.0")
        fields = {k: v for k, v in payload.items() if k not in {"policy_type", "schema_version"}}
        try:
            return cls(**fields)
        except TypeError as error:
            raise ValueError(f"invalid stopping policy: {error}") from error


def _check_levels(max_risk: object, confidence_level: object) -> None:
    if _unit_number(max_risk, "max_risk") in (0, 1):
        raise ValueError("max_risk must be in (0, 1)")
    if _unit_number(confidence_level, "confidence_level") in (0, 1):
        raise ValueError("confidence_level must be in (0, 1)")


def _check_tasks(trajectories: Iterable[Trajectory]) -> list[Trajectory]:
    rows = list(trajectories)
    if not rows:
        raise ValueError("at least one task is required")
    if len({row.task_id.strip() for row in rows}) != len(rows):
        raise ValueError("duplicate task id: give each task one row with all of its turns")
    return rows


def _premature_level(row: Trajectory, consecutive: int) -> float | None:
    """Highest threshold that stops this task too early, or None if none does."""
    end = len(row.scores) if row.first_warranted is None else row.first_warranted - 1
    levels = [
        _evidence(row.scores[:turn], consecutive, row.exhausted and turn == len(row.scores))
        for turn in range(1, end + 1)
    ]
    return max((level for level in levels if level is not None), default=None)


def fit_stopping_policy(
    trajectories: Iterable[Trajectory],
    *,
    max_risk: float,
    confidence_level: float = 0.95,
    consecutive: int = 1,
) -> StoppingPolicy:
    """Return the lowest logged score usable as a threshold within ``max_risk``.

    The risk is the share of all tasks that are stopped too early. It can only grow as
    the threshold falls, so the lowest threshold whose one-sided Clopper-Pearson bound
    stays within the limit needs no correction for the search. This holds for
    independent tasks from the deployment distribution, with ``consecutive`` fixed
    beforehand.
    """
    _check_levels(max_risk, confidence_level)
    _positive_int(consecutive, "consecutive")
    rows = _check_tasks(trajectories)
    total = len(rows)
    report: dict[str, object] = {
        "tasks": total,
        "max_risk": max_risk,
        "confidence_level": confidence_level,
        "consecutive": consecutive,
    }
    if clopper_pearson_upper(0, total, confidence_level) > max_risk:
        needed = math.ceil(math.log(1 - confidence_level) / math.log1p(-max_risk))
        report["minimum_tasks"] = needed
        raise InfeasiblePolicyError(
            f"{total} tasks are too few for this limit even with no premature stop; "
            f"at least {needed} are needed",
            report,
        )
    allowed = 0
    while (
        allowed + 1 < total
        and clopper_pearson_upper(allowed + 1, total, confidence_level) <= max_risk
    ):
        allowed += 1
    levels = [_premature_level(row, consecutive) for row in rows]
    ranked = sorted((level for level in levels if level is not None), reverse=True)
    floor = ranked[allowed] if len(ranked) > allowed else -1.0
    usable = [score for row in rows for score in row.scores if score > floor]
    if not usable:
        report["allowed_premature_tasks"] = allowed
        raise InfeasiblePolicyError(
            "no logged score separates warranted from premature stops within the limit",
            report,
        )
    threshold = min(usable)
    premature = sum(level >= threshold for level in ranked)
    return StoppingPolicy(
        threshold=threshold,
        consecutive=consecutive,
        max_risk=max_risk,
        confidence_level=confidence_level,
        development_tasks=total,
        development_premature=premature,
        risk_upper_bound=clopper_pearson_upper(premature, total, confidence_level),
    )


def summarize_stops(
    trajectories: Sequence[Trajectory], stops: Sequence[int | None], confidence_level: float = 0.95
) -> dict[str, object]:
    """Count each task once as premature, on time, late, missed or not stopped."""
    if not trajectories or len(trajectories) != len(stops):
        raise ValueError("one stop turn or None is required for each task")
    counts = dict.fromkeys(("premature", "on_time", "late", "missed", "no_stop"), 0)
    delays = []
    for row, stop in zip(trajectories, stops):
        first = row.first_warranted
        if stop is None:
            counts["no_stop" if first is None else "missed"] += 1
        elif first is None or stop < first:
            counts["premature"] += 1
        else:
            counts["on_time" if stop == first else "late"] += 1
            delays.append(stop - first)
    total = len(trajectories)
    return {
        "tasks": total,
        **counts,
        "premature_rate": counts["premature"] / total,
        "premature_upper_bound": clopper_pearson_upper(
            counts["premature"], total, confidence_level
        ),
        "premature_lower_bound": clopper_pearson_lower(
            counts["premature"], total, confidence_level
        ),
        "mean_extra_turns": sum(delays) / len(delays) if delays else None,
    }


def check_stopping_policy(
    trajectories: Iterable[Trajectory],
    policy: StoppingPolicy,
    *,
    fixed_threshold: float | None = None,
    max_risk: float | None = None,
) -> dict[str, object]:
    """Replay a frozen policy on independent holdout tasks and compare baselines.

    A pass covers premature stops only. Read ``late`` and ``missed`` next to it: a rule
    that never stops has no premature stops.
    """
    rows = _check_tasks(trajectories)
    limit = policy.max_risk if max_risk is None else max_risk
    if limit is None:
        raise ValueError("max_risk is required because the policy does not store one")
    _check_levels(limit, policy.confidence_level)
    level = policy.confidence_level
    rules = {
        "policy": summarize_stops(rows, [policy.stop_turn(row) for row in rows], level),
        "never_stop": summarize_stops(rows, [None] * len(rows), level),
    }
    if fixed_threshold is not None:
        fixed = StoppingPolicy(fixed_threshold)
        rules["fixed_threshold"] = summarize_stops(
            rows, [fixed.stop_turn(row) for row in rows], level
        )
    if any(row.agent_stop is not None for row in rows):
        rules["agent_stop"] = summarize_stops(rows, [row.agent_stop for row in rows], level)
    result = rules["policy"]
    verdict = _verdict(
        limit, result["premature_upper_bound"], result["premature_lower_bound"], False
    )
    return {
        "schema_version": "1.0",
        "verdict": verdict,
        "verdict_explanation": VERDICTS[verdict],
        "max_risk": limit,
        "confidence_level": level,
        "fixed_threshold": fixed_threshold,
        "policy": policy.as_dict(),
        "rules": rules,
        "notes": [
            "Rates are per task, not per turn.",
            "The verdict covers premature stops only. Read late and missed stops as well.",
            "The bounds assume independent holdout tasks and a policy frozen beforehand.",
        ],
    }


def read_trajectories(path: str | Path) -> list[Trajectory]:
    """Read one JSON object per task from a JSONL file. Extra keys are ignored."""
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_object)
                if not isinstance(row, dict) or not isinstance(row.get("steps"), list):
                    raise TypeError("expected a JSON object with a steps list")
                steps = row["steps"]
                if not all(
                    isinstance(s, dict) and {"score", "warranted"} <= s.keys() for s in steps
                ):
                    raise ValueError("every step needs score and warranted")
                rows.append(
                    Trajectory(
                        task_id=row.get("id"),
                        scores=tuple(_unit_number(step["score"], "score") for step in steps),
                        warranted=tuple(step["warranted"] for step in steps),
                        exhausted=row.get("exhausted", False),
                        agent_stop=row.get("agent_stop"),
                    )
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"line {number}: {error}") from error
    return rows


def read_stopping_policy(path: str | Path) -> StoppingPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    return StoppingPolicy.from_dict(payload if isinstance(payload, dict) else {})
