import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from calibroute import (
    StoppingPolicy,
    Trajectory,
    check_stopping_policy,
    clopper_pearson_upper,
    fit_stopping_policy,
)
from calibroute.cli import main
from calibroute.policy import InfeasiblePolicyError
from calibroute.stopping import read_trajectories, summarize_stops

ROOT = Path(__file__).parents[1]


def make(rng, index):
    length = rng.randint(0, 7)
    first = rng.choice([None, *range(length)]) if length else None
    return Trajectory(
        task_id=f"t{index}",
        scores=tuple(rng.randint(0, 12) / 12 for _ in range(length)),
        warranted=tuple(first is not None and turn >= first for turn in range(length)),
        exhausted=rng.random() < 0.5,
        agent_stop=rng.choice([None, *range(1, length + 1)]),
    )


def premature(policy, row):
    stop = policy.stop_turn(row)
    return stop is not None and not row.warranted[stop - 1]


class StoppingTests(unittest.TestCase):
    def test_fit_matches_brute_force_scan(self):
        rng = random.Random(4)
        fitted = 0
        for trial in range(300):
            rows = [make(rng, i) for i in range(rng.randint(1, 40))]
            risk, need = rng.choice([0.1, 0.3, 0.6]), rng.choice([1, 2, 3])
            best = None
            for score in sorted({s for row in rows for s in row.scores}, reverse=True):
                bad = sum(premature(StoppingPolicy(score, need), row) for row in rows)
                if clopper_pearson_upper(bad, len(rows)) > risk:
                    break
                best = score, bad
            with self.subTest(trial=trial):
                try:
                    policy = fit_stopping_policy(rows, max_risk=risk, consecutive=need)
                except InfeasiblePolicyError:
                    self.assertIsNone(best)
                else:
                    fitted += 1
                    self.assertEqual((policy.threshold, policy.development_premature), best)
                    self.assertLessEqual(policy.risk_upper_bound, risk)
        self.assertGreater(fitted, 50)

    def test_premature_count_never_grows_with_threshold(self):
        rng = random.Random(5)
        rows = [make(rng, i) for i in range(200)]
        for need in (1, 2, 3):
            counts = [
                sum(premature(StoppingPolicy(level / 12, need), row) for row in rows)
                for level in range(13)
            ]
            self.assertEqual(counts, sorted(counts, reverse=True))

    def test_true_risk_is_controlled_over_repeated_fits(self):
        # Four looks at uniform scores, never warranted: true risk is 1 - threshold**4.
        rng = random.Random(6)
        violations = 0
        for _ in range(400):
            rows = [
                Trajectory(str(i), tuple(rng.random() for _ in range(4)), (False,) * 4)
                for i in range(100)
            ]
            policy = fit_stopping_policy(rows, max_risk=0.1)
            violations += 1 - policy.threshold**4 > 0.1
        self.assertLessEqual(violations / 400, 0.05)

    def test_online_decision(self):
        policy = StoppingPolicy(0.5, consecutive=2)
        self.assertFalse(policy.should_stop([]))
        self.assertFalse(policy.should_stop([], exhausted=True))
        self.assertFalse(policy.should_stop([0.9]))
        self.assertTrue(policy.should_stop([0.9], exhausted=True))
        self.assertFalse(policy.should_stop([0.9, 0.1, 0.9]))
        self.assertTrue(policy.should_stop([0.1, 0.5, 0.5]))

    def test_every_task_is_counted_once(self):
        rows = [
            Trajectory("a", (0.9, 0.9), (False, True)),
            Trajectory("b", (0.1, 0.9), (False, True)),
            Trajectory("c", (0.1, 0.1, 0.9), (True, True, True)),
            Trajectory("d", (0.1,), (True,)),
            Trajectory("e", (0.1,), (False,)),
            Trajectory("f", (0.9,), (False,)),
        ]
        policy = StoppingPolicy(0.5)
        result = summarize_stops(rows, [policy.stop_turn(row) for row in rows])
        names = ("premature", "on_time", "late", "missed", "no_stop")
        self.assertEqual([result[name] for name in names], [2, 1, 1, 1, 1])
        self.assertEqual(result["mean_extra_turns"], 1.0)

    def test_check_reports_rules_and_verdicts(self):
        good = [Trajectory(str(i), (0.1, 0.9), (False, True), agent_stop=1) for i in range(60)]
        policy = StoppingPolicy(0.5, max_risk=0.1)
        report = check_stopping_policy(good, policy, fixed_threshold=0.05)
        self.assertEqual(report["verdict"], "pass")
        self.assertEqual(report["rules"]["agent_stop"]["premature"], 60)
        self.assertEqual(report["rules"]["fixed_threshold"]["premature"], 60)
        self.assertEqual(report["rules"]["never_stop"]["missed"], 60)
        self.assertEqual(
            check_stopping_policy(good, StoppingPolicy(0.05, max_risk=0.1))["verdict"], "fail"
        )
        self.assertEqual(check_stopping_policy(good[:5], policy)["verdict"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "max_risk"):
            check_stopping_policy(good, StoppingPolicy(0.5))

    def test_infeasible_reports(self):
        rows = [Trajectory(str(i), (0.1,), (True,)) for i in range(29)]
        self.assertEqual(fit_stopping_policy(rows, max_risk=0.1).threshold, 0.1)
        with self.assertRaises(InfeasiblePolicyError) as caught:
            fit_stopping_policy(rows[:28], max_risk=0.1)
        self.assertEqual(caught.exception.report["minimum_tasks"], 29)
        with self.assertRaisesRegex(InfeasiblePolicyError, "separates"):
            fit_stopping_policy(
                [Trajectory(str(i), (1.0,), (False,)) for i in range(50)], max_risk=0.1
            )

    def test_invalid_input(self):
        valid = {"id": "a", "steps": [{"score": 0.2, "warranted": False}]}
        two = [{"score": 0.2, "warranted": True}, {"score": 0.2, "warranted": False}]
        cases = [
            [],
            valid | {"id": " "},
            valid | {"id": 3},
            valid | {"steps": None},
            valid | {"steps": two},
            valid | {"steps": [{"score": 0.2}]},
            valid | {"steps": [{"score": True, "warranted": False}]},
            valid | {"steps": [{"score": float("nan"), "warranted": False}]},
            valid | {"steps": [{"score": 1.1, "warranted": False}]},
            valid | {"steps": [{"score": 0.2, "warranted": 0}]},
            valid | {"exhausted": 1},
            valid | {"agent_stop": 2},
            valid | {"agent_stop": 0},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "x.jsonl")
            for case in cases:
                path.write_text("\n" + json.dumps(case) + "\n", encoding="utf-8")
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, "line 2"):
                    read_trajectories(path)
        row = Trajectory("a", (0.2,), (False,))
        with self.assertRaisesRegex(ValueError, "duplicate task id"):
            fit_stopping_policy([row, row], max_risk=0.1)
        with self.assertRaises(ValueError):
            fit_stopping_policy([], max_risk=0.1)
        for kwargs in ({"max_risk": 0}, {"max_risk": 1}, {"max_risk": 0.1, "consecutive": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_stopping_policy([row], **kwargs)

    def test_policy_round_trip_rejects_other_files(self):
        policy = StoppingPolicy(0.5, 2, 0.1)
        self.assertEqual(StoppingPolicy.from_dict(policy.as_dict()), policy)
        for payload in ({}, {"accept_threshold": 0.5}, policy.as_dict() | {"extra": 1}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                StoppingPolicy.from_dict(payload)

    def test_cli_reproduces_the_example(self):
        data = ROOT / "examples" / "agent_stopping" / "data"
        expected = {
            ("llama3.1-8b", "1"): (14, 19, 1),
            ("llama3.1-8b", "2"): (12, 35, 0),
            ("qwen3.5-9b", "1"): (4, 25, 0),
            ("qwen3.5-9b", "2"): (11, 61, 0),
        }
        with tempfile.TemporaryDirectory() as folder:
            policy, report = Path(folder, "policy.json"), Path(folder, "report.json")
            for (model, need), (early, warranted, code) in expected.items():
                with self.subTest(model=model, need=need), redirect_stdout(io.StringIO()):
                    fit = ["fit-stopping", "--input", str(data / f"{model}-development.jsonl")]
                    fit += ["--max-risk", "0.1", "--consecutive", need, "--output", str(policy)]
                    self.assertEqual(main(fit), 0)
                    check = ["check-stopping", "--input", str(data / f"{model}-holdout.jsonl")]
                    check += ["--policy", str(policy), "--output", str(report)]
                    self.assertEqual(main(check), code)
                    result = json.loads(report.read_text(encoding="utf-8"))["rules"]["policy"]
                    self.assertEqual(result["premature"], early)
                    self.assertEqual(result["on_time"] + result["late"], warranted)

    def test_cli_exits_2_on_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "few.jsonl")
            path.write_text('{"id":"a","steps":[]}\n', encoding="utf-8")
            output = str(Path(folder, "out.json"))
            args = ["fit-stopping", "--input", str(path), "--max-risk", "0.1", "--output", output]
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as caught:
                main(args)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("at least 29 are needed", err.getvalue())
            self.assertFalse(Path(output).exists())


if __name__ == "__main__":
    unittest.main()
