import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from calibroute import ActionCosts, GatePolicy
from calibroute.cli import main


class OnboardingTests(unittest.TestCase):
    def test_demo_reports_tradeoff_and_blind_spot(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["demo"]), 0)
        text = " ".join(out.getvalue().split())
        self.assertIn("Synthetic document extraction", text)
        self.assertIn("holdout verdict: pass", text)
        self.assertIn("Fixed 0.90 391 51 13.04% 109 0", text)
        self.assertIn("CalibRoute 289 3 1.04% 102 109", text)
        self.assertIn("within_reference_range", text)
        self.assertIn("97/289", text)

    def test_demo_stops_if_holdout_does_not_pass(self):
        with (
            patch(
                "calibroute.demo.validate_policy", return_value={"passed": False, "verdict": "fail"}
            ),
            patch("calibroute.demo.compare_policies") as compare,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["demo"]), 1)
        compare.assert_not_called()

    def test_validation_exit_codes(self):
        policy = GatePolicy(
            accept_threshold=0.9,
            review_threshold=0.8,
            max_validation_risk=0.0,
            validation_coverage=1.0,
            reference_histogram=[0.0, 1.0],
            histogram_bins=2,
            declared_risk_limit=0.1,
        )
        costs = ActionCosts(accept_error=5, human_review=1)
        cost_only = replace(
            policy, declared_risk_limit=None, costs=costs.as_dict(), objective="min_cost"
        )
        fallback = replace(policy, accept_disabled=True, validation_coverage=0.0)
        cases = [
            ("pass", policy, 50, 1.0, 1, 0),
            ("inconclusive", policy, 2, 1.0, 1, 1),
            ("fail", policy, 50, 1.0, 0, 1),
            ("no_accepted", policy, 50, 0.1, 1, 1),
            ("no_risk_limit", cost_only, 50, 1.0, 1, 0),
            ("all_human_fallback", fallback, 50, 1.0, 1, 0),
        ]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data, saved, report = root / "data.csv", root / "policy.json", root / "report.json"
            args = [
                "validate",
                "--input",
                str(data),
                "--policy",
                str(saved),
                "--output",
                str(report),
            ]
            for verdict, frozen, count, score, correct, default in cases:
                with self.subTest(verdict=verdict):
                    saved.write_text(json.dumps(frozen.as_dict()), encoding="utf-8")
                    data.write_text(
                        "id,confidence,correct\n"
                        + "".join(f"{i},{score},{correct}\n" for i in range(count)),
                        encoding="utf-8",
                    )
                    self.assertEqual(main(args), default)
                    original = json.loads(report.read_text(encoding="utf-8"))
                    self.assertEqual(original["verdict"], verdict)
                    self.assertEqual(main([*args, "--require-pass"]), 0 if verdict == "pass" else 1)
                    self.assertEqual(json.loads(report.read_text(encoding="utf-8")), original)
            data.write_text("id,confidence,correct\na,1,1\na,1,1\n", encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main([*args, "--require-pass"])
            self.assertEqual(error.exception.code, 2)
