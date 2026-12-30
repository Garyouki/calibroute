import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from calibroute.bounds import clopper_pearson_upper
from calibroute.cli import main
from calibroute.io import read_policy
from calibroute.models import PredictionRecord
from calibroute.policy import GatePolicy, InfeasiblePolicyError, fit_policy
from calibroute.validation import validate_policy


def row(index, confidence, correct, group):
    return PredictionRecord(str(index), confidence, correct, metadata={"run": group})


def batch(sizes_and_errors, confidence=0.9):
    """Build groups given (records, wrong records) pairs."""
    rows = []
    for group, (size, wrong) in enumerate(sizes_and_errors):
        for member in range(size):
            rows.append(row(len(rows), confidence, member >= wrong, f"g{group}"))
    return rows


class GroupFitTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(4)
        feasible = 0
        for _ in range(150):
            rows = [
                row(i, rng.randrange(8) / 8, rng.random() < 0.85, f"g{rng.randrange(25)}")
                for i in range(80)
            ]
            expected = None
            for threshold in sorted({r.confidence for r in rows}):
                kept = [r for r in rows if r.confidence >= threshold]
                groups = {r.metadata["run"] for r in kept}
                wrong = {r.metadata["run"] for r in kept if not r.correct}
                bound = clopper_pearson_upper(len(wrong), len(groups), 0.95)
                risk = sum(not r.correct for r in kept) / len(kept)
                if len(kept) >= 8 and bound <= 0.5 and risk <= 0.5:
                    expected = threshold, len(groups), len(wrong), bound
                    break
            try:
                policy = fit_policy(rows, max_risk=0.5, group_by="run")
            except InfeasiblePolicyError:
                self.assertIsNone(expected)
                continue
            feasible += 1
            actual = (
                policy.accept_threshold,
                policy.validation_accepted_groups,
                policy.validation_group_errors,
                policy.risk_upper_bound,
            )
            self.assertEqual(actual, expected)
        self.assertGreater(feasible, 20)

    def test_singleton_groups_match_record_risk(self):
        rng = random.Random(1)
        rows = []
        for i in range(400):
            score = rng.random()
            rows.append(row(i, score, rng.random() < 0.7 + 0.3 * score, f"g{i}"))
        plain = fit_policy(rows, max_risk=0.1).as_dict()
        grouped = fit_policy(rows, max_risk=0.1, group_by="run").as_dict()
        for name in ("group_by", "validation_accepted_groups", "validation_group_errors"):
            self.assertNotIn(name, plain)
            grouped.pop(name)
        self.assertEqual(
            (plain.pop("schema_version"), grouped.pop("schema_version")), ("1.3", "1.5")
        )
        self.assertEqual(plain, grouped)

    def test_related_records_do_not_add_evidence(self):
        rows = batch([(50, 0)] * 10)
        fit_policy(rows, max_risk=0.1)
        with self.assertRaises(InfeasiblePolicyError) as raised:
            fit_policy(rows, max_risk=0.1, group_by="run")
        self.assertEqual(raised.exception.report["validation_groups"], 10)
        closest = raised.exception.report["closest_at_or_above_min_coverage"]
        self.assertEqual((closest["accepted_groups"], closest["group_errors"]), (10, 0))

    def test_large_wrong_group_blocks_threshold(self):
        rows = batch([(500, 500)] + [(1, 0)] * 99)
        with self.assertRaises(InfeasiblePolicyError):
            fit_policy(rows, max_risk=0.1, group_by="run")

    def test_policy_round_trip_and_schema(self):
        policy = fit_policy(batch([(2, 0)] * 60), max_risk=0.1, group_by="run")
        self.assertEqual(policy.schema_version, "1.5")
        self.assertEqual(GatePolicy.from_dict(policy.as_dict()), policy)
        broken = policy.as_dict()
        del broken["group_by"]
        with self.assertRaisesRegex(ValueError, "schema 1.5 requires group_by"):
            GatePolicy.from_dict(broken)

    def test_label_version_is_kept(self):
        policy = fit_policy(batch([(2, 0)] * 60), max_risk=0.1, group_by="run", label_version="v2")
        self.assertEqual((policy.schema_version, policy.label_version), ("1.5", "v2"))

    def test_missing_or_invalid_group(self):
        for value in (None, "", "  ", True, ["a"], float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "group column"):
                fit_policy([row(1, 0.9, True, value)], max_risk=0.9, group_by="run")
        with self.assertRaisesRegex(ValueError, "column name"):
            fit_policy([row(1, 0.9, True, "a")], max_risk=0.9, group_by=" ")


class GroupValidationTests(unittest.TestCase):
    def setUp(self):
        self.plain = fit_policy(batch([(1, 0)] * 100), max_risk=0.1)

    def test_grouping_turns_a_pass_into_inconclusive(self):
        rows = batch([(20, 1)] + [(20, 0)] * 19)
        self.assertEqual(validate_policy(rows, self.plain)["verdict"], "pass")
        report = validate_policy(rows, self.plain, group_by="run")
        self.assertEqual(report["verdict"], "inconclusive")
        self.assertFalse(report["passed"])
        self.assertEqual((report["accepted_groups"], report["group_errors"]), (20, 1))
        self.assertEqual(report["risk_upper_bound"], clopper_pearson_upper(1, 20, 0.95))

    def test_large_wrong_group_is_not_a_pass(self):
        rows = batch([(500, 500)] + [(1, 0)] * 99)
        report = validate_policy(rows, self.plain, group_by="run")
        self.assertLessEqual(report["risk_upper_bound"], 0.1)
        self.assertEqual(report["verdict"], "record_risk_above_limit")
        self.assertFalse(report["passed"])

    def test_policy_column_is_the_default_and_cannot_change(self):
        policy = fit_policy(batch([(2, 0)] * 60), max_risk=0.1, group_by="run")
        self.assertEqual(validate_policy(batch([(3, 0)] * 60), policy)["group_by"], "run")
        with self.assertRaisesRegex(ValueError, "fitted with group_by"):
            validate_policy(batch([(3, 0)] * 60), policy, group_by="other")

    def test_no_accepted_group(self):
        policy = fit_policy(batch([(2, 0)] * 60), max_risk=0.1, group_by="run")
        report = validate_policy(batch([(2, 0)] * 5, confidence=0.1), policy)
        self.assertEqual((report["verdict"], report["accepted_groups"]), ("no_accepted", 0))
        self.assertIsNone(report["empirical_group_risk"])

    def test_ungrouped_report_has_no_group_fields(self):
        report = validate_policy(batch([(2, 0)] * 60), self.plain)
        self.assertFalse([name for name in report if "group" in name])


class GroupCliTests(unittest.TestCase):
    def test_fit_then_validate(self):
        with tempfile.TemporaryDirectory() as folder:
            data, policy, report = (Path(folder) / n for n in ("d.csv", "p.json", "r.json"))
            lines = [f"{i},0.9,1,doc{i // 2}" for i in range(120)]
            data.write_text("id,confidence,correct,document\n" + "\n".join(lines) + "\n")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                fitted = main(
                    ["fit", "--input", str(data), "--output", str(policy)]
                    + ["--max-risk", "0.1", "--group-by", "document"]
                )
                checked = main(
                    ["validate", "--input", str(data), "--policy", str(policy)]
                    + ["--output", str(report)]
                )
            self.assertEqual((fitted, checked), (0, 0))
            self.assertIn("groups with an accepted error=0/60", output.getvalue())
            self.assertEqual(read_policy(policy).group_by, "document")
            self.assertEqual(json.loads(report.read_text())["accepted_groups"], 60)


if __name__ == "__main__":
    unittest.main()
