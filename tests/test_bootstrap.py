import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from calibroute.cli import main
from calibroute.metrics import audit_records
from calibroute.models import PredictionRecord


class BootstrapTests(unittest.TestCase):
    def test_repeatable_and_optional(self):
        rows = [PredictionRecord(str(i), float(i % 2), bool(i % 2)) for i in range(10)]
        self.assertNotIn("bootstrap", audit_records(rows))
        result = audit_records(rows, bootstrap=100, seed=7)
        self.assertEqual(result, audit_records(iter(rows), bootstrap=100, seed=7))
        intervals = result["bootstrap"]["intervals"]
        self.assertGreater(intervals["aurc"]["lower"], 0)
        self.assertLess(intervals["aurc"]["lower"], intervals["aurc"]["upper"])
        for key, value in (("ece", 0), ("auroc", 1)):
            self.assertEqual(intervals[key]["lower"], value)
            self.assertEqual(intervals[key]["upper"], value)
        with self.assertRaises(ValueError):
            audit_records(rows, bootstrap=39)

    def test_single_class_cli(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "rows.csv"
            source.write_text("confidence,correct\n0.9,1\n", encoding="utf-8")
            target = source.with_suffix(".md")
            main(
                [
                    "audit",
                    "--input",
                    str(source),
                    "--output",
                    str(target),
                    "--bootstrap",
                    "40",
                    "--seed",
                    "7",
                ]
            )
            self.assertIn("| auroc | n/a | n/a | 0 |", target.read_text(encoding="utf-8"))
