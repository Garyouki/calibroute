import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from calibroute import PredictionRecord, conformal_sets
from calibroute.cli import main


class ConformalTests(unittest.TestCase):
    def test_rank_boundary_ties_and_empty_sets(self):
        calibration = [PredictionRecord(str(i), i / 8, False) for i in range(9)]
        rows = [
            PredictionRecord("a", 0.25, False),
            PredictionRecord("b", 0.75, True),
            PredictionRecord("c", 0.5, True),
            PredictionRecord("d", 1),
        ]
        result = conformal_sets(iter(calibration), iter(rows), alpha=0.7)
        self.assertEqual(result["rank"], 3)
        self.assertEqual(result["threshold"], 0.25)
        self.assertEqual(
            [p["set"] for p in result["predictions"]], [["incorrect"], ["correct"], [], ["correct"]]
        )
        self.assertEqual(result["summary"]["labeled_coverage"], 2 / 3)
        self.assertEqual(result["summary"]["mean_set_size"], 0.75)
        blind = conformal_sets(calibration, [replace(row, correct=None) for row in rows], alpha=0.7)
        self.assertEqual(blind["predictions"], result["predictions"])
        self.assertIsNone(blind["summary"]["labeled_coverage"])

    def test_small_calibration_returns_full_set_even_at_endpoints(self):
        result = conformal_sets(
            [PredictionRecord("a", 1, True)], [PredictionRecord("b", 0), PredictionRecord("c", 1)]
        )
        self.assertEqual(result["rank"], 2)
        self.assertEqual(result["summary"]["both"], 2)
        self.assertEqual(result["summary"]["mean_set_size"], 2)

    def test_marginal_coverage_over_all_held_out_positions(self):
        for scores in (range(11), [5] * 11):
            rows = [
                PredictionRecord(str(i), 1 - s / 10 if i % 2 else s / 10, bool(i % 2))
                for i, s in enumerate(scores)
            ]
            for alpha in (0.01, 0.1, 0.25, 0.5, 0.9):
                hits = 0
                for i, row in enumerate(rows):
                    report = conformal_sets(rows[:i] + rows[i + 1 :], [row], alpha=alpha)
                    hits += report["summary"]["covered"]
                self.assertGreaterEqual(hits / len(rows), 1 - alpha)
                if isinstance(scores, range):
                    self.assertEqual(hits, report["rank"])

    def test_reject_invalid_splits(self):
        a = PredictionRecord("a", 0.8, True)
        b = PredictionRecord("b", 0.2)
        for calibration, batch in (
            ([], [b]),
            ([a], []),
            ([b], [a]),
            ([a, a], [b]),
            ([a], [b, b]),
            ([a], [replace(b, record_id=" a ")]),
            ([a], [replace(b, record_id=" ")]),
        ):
            with self.subTest(calibration=calibration, batch=batch), self.assertRaises(ValueError):
                conformal_sets(calibration, batch)
        for alpha in (0, 1, -0.1, float("nan"), float("inf")):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, "alpha"):
                conformal_sets([a], [b], alpha=alpha)

    def test_cli_requires_explicit_ids_and_writes_json(self):
        with TemporaryDirectory() as directory:
            cal = Path(directory) / "cal.csv"
            batch = Path(directory) / "batch.jsonl"
            out = Path(directory) / "report.json"
            cal.write_text("id,confidence,correct\na,0.75,1\n", encoding="utf-8")
            args = [
                "conformal",
                "--calibration",
                str(cal),
                "--input",
                str(batch),
                "--alpha",
                "0.5",
                "--output",
                str(out),
            ]
            batch.write_text('{"confidence":0.8}', encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(args)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(out.exists())
            batch.write_text('{"id":"b","confidence":0.8}', encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["predictions"], [{"id": "b", "set": ["correct"]}])
