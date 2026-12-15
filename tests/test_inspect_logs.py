"""Round-trip actual Inspect files when the optional dependency is installed."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from calibroute.cli import main


@unittest.skipUnless(find_spec("inspect_ai"), "requires the inspect extra")
class InspectComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dev = Path(folder.name) / "development.eval"
        self.test = Path(folder.name) / "holdout.eval"
        self.output = Path(folder.name) / "results.json"
        self.write_log(
            self.dev,
            [
                (i, 1, 0.95 if i < 60 else 0.85 if i < 80 else 0.55, "C" if i < 80 else "I")
                for i in range(100)
            ],
        )

    def write_log(self, path, rows):
        from inspect_ai.log import (
            EvalConfig,
            EvalDataset,
            EvalLog,
            EvalSample,
            EvalSpec,
            write_eval_log,
        )
        from inspect_ai.scorer import Score

        spec = EvalSpec(
            created="2026-12-15T00:00:00Z",
            task="test",
            model="mockllm/model",
            config=EvalConfig(),
            dataset=EvalDataset(),
        )
        samples = [
            EvalSample(
                id=key,
                epoch=epoch,
                input="private text",
                target="yes",
                scores={"c": Score(value=c), **({"y": Score(value=y)} if y is not None else {})},
            )
            for key, epoch, c, y in rows
        ]
        write_eval_log(EvalLog(status="success", eval=spec, samples=samples), path)

    def compare(self):
        main(
            [
                "compare-inspect",
                "--development",
                str(self.dev),
                "--holdout",
                str(self.test),
                "--confidence-scorer",
                "c",
                "--correctness-scorer",
                "y",
                "--fixed-threshold",
                "0.9",
                "--max-risk",
                "0.1",
                "--output",
                str(self.output),
            ]
        )
        return json.loads(self.output.read_text())

    def test_review_counts(self):
        self.write_log(
            self.test,
            [
                (100 + i, 1, 0.95 if i < 60 else 0.85 if i < 80 else 0.55, int(i != 61))
                for i in range(100)
            ],
        )
        report = self.compare()
        self.assertEqual(report["fixed"]["human_review"], 40)
        self.assertEqual(report["fixed"]["errors"], 0)
        self.assertEqual(report["fitted"]["accept_threshold"], 0.85)
        self.assertEqual(report["fitted"]["human_review"], 20)
        self.assertEqual(report["fitted"]["errors"], 1)
        self.assertFalse(report["fitted"]["too_few_accepted_even_if_error_free"])

    def test_exclusions_and_small_holdout(self):
        self.write_log(
            self.test,
            [
                ("private-id", 1, 0.86, True),
                ("private-id", 2, 0.99, False),
                ("b", 1, 0.9, None),
                ("c", 1, 1.1, "C"),
                ("d", 1, 0.97, "P"),
            ],
        )
        report = self.compare()
        self.assertEqual(
            report["holdout"],
            {"used": 1, "errored": 0, "other_epoch": 1, "missing": 1, "invalid": 2},
        )
        self.assertEqual(report["fixed"]["verdict"], "no_accepted")
        self.assertEqual(report["fitted"]["verdict"], "inconclusive")
        self.assertTrue(report["fitted"]["too_few_accepted_even_if_error_free"])
        self.assertNotIn("private", self.output.read_text())

    def test_overlap_before_filtering(self):
        from contextlib import redirect_stderr
        from io import StringIO

        self.write_log(self.test, [("new", 1, 0.95, "C"), ("21", 2, 0.7, None)])
        with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
            self.compare()
        self.assertIn("overlap", errors.getvalue())
        self.assertFalse(self.output.exists())
