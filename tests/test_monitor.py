import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from pathlib import Path

from calibroute import (
    Action,
    GatePolicy,
    PredictionRecord,
    compare_policies,
    fit_policy,
    monitor_outcomes,
    route_batch,
    validate_policy,
)
from calibroute.cli import main


class MonitorTests(unittest.TestCase):
    def test_all_label_patterns_against_all_completions(self):
        decisions = [(str(i), Action.ACCEPT) for i in range(5)]
        for pattern in product([True, False, None], repeat=5):
            labels = [(str(i), x) for i, x in enumerate(pattern) if x is not None]
            possible = [
                (pattern.count(False) + extra.count(False)) / 5
                for extra in product([True, False], repeat=pattern.count(None))
            ]
            r = monitor_outcomes(decisions, reversed(labels), max_risk=0.2)
            self.assertEqual(r["min_batch_error_rate"], min(possible))
            self.assertEqual(r["max_batch_error_rate"], max(possible))
            self.assertEqual(r["verdict"] == "over_limit", all(x > 0.2 for x in possible))
            self.assertEqual(r["verdict"] == "within_limit", all(x <= 0.2 for x in possible))

    def test_no_accepts(self):
        r = monitor_outcomes([("a", Action.ABSTAIN)], [("a", False)], max_risk=0.1)
        self.assertEqual(r["verdict"], "no_accepted")
        self.assertIsNone(r["min_batch_error_rate"])
        self.assertIsNone(r["max_batch_error_rate"])
        self.assertIsNone(r["labeled_error_rate"])

    def test_labels_only_on_reviews_are_uninformative(self):
        r = monitor_outcomes([("a", "accept"), ("b", "human_review")], [("b", True)], max_risk=0.1)
        self.assertEqual(r["verdict"], "unresolved")
        self.assertEqual(r["labeled_accepted"], 0)
        self.assertIsNone(r["labeled_error_rate"])

    def test_invalid_joins(self):
        a = [("a", "accept")]
        for decisions, labels in [
            ([], []),
            (a + a, []),
            ([("  ", "accept")], []),
            ([("a", "typo")], []),
            (a, [("b", True)]),
            (a, [("a", True), (" a ", False)]),
        ]:
            with self.subTest(decisions=decisions, labels=labels), self.assertRaises(ValueError):
                monitor_outcomes(decisions, labels, max_risk=0.1)
        with self.assertRaises(TypeError):
            monitor_outcomes(a, [("a", "0")], max_risk=0.1)
        for risk in [-1, 1, float("nan")]:
            with self.assertRaises(ValueError):
                monitor_outcomes(a, [], max_risk=risk)

    def test_identical_confidence_different_errors(self):
        dev = [PredictionRecord(f"d{i}", 0.99, True) for i in range(100)]
        policy = fit_policy(dev, max_risk=0.10)
        batch = [PredictionRecord(str(i), 0.99) for i in range(100)]
        decisions, summary = route_batch(batch, policy)
        self.assertEqual(summary["shift_status"], "within_reference_range")
        log = [(d.record_id, d.action) for d in decisions]
        for n, expected in [(0, "within_limit"), (10, "within_limit"), (11, "over_limit")]:
            labels = [(str(i), i >= n) for i in range(100)]
            self.assertEqual(monitor_outcomes(log, labels, max_risk=0.1)["verdict"], expected)
        self.assertEqual(monitor_outcomes(log, labels[:11], max_risk=0.1)["verdict"], "over_limit")

    def test_older_client_dropped_label_version(self):
        rows = [PredictionRecord("d", 0.99, True)]
        saved = fit_policy(
            rows, max_risk=0.1, risk_method="empirical", label_version="v1"
        ).as_dict()
        # An older reader keeps the schema number but drops the binding on save.
        del saved["label_version"]
        with self.assertRaisesRegex(ValueError, "requires label_version"):
            GatePolicy.from_dict(saved)

    def test_policy_binding(self):
        rows = [PredictionRecord("d", 0.99, True)]
        old = fit_policy(rows, max_risk=0.1, risk_method="empirical")
        self.assertNotIn("label_version", old.as_dict())
        with self.assertRaises(ValueError):
            route_batch(rows, old, label_version="v2")
        for invalid in ["", "  ", "v1 ", 7]:
            with self.assertRaises(ValueError):
                fit_policy(rows, max_risk=0.1, risk_method="empirical", label_version=invalid)
        bound = fit_policy(rows, max_risk=0.1, risk_method="empirical", label_version="v1")
        restored = GatePolicy.from_dict(bound.as_dict())
        self.assertEqual(restored, bound)
        self.assertEqual(restored.schema_version, "1.4")
        self.assertEqual(validate_policy(rows, restored, label_version="v1")["label_version"], "v1")
        self.assertEqual(route_batch(rows, restored, label_version="v1")[1]["label_version"], "v1")
        for version in [None, "v2"]:
            with self.assertRaisesRegex(ValueError, "label version mismatch"):
                route_batch(rows, restored, label_version=version)
            with self.assertRaisesRegex(ValueError, "label version mismatch"):
                compare_policies(rows, restored, label_version=version, fixed_threshold=0.9)
            with self.assertRaisesRegex(ValueError, "label version mismatch"):
                validate_policy(rows, restored, label_version=version)

    def test_cli_round_trip(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            root = Path(directory)
            dev, batch, policy, log, labels, report = [
                str(root / name)
                for name in ("dev.csv", "b.csv", "p.json", "d.csv", "l.csv", "r.json")
            ]
            Path(dev).write_text("id,confidence,correct\nd,0.9,1\n", encoding="utf-8")
            Path(batch).write_text("id,confidence\na,0.92\nb,0.94\nc,0.2\n", encoding="utf-8")
            version = ["--label-version", "v1"]
            self.assertEqual(
                main(
                    [
                        "fit",
                        "--input",
                        dev,
                        "--output",
                        policy,
                        "--max-risk",
                        "0.1",
                        "--risk-method",
                        "empirical",
                        *version,
                    ]
                ),
                0,
            )
            route = ["route", "--require-id", "--input", batch, "--policy", policy, "--output", log]
            with self.assertRaises(SystemExit) as exc:
                main([*route, "--label-version", "v2"])
            self.assertEqual(exc.exception.code, 2)
            self.assertFalse(Path(log).exists())
            original = Path(batch).read_text()
            for malformed in ["confidence\n0.92\n", "id,confidence\na,0.92\n a ,0.94\n"]:
                Path(batch).write_text(malformed)
                with self.assertRaises(SystemExit) as exc:
                    main([*route, *version])
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse(Path(log).exists())
            Path(batch).write_text(original)
            self.assertEqual(main([*route, *version]), 0)
            monitor = [
                "monitor",
                "--decisions",
                log,
                "--labels",
                labels,
                "--max-risk",
                "0.1",
                "--output",
                report,
            ]
            for data, outcome in [
                ("", "unresolved"),
                ("c,0\nb,1\n", "unresolved"),
                ("a,0\n", "over_limit"),
                ("b,1\na,1\n", "within_limit"),
            ]:
                Path(labels).write_text("id,correct\n" + data, encoding="utf-8")
                self.assertEqual(main(monitor), 0 if outcome == "within_limit" else 1)
                self.assertEqual(json.loads(Path(report).read_text())["verdict"], outcome)
            for bad in [
                "id,wrong\na,0\n",
                "id,correct\na,\n",
                "id,correct\na,maybe\n",
                "id,correct\nz,1\n",
            ]:
                Path(labels).write_text(bad, encoding="utf-8")
                with self.assertRaises(SystemExit) as exc:
                    main(monitor)
                self.assertEqual(exc.exception.code, 2)
