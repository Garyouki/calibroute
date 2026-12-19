import unittest
from datetime import datetime, timedelta, timezone

from calibroute.models import PredictionRecord
from calibroute.monitor import monitor_windows
from calibroute.policy import GatePolicy


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.policy = GatePolicy(
            0.9,
            0.5,
            0.1,
            0.7,
            [0, 1],
            histogram_bins=2,
            shift_min_batch_size=2,
            max_js_divergence=0.1,
        )
        self.start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.hour = timedelta(hours=1)

    def test_utc_boundaries_and_logged_acceptances(self):
        events = [
            (self.start + self.hour, PredictionRecord("c", 0.95), "accept"),
            (
                self.start.astimezone(timezone(self.hour)),
                PredictionRecord("a", 0.1, False),
                "accept",
            ),
            (
                self.start + self.hour - timedelta(seconds=1),
                PredictionRecord("b", 0.2, True),
                "human_review",
            ),
        ]
        first, second = monitor_windows(events, self.policy, window=self.hour, max_risk=0.1)
        self.assertEqual(first["end"], second["start"])
        self.assertEqual(first["shift"]["shift_status"], "severe_shift")
        self.assertEqual(first["outcomes"]["accepted"], 1)
        self.assertEqual(first["outcomes"]["verdict"], "over_limit")
        self.assertEqual(second["shift"]["shift_status"], "insufficient_batch")
        self.assertEqual(second["outcomes"]["verdict"], "unresolved")

    def test_invalid_events(self):
        row = PredictionRecord("a", 0.9)
        for times in ([], [self.start.replace(tzinfo=None)], [self.start, self.start + self.hour]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                monitor_windows(
                    [(t, row, "accept") for t in times], self.policy, window=self.hour, max_risk=0.1
                )
        with self.assertRaisesRegex(ValueError, "positive"):
            monitor_windows([], self.policy, window=timedelta(0), max_risk=0.1)
