import unittest

from calibroute.policy import GatePolicy


class PolicyBooleanTests(unittest.TestCase):
    def test_accept_disabled_requires_boolean(self):
        data = {
            "accept_threshold": 0.9,
            "review_threshold": 0.5,
            "max_validation_risk": 0.1,
            "validation_coverage": 0.7,
            "reference_histogram": [0.1, 0.9],
            "histogram_bins": 2,
        }
        self.assertIs(GatePolicy.from_dict(data).accept_disabled, False)
        for flag in (True, False):
            policy = GatePolicy.from_dict(
                dict(data, accept_disabled=flag, validation_coverage=0 if flag else 0.7)
            )
            self.assertIs(policy.accept_disabled, flag)
        for value in ("false", "true", 0, 1, None, [], {}):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(TypeError, "accept_disabled must be a boolean"),
            ):
                GatePolicy.from_dict(dict(data, accept_disabled=value))
