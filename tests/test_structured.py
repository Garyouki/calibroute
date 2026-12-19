import unittest

from calibroute.adapters import structured_record
from calibroute.metrics import audit_records


class StructuredTests(unittest.TestCase):
    def test_nested_match_and_audit(self):
        row = structured_record(
            "a", 0.9, '{"x":{"a":1,"b":2}}', '{"x":{"b":2, "a":1}}', domain="orders"
        )
        self.assertEqual(audit_records([row])["domains"]["orders"]["accuracy"], 1)

    def test_field_diagnostics(self):
        row = structured_record(
            "a",
            0.8,
            '{"a":true,"b":[2,1],"c":1,"extra":0}',
            '{"a":1,"b":[1,2],"c":1,"missing":null}',
        )
        self.assertFalse(row.correct)
        self.assertEqual(row.metadata["missing_fields"], ["missing"])
        self.assertEqual(row.metadata["extra_fields"], ["extra"])
        self.assertEqual(
            row.metadata["field_correct"], {"a": False, "b": False, "c": True, "missing": False}
        )

    def test_invalid_outputs_count_as_errors_and_bad_references_raise(self):
        for raw in ('{"a":1,"a":1}', "[]", "{", '{"x":NaN}'):
            with self.subTest(raw=raw):
                row = structured_record("a", 0.5, raw, "{}")
                self.assertFalse(row.correct)
                self.assertTrue(row.metadata["invalid_output"])
                with self.assertRaises((TypeError, ValueError)):
                    structured_record("a", 0.5, "{}", raw)
