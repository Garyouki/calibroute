import tempfile
import unittest
from pathlib import Path

from calibroute.io import read_records


class CSVHeaderTests(unittest.TestCase):
    def test_reject_duplicate_columns_before_reading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            for name in ("confidence", "correct", "id", "extra"):
                with self.subTest(name=name):
                    path.write_text(f'{name},domain,"{name}"\n', encoding="utf-8-sig")
                    with self.assertRaisesRegex(
                        ValueError, f"line 1: duplicate CSV column '{name}'"
                    ):
                        read_records(path)

    def test_distinct_headers_can_have_equal_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            path.write_text("id,confidence,score\na,0.9,0.9\n", encoding="utf-8")
            self.assertEqual(read_records(path)[0].metadata, {"score": "0.9"})

    def test_extra_fields_report_physical_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.csv"
            valid = 'id,confidence,correct,note\na,0.8,,"first,\nsecond"\n'
            path.write_text(valid, encoding="utf-8")
            row = read_records(path)[0]
            self.assertIsNone(row.correct)
            self.assertEqual(row.metadata["note"], "first,\nsecond")
            for extra in ("", "0"):
                with self.subTest(extra=extra):
                    path.write_text(valid + f"b,0.8,1,text,{extra}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "line 4: unexpected extra CSV fields"):
                        read_records(path)
