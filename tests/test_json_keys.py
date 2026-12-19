import tempfile
import unittest
from pathlib import Path

from calibroute.io import read_records


class JSONKeyTests(unittest.TestCase):
    def test_duplicate_keys_include_physical_line_number(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix, row, key in [
                ("jsonl", '{"confidence":0.1,"confidence":0.9}', "confidence"),
                ("ndjson", '{"confidence":0.1,"data":{"x":0,"x":1}}', "x"),
            ]:
                with self.subTest(suffix=suffix):
                    path = Path(directory) / f"records.{suffix}"
                    path.write_text('\n{"confidence":0.5}\n' + row, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"line 3: duplicate JSON key '{key}'"):
                        read_records(path)

    def test_keys_are_local_to_each_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text('{"confidence":0.1,"data":{"confidence":0.9}}', encoding="utf-8")
            self.assertEqual(read_records(path)[0].metadata["data"], {"confidence": 0.9})
