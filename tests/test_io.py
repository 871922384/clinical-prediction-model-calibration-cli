import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from clinical_predcal_cli.io import DataError, load_table, write_text


def _write(directory: str, name: str, content: str) -> str:
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    return path


class CsvInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_basic_csv(self):
        path = _write(self.dir, "a.csv", "p,y\n0.2,0\n0.8,1\n")
        table = load_table(path)
        self.assertEqual(table.names, ["p", "y"])
        self.assertEqual(table.n_rows, 2)
        self.assertEqual(table.numeric("p"), [0.2, 0.8])
        self.assertEqual(table.binary("y"), [0.0, 1.0])

    def test_case_insensitive_resolve(self):
        path = _write(self.dir, "a.csv", "Pred,Outcome\n0.2,0\n")
        table = load_table(path)
        self.assertEqual(table.resolve("pred"), "Pred")
        self.assertEqual(table.resolve(" OUTCOME "), "Outcome")

    def test_missing_column(self):
        path = _write(self.dir, "a.csv", "p,y\n0.2,0\n")
        table = load_table(path)
        with self.assertRaises(DataError):
            table.resolve("absent")

    def test_non_numeric_value(self):
        path = _write(self.dir, "a.csv", "p,y\nabc,0\n")
        table = load_table(path)
        with self.assertRaises(DataError):
            table.numeric("p")

    def test_missing_value(self):
        path = _write(self.dir, "a.csv", "p,y\n,0\n0.4,1\n")
        table = load_table(path)
        with self.assertRaises(DataError):
            table.numeric("p")

    def test_binary_rejects_two(self):
        path = _write(self.dir, "a.csv", "p,y\n0.2,2\n")
        table = load_table(path)
        with self.assertRaises(DataError):
            table.binary("y")

    def test_ragged_row(self):
        path = _write(self.dir, "a.csv", "p,y\n0.2,0,extra\n")
        with self.assertRaises(DataError):
            load_table(path)

    def test_duplicate_header(self):
        path = _write(self.dir, "a.csv", "p,p\n0.2,0.3\n")
        with self.assertRaises(DataError):
            load_table(path)

    def test_empty_file(self):
        path = _write(self.dir, "a.csv", "")
        with self.assertRaises(DataError):
            load_table(path)

    def test_header_only(self):
        path = _write(self.dir, "a.csv", "p,y\n")
        with self.assertRaises(DataError):
            load_table(path)

    def test_blank_lines_skipped(self):
        path = _write(self.dir, "a.csv", "p,y\n0.2,0\n\n0.8,1\n")
        self.assertEqual(load_table(path).n_rows, 2)

    def test_bom_handled(self):
        path = _write(self.dir, "a.csv", "\ufeffp,y\n0.2,0\n")
        self.assertEqual(load_table(path).names, ["p", "y"])

    def test_missing_file(self):
        with self.assertRaises(DataError):
            load_table(os.path.join(self.dir, "nope.csv"))


class JsonInputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_column_arrays(self):
        path = _write(self.dir, "a.json", json.dumps({"p": [0.2, 0.7], "y": [0, 1]}))
        table = load_table(path)
        self.assertEqual(table.numeric("p"), [0.2, 0.7])

    def test_list_of_records(self):
        path = _write(
            self.dir, "a.json", json.dumps([{"p": 0.2, "y": 0}, {"p": 0.7, "y": 1}])
        )
        table = load_table(path)
        self.assertEqual(table.n_rows, 2)
        self.assertEqual(table.binary("y"), [0.0, 1.0])

    def test_data_key(self):
        path = _write(
            self.dir,
            "a.json",
            json.dumps({"data": [{"p": 0.3, "y": 1}, {"p": 0.6, "y": 0}]}),
        )
        self.assertEqual(load_table(path).n_rows, 2)

    def test_boolean_outcome(self):
        path = _write(self.dir, "a.json", json.dumps([{"p": 0.3, "y": True}]))
        self.assertEqual(load_table(path).binary("y"), [1.0])

    def test_unequal_column_lengths(self):
        path = _write(self.dir, "a.json", json.dumps({"p": [0.2, 0.3], "y": [0]}))
        with self.assertRaises(DataError):
            load_table(path)

    def test_empty_records(self):
        path = _write(self.dir, "a.json", json.dumps([]))
        with self.assertRaises(DataError):
            load_table(path)

    def test_invalid_json(self):
        path = _write(self.dir, "a.json", "{not json")
        with self.assertRaises(DataError):
            load_table(path)

    def test_non_object_records(self):
        path = _write(self.dir, "a.json", json.dumps([1, 2, 3]))
        with self.assertRaises(DataError):
            load_table(path)

    def test_object_without_records(self):
        path = _write(self.dir, "a.json", json.dumps({"meta": 1}))
        with self.assertRaises(DataError):
            load_table(path)

    def test_null_value_reported(self):
        path = _write(self.dir, "a.json", json.dumps([{"p": None, "y": 1}]))
        with self.assertRaises(DataError):
            load_table(path).numeric("p")


class OutputTests(unittest.TestCase):
    def test_write_text_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.txt"
            write_text(str(path), "hello")
            self.assertEqual(path.read_text(encoding="utf-8"), "hello")

    def test_write_text_adds_newline_to_stdout(self):
        buffer = io.StringIO()
        import contextlib

        with contextlib.redirect_stdout(buffer):
            write_text(None, "hello")
        self.assertEqual(buffer.getvalue(), "hello\n")

    def test_write_text_bad_directory(self):
        with self.assertRaises(DataError):
            write_text("/nonexistent-dir-xyz/file.txt", "x")


if __name__ == "__main__":
    unittest.main()
