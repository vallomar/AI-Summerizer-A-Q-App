import tempfile
import unittest
from pathlib import Path

from core.dataset import DatasetError, document_choices, load_choices, load_jsonl_dataset

ROOT = Path(__file__).resolve().parents[1]


def write(tmp, body):
    path = Path(tmp) / "corpus.jsonl"
    path.write_text(body, encoding="utf-8")
    return str(path)


class LoadingTests(unittest.TestCase):
    def test_bad_line_names_file_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '{"id": 1, "text": "ok"}\n\n{"id": 2, "text": oops}\n')
            with self.assertRaises(DatasetError) as ctx:
                load_jsonl_dataset(path)
            self.assertIn("line 3", str(ctx.exception))

    def test_a_json_list_spread_over_lines_loads_its_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '[\n  {"id": 1, "title": "Cell", "text": "ok"},\n  {"id": 2, "text": "two"}\n]\n')
            self.assertEqual([d["id"] for d in load_jsonl_dataset(path)], [1, 2])
            choices, warning = load_choices(path)
            self.assertIsNone(warning)
            self.assertEqual(list(choices), ["1 - Cell", "2 - Untitled"])

    def test_one_document_spread_over_lines_loads_as_one_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '{\n  "id": "d1",\n  "title": "Osmose",\n  "text": "L\'eau traverse la membrane."\n}\n')
            self.assertEqual(load_jsonl_dataset(path),
                             [{"id": "d1", "title": "Osmose", "text": "L'eau traverse la membrane."}])
            choices, warning = load_choices(path)
            self.assertIsNone(warning)
            self.assertEqual(list(choices), ["d1 - Osmose"])

    def test_a_list_wrapped_in_an_object_loads_its_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '{"version": "1.0", "data": [\n  {"id": 1, "title": "Cell", "text": "ok"},\n'
                              '  {"id": 2, "text": "two"}\n]}\n')
            self.assertEqual([d["id"] for d in load_jsonl_dataset(path)], [1, 2])
            choices, warning = load_choices(path)
            self.assertIsNone(warning)
            self.assertEqual(list(choices), ["1 - Cell", "2 - Untitled"])
            # a document that holds a list of its own (tags) is still one document
            path = write(tmp, '{"id": "d1", "tags": ["bio", "cell"], "text": "ok"}')
            self.assertEqual(len(load_jsonl_dataset(path)), 1)

    def test_json_lines_with_several_records_still_load_line_by_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '{"id": 1, "text": "a"}\n{"id": 2, "text": "b"}\n')
            self.assertEqual([d["id"] for d in load_jsonl_dataset(path)], [1, 2])

    def test_a_broken_json_list_still_names_the_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '[\n  {"id": 1, "text": "ok"},\n')
            with self.assertRaises(DatasetError) as ctx:
                load_jsonl_dataset(path)
            self.assertIn("line 1", str(ctx.exception))

    def test_a_line_separator_inside_a_text_does_not_split_the_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, '{"id": 1, "text": "one\u2028two"}\n')
            self.assertEqual(load_jsonl_dataset(path)[0]["text"], "one\u2028two")

    def test_byte_order_mark_is_not_a_json_error(self):
        # Notepad saves "UTF-8" with a BOM; line 1 used to fail as invalid JSON.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.jsonl"
            path.write_bytes('{"id": 1, "title": "Cell", "text": "ok"}\n'.encode("utf-8-sig"))
            self.assertEqual(load_jsonl_dataset(str(path))[0]["id"], 1)

    def test_load_choices_reports_a_non_utf8_file_and_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.jsonl"
            # Arabic saved as Windows-1256 is not valid UTF-8.
            path.write_bytes('{"id": 1, "text": "مرحبا"}\n'.encode("cp1256"))
            choices, warning = load_choices(str(path))
            self.assertEqual(choices, {})
            self.assertIn("not UTF-8", warning)
            choices, warning = load_choices(tmp)
            self.assertEqual(choices, {})
            self.assertIn("folder", warning)

    def test_load_choices_reports_problems_instead_of_crashing(self):
        choices, warning = load_choices("does/not/exist.jsonl")
        self.assertEqual(choices, {})
        self.assertIn("not found", warning)
        with tempfile.TemporaryDirectory() as tmp:
            choices, warning = load_choices(write(tmp, "{broken\n"))
            self.assertEqual(choices, {})
            self.assertIn("line 1", warning)

    def test_load_choices_says_when_no_document_can_be_picked(self):
        with tempfile.TemporaryDirectory() as tmp:
            choices, warning = load_choices(write(tmp, "\n\n"))
            self.assertEqual(choices, {})
            self.assertIn("no documents", warning)
            choices, warning = load_choices(write(tmp, '{"id": 1, "title": "A"}\n{"id": 2, "text": "  "}\n'))
            self.assertEqual(choices, {})
            self.assertIn('"text"', warning)
            choices, warning = load_choices(write(tmp, '{"id": 1, "text": "Some text"}\n'))
            self.assertEqual(list(choices.values()), ["Some text"])
            self.assertIsNone(warning)

    def test_shipped_dataset_loads(self):
        choices, warning = load_choices(str(ROOT / "datasets" / "my_dataset.jsonl"))
        self.assertIsNone(warning)
        self.assertTrue(choices)
        for label, text in choices.items():
            self.assertNotIn("Untitled", label)
            self.assertGreaterEqual(len(text.strip()), 80, label)


class ChoicesTests(unittest.TestCase):
    def test_records_without_text_are_skipped(self):
        docs = [{"id": "a", "title": "A", "text": "hello"}, {"id": "b", "title": "B"}, {"id": "c", "text": "  "}, "junk"]
        self.assertEqual(document_choices(docs), {"a - A": "hello"})

    def test_a_text_named_article_content_or_body_is_read(self):
        docs = [{"id": "cnn", "article": "news"}, {"id": "c", "content": "notes"}, {"id": "b", "body": "page"},
                {"id": "t", "text": "  ", "article": "used when text is blank"}]
        self.assertEqual(document_choices(docs), {"cnn - Untitled": "news", "c - Untitled": "notes",
                                                  "b - Untitled": "page", "t - Untitled": "used when text is blank"})
        self.assertEqual(document_choices([{"id": 1, "text": "first", "article": "second"}]), {"1 - Untitled": "first"})

    def test_missing_id_or_title_falls_back(self):
        self.assertEqual(document_choices([{"text": "hi"}]), {"1 - Untitled": "hi"})

    def test_repeated_id_and_title_keep_every_document(self):
        docs = [{"id": 7, "title": "Notes", "text": "one"}, {"id": 7, "title": "Notes", "text": "two"},
                {"id": 7, "title": "Notes", "text": "three"}]
        self.assertEqual(document_choices(docs),
                         {"7 - Notes": "one", "7 - Notes (2)": "two", "7 - Notes (3)": "three"})

    def test_a_text_that_is_not_a_string_comes_back_as_text(self):
        choices = document_choices([{"id": 1, "title": "Year", "text": 2026}, {"id": 2, "title": "Ok", "text": "fine"}])
        self.assertEqual(choices, {"1 - Year": "2026", "2 - Ok": "fine"})
        self.assertTrue(all(isinstance(v, str) for v in choices.values()))

    def test_blank_or_multi_line_id_and_title_make_a_one_line_label(self):
        docs = [{"id": "", "title": "   ", "text": "one"},
                {"id": " b ", "title": "Cell\nbiology\t notes", "text": "two"},
                {"id": 0, "title": None, "text": "three"}]
        self.assertEqual(list(document_choices(docs)), ["1 - Untitled", "b - Cell biology notes", "0 - Untitled"])

    def test_a_long_title_is_cut_on_a_word_in_the_label(self):
        title = "The movement of water through a semi-permeable membrane from a weak solution to a strong one"
        (label,) = document_choices([{"id": "d1", "title": title, "text": "x"}])
        self.assertTrue(label.startswith("d1 - The movement of water"))
        self.assertTrue(label.endswith("…"))
        self.assertLessEqual(len(label) - len("d1 - "), 60)
        self.assertFalse(label[:-1].endswith(" "))
        # a title that fits is left alone, and two long titles cut the same still get their own label
        self.assertEqual(list(document_choices([{"id": 1, "title": "Osmosis", "text": "x"}])), ["1 - Osmosis"])
        twins = document_choices([{"id": "d", "title": title + " A", "text": "a"},
                                  {"id": "d", "title": title + " B", "text": "b"}])
        self.assertEqual(list(twins.values()), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
