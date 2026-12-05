import tempfile
import unittest
from pathlib import Path

from core.exporter import make_txt, save_txt


class ExporterTests(unittest.TestCase):
    def test_make_txt_has_header_and_sections(self):
        text = make_txt("short summary", "Q: why?\nA: because", "en")
        self.assertTrue(text.startswith("Revision Notes (Generated: "))
        self.assertIn("=== SUMMARY ===\nshort summary", text)
        self.assertIn("=== Q&A ===\nQ: why?\nA: because", text)

    def test_make_txt_french_header(self):
        text = make_txt("s", "q", "fr")
        self.assertTrue(text.startswith("Notes de révision (Généré: "))

    def test_make_txt_unknown_language_falls_back_to_english(self):
        text = make_txt("s", "q", "xx")
        self.assertTrue(text.startswith("Revision Notes (Generated: "))

    def test_save_txt_writes_utf8_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "notes.txt"
            saved = save_txt("ملاحظات", str(target))
            self.assertEqual(Path(saved).read_text(encoding="utf-8"), "ملاحظات")


if __name__ == "__main__":
    unittest.main()
