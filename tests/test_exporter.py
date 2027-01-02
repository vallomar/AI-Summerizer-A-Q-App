import tempfile
import unittest
from pathlib import Path

from core.exporter import make_txt, new_export_dir, pdf_bytes, pdf_supported, pdf_text, save_pdf, save_txt, wrap_lines


class ExporterTests(unittest.TestCase):
    def test_make_txt_has_header_and_sections(self):
        text = make_txt("short summary", "Q: why?\nA: because", "en")
        self.assertTrue(text.startswith("Revision Notes (Generated: "))
        self.assertIn("=== SUMMARY ===\nshort summary", text)
        self.assertIn("=== Q&A ===\nQ: why?\nA: because", text)

    def test_make_txt_french_header(self):
        text = make_txt("s", "q", "fr")
        self.assertTrue(text.startswith("Notes de révision (Généré: "))
        self.assertIn("=== RÉSUMÉ ===\ns", text)
        self.assertIn("=== QUESTIONS-RÉPONSES ===\nq", text)

    def test_make_txt_arabic_section_titles(self):
        text = make_txt("ملخص", "س1", "ar")
        self.assertIn("=== الملخص ===\nملخص", text)
        self.assertIn("=== أسئلة وأجوبة ===\nس1", text)
        self.assertNotIn("SUMMARY", text)

    def test_make_txt_unknown_language_falls_back_to_english(self):
        text = make_txt("s", "q", "xx")
        self.assertTrue(text.startswith("Revision Notes (Generated: "))
        self.assertIn("=== SUMMARY ===", text)

    def test_save_txt_writes_utf8_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "notes.txt"
            saved = save_txt("ملاحظات", str(target))
            self.assertEqual(Path(saved).read_text(encoding="utf-8"), "ملاحظات")

    def test_save_txt_creates_a_missing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "exports" / "2026" / "notes.txt"
            saved = save_txt("notes", str(target))
            self.assertEqual(Path(saved).read_text(encoding="utf-8"), "notes")

    def test_save_pdf_creates_a_missing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "exports" / "notes.pdf"
            saved = save_pdf("notes " * 50, str(target))
            if not saved:
                self.skipTest("reportlab not installed")
            self.assertTrue(Path(saved).is_file())

    def test_wrap_lines_keeps_every_word_of_long_lines(self):
        long_line = " ".join(f"word{i}" for i in range(60))
        lines = wrap_lines(long_line, width=40)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(len(l) <= 40 for l in lines))
        self.assertEqual(" ".join(lines), long_line)

    def test_wrap_lines_keeps_blank_lines(self):
        self.assertEqual(wrap_lines("a\n\nb"), ["a", "", "b"])

    def test_save_pdf_writes_a_pdf_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "notes.pdf"
            saved = save_pdf("x " * 400, str(target))
            if not saved:
                self.skipTest("reportlab not installed")
            self.assertTrue(Path(saved).read_bytes().startswith(b"%PDF"))

    def test_arabic_text_gets_no_pdf_instead_of_empty_boxes(self):
        self.assertFalse(pdf_supported(make_txt("ملخص", "س: لماذا؟", "ar")))
        self.assertTrue(pdf_supported(make_txt("résumé", "Q: pourquoi ?", "fr")))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "notes.pdf"
            self.assertEqual(save_pdf("مرحبا بالعالم", str(target)), "")
            self.assertFalse(target.exists())

    def test_pdf_draws_latin_letters_outside_helvetica_as_their_base_letter(self):
        self.assertEqual(pdf_text("Kraków, Łódź"), "Kraków, Lódz")
        self.assertEqual(pdf_text("București, Ağrı, Győr"), "Bucuresti, Agri, Gyor")
        self.assertEqual(pdf_text("ﬁn"), "fin")
        # Western European letters Helvetica has, and signs reportlab draws from Symbol, stay.
        self.assertEqual(pdf_text("Éléonore œuvre ß → ≈ ½"), "Éléonore œuvre ß → ≈ ½")
        self.assertEqual(pdf_text("水"), "水", "no base letter: left as it is")

    def test_pdf_bytes_leaves_no_folder_behind(self):
        before = set(Path(tempfile.gettempdir()).glob("revision-notes-*"))
        data = pdf_bytes("Notes de révision\n\nQ1: Pourquoi ?")
        if data is None:
            self.skipTest("reportlab not installed")
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertEqual(set(Path(tempfile.gettempdir()).glob("revision-notes-*")), before)
        self.assertIsNone(pdf_bytes("مرحبا بالعالم"), "no PDF for Arabic text")

    def test_each_export_gets_a_new_empty_folder(self):
        a, b = new_export_dir(), new_export_dir()
        try:
            self.assertNotEqual(a, b)
            self.assertEqual(list(Path(a).iterdir()), [])
            first = save_txt("notes for A", str(Path(a) / "revision_notes.txt"))
            second = save_txt("notes for B", str(Path(b) / "revision_notes.txt"))
            # same file name, two runs: neither overwrites the other
            self.assertEqual(Path(first).read_text(encoding="utf-8"), "notes for A")
            self.assertEqual(Path(second).read_text(encoding="utf-8"), "notes for B")
        finally:
            import shutil
            shutil.rmtree(a, ignore_errors=True)
            shutil.rmtree(b, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
