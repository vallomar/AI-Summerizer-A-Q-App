import json
import tempfile
import unittest
from pathlib import Path

from core.dataset import load_jsonl_dataset
from core.utils import clean_text, detect_lang


class DatasetTests(unittest.TestCase):
    def test_load_jsonl_skips_blank_lines_and_reads_utf8(self):
        rows = [{"id": 1, "text": "bonjour"}, {"id": 2, "text": "مرحبا"}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.jsonl"
            body = "\n\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
            path.write_text(body + "\n\n", encoding="utf-8")
            self.assertEqual(load_jsonl_dataset(str(path)), rows)


class UtilsTests(unittest.TestCase):
    def test_clean_text_strips_and_handles_none(self):
        self.assertEqual(clean_text("  hello \n"), "hello")
        self.assertEqual(clean_text(None), "")

    def test_detect_lang_defaults_to_english_on_empty_input(self):
        self.assertEqual(detect_lang(""), "en")
        self.assertEqual(detect_lang("   "), "en")
        self.assertEqual(detect_lang(None), "en")

    def test_detect_lang_recognises_supported_languages(self):
        self.assertEqual(
            detect_lang("L'apprentissage automatique permet aux machines d'apprendre."),
            "fr",
        )
        self.assertEqual(detect_lang("التعلم الآلي فرع من فروع الذكاء الاصطناعي."), "ar")
        self.assertEqual(
            detect_lang("Machine learning lets computers learn from data."), "en"
        )

    def test_detect_lang_is_stable_across_calls(self):
        text = "Bonjour tout le monde"
        first = detect_lang(text)
        for _ in range(20):
            self.assertEqual(detect_lang(text), first)

    def test_detect_lang_falls_back_to_english_without_letters(self):
        self.assertEqual(detect_lang("12345 !!!"), "en")

    def test_detect_lang_reads_mostly_arabic_script_as_arabic(self):
        # Short Arabic texts that langdetect tends to call Persian or Urdu.
        for text in ("ما هو", "كتاب جديد", "الذكاء الاصطناعي AI"):
            self.assertEqual(detect_lang(text), "ar", text)
        # A few Arabic words inside an English sentence do not make it Arabic.
        self.assertEqual(detect_lang("The word كتاب means book in this sentence"), "en")


if __name__ == "__main__":
    unittest.main()


class ResolveLangTests(unittest.TestCase):
    def test_a_picked_language_wins_and_auto_reads_the_text(self):
        from core.utils import resolve_lang
        arabic = "التعلم الآلي فرع من فروع الذكاء الاصطناعي."
        self.assertEqual(resolve_lang("fr", arabic), "fr")
        self.assertEqual(resolve_lang("auto", arabic), "ar")
        self.assertEqual(resolve_lang(None, "L'apprentissage automatique permet aux machines d'apprendre."), "fr")
        self.assertEqual(resolve_lang("auto", ""), "en")
        self.assertEqual(resolve_lang("de", "Machine learning lets computers learn from data."), "en")
