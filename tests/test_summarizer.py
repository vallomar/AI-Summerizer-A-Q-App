import sys
import types
import unittest
from unittest import mock

from core import summarizer_hf


class PrepareInputTests(unittest.TestCase):
    def test_collapses_whitespace_and_adds_no_prefix(self):
        self.assertEqual(summarizer_hf.prepare_input("  Hello\n\n world\t again  "), "Hello world again")
        self.assertFalse(summarizer_hf.prepare_input("Some text").startswith("summarize:"))
        self.assertEqual(summarizer_hf.prepare_input(None), "")


class SummarizeTextTests(unittest.TestCase):
    def test_short_text_message_per_language_without_loading_the_model(self):
        with mock.patch.object(summarizer_hf, "_get_summarizer") as loader:
            self.assertEqual(summarizer_hf.summarize_text("short", "fr"), "Texte trop court pour résumer.")
            self.assertEqual(summarizer_hf.summarize_text("short", "ar"), "النص قصير جدًا للتلخيص.")
            self.assertEqual(summarizer_hf.summarize_text("short", "de"), "Text too short to summarize.")
            loader.assert_not_called()

    def test_long_text_goes_to_the_model_cleaned_and_truncated(self):
        calls = []

        def fake(text, **kwargs):
            calls.append((text, kwargs))
            return [{"generated_text": "  A summary. "}]

        long_text = "word \n" * 40
        with mock.patch.object(summarizer_hf, "_get_summarizer", return_value=fake):
            self.assertEqual(summarizer_hf.summarize_text(long_text), "A summary.")
        text, kwargs = calls[0]
        self.assertEqual(text, ("word " * 40).strip())
        self.assertTrue(kwargs["truncation"])

    def test_model_is_loaded_once_on_first_use(self):
        made = []
        fake_transformers = types.SimpleNamespace(
            pipeline=lambda task, model: made.append(model) or (lambda *a, **k: [{"generated_text": "x"}])
        )
        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}), \
                mock.patch.object(summarizer_hf, "_summarizer", None):
            summarizer_hf._get_summarizer()
            summarizer_hf._get_summarizer()
        self.assertEqual(made, [summarizer_hf.MODEL])


if __name__ == "__main__":
    unittest.main()
