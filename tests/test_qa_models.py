import unittest
from unittest import mock

from core import auto_qa_hf, qa_hf


class AnswerQuestionTests(unittest.TestCase):
    def test_empty_input_does_not_load_the_model(self):
        with mock.patch.object(qa_hf, "_get_qa") as loader:
            self.assertEqual(qa_hf.answer_question_with_score("", "Why?"), {"answer": "", "score": 0.0})
            self.assertEqual(qa_hf.answer_question_with_score("Some text.", "  "), {"answer": "", "score": 0.0})
            loader.assert_not_called()

    def test_answer_is_trimmed_and_blank_answers_score_zero(self):
        def fake(question, context):
            return {"answer": "  Paris ", "score": 0.87} if "capital" in question else {"answer": " ", "score": 0.4}

        with mock.patch.object(qa_hf, "_get_qa", return_value=fake):
            self.assertEqual(qa_hf.answer_question_with_score("ctx", "capital?"), {"answer": "Paris", "score": 0.87})
            self.assertEqual(qa_hf.answer_question_with_score("ctx", "other?"), {"answer": "", "score": 0.0})

    def test_a_missing_or_odd_score_counts_as_zero(self):
        for score in (None, "n/a", float("nan")):
            with mock.patch.object(qa_hf, "_get_qa", return_value=lambda **k: {"answer": "Paris", "score": score}):
                self.assertEqual(qa_hf.answer_question_with_score("ctx", "capital?"), {"answer": "Paris", "score": 0.0})

    def test_a_list_of_candidates_uses_the_best_one(self):
        best = [{"answer": "Paris", "score": 0.9}, {"answer": "Lyon", "score": 0.1}]
        with mock.patch.object(qa_hf, "_get_qa", return_value=lambda **k: best):
            self.assertEqual(qa_hf.answer_question_with_score("ctx", "capital?"), {"answer": "Paris", "score": 0.9})
        with mock.patch.object(qa_hf, "_get_qa", return_value=lambda **k: []):
            self.assertEqual(qa_hf.answer_question_with_score("ctx", "capital?"), {"answer": "", "score": 0.0})


class GenerateQuestionsTests(unittest.TestCase):
    def test_short_text_gets_one_question_without_loading_the_model(self):
        with mock.patch.object(auto_qa_hf, "_get_qg") as loader:
            self.assertEqual(auto_qa_hf.generate_questions("short", "fr"), ["Quel est le sujet principal ?"])
            self.assertEqual(auto_qa_hf.generate_questions("short", "ar"), ["ما موضوع النص؟"])
            loader.assert_not_called()

    def test_model_output_is_parsed_into_questions(self):
        out = [{"generated_text": "1. What is X?\n2. Why does Y matter?"}]
        with mock.patch.object(auto_qa_hf, "_get_qg", return_value=lambda *a, **k: out):
            qs = auto_qa_hf.generate_questions("A long enough text about X and Y. " * 5, "en")
        self.assertIn("What is X?", qs)
        self.assertIn("Why does Y matter?", qs)

    def test_empty_model_output_falls_back_to_generic_questions(self):
        with mock.patch.object(auto_qa_hf, "_get_qg", return_value=lambda *a, **k: [{"generated_text": ""}]):
            qs = auto_qa_hf.generate_questions("A long enough text about X and Y. " * 5, "en")
        self.assertEqual(qs, ["What is the topic?", "What are the key points?", "Why is it important?"])

    def test_long_text_is_truncated_with_the_instruction_kept(self):
        calls = []

        def fake(prompt, **kwargs):
            calls.append((prompt, kwargs))
            return [{"generated_text": "What is X?"}]

        with mock.patch.object(auto_qa_hf, "_get_qg", return_value=fake):
            auto_qa_hf.generate_questions("A very long text about X. " * 2000, "fr")
        prompt, kwargs = calls[0]
        self.assertTrue(kwargs.get("truncation"))
        self.assertTrue(prompt.startswith("Génère des questions"))


if __name__ == "__main__":
    unittest.main()
