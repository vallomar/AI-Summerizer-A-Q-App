import unittest

from core.revision import (
    format_qa, generic_questions, no_answers_message, parse_questions, question_key, select_qa, too_short_message,
)


def fake(answers):
    """answer() stub: answers[q] = (answer, score); records what was asked."""
    asked = []

    def answer(q):
        asked.append(q)
        a, s = answers.get(q, ("", 0.0))
        return {"answer": a, "score": s}

    return answer, asked


class SelectQaTests(unittest.TestCase):
    def test_keeps_the_best_k_above_the_threshold(self):
        answer, _ = fake({"a?": ("one", 0.5), "b?": ("two", 0.9), "c?": ("three", 0.05), "d?": ("four", 0.3)})
        top = select_qa([(["a?", "b?", "c?", "d?"], 0.10)], answer, k=2)
        self.assertEqual(top, [(0.9, "b?", "two"), (0.5, "a?", "one")])

    def test_same_question_is_asked_once(self):
        answer, asked = fake({"What is ML?": ("a field of AI", 0.8)})
        top = select_qa([(["What is ML?", "what is  ML", "WHAT IS ML?"], 0.1)], answer, k=3)
        self.assertEqual(len(top), 1)
        self.assertEqual(asked, ["What is ML?"])

    def test_later_round_not_asked_when_enough_found(self):
        answer, asked = fake({"a?": ("xx", 0.9), "b?": ("yy", 0.9), "c?": ("zz", 0.9)})
        select_qa([(["a?", "b?", "c?"], 0.1), (["late?"], 0.0)], answer, k=3)
        self.assertNotIn("late?", asked)

    def test_a_round_given_as_a_function_is_only_built_when_needed(self):
        built = []

        def later():
            built.append(1)
            return ["late?"]

        answer, _ = fake({"a?": ("xx", 0.9), "b?": ("yy", 0.9), "c?": ("zz", 0.9)})
        select_qa([(["a?", "b?", "c?"], 0.1), (later, 0.0)], answer, k=3)
        self.assertEqual(built, [])
        answer, _ = fake({"late?": ("ok", 0.5)})
        top = select_qa([([], 0.1), (later, 0.0)], answer, k=3)
        self.assertEqual(built, [1])
        self.assertEqual(top, [(0.5, "late?", "ok")])

    def test_later_round_fills_up_with_its_own_threshold(self):
        answer, _ = fake({"a?": ("xx", 0.9), "g?": ("yy", 0.03)})
        top = select_qa([(["a?"], 0.10), (["g?"], 0.02)], answer, k=3)
        self.assertEqual([q for _, q, _ in top], ["a?", "g?"])

    def test_a_question_repeated_across_rounds_is_not_asked_again(self):
        answer, asked = fake({"a?": ("x", 0.05)})
        select_qa([(["a?"], 0.10), (["a?"], 0.02)], answer, k=3)
        self.assertEqual(asked, ["a?"])

    def test_two_questions_with_the_same_answer_count_once(self):
        answer, _ = fake({"a?": ("Paris", 0.9), "b?": ("paris", 0.8), "c?": ("Lyon", 0.4)})
        top = select_qa([(["a?", "b?", "c?"], 0.1)], answer, k=3)
        self.assertEqual([a for _, _, a in top], ["Paris", "Lyon"])

    def test_too_short_answers_are_dropped(self):
        answer, _ = fake({"a?": ("x", 0.9)})
        self.assertEqual(select_qa([(["a?"], 0.1)], answer), [])


class NoAnswersWantedTests(unittest.TestCase):
    def test_k_below_one_asks_the_model_nothing(self):
        for k in (0, -2):
            answer, asked = fake({"a?": ("one", 0.9)})
            generated = []
            self.assertEqual(select_qa([(["a?"], 0.1), (lambda g=generated: g.append(1) or ["b?"], 0.0)], answer, k=k), [])
            self.assertEqual(asked, [])
            self.assertEqual(generated, [], "the costly generator is not run either")


class BadScoreTests(unittest.TestCase):
    def test_missing_or_nan_score_is_not_a_good_answer(self):
        def answer(q):
            return {"a?": {"answer": "one", "score": None}, "b?": {"answer": "two", "score": float("nan")},
                    "c?": {"answer": "three", "score": "0.7"}, "d?": {"answer": "four"}}[q]
        top = select_qa([(["a?", "b?", "c?", "d?"], 0.1)], answer, k=3)
        self.assertEqual(top, [(0.7, "c?", "three")])
        # a round with no minimum still keeps them, at score 0
        self.assertEqual(len(select_qa([(["a?", "b?"], 0.0)], answer, k=3)), 2)


class SameAnswerTests(unittest.TestCase):
    def test_answers_differing_only_in_punctuation_or_spacing_count_once(self):
        answer, _ = fake({
            "Capital?": ("Paris.", 0.9), "Main city?": ("paris", 0.8), "Where?": (" Paris ! ", 0.7),
            "ما العاصمة؟": ("نواكشوط", 0.6), "أين؟": ("نواكشوط.", 0.5), "Who?": ("Omar", 0.4),
        })
        top = select_qa([(["Capital?", "Main city?", "Where?", "ما العاصمة؟", "أين؟", "Who?"], 0.1)], answer, k=5)
        self.assertEqual([a for _, _, a in top], ["Paris.", "نواكشوط", "Omar"])


class HelperTests(unittest.TestCase):
    def test_straight_and_curly_apostrophes_make_the_same_question_and_answer(self):
        self.assertEqual(question_key("Qu'est-ce que l'osmose ?"), question_key("Qu’est-ce que l’osmose ?"))
        answer, asked = fake({"Qu'est-ce que l'osmose ?": ("l'eau", 0.9), "Qu’est-ce que l’osmose ?": ("l’eau", 0.9),
                              "D’où vient l’eau ?": ("l’eau", 0.8)})
        out = select_qa([(["Qu'est-ce que l'osmose ?", "Qu’est-ce que l’osmose ?", "D’où vient l’eau ?"], 0.1)],
                        answer=answer, k=3)
        self.assertEqual(asked, ["Qu'est-ce que l'osmose ?", "D’où vient l’eau ?"])
        self.assertEqual(len(out), 1)

    def test_question_key_ignores_case_spaces_and_question_mark(self):
        self.assertEqual(question_key("  What  is it ? "), question_key("what is it"))
        self.assertEqual(question_key("ما موضوع النص؟"), question_key("ما موضوع النص"))

    def test_generic_questions_per_language_with_english_fallback(self):
        self.assertTrue(generic_questions("ar")[0].endswith("؟"))
        self.assertEqual(generic_questions("de"), generic_questions("en"))
        self.assertEqual(len(generic_questions("fr")), 5)

    def test_format_qa(self):
        self.assertEqual(format_qa([(0.5, "Why?", "Because")]), "Q1: Why?\nA1: Because\n(Confidence: 0.50)\n\n")
        self.assertEqual(format_qa([]), "")

    def test_format_qa_labels_follow_the_language(self):
        self.assertEqual(format_qa([(0.5, "Pourquoi ?", "Parce que")], "fr"), "Q1: Pourquoi ?\nR1: Parce que\n(Confiance: 0.50)\n\n")
        self.assertEqual(format_qa([(0.5, "لماذا؟", "لأن")], "ar"), "س1: لماذا؟\nج1: لأن\n(الثقة: 0.50)\n\n")
        self.assertTrue(format_qa([(0.5, "Why?", "Because")], "de").startswith("Q1: Why?\nA1:"))


    def test_format_qa_keeps_each_answer_on_one_line(self):
        out = format_qa([(0.5, "What  is\nosmosis?", "water moving\n  through a\r\nmembrane")])
        self.assertEqual(out, "Q1: What is osmosis?\nA1: water moving through a membrane\n(Confidence: 0.50)\n\n")


class TooShortTests(unittest.TestCase):
    def test_message_in_the_users_language_below_the_limit(self):
        self.assertEqual(too_short_message("abc", "fr", 80), "Texte trop court. Ajoutez plus de texte.")
        self.assertIn("قصير", too_short_message("نص", "ar", 80))
        self.assertTrue(too_short_message(None, "en", 1).startswith("Text too short"))
        self.assertTrue(too_short_message("hi", "de", 80).startswith("Text too short"))

    def test_none_at_or_above_the_limit_counting_stripped_text(self):
        self.assertIsNone(too_short_message("x" * 80, "en", 80))
        self.assertIsNotNone(too_short_message("   " + "x" * 79 + "   ", "en", 80))

    def test_runs_of_whitespace_count_once_as_the_summarizer_counts_them(self):
        from core.summarizer_hf import prepare_input
        padded = "word " * 10 + "\n\n\n\n" + " " * 40 + "end"
        self.assertLess(len(prepare_input(padded)), 80)
        self.assertGreaterEqual(len(padded.strip()), 80)
        self.assertIsNotNone(too_short_message(padded, "en", 80))
        self.assertIsNone(too_short_message("word  " * 20, "en", 80))


class NoAnswersTests(unittest.TestCase):
    def test_message_in_the_users_language(self):
        self.assertTrue(no_answers_message("en").startswith("Could not extract"))
        self.assertTrue(no_answers_message("fr").startswith("Aucune réponse"))
        self.assertIn("إجابات", no_answers_message("ar"))
        self.assertEqual(no_answers_message("de"), no_answers_message("en"))


class ParseQuestionsTests(unittest.TestCase):
    def test_heading_before_the_list_is_not_a_question(self):
        out = parse_questions("Here are some questions:\n1. What is the main idea\nQuestions :\n", "en")
        self.assertEqual(out, ["What is the main idea?"])
        self.assertEqual(parse_questions("أسئلة حول النص:\n١. ما الفكرة الرئيسية", "ar"), ["ما الفكرة الرئيسية؟"])

    def test_strips_list_markers(self):
        raw = "1. What is ML?\n2) Why use data\nQ3: How does training work?\n- What is a model?\n• Who invented it?"
        self.assertEqual(parse_questions(raw), [
            "What is ML?", "Why use data?", "How does training work?", "What is a model?", "Who invented it?",
        ])

    def test_arabic_numbers_and_question_mark(self):
        self.assertEqual(parse_questions("١. ما هو التعلم الآلي\n٢) لماذا نستخدم البيانات؟", lang="ar"),
                         ["ما هو التعلم الآلي؟", "لماذا نستخدم البيانات؟"])

    def test_arabic_question_with_a_latin_question_mark_gets_the_arabic_one(self):
        self.assertEqual(parse_questions("ما هو التعلم الآلي?\n2. لماذا نستخدم البيانات ?", lang="ar"),
                         ["ما هو التعلم الآلي؟", "لماذا نستخدم البيانات؟"])
        # the same question with either mark counts once
        self.assertEqual(parse_questions("ما الفكرة الرئيسية?\nما الفكرة الرئيسية؟", lang="ar"), ["ما الفكرة الرئيسية؟"])
        # other languages keep the "?" they were given
        self.assertEqual(parse_questions("Pourquoi ?", lang="fr", n=1), ["Pourquoi ?"])

    def test_spelled_out_question_numbers_and_persian_digits(self):
        raw = "Question 1: What is AI?\nquestion 2 - Why does it matter?\nQuestion 3 : Qui l'a inventé ?"
        self.assertEqual(parse_questions(raw), ["What is AI?", "Why does it matter?", "Qui l'a inventé ?"])
        self.assertEqual(parse_questions("سؤال 1: ما الفكرة الرئيسية\nالسؤال ٢: لماذا هذا مهم\n۳. كيف يعمل", "ar"),
                         ["ما الفكرة الرئيسية؟", "لماذا هذا مهم؟", "كيف يعمل؟"])
        # a question that starts with the word "question" but no number is left alone
        self.assertEqual(parse_questions("Question marks are used how?"), ["Question marks are used how?"])

    def test_drops_short_lines_and_repeats_and_caps(self):
        raw = "ok\nWhat is ML?\n2. what is ml\nWhy data?\nHow so now?"
        self.assertEqual(parse_questions(raw, n=2), ["What is ML?", "Why data?"])

    def test_strips_bracketed_numbers_and_letter_markers(self):
        raw = "(1) What is AI?\n( 2 ) Why does it matter?\na) Who made it?\nB) When was it made?"
        self.assertEqual(parse_questions(raw), [
            "What is AI?", "Why does it matter?", "Who made it?", "When was it made?",
        ])
        # A question that merely starts with a word is left alone.
        self.assertEqual(parse_questions("Are machines able to learn?"), ["Are machines able to learn?"])

    def test_strips_roman_numeral_markers(self):
        raw = "I. What is AI?\nII) Why does it matter?\niv. Who made it?\nIX. When was it made?"
        self.assertEqual(parse_questions(raw), [
            "What is AI?", "Why does it matter?", "Who made it?", "When was it made?",
        ])
        # Without a space after the mark it is a word, not a number.
        self.assertEqual(parse_questions("I.e. what does it mean?"), ["I.e. what does it mean?"])
        self.assertEqual(parse_questions("Is it true?"), ["Is it true?"])

    def test_markdown_headings_and_quote_marks(self):
        raw = "## Questions\n> What is AI?\n#1 Why does it matter?\n### 2. Who made it?\n# Revision"
        self.assertEqual(parse_questions(raw), ["What is AI?", "Why does it matter?", "Who made it?"])
        self.assertEqual(parse_questions("## أسئلة المراجعة\n> ما هو الذكاء الاصطناعي", lang="ar"),
                         ["ما هو الذكاء الاصطناعي؟"])
        # A "#" inside the question stays.
        self.assertEqual(parse_questions("What does C# mean?"), ["What does C# mean?"])

    def test_n_below_one_returns_no_questions(self):
        raw = "What is AI?\nWhy does it matter?"
        self.assertEqual(parse_questions(raw, n=0), [])
        self.assertEqual(parse_questions(raw, n=-3), [])
        self.assertEqual(parse_questions(raw, n=1), ["What is AI?"])

    def test_numbers_inside_a_question_are_kept(self):
        self.assertEqual(parse_questions("What happened in 1990?"), ["What happened in 1990?"])
        self.assertEqual(parse_questions(""), [])



class SeveralQuestionsOnOneLineTests(unittest.TestCase):
    def test_a_line_with_several_questions_is_split(self):
        out = parse_questions("1. What is X? 2. Why does Y matter? How does Z work?")
        self.assertEqual(out, ["What is X?", "Why does Y matter?", "How does Z work?"])

    def test_arabic_questions_on_one_line_are_split(self):
        out = parse_questions("ما هو الماء؟ لماذا نحتاجه؟", lang="ar")
        self.assertEqual(out, ["ما هو الماء؟", "لماذا نحتاجه؟"])

    def test_a_question_mark_inside_a_word_does_not_split(self):
        self.assertEqual(parse_questions("What does ?x mean in SPARQL"), ["What does ?x mean in SPARQL?"])

    def test_questions_run_together_without_a_space_are_split(self):
        self.assertEqual(parse_questions("Quelle est la cause ?Quel est l'effet ?", lang="fr"),
                         ["Quelle est la cause ?", "Quel est l'effet ?"])
        self.assertEqual(parse_questions("What is X?Why does it matter?"), ["What is X?", "Why does it matter?"])
        self.assertEqual(parse_questions("ما السبب؟ما النتيجة؟", lang="ar"), ["ما السبب؟", "ما النتيجة؟"])

    def test_french_spacing_before_the_question_mark_still_splits(self):
        out = parse_questions("Quel est le sujet ? Pourquoi est-ce important ?", lang="fr")
        self.assertEqual(out, ["Quel est le sujet ?", "Pourquoi est-ce important ?"])


class EndingMarkTests(unittest.TestCase):
    def test_a_full_stop_or_exclamation_mark_at_the_end_becomes_the_question_mark(self):
        self.assertEqual(parse_questions("What is osmosis.\nWhy does it matter!"),
                         ["What is osmosis?", "Why does it matter?"])
        self.assertEqual(parse_questions("What is osmosis..."), ["What is osmosis?"])
        self.assertEqual(parse_questions("ما هو التناضح.\nلماذا يحدث،", lang="ar"), ["ما هو التناضح؟", "لماذا يحدث؟"])

    def test_several_marks_at_the_end_are_one_question_mark(self):
        self.assertEqual(parse_questions("What is osmosis??\nWhy does it matter?!\nWhat is osmosis?"),
                         ["What is osmosis?", "Why does it matter?"])
        self.assertEqual(parse_questions("Pourquoi l'eau bout-elle ??", lang="fr"), ["Pourquoi l'eau bout-elle ?"])
        self.assertEqual(parse_questions("لماذا يحدث التناضح؟؟\nما هو التناضح?؟", lang="ar"),
                         ["لماذا يحدث التناضح؟", "ما هو التناضح؟"])

    def test_a_full_stop_inside_the_question_stays(self):
        self.assertEqual(parse_questions("What did Dr. Smith find in 2.5 hours."), ["What did Dr. Smith find in 2.5 hours?"])


if __name__ == "__main__":
    unittest.main()


class ArabicMarksTests(unittest.TestCase):
    def test_vowel_marks_and_tatweel_do_not_make_a_new_answer(self):
        answer, _ = fake({"من؟": ("مُحَمَّد", 0.9), "من هو؟": ("محمد.", 0.8), "أين؟": ("نـواكشوط", 0.7)})
        found = select_qa([(["من؟", "من هو؟", "أين؟"], 0.1)], answer, k=3)
        self.assertEqual([a for _, _, a in found], ["مُحَمَّد", "نـواكشوط"])

    def test_vowel_marks_do_not_make_a_new_question(self):
        self.assertEqual(question_key("ما عَاصِمَةُ موريتانيا؟"), question_key("ما عاصمة موريتانيا ؟"))
        self.assertEqual(parse_questions("ما عَاصِمَةُ موريتانيا؟\nما عاصمة موريتانيا؟", lang="ar"),
                         ["ما عَاصِمَةُ موريتانيا؟"])


class QuotedQuestionsTests(unittest.TestCase):
    def test_quotes_around_a_question_are_dropped(self):
        out = parse_questions('1. "What is photosynthesis?"\n- “Why do plants need light?”', lang="en")
        self.assertEqual(out, ["What is photosynthesis?", "Why do plants need light?"])
        self.assertEqual(parse_questions("« Pourquoi la lumière compte-t-elle ? »", lang="fr"),
                         ["Pourquoi la lumière compte-t-elle ?"])
        self.assertEqual(parse_questions("«ما هو التمثيل الضوئي؟»", lang="ar"), ["ما هو التمثيل الضوئي؟"])

    def test_a_quote_inside_the_question_stays(self):
        self.assertEqual(parse_questions('What does "osmosis" mean?'), ['What does "osmosis" mean?'])
        self.assertEqual(parse_questions('What is "osmosis"'), ['What is "osmosis"?'])
        self.assertEqual(parse_questions("Qu'est-ce que l’osmose ?", lang="fr"), ["Qu'est-ce que l’osmose ?"])

    def test_several_quoted_questions_on_one_line(self):
        self.assertEqual(parse_questions('"What is X?" "Why is Y?"'), ["What is X?", "Why is Y?"])
        self.assertEqual(parse_questions("« Qui est-ce ? » « Où est-ce ? »", lang="fr"),
                         ["Qui est-ce ?", "Où est-ce ?"])


class PunctuationOnlyAnswerTests(unittest.TestCase):
    def test_an_answer_with_no_letter_or_digit_is_skipped(self):
        answer, _ = fake({"A?": ("..", 0.9), "B?": ("؟؟", 0.9), "C?": ("ـــ", 0.9),
                          "D?": ("--", 0.9), "E?": ("42", 0.5), "F?": ("Paris", 0.4)})
        top = select_qa([(["A?", "B?", "C?", "D?", "E?", "F?"], 0.1)], answer=answer, k=5)
        self.assertEqual([a for _, _, a in top], ["42", "Paris"])


class EchoedInstructionTests(unittest.TestCase):
    def test_the_instruction_written_back_is_not_a_question(self):
        out = parse_questions(
            "Generate short revision questions based only on this text. One question per line.\n"
            "1. What is osmosis?\nOne question per line\n2. Why does water move?")
        self.assertEqual(out, ["What is osmosis?", "Why does water move?"])

    def test_french_and_arabic_instructions_are_dropped_too(self):
        fr = parse_questions("Génère des questions de révision courtes basées uniquement sur ce texte.\n"
                             "Qu'est-ce que l'osmose ?", lang="fr")
        self.assertEqual(fr, ["Qu'est-ce que l'osmose ?"])
        ar = parse_questions("اكتب سؤالًا في كل سطر.\nما هي الخلية؟", lang="ar")
        self.assertEqual(ar, ["ما هي الخلية؟"])

    def test_a_real_question_that_shares_words_with_the_instruction_stays(self):
        out = parse_questions("What does this text say about revision questions?")
        self.assertEqual(out, ["What does this text say about revision questions?"])


class AnswerLinesTests(unittest.TestCase):
    def test_answer_lines_written_by_the_generator_are_not_questions(self):
        out = parse_questions("Q1: What is X?\nA1: X is Y\nAnswer: because\n2. Why does Y matter?")
        self.assertEqual(out, ["What is X?", "Why does Y matter?"])
        fr = parse_questions("1. Qu'est-ce que X ?\nR1 : X est Y\nRéponse : parce que", lang="fr")
        self.assertEqual(fr, ["Qu'est-ce que X ?"])
        ar = parse_questions("1. ما هي الخلية؟\nج1: وحدة الحياة\nالجواب: نعم", lang="ar")
        self.assertEqual(ar, ["ما هي الخلية؟"])

    def test_a_question_that_starts_with_an_a_word_stays(self):
        out = parse_questions("Are cells alive?\nAnswering machines: how do they work?")
        self.assertEqual(out, ["Are cells alive?", "Answering machines: how do they work?"])

    def test_an_unnumbered_question_label_is_dropped(self):
        out = parse_questions("Q: What is osmosis?\nQuestion: Why does water move?")
        self.assertEqual(out, ["What is osmosis?", "Why does water move?"])
        self.assertEqual(parse_questions("Question : Pourquoi l'eau bouge ?", lang="fr"), ["Pourquoi l'eau bouge ?"])
        self.assertEqual(parse_questions("س: ما هي الخلية؟\nالسؤال: لماذا تنقسم الخلية؟", lang="ar"),
                         ["ما هي الخلية؟", "لماذا تنقسم الخلية؟"])
        # a question about the letter Q keeps its words
        self.assertEqual(parse_questions("Quel est le rôle de Q ?", lang="fr"), ["Quel est le rôle de Q ?"])

    def test_markdown_bold_or_italic_around_a_question_is_dropped(self):
        self.assertEqual(parse_questions("**What is osmosis?**"), ["What is osmosis?"])
        self.assertEqual(parse_questions("1. **Why does it matter?**"), ["Why does it matter?"])
        self.assertEqual(parse_questions("- *What is a membrane?*"), ["What is a membrane?"])
        self.assertEqual(parse_questions("__Pourquoi est-ce important ?__", "fr"), ["Pourquoi est-ce important ?"])
        self.assertEqual(parse_questions("**ما هي الخلية؟**", "ar"), ["ما هي الخلية؟"])

    def test_underscores_inside_a_question_stay(self):
        self.assertEqual(parse_questions("What does __init__ do?"), ["What does __init__ do?"])


class FrenchQuestionMarkTests(unittest.TestCase):
    def test_a_french_question_gets_a_space_before_its_question_mark(self):
        out = parse_questions("Quelle est la cause?\nPourquoi l'eau bout\nQuel est l'effet ?", lang="fr")
        self.assertEqual(out, ["Quelle est la cause ?", "Pourquoi l'eau bout ?", "Quel est l'effet ?"])
        self.assertEqual(parse_questions("Qu'est-ce que X\u00a0?", lang="fr"), ["Qu'est-ce que X ?"])
        self.assertEqual(parse_questions("Quelle est la cause? Quelle est la cause ?", lang="fr"),
                         ["Quelle est la cause ?"], "with or without the space it is one question")

    def test_english_questions_keep_no_space(self):
        self.assertEqual(parse_questions("What is X?\nWhy does it matter", lang="en"),
                         ["What is X?", "Why does it matter?"])
