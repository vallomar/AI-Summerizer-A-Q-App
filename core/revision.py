"""Pick the best revision questions and answers, shared by both apps.

Nothing here loads a model: the caller passes `answer`, a function
(question) -> {"answer": str, "score": float}, so this logic can be tested
without the multi-GB transformers stack.
"""
from __future__ import annotations

import math
import re
from typing import Callable, Iterable

Answer = Callable[[str], dict]

GENERIC_QUESTIONS = {
    "en": [
        "What is the text about?",
        "What are the key points?",
        "Why is it important?",
        "How does it work?",
        "What is the outcome or conclusion?",
    ],
    "fr": [
        "De quoi parle le texte ?",
        "Quels sont les points importants ?",
        "Pourquoi cela est-il important ?",
        "Comment cela fonctionne ?",
        "Quel est le résultat ou la conclusion ?",
    ],
    "ar": [
        "ما موضوع النص؟",
        "ما أهم النقاط؟",
        "لماذا هذا مهم؟",
        "كيف يحدث ذلك؟",
        "ما النتيجة أو الخلاصة؟",
    ],
}


def generic_questions(lang: str) -> list[str]:
    return list(GENERIC_QUESTIONS.get(lang, GENERIC_QUESTIONS["en"]))


TOO_SHORT = {
    "en": "Text too short. Please add more text.",
    "fr": "Texte trop court. Ajoutez plus de texte.",
    "ar": "النص قصير جدًا، أضف نصًا أطول.",
}


def too_short_message(text: str | None, lang: str, min_chars: int) -> str | None:
    """The "add more text" message in the user's language when the text has fewer than
    min_chars characters, else None. Both apps use it, so the wording is the same in each
    and an unknown language falls back to English.

    Runs of spaces and line breaks count as one character, as the summarizer counts them
    (it collapses whitespace before its own 80-character check). A text padded with blank
    lines used to pass this check and then come back from the summarizer as "Text too
    short to summarize." under the Summary heading."""
    if len(re.sub(r"\s+", " ", (text or "").strip())) >= min_chars:
        return None
    return TOO_SHORT.get(lang, TOO_SHORT["en"])


NO_ANSWERS = {
    "en": "Could not extract strong answers. Try a longer or clearer text.",
    "fr": "Aucune réponse fiable trouvée. Essayez un texte plus long ou plus clair.",
    "ar": "تعذّر استخراج إجابات موثوقة. جرّب نصًا أطول أو أوضح.",
}


def no_answers_message(lang: str) -> str:
    """Shown when no question got a good enough answer, in the user's language.
    Both apps used to print it in English (with two different wordings), even
    for a French or Arabic text."""
    return NO_ANSWERS.get(lang, NO_ANSWERS["en"])


# Arabic short vowels, shadda, sukun, the dagger alef and the tatweel stretch. The generator and
# the QA model write them on some words and not others, so "مُحَمَّد" and "محمد" were counted
# as two answers (and two questions) though they are one word.
_ARABIC_MARKS = re.compile(r"[\u064B-\u065F\u0670\u0640]")

# The generator and the QA model mix the straight apostrophe with the curly one (and its
# look-alikes), so "Qu'est-ce que l'osmose ?" and "Qu’est-ce que l’osmose ?" were asked twice,
# and "l'eau" and "l’eau" counted as two answers.
_APOSTROPHES = str.maketrans({c: "'" for c in "’‘ʼ`´′"})


def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", _ARABIC_MARKS.sub("", text.translate(_APOSTROPHES))).strip().casefold()


def question_key(question: str) -> str:
    """Case, spacing, the kind of apostrophe, Arabic vowel marks and the final ? / ؟ do not make a
    question different."""
    return _fold(question).rstrip(" ?؟")


def _score(value) -> float:
    """The answer's score as a number. A missing score (None) used to raise a TypeError, and
    NaN passed every threshold (NaN < 0.1 is False) and then sorted at random; both count
    as 0, so the answer is only kept when the round asks for no minimum."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def answer_key(answer: str) -> str:
    """Case, spacing, Arabic vowel marks and final punctuation do not make an answer
    different: "Paris." and "paris" are the same answer, and so are "مُحَمَّد" and "محمد"."""
    return _fold(answer).rstrip(" .,;:!?؟،؛")


def select_qa(
    rounds: Iterable[tuple[Iterable[str] | Callable[[], Iterable[str]], float]],
    answer: Answer,
    k: int = 3,
    min_answer_len: int = 2,
) -> list[tuple[float, str, str]]:
    """Return up to k (score, question, answer) tuples, best first.

    `rounds` is tried in order, each as (questions, minimum score); a later
    round is only asked while fewer than k answers are found. `questions`
    may be a function returning the list, so costly generation for a later
    round only happens when that round is needed. A question
    asked once is never asked again (the generator often repeats itself), and
    two questions with the same answer only count once.
    """
    asked: set[str] = set()
    seen_answers: set[str] = set()
    found: list[tuple[float, str, str]] = []
    # k=0 (or less) wants no answers; the model used to be asked every question of the
    # first round anyway, which is the slow part, before an empty list came back.
    if k < 1:
        return found
    for questions, min_score in rounds:
        if len(found) >= k:
            break
        if callable(questions):
            questions = questions()
        for q in questions:
            key = question_key(q)
            if not key or key in asked:
                continue
            asked.add(key)
            res = answer(q)
            ans = (res.get("answer") or "").strip()
            score = _score(res.get("score"))
            if score < min_score or len(ans) < min_answer_len:
                continue
            # An answer of only punctuation or marks ("..", "؟؟", "--") passed the length check
            # and showed up in the notes as the answer to a question; it says nothing.
            if not any(c.isalnum() for c in _ARABIC_MARKS.sub("", ans)):
                continue
            # "Paris." and "paris" used to count as two answers, so the notes asked the same
            # thing twice in different words.
            if answer_key(ans) in seen_answers:
                continue
            seen_answers.add(answer_key(ans))
            found.append((score, q, ans))
    found.sort(key=lambda x: x[0], reverse=True)
    return found[:k]


# Question / answer / confidence labels for the notes, so a French or Arabic
# text no longer gets "Q1: ... A1: ... (Confidence: ...)" in English.
QA_LABELS = {
    "en": ("Q", "A", "Confidence"),
    "fr": ("Q", "R", "Confiance"),
    "ar": ("س", "ج", "الثقة"),
}


def qa_labels(lang: str) -> tuple[str, str, str]:
    """(question mark, answer mark, confidence word); unknown languages get English."""
    return QA_LABELS.get(lang, QA_LABELS["en"])


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def format_qa(pairs: list[tuple[float, str, str]], lang: str = "en") -> str:
    """The notes' Q&A block. An answer is a span of the text, so it can hold the text's own line
    breaks; they used to cut the block in the middle of an answer ("A1: the first\nline"), and the
    second line read as a line of its own in the TXT and PDF notes. Each question and answer is
    written on one line."""
    q_mark, a_mark, conf = qa_labels(lang)
    return "".join(
        f"{q_mark}{i}: {_one_line(q)}\n{a_mark}{i}: {_one_line(ans)}\n({conf}: {score:.2f})\n\n"
        for i, (score, q, ans) in enumerate(pairs, start=1)
    )


# "1." "2)" "(3)" "Q4:" "a)" "-" "•" "*" at the start of a generated line. "(3)" and
# "a)" used to stay at the front of the question ("(3) Why does it matter?").
# "Question 5:" (French and English) and "سؤال 6:" / "السؤال ٦:" used to stay at the front of
# the question. (\d also matches Arabic-Indic and Persian digits.)
# "Q:", "Question :", "س:" and "السؤال:" with no number used to stay too ("Q: What is X?").
# Roman numerals ("I.", "II)", "iv.") number a list too; they used to stay at the front
# ("II. Why does it matter?"). They need a space after the mark, so "I.e." is left alone.
_LIST_MARK = re.compile(
    r"^\s*(?:[-•*]+|(?:q\s*|question\s*|(?:ال)?سؤال\s*)?\d+\s*[.):\-]|\(\s*\d+\s*\)|[a-z]\)"
    r"|(?:q|question|س|(?:ال)?سؤال)\s*[:：]|(?:x{0,3}(?:ix|iv|v?i{0,3}))(?<=[ivx])[.)](?=\s))\s*",
    re.IGNORECASE,
)


# Markdown bold or italic around the whole question ("**What is osmosis?**", "_Pourquoi ?_").
# The leading "**" was taken for a list bullet and the trailing one stayed, so the question
# came out as "What is osmosis?**?".
_EMPHASIS = re.compile(r"^(\*{1,3}|_{1,3})(.+?)\1$")


def _unemphasize(q: str) -> str:
    m = _EMPHASIS.match(q.strip())
    return m.group(2).strip() if m else q


_DOUBLE_QUOTES = "\"“”„«»‹›「」"
_QUOTE_EDGES = _DOUBLE_QUOTES + "'‘’ \t\u00a0\u202f"


def _unquote(q: str) -> str:
    """The question without the quotes around it. Quotes go only when none is left inside:
    'What is "osmosis"' keeps its quotes. A closing quote cut off by the split after "?"
    (« A ? » « B ? ») is dropped the same way."""
    core = q.strip(_QUOTE_EDGES)
    return core if not any(c in _DOUBLE_QUOTES for c in core) else q


# What the question generator is asked, in each language. The model sometimes writes the
# instruction back ("Generate short revision questions based only on this text."), and that
# line came out as a revision question: "... One question per line.?".
INSTRUCTIONS = {
    "en": "Generate short revision questions based only on this text. One question per line.",
    "fr": "Génère des questions de révision courtes basées uniquement sur ce texte. Une question par ligne.",
    "ar": "أنشئ أسئلة مراجعة قصيرة اعتمادًا على هذا النص فقط. اكتب سؤالًا في كل سطر.",
}
_INSTRUCTION_KEYS = [question_key(i) for i in INSTRUCTIONS.values()]


def _echoes_instruction(q: str) -> bool:
    """True for a line that is the instruction, or a sentence of it, written back."""
    key = question_key(q).rstrip(" .")
    return bool(key) and any(key in i for i in _INSTRUCTION_KEYS)


# The generator sometimes writes question-and-answer pairs ("Q: ... / A: ...", "R1 : ...",
# "ج: ..."). The answer line came out as a question ("A: Water moving through a membrane?").
_ANSWER_LINE = re.compile(
    r"^\s*(?:a|r|answer|réponse|reponse|ج|جواب|الجواب|إجابة|الإجابة|اجابة|الاجابة)\s*\d*\s*[:：]",
    re.IGNORECASE,
)


# Markdown the generator sometimes writes: a heading ("## Questions"), a quote (">") or a
# numbered "#1". A heading that is not a question used to come out as one ("Questions?"),
# and "> " or "#1 " stayed at the front of the question.
_MD_HEADING = re.compile(r"^\s*#{1,6}\s")
_MD_MARK = re.compile(r"^\s*(?:>+|#{1,6}\s*\d*[.):]?)\s*")


def parse_questions(generated: str, lang: str = "en", n: int = 60) -> list[str]:
    """Turn the generator's raw output into a clean, de-duplicated question list.

    Splits a line that holds several questions, strips list markers such as
    "1.", "2)", "Q3:", "-" or "•" (Arabic-Indic digits too), drops fragments under 6 characters, ends each question with
    "?" (always "؟" for Arabic, even when the generator wrote "?", and " ?" with its space for
    French), and keeps the
    first n distinct questions.
    """
    out: list[str] = []
    seen: set[str] = set()
    # n=0 (or less) asks for no questions; the check after appending used to return one.
    if n < 1:
        return out
    # The generator often ignores "one question per line" and writes several on one line
    # ("What is X? Why does Y matter? 3. How?"); that used to come out as one long question.
    # Split after each ? or ؟ that is followed by more text.
    # A closing quote right after the "?" belongs to that question ('"What is X?" "Why?"').
    # The generator also runs questions together with no space ("Quelle est la cause ?Quel est
    # l'effet ?", "ما السبب؟ما النتيجة؟"); a capital or Arabic letter right after the mark starts
    # the next one. A lowercase letter does not ("?x" in SPARQL stays one question).
    parts = (p for line in (generated or "").splitlines()
             for p in re.split(r"(?<=[?؟])[\"”’»›」]*\s+|(?<=[?؟])(?=[A-ZÀ-ÖØ-Þ\u0621-\u064A])", line))
    for line in parts:
        if _MD_HEADING.match(line) and not line.rstrip().endswith(("?", "؟")):
            continue
        line = _MD_MARK.sub("", line)
        if _ANSWER_LINE.match(line):
            continue
        q = _unemphasize(_LIST_MARK.sub("", _unemphasize(line)).strip())
        # A question wrapped in quotes ("What is X?", « Pourquoi ? », “...”) used to keep them and,
        # ending in a quote rather than "?", got a second "?" after it: '"What is X?"?'.
        q = _unquote(q)
        # A heading the generator writes before its list ("Here are some questions:")
        # is not a question; it used to come out as "Here are some questions:?".
        if len(q) < 6 or q.endswith((":", "：")) or _echoes_instruction(q):
            continue
        # A question the generator ended with a full stop, a comma or an exclamation mark
        # ("What is osmosis.") used to keep it and get "?" after it: "What is osmosis.?".
        # The mark is replaced by the question mark. An ellipsis is a mark too.
        q = re.sub(r"(?:\s*[.!,;…،؛])+$", "", q) if not q.endswith(("?", "؟")) else q
        # Several marks at the end ("What is osmosis??", "Pourquoi ?!", "لماذا؟؟") are one question
        # mark; they used to stay, and "What is X??" and "What is X?" were two questions.
        q = re.sub(r"([?؟])[?؟!]+$", r"\1", q)
        if lang == "ar":
            # An Arabic question ends with "؟"; the generator often writes a Latin "?" (or
            # " ?"), which looked out of place next to the questions that got "؟" added.
            q = q.rstrip(" ?؟") + "؟"
        elif lang == "fr":
            # French puts a space before "?" ("Pourquoi ?"), as the built-in French questions do.
            # The generator often leaves it out ("Quelle est la cause?"), and a question that got
            # "?" added had none either, so the notes mixed both. A no-break space the generator
            # wrote before it is made an ordinary space, like the rest of the notes.
            q = q.rstrip(" ?؟\u00a0\u202f") + " ?"
        elif not q.endswith(("?", "؟")):
            q += "?"
        key = question_key(q)
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= n:
            break
    return out
