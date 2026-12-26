from core.revision import parse_questions

MODEL = "google/mt5-base"

_qg = None


def _get_qg():
    # Load the model on first use, not at import.
    global _qg
    if _qg is None:
        from transformers import pipeline

        _qg = pipeline("text2text-generation", model=MODEL)
    return _qg


def generate_questions(text: str, lang: str = "en", n_questions: int = 60):
    # n_questions=0 (or less) asks for none. The model used to run anyway, and then the
    # fallback below returned three questions to a caller that wanted none.
    if n_questions < 1:
        return []
    text = (text or "").strip()
    if len(text) < 80:
        if lang == "fr":
            return ["Quel est le sujet principal ?"]
        if lang == "ar":
            return ["ما موضوع النص؟"]
        return ["What is the main topic?"]

    if lang == "fr":
        prompt = (
            "Génère des questions de révision courtes basées uniquement sur ce texte. "
            "Une question par ligne.\n\n"
            f"TEXTE:\n{text}"
        )
    elif lang == "ar":
        prompt = (
            "أنشئ أسئلة مراجعة قصيرة اعتمادًا على هذا النص فقط. "
            "اكتب سؤالًا في كل سطر.\n\n"
            f"النص:\n{text}"
        )
    else:
        prompt = (
            "Generate short revision questions based only on this text. "
            "One question per line.\n\n"
            f"TEXT:\n{text}"
        )

    # truncation: mT5 is trained on 512-token inputs; a long text used to go in whole, which
    # is slow, can run out of memory, and makes the model ignore the instruction at the top.
    # The instruction comes first, so cutting the end keeps it.
    out = _get_qg()(prompt, max_length=256, do_sample=False, truncation=True)[0]["generated_text"]
    final = parse_questions(out, lang=lang, n=n_questions)

    if not final:
        if lang == "fr":
            final = ["Quel est le sujet ?", "Quels sont les points clés ?", "Pourquoi est-ce important ?"]
        elif lang == "ar":
            final = ["ما موضوع النص؟", "ما أهم النقاط؟", "لماذا هذا مهم؟"]
        else:
            final = ["What is the topic?", "What are the key points?", "Why is it important?"]

    # The fallback has three questions; a caller that asked for fewer gets only that many.
    return final[:n_questions]
