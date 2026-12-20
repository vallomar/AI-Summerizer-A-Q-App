import re

MODEL = "csebuetnlp/mT5_multilingual_XLSum"
MIN_CHARS = 80

_SHORT = {
    "fr": "Texte trop court pour résumer.",
    "ar": "النص قصير جدًا للتلخيص.",
    "en": "Text too short to summarize.",
}

_summarizer = None


def _get_summarizer():
    # Load the model on first use, so importing this module (or the app) does
    # not download and load a multi-GB model before it is needed.
    global _summarizer
    if _summarizer is None:
        from transformers import pipeline

        _summarizer = pipeline("text2text-generation", model=MODEL)
    return _summarizer


def prepare_input(text: str) -> str:
    """Text as the XLSum model expects it: one line, single spaces, no task prefix.

    The model card feeds the article straight in after this whitespace clean-up;
    a "summarize:" prefix (a T5 habit) only adds noise for this model.
    """
    return re.sub(r"\s+", " ", (text or "").strip())


def summarize_text(text: str, lang: str = "en") -> str:
    text = prepare_input(text)
    if len(text) < MIN_CHARS:
        return _SHORT.get(lang, _SHORT["en"])

    # truncation: the model takes 512 tokens; longer input used to raise an error.
    out = _get_summarizer()(
        text,
        max_length=84,
        no_repeat_ngram_size=2,
        num_beams=4,
        truncation=True,
    )
    return out[0]["generated_text"].strip()
