from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect

# langdetect is random by default: the same short text can come back as a
# different language on each call. A fixed seed makes the answer stable.
DetectorFactory.seed = 0


def _is_arabic_script(c: str) -> bool:
    o = ord(c)
    return 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF


def detect_lang(text: str) -> str:
    """
    Returns: 'en' or 'fr' or 'ar'
    """
    text = (text or "").strip()
    if not text:
        return "en"
    # The app only knows one language written in Arabic script, so mostly-Arabic text is
    # Arabic. langdetect often calls a short Arabic text Persian or Urdu ("fa", "ur"),
    # which used to fall through to English questions and labels.
    letters = [c for c in text if c.isalpha()]
    if letters and sum(_is_arabic_script(c) for c in letters) * 2 > len(letters):
        return "ar"
    try:
        lang = detect(text)
    except LangDetectException:
        # Raised when the text has no usable characters (digits, emoji...).
        return "en"

    if lang.startswith("fr"):
        return "fr"
    if lang.startswith("ar"):
        return "ar"
    return "en"


LANGUAGES = ("en", "fr", "ar")


def resolve_lang(choice: str | None, text: str) -> str:
    """The language picked in the app, or the text's own language for "auto" (or nothing).

    Both apps used to start on English, so a French or Arabic text pasted without changing
    the picker got English questions and labels; "auto" now reads the text instead.
    """
    return choice if choice in LANGUAGES else detect_lang(text)


def clean_text(t: str) -> str:
    return (t or "").strip()
