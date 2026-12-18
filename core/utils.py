from langdetect import DetectorFactory, LangDetectException, detect

# langdetect is random by default: the same short text can come back as a
# different language on each call. A fixed seed makes the answer stable.
DetectorFactory.seed = 0


def detect_lang(text: str) -> str:
    """
    Returns: 'en' or 'fr' or 'ar'
    """
    text = (text or "").strip()
    if not text:
        return "en"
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


def clean_text(t: str) -> str:
    return (t or "").strip()
