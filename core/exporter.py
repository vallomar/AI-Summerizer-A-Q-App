from __future__ import annotations

import re
import tempfile
import textwrap
import unicodedata
from datetime import datetime
from pathlib import Path

# Helvetica 11pt fits about this many characters between 2 cm margins on A4.
PDF_LINE_WIDTH = 95


def wrap_lines(text: str, width: int = PDF_LINE_WIDTH) -> list[str]:
    """Split text into lines no longer than width, keeping blank lines."""
    out: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            out.append("")
            continue
        out.extend(
            textwrap.wrap(line, width=width, break_long_words=True, break_on_hyphens=False)
        )
    return out


SECTION_TITLES = {
    "en": ("SUMMARY", "Q&A"),
    "fr": ("RÉSUMÉ", "QUESTIONS-RÉPONSES"),
    "ar": ("الملخص", "أسئلة وأجوبة"),
}


def make_txt(summary: str, qa_text: str, lang: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = {
        "en": f"Revision Notes (Generated: {now})",
        "fr": f"Notes de révision (Généré: {now})",
        "ar": f"ملاحظات للمراجعة (تم الإنشاء: {now})",
    }.get(lang, f"Revision Notes (Generated: {now})")

    # Section titles follow the language too; they were "SUMMARY" and "Q&A" in
    # English under a French or Arabic header.
    summary_title, qa_title = SECTION_TITLES.get(lang, SECTION_TITLES["en"])
    content = (
        f"{header}\n\n"
        f"=== {summary_title} ===\n{summary}\n\n"
        f"=== {qa_title} ===\n{qa_text}\n"
    )
    return content


def new_export_dir(prefix: str = "revision-notes-") -> str:
    """A new, empty folder for one set of exported notes.

    The Gradio app is shared with share=True, and every run wrote revision_notes.txt and
    .pdf into the working folder: two people generating notes at the same time could
    download each other's file. Each run now saves into a folder of its own.
    """
    return tempfile.mkdtemp(prefix=prefix)


def save_txt(text: str, filename: str = "revision_notes.txt") -> str:
    out_path = Path(filename).resolve()
    # A name such as "exports/notes.txt" failed with FileNotFoundError when the
    # folder did not exist yet; create it.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return str(out_path)


# Arabic, Arabic Supplement and the presentation forms.
_ARABIC = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def pdf_supported(text: str) -> bool:
    """False when the text holds Arabic script. The PDF uses Helvetica, which has no
    Arabic letters and no right-to-left shaping, so an Arabic page came out as rows of
    empty boxes. The TXT export keeps the Arabic text."""
    return not _ARABIC.search(text or "")


# Letters with a stroke have no accent for NFKD to take off, so they are named here.
_STROKED = str.maketrans({"Ł": "L", "ł": "l", "Đ": "D", "đ": "d", "Ħ": "H", "ħ": "h", "ı": "i", "Ŧ": "T", "ŧ": "t"})


def _pdf_char(c: str) -> str:
    """A character Helvetica can draw, when c is a Latin letter outside its set.

    Helvetica holds the Western European letters (é, ç, œ, ß...) but not ą, ł, ș, ğ or ő, which
    came out of the PDF as black boxes: "Kraków, Łódź" lost most of its letters. Those are drawn as
    their base letter (ą -> a, ł -> l), so Łódź is Lódz. Anything else is left as it is; reportlab already draws
    arrows, maths signs and Greek letters from its Symbol font."""
    try:
        c.encode("cp1252")
        return c
    except UnicodeEncodeError:
        pass
    base = "".join(ch for ch in unicodedata.normalize("NFKD", c.translate(_STROKED))
                   if not unicodedata.combining(ch))
    try:
        base.encode("cp1252")
        return base if base.isalpha() else c
    except UnicodeEncodeError:
        return c


def pdf_text(line: str) -> str:
    """The line with Latin letters outside Helvetica's set replaced by their base letter."""
    return "".join(_pdf_char(c) for c in line)


def save_pdf(text: str, filename: str = "revision_notes.pdf") -> str:
    """
    Optional PDF export.
    Returns an empty string (no crash, no file) if reportlab is not installed or
    the text is Arabic, which Helvetica cannot draw (see pdf_supported).
    """
    if not pdf_supported(text):
        return ""
    try:
        # ✅ Import inside function to avoid IDE errors when dependency is missing
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
    except Exception:
        return ""

    out_path = Path(filename).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(out_path), pagesize=A4)
    width, height = A4

    # Margins
    x = 2 * cm
    y = height - 2 * cm
    line_height = 14

    # Use a font that exists by default
    c.setFont("Helvetica", 11)

    # Wrap long lines instead of cutting them, so no text is lost.
    for line in wrap_lines(text):
        if y < 2 * cm:
            c.showPage()
            c.setFont("Helvetica", 11)
            y = height - 2 * cm

        c.drawString(x, y, pdf_text(line))
        y -= line_height

    c.save()
    return str(out_path)


def pdf_bytes(text: str) -> bytes | None:
    """The PDF notes as bytes, for a download button, or None when there is no PDF (Arabic
    text, or reportlab missing). The Streamlit app reruns its script on every click and used to
    save the PDF into a new temporary folder each time, leaving a folder behind per click; the
    file here is written in a temporary folder that is removed as soon as it has been read."""
    with tempfile.TemporaryDirectory(prefix="revision-notes-") as folder:
        path = save_pdf(text, str(Path(folder) / "revision_notes.pdf"))
        return Path(path).read_bytes() if path else None
