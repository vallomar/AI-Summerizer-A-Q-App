from __future__ import annotations

import textwrap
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


def make_txt(summary: str, qa_text: str, lang: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = {
        "en": f"Revision Notes (Generated: {now})",
        "fr": f"Notes de révision (Généré: {now})",
        "ar": f"ملاحظات للمراجعة (تم الإنشاء: {now})",
    }.get(lang, f"Revision Notes (Generated: {now})")

    content = (
        f"{header}\n\n"
        f"=== SUMMARY ===\n{summary}\n\n"
        f"=== Q&A ===\n{qa_text}\n"
    )
    return content


def save_txt(text: str, filename: str = "revision_notes.txt") -> str:
    out_path = Path(filename).resolve()
    out_path.write_text(text, encoding="utf-8")
    return str(out_path)


def save_pdf(text: str, filename: str = "revision_notes.pdf") -> str:
    """
    Optional PDF export.
    If reportlab is not installed, returns empty string (no crash).
    """
    try:
        # ✅ Import inside function to avoid IDE errors when dependency is missing
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
    except Exception:
        return ""

    out_path = Path(filename).resolve()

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

        c.drawString(x, y, line)
        y -= line_height

    c.save()
    return str(out_path)
