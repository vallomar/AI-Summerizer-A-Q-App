from __future__ import annotations

from datetime import datetime
from pathlib import Path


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

    # Draw text line by line (simple and stable)
    for line in text.splitlines():
        if y < 2 * cm:
            c.showPage()
            c.setFont("Helvetica", 11)
            y = height - 2 * cm

        # Prevent overflow
        safe_line = line[:120]
        c.drawString(x, y, safe_line)
        y -= line_height

    c.save()
    return str(out_path)
