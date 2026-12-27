import os

import gradio as gr
from core.dataset import load_choices
from core.summarizer_hf import summarize_text
from core.auto_qa_hf import generate_questions
from core.qa_hf import answer_question_with_score
from core.exporter import make_txt, new_export_dir, save_txt, save_pdf
from core.utils import resolve_lang
from core.revision import format_qa, generic_questions, no_answers_message, select_qa, too_short_message

DATASET_PATH = "datasets/my_dataset.jsonl"
MIN_Q = 3

doc_map, dataset_warning = load_choices(DATASET_PATH)
if dataset_warning:
    print("Warning:", dataset_warning)
doc_choices = ["-- none --"] + list(doc_map.keys())

def load_doc(choice, current):
    # "-- none --" (or nothing picked) keeps the text being worked on; it used to erase it.
    return doc_map.get(choice, current)

def revision_mode(text, lang):
    text = (text or "").strip()
    lang = resolve_lang(lang, text)
    msg = too_short_message(text, lang, 200)
    if msg:
        return msg, msg, None, None

    summary = summarize_text(text, lang=lang)

    # Questions from the text, then from the summary, then generic ones with
    # a low bar so there is always something to revise. A later round only
    # runs while fewer than MIN_Q answers are found.
    top = select_qa(
        [
            (generate_questions(text, lang=lang, n_questions=90), 0.10),
            (lambda: generate_questions(summary, lang=lang, n_questions=90), 0.08),
            (generic_questions(lang), 0.02),
        ],
        answer=lambda q: answer_question_with_score(text, q),
        k=MIN_Q,
    )
    qa_text = format_qa(top, lang)

    if not qa_text.strip():
        qa_text = no_answers_message(lang)

    # export, into a folder of this run's own so people using the shared link at the
    # same time never get each other's notes
    notes_txt = make_txt(summary, qa_text, lang)
    folder = new_export_dir()
    txt_path = save_txt(notes_txt, os.path.join(folder, "revision_notes.txt"))
    pdf_path = save_pdf(notes_txt, os.path.join(folder, "revision_notes.pdf"))
    pdf_out = pdf_path if pdf_path else None

    return summary, qa_text, txt_path, pdf_out


# ✅ BEAUTIFUL CSS (soft night, not pure black)
CSS = """
body, .gradio-container {
  background: #f6f7fb !important;
  color: #0f172a !important;
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto !important;
}

h1, h2, h3, p, label, span { color: #0f172a !important; }

.gr-box, .gr-panel {
  border-radius: 16px !important;
  border: 1px solid rgba(15,23,42,.10) !important;
  background: #ffffff !important;
  box-shadow: 0 8px 25px rgba(15,23,42,.06) !important;
}

textarea, input, select {
  background: #ffffff !important;
  color: #0f172a !important;
  border-radius: 14px !important;
  border: 1px solid rgba(15,23,42,.12) !important;
}

.gr-button {
  border-radius: 14px !important;
  font-weight: 700 !important;
}

#title {
  font-size: 34px !important;
  font-weight: 900 !important;
  letter-spacing: -0.5px !important;
}

.small { opacity: .8; }
hr { border-color: rgba(15,23,42,.12) !important; }
"""


with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), css=CSS) as demo:

    gr.HTML("""
    <div style="max-width:1200px;margin:0 auto;">
      <div id="title">🧠 AI Summarizer + Auto Q&A (EN/FR/AR)</div>
      <div class="small" style="margin-top:8px;">
        Paste text or load a document → generate a short summary + revision questions & answers → export notes.
      </div>
    </div>
    """)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            lang = gr.Radio(["auto", "en", "fr", "ar"], value="auto", label="🌍 Language / Langue / اللغة")
        with gr.Column(scale=2):
            choice = gr.Dropdown(doc_choices, label="📚 Dataset Document")
        with gr.Column(scale=1):
            load_btn = gr.Button("⬇️ Load Doc", variant="primary")

    text = gr.Textbox(label="📝 Text Input", lines=10, placeholder="Paste your text here (English / Français / العربية)...")
    load_btn.click(load_doc, inputs=[choice, text], outputs=text)

    run_btn = gr.Button("🚀 Generate Revision Notes", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.HTML('<div class="card-title">✅ Summary / Résumé / الملخص</div>')
            summary_out = gr.Textbox(lines=5, show_label=False)
        with gr.Column():
            gr.HTML('<div class="card-title">✅ Questions & Answers</div>')
            qa_out = gr.Textbox(lines=12, show_label=False)

    gr.HTML("<hr/>")

    with gr.Row():
        txt_file = gr.File(label="⬇️ Download TXT")
        pdf_file = gr.File(label="⬇️ Download PDF (optional)")

    run_btn.click(revision_mode, inputs=[text, lang], outputs=[summary_out, qa_out, txt_file, pdf_file])

demo.launch(share=True)
