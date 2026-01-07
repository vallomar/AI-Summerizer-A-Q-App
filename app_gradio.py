import gradio as gr
from core.dataset import load_jsonl_dataset
from core.summarizer_hf import summarize_text
from core.auto_qa_hf import generate_questions
from core.qa_hf import answer_question_with_score
from core.exporter import make_txt, save_txt, save_pdf

DATASET_PATH = "datasets/my_dataset.jsonl"
MIN_Q = 3

docs = load_jsonl_dataset(DATASET_PATH)
doc_map = {f"{d['id']} - {d['title']}": d["text"] for d in docs}
doc_choices = ["-- none --"] + list(doc_map.keys())

def load_doc(choice):
    if choice == "-- none --":
        return ""
    return doc_map.get(choice, "")

def _generic_questions(lang: str):
    if lang == "fr":
        return [
            "De quoi parle le texte ?",
            "Quels sont les points importants ?",
            "Pourquoi cela est-il important ?",
            "Comment cela fonctionne ?",
            "Quel est le résultat ou la conclusion ?"
        ]
    if lang == "ar":
        return [
            "ما موضوع النص؟",
            "ما أهم النقاط؟",
            "لماذا هذا مهم؟",
            "كيف يحدث ذلك؟",
            "ما النتيجة أو الخلاصة؟"
        ]
    return [
        "What is the text about?",
        "What are the key points?",
        "Why is it important?",
        "How does it work?",
        "What is the outcome or conclusion?"
    ]

def revision_mode(text, lang):
    text = (text or "").strip()
    if len(text) < 200:
        msg = "Texte trop court. Ajoutez plus de texte." if lang == "fr" else ("النص قصير جدًا، أضف نصًا أطول." if lang == "ar" else "Text too short. Please add more text.")
        return msg, msg, None, None

    summary = summarize_text(text, lang=lang)

    # 1) generate many questions
    candidates = generate_questions(text, lang=lang, n_questions=90)

    scored = []
    for q in candidates:
        res = answer_question_with_score(text, q)
        ans, score = res["answer"], res["score"]
        if score >= 0.10 and len(ans) >= 2:
            scored.append((score, q, ans))

    # 2) retry from summary
    if len(scored) < MIN_Q:
        candidates2 = generate_questions(summary, lang=lang, n_questions=90)
        for q in candidates2:
            res = answer_question_with_score(text, q)
            ans, score = res["answer"], res["score"]
            if score >= 0.08 and len(ans) >= 2:
                scored.append((score, q, ans))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:MIN_Q]

    # 3) final fill with general questions (lower threshold to force 3 answers)
    if len(top) < MIN_Q:
        for q in _generic_questions(lang):
            res = answer_question_with_score(text, q)
            ans, score = res["answer"], res["score"]
            if score >= 0.02 and len(ans) >= 2:
                top.append((score, q, ans))
            if len(top) >= MIN_Q:
                break

    qa_text = ""
    for i, (score, q, ans) in enumerate(top[:MIN_Q], start=1):
        qa_text += f"Q{i}: {q}\nA{i}: {ans}\n(Confidence: {score:.2f})\n\n"

    if not qa_text.strip():
        qa_text = "Could not extract strong answers. Try a longer / clearer text."

    # export
    notes_txt = make_txt(summary, qa_text, lang)
    txt_path = save_txt(notes_txt, "revision_notes.txt")
    pdf_path = save_pdf(notes_txt, "revision_notes.pdf")
    pdf_out = pdf_path if pdf_path else None

    return summary, qa_text, txt_path, pdf_out


# ✅ BEAUTIFUL CSS (soft night, not pure black)
CSS = """
body, .gradio-container {
  background: linear-gradient(120deg, #0b1220 0%, #101a2e 60%, #0b1220 100%) !important;
  color: #eaf0ff !important;
  font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto !important;
}

h1, h2, h3, p, label, span { color: #eaf0ff !important; }

.gr-box, .gr-panel {
  border-radius: 18px !important;
  border: 1px solid rgba(148,163,184,.25) !important;
  background: rgba(17,24,39,.65) !important;
  backdrop-filter: blur(10px) !important;
}

textarea, input, select {
  background: rgba(15,23,42,.9) !important;
  color: #eaf0ff !important;
  border-radius: 14px !important;
  border: 1px solid rgba(148,163,184,.25) !important;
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

.small {
  opacity: .9;
}

.card-title {
  font-weight: 800;
  font-size: 18px;
  margin-bottom: 8px;
}

hr { border-color: rgba(148,163,184,.25) !important; }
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
            lang = gr.Radio(["en", "fr", "ar"], value="en", label="🌍 Language / Langue / اللغة")
        with gr.Column(scale=2):
            choice = gr.Dropdown(doc_choices, label="📚 Dataset Document")
        with gr.Column(scale=1):
            load_btn = gr.Button("⬇️ Load Doc", variant="primary")

    text = gr.Textbox(label="📝 Text Input", lines=10, placeholder="Paste your text here (English / Français / العربية)...")
    load_btn.click(load_doc, inputs=choice, outputs=text)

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
