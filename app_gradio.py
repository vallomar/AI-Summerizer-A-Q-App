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
        return ["De quoi parle le texte ?", "Quels sont les points importants ?", "Pourquoi cela est-il important ?",
                "Comment cela fonctionne ?", "Quel est le résultat ?"]
    if lang == "ar":
        return ["ما موضوع النص؟", "ما أهم النقاط؟", "لماذا هذا مهم؟", "كيف يحدث ذلك؟", "ما النتيجة؟"]
    return ["What is the text about?", "What are the key points?", "Why is it important?",
            "How does it work?", "What is the outcome?"]

def revision_mode(text, lang):
    text = (text or "").strip()
    if len(text) < 120:
        msg = "Texte trop court." if lang == "fr" else ("النص قصير جدًا." if lang == "ar" else "Text too short.")
        return msg, msg, None, None

    summary = summarize_text(text, lang=lang)

    # candidate questions
    candidates = generate_questions(text, lang=lang, n_questions=90)

    scored = []
    for q in candidates:
        res = answer_question_with_score(text, q)
        ans, score = res["answer"], res["score"]
        if score >= 0.10 and len(ans) >= 2:
            scored.append((score, q, ans))

    # second try from summary
    if len(scored) < MIN_Q:
        candidates2 = generate_questions(summary, lang=lang, n_questions=90)
        for q in candidates2:
            res = answer_question_with_score(text, q)
            ans, score = res["answer"], res["score"]
            if score >= 0.08 and len(ans) >= 2:
                scored.append((score, q, ans))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:MIN_Q]

    # final fill with general questions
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

    # Build downloadable notes
    notes_txt = make_txt(summary, qa_text, lang)

    txt_path = save_txt(notes_txt, "revision_notes.txt")
    pdf_path = save_pdf(notes_txt, "revision_notes.pdf")

    # If pdf not available, return None
    pdf_out = pdf_path if pdf_path else None

    return summary, qa_text, txt_path, pdf_out


SOFT_DARK_CSS = """
body, .gradio-container {background: #0f172a !important;}
.gradio-container {color: #e5e7eb !important;}
textarea, input, select {background:#111827 !important; color:#e5e7eb !important;}
label, span, p, h1, h2, h3 {color:#e5e7eb !important;}
.gr-button {border-radius: 12px !important;}
.gr-box {border-radius: 16px !important; border: 1px solid #24314a !important;}
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo"), css=SOFT_DARK_CSS) as demo:
    gr.Markdown("# 🧠 AI Summarizer + Auto Q&A (EN/FR/AR)")
    gr.Markdown("Paste text or load from dataset → get a short summary + revision Q&A. Then export notes.")

    with gr.Row():
        lang = gr.Radio(["en", "fr", "ar"], value="en", label="Language / Langue / اللغة")
        choice = gr.Dropdown(doc_choices, label="📚 Dataset Document")
        load_btn = gr.Button("Load Doc")

    text = gr.Textbox(label="📝 Text Input", lines=12, placeholder="Paste your text here...")
    load_btn.click(load_doc, inputs=choice, outputs=text)

    run_btn = gr.Button("🚀 Generate (Summary + Auto Q&A + Export)")

    with gr.Row():
        summary_out = gr.Textbox(label="✅ Summary / Résumé / الملخص", lines=5)
        qa_out = gr.Textbox(label="✅ Q&A / Questions-Réponses / أسئلة وأجوبة", lines=12)

    with gr.Row():
        txt_file = gr.File(label="⬇️ Download TXT")
        pdf_file = gr.File(label="⬇️ Download PDF (optional)")

    run_btn.click(revision_mode, inputs=[text, lang], outputs=[summary_out, qa_out, txt_file, pdf_file])

demo.launch(share=True)
