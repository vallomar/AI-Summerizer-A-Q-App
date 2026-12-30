import streamlit as st
from core.dataset import load_choices
from core.summarizer_hf import summarize_text
from core.auto_qa_hf import generate_questions
from core.qa_hf import answer_question_with_score
import os

from core.utils import resolve_lang
from core.exporter import make_txt, new_export_dir, save_pdf
from core.revision import format_qa, generic_questions, no_answers_message, qa_labels, select_qa, too_short_message

DATASET_PATH = "datasets/my_dataset.jsonl"
MIN_Q = 3

# ---------- Page config ----------
st.set_page_config(
    page_title="AI Summarizer + Auto Q&A",
    page_icon="🧠",
    layout="wide"
)

# ---------- Dark style ----------
st.markdown("""
<style>
    .stApp {background: #0b1220; color: #e6eefc;}
    h1, h2, h3, p, label {color:#e6eefc !important;}
    .block-container {padding-top: 2rem;}
    textarea {background:#0f1a30 !important; color:#e6eefc !important;}
    .stSelectbox, .stRadio {background:#0f1a30;}
    .stButton>button {background:#2563eb; color:white; border-radius:10px; padding:0.6rem 1rem;}
    .card {background:#0f1a30; border:1px solid #1f2a44; border-radius:14px; padding:14px; margin-bottom:12px;}
    .small {opacity:0.85;}
</style>
""", unsafe_allow_html=True)

# ---------- Load dataset ----------
doc_map, dataset_warning = load_choices(DATASET_PATH)
doc_choices = ["-- none --"] + list(doc_map.keys())

def run_revision(text: str, lang: str):
    text = (text or "").strip()
    summary = summarize_text(text, lang=lang)

    # The summary round is a function, so it only runs if the first falls short.
    top = select_qa(
        [
            (generate_questions(text, lang=lang, n_questions=80), 0.10),
            (lambda: generate_questions(summary, lang=lang, n_questions=80), 0.08),
            (generic_questions(lang), 0.03),
        ],
        answer=lambda q: answer_question_with_score(text, q),
        k=MIN_Q,
    )
    return summary, top

# ---------- UI ----------
st.title("🧠 AI Summarizer + Auto Q&A")
st.write("**EN / FR / AR** — Summary + revision questions with answers.")

col1, col2 = st.columns([1, 1])

with col1:
    # "auto" (the default) reads the language from the text itself.
    lang_choice = st.radio("Language / Langue / اللغة", ["auto", "en", "fr", "ar"], horizontal=True)
    if dataset_warning:
        st.warning(dataset_warning)
    choice = st.selectbox("📚 Dataset Document", doc_choices)

    # With "-- none --" picked, the button used to replace the text being worked on with
    # nothing; now it keeps the text and says to pick a document first.
    if st.button("Load selected document"):
        if choice in doc_map:
            st.session_state["text"] = doc_map[choice]
        else:
            st.info("Pick a document in the list first. / Choisissez d'abord un document. / اختر وثيقة أولًا.")

    text = st.text_area("📝 Text Input", height=240, value=st.session_state.get("text", ""))

    run = st.button("🚀 Generate (Summary + Auto Q&A)")
    lang = resolve_lang(lang_choice, text)

with col2:
    st.markdown('<div class="card"><h3>✅ Output</h3><p class="small">Summary + Q&A will appear here.</p></div>', unsafe_allow_html=True)

    # A too-short text used to come back as the "summary", under the Summary
    # heading and followed by "Could not extract strong answers". Say it once.
    short = too_short_message(text, lang, 80) if run else None
    if short:
        st.session_state.pop("notes", None)
        st.warning(short)
    elif run:
        summary, qa_pairs = run_revision(text, lang)
        # Kept in the session: a download button reruns the script with run=False, which
        # used to clear the summary and the answers from the page.
        st.session_state["notes"] = {"summary": summary, "pairs": qa_pairs, "lang": lang}

    notes = st.session_state.get("notes") if not short else None
    if notes:
        summary, qa_pairs, notes_lang = notes["summary"], notes["pairs"], notes["lang"]

        st.markdown('<div class="card"><h3>✅ Summary / Résumé / الملخص</h3></div>', unsafe_allow_html=True)
        st.write(summary)

        st.markdown('<div class="card"><h3>✅ Q&A / Questions-Réponses / أسئلة وأجوبة</h3></div>', unsafe_allow_html=True)
        if isinstance(qa_pairs, list) and qa_pairs:
            q_mark, _, conf = qa_labels(notes_lang)
            for i, (score, q, ans) in enumerate(qa_pairs, start=1):
                with st.expander(f"{q_mark}{i}: {q}"):
                    st.write(ans)
                    st.caption(f"{conf}: {score:.2f}")
        else:
            st.warning(no_answers_message(notes_lang))

        # The same TXT and PDF notes as the Gradio app; only Gradio could export them before.
        qa_text = format_qa(qa_pairs, notes_lang) if qa_pairs else no_answers_message(notes_lang)
        notes_txt = make_txt(summary, qa_text, notes_lang)
        st.download_button("⬇️ Download TXT", data=notes_txt.encode("utf-8"),
                           file_name="revision_notes.txt", mime="text/plain")
        pdf_path = save_pdf(notes_txt, os.path.join(new_export_dir(), "revision_notes.pdf"))
        if pdf_path:
            with open(pdf_path, "rb") as f:
                st.download_button("⬇️ Download PDF", data=f.read(),
                                   file_name="revision_notes.pdf", mime="application/pdf")
        else:
            st.caption("PDF not available for this text (Arabic, or reportlab not installed); use the TXT.")
