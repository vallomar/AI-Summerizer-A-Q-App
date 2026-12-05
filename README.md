This project provides a simple AI MVP that performs:

- Text Summarization
- Question Answering (Extractive QA)

Users can input their own text or select from a custom dataset (JSONL corpus).

Models are free and run locally via HuggingFace Transformers.

The app is deployable via Streamlit or Gradio, and can later be extended with APIs, PDF input, and RAG retrieval.

## Run it locally

Requires Python 3 and enough disk space for the HuggingFace models (downloaded on first run).

```bash
pip install -r requirements.txt

# Streamlit version
streamlit run app_streamlit.py

# or Gradio version
python app_gradio.py
```

## Project layout

- `app_streamlit.py`, `app_gradio.py`: the two web interfaces
- `core/`: summarization, question generation, question answering, dataset loading and export (TXT/PDF)
- `datasets/`: the custom JSONL corpus
- `requirements.txt`: Python dependencies
