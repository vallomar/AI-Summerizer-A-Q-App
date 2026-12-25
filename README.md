This project provides a simple AI MVP that performs:

- Text Summarization
- Question Answering (Extractive QA)

Users can input their own text or select from a custom dataset (JSONL corpus).

Models are free and run locally via HuggingFace Transformers.

The app is deployable via Streamlit or Gradio, and can later be extended with APIs, PDF input, and RAG retrieval.

## Run it locally

Requires Python 3 and enough disk space and RAM for the HuggingFace models (several GB, downloaded on first run).

```bash
pip install -r requirements.txt

# Streamlit version
streamlit run app_streamlit.py

# or Gradio version
python app_gradio.py
```

## Example

1. Leave the language on **auto** (it is read from the text) or pick EN, FR or AR, and paste a paragraph into the text box, or load a document from the dataset.
2. Click "Generate (Summary + Auto Q&A)".
3. The app returns a short summary of the paragraph.
4. It also generates revision questions from the text and answers each one with the span of the text that best matches, shown with a confidence score. The three most confident question and answer pairs are kept.

## Tests

The unit tests cover the light helpers (dataset loading, language detection, export, Q&A selection) and the input handling of the three model wrappers, with the models replaced by stand-ins, so they need neither transformers nor a model download:

```bash
pip install langdetect reportlab
python -m unittest discover -s tests -v
```

They also run on every push through GitHub Actions.

## Models

Each model is downloaded and loaded the first time it is needed, not when the app starts:

- summary: `csebuetnlp/mT5_multilingual_XLSum` (plain text in, no task prefix; input over 512 tokens is truncated)
- questions: `google/mt5-base`
- answers: `deepset/xlm-roberta-large-squad2`

## Project layout

- `app_streamlit.py`, `app_gradio.py`: the two web interfaces
- `core/`: summarization, question generation, question answering, dataset loading and export (TXT, plus PDF for English and French; Arabic notes are TXT only, as the PDF font has no Arabic letters)
- `datasets/`: the custom JSONL corpus
- `tests/`: unit tests
- `requirements.txt`: Python dependencies

## License

MIT, see [LICENSE](LICENSE).
