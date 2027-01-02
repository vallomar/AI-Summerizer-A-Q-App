<h1 align="center">🧠 AI Summarizer + Auto Q&amp;A</h1>

<p align="center">
  <b>Turn a text into revision notes: a short summary, questions and answers.</b><br />
  English, French and Arabic. Free models that run on your own machine, with no API key.
</p>

<p align="center">
  <a href="https://github.com/vallomar/AI-Summerizer-A-Q-App/actions/workflows/tests.yml"><img src="https://github.com/vallomar/AI-Summerizer-A-Q-App/actions/workflows/tests.yml/badge.svg" alt="Tests" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Transformers" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT license" /></a>
</p>

<p align="center">
  <img src="docs/images/streamlit.png" width="90%" alt="The Streamlit app with a document loaded and ready to summarize" />
</p>

## Features

- **Summary** of an article or a lesson in a few lines.
- **Revision questions with answers.** Each answer is a passage taken from your text, not invented, and comes with a confidence score.
- **Three languages.** The app reads the language from the text, or you choose it.
- **Export** to TXT, and to PDF for English and French, in both apps.
- **Private.** After the models are downloaded, your text is processed on your computer.
- **Ten sample documents** about machine learning, to try it right away.

## Quick start

You need Python 3.10 or later, and several GB of free disk space and memory for the models.

```bash
git clone https://github.com/vallomar/AI-Summerizer-A-Q-App.git
cd AI-Summerizer-A-Q-App

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app_streamlit.py
```

Then load a sample document or paste your own text, and press **Generate**. The first run is slow because it downloads the models.

### Two interfaces

| | Streamlit | Gradio |
|---|---|---|
| Run | `streamlit run app_streamlit.py` | `python app_gradio.py` |
| Shortest text | 80 characters | 200 characters |
| Download the notes | TXT and PDF | TXT and PDF |
| Public link | No | Yes, created at startup |

> [!WARNING]
> `app_gradio.py` starts with `share=True`: Gradio opens a temporary public link, and anyone who has it can use your app. To keep it on your computer, change the last line to `demo.launch()`.

<details>
<summary>See the Gradio interface</summary>
<br />
<img src="docs/images/gradio.png" width="90%" alt="The Gradio app" />
</details>

## How it works

```mermaid
flowchart LR
    A[Your text] --> B[Detect language]
    B --> C[Summarize]
    B --> D[Write questions]
    D --> E[Find each answer in the text]
    E --> F[Drop weak and repeated answers]
    F --> G[Best 3 pairs]
    C --> H[Revision notes]
    G --> H
```

If fewer than three good answers are found, the app writes more questions from the summary, then tries general ones such as "What is the text about?".

| Step | Model |
|---|---|
| Summary | [`csebuetnlp/mT5_multilingual_XLSum`](https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum) |
| Questions | [`google/mt5-base`](https://huggingface.co/google/mt5-base) |
| Answers | [`deepset/xlm-roberta-large-squad2`](https://huggingface.co/deepset/xlm-roberta-large-squad2) |

Each model loads the first time it is needed, so the app itself opens quickly.

## Use your own documents

Add one JSON object per line to `datasets/my_dataset.jsonl`:

```json
{"id": "doc_011", "title": "My lesson", "source": "Class notes", "text": "The full text goes here..."}
```

Only `text` is required; a record that names it `article`, `content` or `body` instead, as some datasets do, is read too. Save the file as UTF-8 and restart the app. A file holding one JSON list of these objects (`[{...}, {...}]`, as `json.dump` writes it) works too. So does a file holding a single document spread over several lines, or an object that holds the list under one name (`{"data": [{...}, {...}]}`).

## Limits

- **Long texts:** the summary and the questions use about the first 512 tokens, roughly a page. Answers are searched in the whole text.
- **Questions:** `mt5-base` is a general model that was not trained to write questions, so the app often falls back to general ones. A model fine-tuned for this task is the most useful next improvement.
- **Arabic PDF:** not available, because the PDF font has no Arabic letters. Use the TXT export.
- **Other Latin letters in the PDF:** letters outside the PDF font's Western European set (ą, ł, ș, ğ, ő) are written as their base letter (a, l, s, g, o). The TXT export keeps them as they are.
- **Accuracy:** the confidence score is the model's own estimate. Check important facts against the text.

## Project layout

```text
app_streamlit.py     Streamlit interface, with export
app_gradio.py        Gradio interface, with export
core/
  summarizer_hf.py   summary
  auto_qa_hf.py      question generation
  qa_hf.py           answers and confidence scores
  revision.py        cleaning, filtering and ranking of the pairs
  dataset.py         JSONL documents
  exporter.py        TXT and PDF notes
  utils.py           language detection
datasets/            sample documents
tests/               unit tests
```

## Tests

The tests replace the models with stand-ins, so they finish in seconds and download nothing.

```bash
pip install langdetect reportlab
python -m unittest discover -s tests -v
```

GitHub Actions runs them on Python 3.10 and 3.12 after every push.

## License

The code is under the [MIT license](LICENSE). The models have their own licenses: read each model page before commercial use.

---

<p align="center">Made by <a href="https://github.com/vallomar">Omar Medvall</a></p>
