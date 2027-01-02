import json


class DatasetError(ValueError):
    """A dataset line that is not valid JSON, with its file and line number."""


def load_jsonl_dataset(path: str):
    docs = []
    # utf-8-sig drops the byte-order mark that Notepad and some exports put at the
    # start of the file; with plain utf-8 it made line 1 "not valid JSON".
    with open(path, "r", encoding="utf-8-sig") as f:
        body = f.read()
    # A dataset saved as one JSON list ([{...}, {...}], often spread over many lines by an
    # editor or json.dump(indent=2)) failed at line 1 as "not valid JSON"; read it as a list.
    # One document saved on its own and spread over lines ({\n  "id": ..., "text": ...\n})
    # failed the same way; it is a dataset of that one document. If the whole file is not one
    # JSON value (a JSON Lines file with several records), it is read line by line as before.
    if body.lstrip().startswith(("[", "{")):
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            # Exports often wrap the list in an object ({"data": [...]}, {"documents": [...]}),
            # which was taken for one document with no "text" and gave an empty picker. An
            # object without a "text" whose only list holds the records is read as that list.
            lists = [v for v in data.values() if isinstance(v, list)]
            if not any(k in data for k in TEXT_FIELDS) and len(lists) == 1 and any(isinstance(r, dict) for r in lists[0]):
                return lists[0]
            return [data]
    # split("\n"), not splitlines(): a JSON string may hold U+2028 or U+0085, which
    # splitlines() also breaks on, and reading the file line by line never did.
    for lineno, line in enumerate(body.split("\n"), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            docs.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise DatasetError(f"{path}, line {lineno}: not valid JSON ({e.msg})") from e
    return docs


def _one_line(value) -> str:
    return " ".join(str(value).split()) if value is not None else ""


# Longer titles are cut in the picker: a title of a whole sentence or a pasted first paragraph
# made a label wider than the dropdown, and the id at its start was all that showed.
TITLE_MAX = 60


def _short_title(title: str) -> str:
    if len(title) <= TITLE_MAX:
        return title
    cut = title[:TITLE_MAX - 1]
    # End on a whole word when there is one to end on.
    if " " in cut[TITLE_MAX // 2:]:
        cut = cut[:cut.rindex(" ")]
    return cut.rstrip(" ,;:.-–—") + "…"


# Other datasets name the text field differently: CNN/DailyMail calls it "article", and many
# exports "content" or "body". Such records were all skipped as having no text.
TEXT_FIELDS = ("text", "article", "content", "body")


def _text_of(d: dict):
    """The record's text: the first of TEXT_FIELDS that is not blank, else None."""
    return next((d[k] for k in TEXT_FIELDS if str(d.get(k) or "").strip()), None)


def document_choices(docs):
    """Map "id - title" to text for the document picker.

    A record without a text, or that is not an object, is skipped instead of
    crashing the app at startup; a missing id or title falls back to its
    position so the document can still be picked. Two records with the same
    id and title used to share one label, so the second silently replaced the
    first; the repeat now gets " (2)", " (3)" and so on.
    """
    choices = {}
    for i, d in enumerate(docs, start=1):
        text = _text_of(d) if isinstance(d, dict) else None
        if text is None:
            continue
        # A blank title ("   ") used to give "3 -    " and a title with a line break split the
        # label in the picker; spaces and line breaks in the id and title are collapsed.
        doc_id = _one_line(d.get("id")) or str(i)
        title = _short_title(_one_line(d.get("title")) or "Untitled")
        base = f"{doc_id} - {title}"
        label, n = base, 1
        while label in choices:
            n += 1
            label = f"{base} ({n})"
        # A number or other non-text value (e.g. "text": 2026 in hand-made data) is passed on
        # as text, so the apps can strip and summarise it like any other document.
        choices[label] = text if isinstance(text, str) else str(text)
    return choices


def load_choices(path: str):
    """Document picker entries, plus a warning to show when the file can't be used."""
    try:
        docs = load_jsonl_dataset(path)
        choices = document_choices(docs)
        # An empty file, or one whose records all lack a "text", gave an empty picker with no
        # word of why; say so like the other problems.
        if not choices:
            return {}, (f"Dataset file has no documents: {path}" if not docs else
                        f'Dataset file has no document with a "text" field (or "article", "content", "body"): {path}')
        return choices, None
    except FileNotFoundError:
        return {}, f"Dataset file not found: {path}"
    except DatasetError as e:
        return {}, str(e)
    except UnicodeDecodeError:
        # A file saved in another encoding (Windows-1256, Latin-1...) used to crash
        # both apps at startup with a traceback.
        return {}, f"Dataset file is not UTF-8 text: {path} (save it as UTF-8)"
    except IsADirectoryError:
        return {}, f"Dataset path is a folder, not a file: {path}"
