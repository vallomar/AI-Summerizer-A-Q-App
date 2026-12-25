import math

MODEL = "deepset/xlm-roberta-large-squad2"

_qa = None


def _get_qa():
    # Load the model on first use, not at import.
    global _qa
    if _qa is None:
        from transformers import pipeline

        _qa = pipeline("question-answering", model=MODEL)
    return _qa


def answer_question_with_score(context: str, question: str):
    context = (context or "").strip()
    question = (question or "").strip()
    if not context or not question:
        return {"answer": "", "score": 0.0}

    res = _get_qa()(question=question, context=context)
    # With top_k above 1 the pipeline returns a list of candidates, best first.
    if isinstance(res, list):
        res = res[0] if res else {}
    ans = (res.get("answer") or "").strip()
    # A score of None used to raise a TypeError here, before the app could skip the answer;
    # None, text or NaN now count as 0.
    try:
        score = float(res.get("score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if not math.isfinite(score):
        score = 0.0

    if not ans:
        return {"answer": "", "score": 0.0}

    return {"answer": ans, "score": score}
