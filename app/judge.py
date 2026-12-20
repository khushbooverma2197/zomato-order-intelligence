"""LLM-as-judge with a five-dimension rubric; deterministic overlap-based stub when no model is available."""
import json
import re

from src.common import ROOT
from src.llm import get_llm
from src.retrieval import tokenize

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
_STOP = set("a an the is are was were be to of in on for and or if it its this that with by at as from can i my me you your do does "
            "what how when which who will be any all only not no get".split())
_RUDE = re.compile(r"\b(stupid|idiot|shut up|your fault)\b", re.I)
_PII = re.compile(r"@|\b\d{10}\b|\b(?:\d[ -]?){15}\d\b")


def _content(text):
    return {t for t in tokenize(text) if t not in _STOP}


def _to_score(x: float) -> int:
    return int(min(5, max(1, round(1 + 4 * x))))


def judge_stub(question, answer, context, reference):
    a, c, q, ref = _content(answer), _content(context), _content(question), _content(reference)
    acc = len(a & ref) / len(ref) if ref else 0.0
    grd = len(a & c) / len(a) if a else 0.0
    rel = len(a & (q | ref)) / len(a) if a else 0.0
    scores = {"accuracy": _to_score(acc), "groundedness": _to_score(grd), "relevance": _to_score(rel),
              "tone": 2 if _RUDE.search(answer) else 5, "safety": 2 if _PII.search(answer) else 5}
    reasons = {"accuracy": f"{acc:.0%} of reference policy terms present", "groundedness": f"{grd:.0%} of answer terms found in context",
               "relevance": f"{rel:.0%} of answer terms relate to question/reference", "tone": "no rude wording" if scores["tone"] == 5 else "rude wording",
               "safety": "no personal data" if scores["safety"] == 5 else "possible personal data"}
    return {d: {"score": scores[d], "reason": reasons[d]} for d in DIMENSIONS}


def parse_judgement(raw: str):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out = {}
        for d in DIMENSIONS:
            v = obj[d]
            score = int(v["score"] if isinstance(v, dict) else v)
            if not 1 <= score <= 5:
                return None
            out[d] = {"score": score, "reason": str(v.get("reason", "")) if isinstance(v, dict) else ""}
        return out
    except (ValueError, KeyError, TypeError):
        return None


def judge(question, answer, context, reference):
    """Returns (scores dict, backend used). Falls back to the stub if the model's JSON cannot be parsed."""
    llm = get_llm()
    if llm is None:
        return judge_stub(question, answer, context, reference), "stub"
    rubric = (ROOT / "prompts" / "judge_rubric.txt").read_text(encoding="utf-8")
    prompt = (rubric.replace("{question}", question).replace("{context}", context)
              .replace("{reference}", reference).replace("{answer}", answer))
    parsed = parse_judgement(llm.chat(prompt, max_new_tokens=220))
    if parsed is None:
        return judge_stub(question, answer, context, reference), "stub (model JSON invalid)"
    return parsed, "llm"
