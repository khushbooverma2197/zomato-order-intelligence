"""Retrieval-augmented policy answers with a similarity-threshold guardrail."""
import json
import re

from src.common import MODELS, ROOT
from src.llm import get_llm
from src.retrieval import get_retriever

REFUSAL = "I don't have information about that. Please contact support."
CONFIG_PATH = MODELS / "assistant_config.json"
DEFAULTS = {"retriever": "hybrid", "similarity_threshold": 0.35, "context_docs": 3}


def config() -> dict:
    if CONFIG_PATH.exists():
        return {**DEFAULTS, **json.loads(CONFIG_PATH.read_text())}
    return dict(DEFAULTS)


def build_prompt(question: str, doc_ids) -> str:
    r = get_retriever()
    template = (ROOT / "prompts" / "rag_answer.txt").read_text(encoding="utf-8")
    context = "\n".join(r.indexed[d] for d in doc_ids)
    return template.replace("{context}", context).replace("{question}", question)


def generate(question: str, doc_ids) -> str:
    llm = get_llm()
    if llm is None:  # stub: top retrieved policy text verbatim
        return get_retriever().indexed[doc_ids[0]]
    out = llm.chat(build_prompt(question, doc_ids), max_new_tokens=120)
    return re.sub(r"\s+", " ", out).strip()


def answer(question: str, threshold: float | None = None, retriever: str | None = None) -> dict:
    cfg = config()
    threshold = cfg["similarity_threshold"] if threshold is None else threshold
    method = retriever or cfg["retriever"]
    r = get_retriever()
    top_sim = r.top_similarity(question)
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "threshold": threshold, "retriever": method}
    docs = [d for d, _ in r.search(question, method)[:cfg["context_docs"]]]
    if not docs:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim, "threshold": threshold, "retriever": method}
    return {"answer": generate(question, docs), "refused": False, "sources": docs, "top_similarity": top_sim,
            "threshold": threshold, "retriever": method}
