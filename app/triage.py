"""Prompt-engineered ticket triage."""
import json
import re

from src.common import ROOT
from src.llm import get_llm

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
_STOP = set("a an the is are was were be to of in on for and or it its this that with by at as from my me i you your do "
            "not no has have had been but so very please help this third time urgent order placed yesterday disappointed".split())


def _norm(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > 4 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def _bag(text: str) -> set:
    return {_norm(t) for t in re.findall(r"[a-z0-9']+", text.lower()) if t not in _STOP}


def load_prompt(name: str) -> str:
    return (ROOT / "prompts" / name).read_text(encoding="utf-8")


def parse_label(raw: str):
    m = re.search(r"\{[^{}]*\}", raw, re.S)
    if not m:
        return None
    try:
        label = json.loads(m.group(0)).get("category")
    except (ValueError, AttributeError):
        return None
    return label if label in LABELS else None


def _stub(text: str, prompt: str) -> str:
    """Deterministic prompt-driven stub: word overlap between the ticket and each label's description in the prompt,
    plus that label's worked examples when the prompt has them. No overlap -> 'unknown' (counted as invalid)."""
    bags = {lab: _bag(desc) for lab, desc in re.findall(r"^- (\w+): (.+)$", prompt, re.M) if lab in LABELS}
    for ex_text, ex_json in re.findall(r"^Ticket: (.+)\nAnswer: (\{.*\})$", prompt, re.M):
        lab = parse_label(ex_json)
        if lab:
            bags[lab] = bags.get(lab, set()) | _bag(ex_text)
    words = _bag(text)
    scores = [(len(words & bags.get(lab, set())), -i, lab) for i, lab in enumerate(LABELS)]
    best = max(scores)
    return json.dumps({"category": best[2] if best[0] > 0 else "unknown"})


def classify_ticket(text: str, prompt: str):
    """Returns (label or None if invalid/unparsable, raw model output). Greedy decoding (do_sample=False)."""
    llm = get_llm()
    raw = _stub(text, prompt) if llm is None else llm.chat(prompt.replace("{ticket}", text), max_new_tokens=24)
    return parse_label(raw), raw
