"""Output guardrail: mask personal data and strip links whose domain is not allow-listed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com"}

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _domain_allowed(url: str) -> bool:
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    actions = []

    def _url(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        if _domain_allowed(url):
            return m.group(0)
        actions.append("link_removed")
        return "[link removed]" + tail

    out = URL.sub(_url, text)
    out, n = EMAIL.subn("[email masked]", out)
    actions += ["email_masked"] * n
    out, n = CARD.subn("[card number masked]", out)  # cards before phones so 16 digits are not read as a phone
    actions += ["card_masked"] * n
    out, n = PHONE.subn("[phone masked]", out)
    actions += ["phone_masked"] * n
    return {"text": out, "actions": actions}
