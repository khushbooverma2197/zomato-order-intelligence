"""Shared helpers: repository paths, seeds, hashing and Markdown rendering."""
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(v, floatfmt: str) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return format(v, floatfmt)
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, index: bool = False, floatfmt: str = ".4f") -> str:
    """Render a DataFrame as a Markdown table without the optional tabulate dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, floatfmt) for v in row) + " |")
    return "\n".join(lines)


class Report:
    """Collects Markdown sections and writes them to reports/<name>."""

    def __init__(self, name: str, title: str):
        self.path = REPORTS / name
        self.parts = [f"# {title}\n"]

    def h(self, text: str, level: int = 2):
        self.parts.append(f"\n{'#' * level} {text}\n")

    def p(self, text: str):
        self.parts.append(text.strip() + "\n")

    def table(self, df: pd.DataFrame, index: bool = False, floatfmt: str = ".4f"):
        self.parts.append(md_table(df, index=index, floatfmt=floatfmt) + "\n")

    def code(self, text: str, lang: str = "text"):
        self.parts.append(f"```{lang}\n{text.rstrip()}\n```\n")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.parts), encoding="utf-8", newline="\n")
        print(f"report written: {self.path.relative_to(ROOT)}")
