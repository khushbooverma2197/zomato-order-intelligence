"""Drift detection: two-sample KS test and Population Stability Index (quantile bins of the reference)."""
import numpy as np
import pandas as pd
from scipy import stats

from src.common import SEED

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}  # excluded by the Part B leakage register, still monitored as a data input
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _shares(counts: np.ndarray) -> np.ndarray:
    s = counts / counts.sum()
    s = np.where(s == 0, EPS, s)
    return s


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10):
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = len(edges) - 1
    if n_bins <= 1:  # e.g. promo_used: every quantile edge is 0 or 1 -> a single bin, PSI = 0 by definition
        return 0.0, 1
    inner = edges[1:-1]  # outer bins are open so out-of-range current values are still counted
    e = _shares(np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_bins).astype(float))
    a = _shares(np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_bins).astype(float))
    return float(np.sum((a - e) * np.log(a / e))), n_bins


def psi_categorical(ref: pd.Series, cur: pd.Series, cats=WEATHER_CATS) -> float:
    r = ref.fillna("missing").value_counts().reindex(cats, fill_value=0).to_numpy(float)
    c = cur.fillna("missing").value_counts().reindex(cats, fill_value=0).to_numpy(float)
    e, a = _shares(r), _shares(c)
    return float(np.sum((a - e) * np.log(a / e)))


def status(psi: float) -> str:
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in NUMERIC_INPUTS:
        ks = stats.ks_2samp(ref[c].dropna(), cur[c].dropna())
        p, nb = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c, "model feature?": "not a model feature" if c in NOT_MODEL_FEATURES else "yes",
                     "bins used": nb, "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI": p, "status": status(p)})
    p = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (clear/rain/heavy_rain/missing)", "model feature?": "yes", "bins used": 4,
                 "KS statistic": np.nan, "KS p-value": np.nan, "PSI": p, "status": status(p)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame, heavy_share: float = 0.25, seed: int = SEED) -> pd.DataFrame:
    """distance_km + 4; relabel random non-heavy_rain rows (incl. missing weather) to heavy_rain until it is 25% of rows."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(heavy_share * len(s)))
    current = int((s["weather"] == "heavy_rain").sum())
    others = s.index[s["weather"] != "heavy_rain"]  # NaN != "heavy_rain" -> missing rows are eligible
    pick = np.random.default_rng(seed).choice(others, size=max(target - current, 0), replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    return s
