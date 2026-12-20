"""Release gates: data quality, model quality and output sanity. Exits non-zero if any gate fails.

Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--min-minority 0.05]
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error
from sklearn.pipeline import Pipeline

from src.common import DATA, MODELS
from src.features import FEATURES

# Relaxed, configurable: cancellations are a naturally rare event (~6.5%), so a generic 10-20% balance rule would block every release.
DEFAULT_MIN_MINORITY = 0.05


def _prep(pipe):
    return Pipeline([(n, s) for n, s in pipe.steps if n in ("features", "prep")])


def data_gate(train: pd.DataFrame, cancel_pipe, min_minority: float = DEFAULT_MIN_MINORITY):
    reasons = []
    feats = cancel_pipe.named_steps["features"].transform(train)
    X = np.asarray(_prep(cancel_pipe).transform(train), dtype=float)
    expected = len(cancel_pipe.named_steps["prep"].get_feature_names_out())
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    if list(feats.columns) != FEATURES:
        reasons.append(f"feature list mismatch: {list(feats.columns)}")
    if X.shape[1] != expected:
        reasons.append(f"feature count {X.shape[1]} != expected {expected}")
    y = train["cancelled"]
    if not set(y.dropna().unique()) <= {0, 1} or y.isna().any():
        reasons.append(f"target 'cancelled' not binary: values {sorted(y.dropna().unique())}")
    constant = [c for c in feats.columns if feats[c].nunique(dropna=False) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    minority = float(min(y.mean(), 1 - y.mean()))
    if minority < min_minority:
        reasons.append(f"minority-class share {minority:.4f} < {min_minority}")
    return {"gate": "data_quality", "passed": not reasons, "reasons": reasons or [f"ok: {X.shape[1]} features, minority share {minority:.4f}"]}


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons = []
    base = float(np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean()))))
    rmse = float(np.sqrt(mean_squared_error(test.delivery_time_min, eta_pipe.predict(test))))
    if rmse > 0.7 * base:
        reasons.append(f"ETA test RMSE {rmse:.3f} not >= 30% below baseline {base:.3f}")
    proba = cancel_pipe.predict_proba(test)[:, 1]
    if np.isnan(proba).any():
        reasons.append("NaN in predicted probabilities")
    pos = float(test.cancelled.mean())
    pr_auc = float(average_precision_score(test.cancelled, np.nan_to_num(proba)))
    if pr_auc < 2 * pos:
        reasons.append(f"cancel PR-AUC {pr_auc:.4f} < 2 x positive rate {2 * pos:.4f}")
    ok = f"ok: ETA RMSE {rmse:.3f} vs baseline {base:.3f} ({1 - rmse / base:.1%} lower); PR-AUC {pr_auc:.4f} vs 2 x {pos:.4f}"
    return {"gate": "model_quality", "passed": not reasons, "reasons": reasons or [ok]}


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons = []
    labels = (cancel_pipe.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels outside {0, 1}")
    eta = eta_pipe.predict(test)
    if not np.all(eta > 0):
        reasons.append(f"{int((eta <= 0).sum())} non-positive ETA predictions")
    return {"gate": "output", "passed": not reasons, "reasons": reasons or [f"ok: labels in {{0,1}}, min ETA {eta.min():.2f} min"]}


def run_gates(train_path=DATA / "train.csv", test_path=DATA / "test.csv", min_minority=DEFAULT_MIN_MINORITY):
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    eta_pipe = joblib.load(MODELS / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(MODELS / "cancel_pipeline.joblib")
    thr = json.loads((MODELS / "cancel_threshold.json").read_text())["threshold"]
    return [data_gate(train, cancel_pipe, min_minority), model_gate(train, test, eta_pipe, cancel_pipe), output_gate(test, eta_pipe, cancel_pipe, thr)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(DATA / "train.csv"))
    ap.add_argument("--test", default=str(DATA / "test.csv"))
    ap.add_argument("--min-minority", type=float, default=DEFAULT_MIN_MINORITY)
    a = ap.parse_args(argv)
    results = run_gates(a.train, a.test, a.min_minority)
    for r in results:
        print(f"[{'PASS' if r['passed'] else 'FAIL'}] {r['gate']}: " + " | ".join(r["reasons"]))
    ok = all(r["passed"] for r in results)
    print("ALL GATES PASSED" if ok else "RELEASE BLOCKED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
