"""Part E: drift, fairness, privacy, human-oversight bands and latency; writes reports/partE_serving_and_responsible_ai.md.

Run: PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from mlops.drift import drift_table, shifted_copy
from src.common import DATA, MODELS, Report, set_seeds

COST_FN, COST_CONFIRM, COST_CALL = 120, 15, 60

PRIVACY = [
    ("orders.csv / train*.csv / test*.csv", "order_id", "quasi-identifier", "unique order key; links to a person through customer_id"),
    ("orders.csv / train*.csv / test*.csv", "customer_id", "direct identifier (pseudonymous)", "persistent per-person key; re-identifies a customer across systems"),
    ("orders.csv / train*.csv / test*.csv", "restaurant_id", "non-identifying (for customers)", "business identifier"),
    ("orders.csv / train*.csv / test*.csv", "order_ts", "quasi-identifier", "exact time of activity; combined with city/value it can single out a person"),
    ("orders.csv / train*.csv / test*.csv", "city", "quasi-identifier", "coarse location"),
    ("orders.csv / train*.csv / test*.csv", "items, order_value_inr", "quasi-identifier", "basket details are distinctive, especially extreme baskets"),
    ("orders.csv / train*.csv / test*.csv", "distance_km", "quasi-identifier", "distance from a known restaurant narrows the home location"),
    ("orders.csv / train*.csv / test*.csv", "prep_time_min, rider_load, weather", "non-identifying", "operational context"),
    ("orders.csv / train*.csv / test*.csv", "payment_mode, promo_used", "quasi-identifier", "behavioural/financial attributes"),
    ("orders.csv / train*.csv / test*.csv", "delivery_time_min, cancelled, refund_issued", "non-identifying", "outcomes"),
    ("train.csv / test.csv", "is_value_outlier", "non-identifying", "derived audit flag"),
    ("restaurants.csv", "restaurant_id, cuisine, rating, avg_prep_min, price_tier", "non-identifying", "business data, no individuals"),
    ("customers.csv", "customer_id", "direct identifier (pseudonymous)", "person key"),
    ("customers.csv", "city", "quasi-identifier", "coarse location"),
    ("customers.csv", "monthly_orders, avg_order_value_inr, promo_share, late_night_share", "quasi-identifier", "behavioural profile; a combination can be unique"),
    ("anomaly_truth.csv", "order_id", "quasi-identifier", "order key (links back to orders)"),
    ("interactions.csv", "user_id", "direct identifier (pseudonymous)", "person key of the rating panel"),
    ("interactions.csv", "restaurant_id", "non-identifying", "business id"),
    ("interactions.csv", "rating", "quasi-identifier", "taste profile; many ratings together can fingerprint a user"),
    ("tickets.csv", "ticket_id", "quasi-identifier", "case key linking to a customer in a real system"),
    ("tickets.csv", "text", "quasi-identifier (may contain direct identifiers)", "free text can contain names, phones, emails - must be masked"),
    ("tickets.csv", "category", "non-identifying", "label"),
    ("help_center.json", "doc_id, text", "non-identifying", "public policy content"),
    ("golden_set.json", "question, expected_doc_id", "non-identifying", "synthetic evaluation questions"),
    ("oos_questions.json", "question, type", "non-identifying", "synthetic evaluation questions"),
]


def cost_sweep(y, p, fp_cost):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = []
    for t in grid:
        tn, fp, fn, tp = confusion_matrix(y, (p >= t).astype(int), labels=[0, 1]).ravel()
        costs.append((COST_FN * fn + fp_cost * fp) / len(y) * 1000)
    return float(grid[int(np.argmin(costs))])


def main():
    set_seeds()
    rep = Report("partE_serving_and_responsible_ai.md", "Part E - Serving, MLOps, monitoring and responsible AI")
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    cancel = joblib.load(MODELS / "cancel_pipeline.joblib")
    thr = json.loads((MODELS / "cancel_threshold.json").read_text())["threshold"]

    rep.h("1. API, packaging, gates, logging")
    rep.p("""`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
Pydantic validates every body (e.g. `items >= 1`, `weather` in clear/rain/heavy_rain, `city` in the five cities). Both pipelines are loaded once in the
lifespan start-up hook and start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so serving runs exactly the training
feature code with the training-set frequency counts (no training-serving skew). `/support/ask` = input guard (injection levels 1+2, harmful-content
policy) -> similarity-threshold guard -> retrieval + generation -> output guard. Evidence (API checks, Docker, gates, latency, log lines) is in
`docs/verification_log.md`. The minority-share gate threshold is configurable (`--min-minority`, default 0.05) because cancellations are a naturally rare
event: a generic class-balance rule would block every release of a correct model.""")

    # ---------------- drift ----------------
    shifted = shifted_copy(test)
    d1, d2 = drift_table(train, test), drift_table(train, shifted)
    print(f"weather missing: train {train.weather.isna().sum()} / test {test.weather.isna().sum()}; heavy_rain test {(test.weather == 'heavy_rain').sum()} -> shifted {(shifted.weather == 'heavy_rain').sum()} of {len(shifted)}")
    print("PSI test:", dict(zip(d1.feature, d1.PSI.round(4))))
    print("PSI shifted:", dict(zip(d2.feature, d2.PSI.round(4))))
    assert (d1.PSI <= 0.2).all() and d2.loc[d2.feature == "distance_km", "PSI"].iloc[0] > 0.2
    rep.h("2. Drift detection (reference = data/train.csv)")
    rep.p(f"KS two-sample test and PSI (10 bins at reference quantiles, duplicate edges dropped, open outer bins, 1e-4 for empty bins; "
          f"PSI = sum (a - e) ln(a / e)). Weather PSI uses four categories with missing as its own category (missing: {train.weather.isna().sum()} of "
          f"{len(train):,} reference rows, {test.weather.isna().sum()} of {len(test):,} test rows). Status: < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant.")
    rep.h("(a) train vs test", 3)
    rep.table(d1, floatfmt=".4g")
    rep.h("(b) train vs shifted test (distance_km + 4; weather relabelled to 25% heavy_rain, seed 42)", 3)
    rep.p(f"heavy_rain rows: {(test.weather == 'heavy_rain').sum()} -> {(shifted.weather == 'heavy_rain').sum()} of {len(shifted):,} "
          f"({(shifted.weather == 'heavy_rain').sum() - (test.weather == 'heavy_rain').sum()} rows relabelled, including rows with missing weather).")
    rep.table(d2, floatfmt=".4g")
    rep.p("Retraining rule: any model feature with PSI > 0.2 (or two consecutive weekly checks in the 0.1-0.2 band) triggers an investigation and a "
          "retrain on the latest 120 days, which is released only if it passes all three gates. Independently, if live ETA RMSE (from delivered orders) "
          "exceeds the Part B test RMSE by 15 percent for a week, retrain even without input drift (concept drift).")

    # ---------------- fairness ----------------
    p = cancel.predict_proba(test)[:, 1]
    flag = (p >= thr).astype(int)
    rows = []
    for c, g in test.assign(flag=flag).groupby("city"):
        tn, fp, fn, tp = confusion_matrix(g.cancelled, g.flag, labels=[0, 1]).ravel()
        rows.append({"city": c, "orders": len(g), "positives": int(tp + fn), "selection rate": g.flag.mean(),
                     "TPR": tp / (tp + fn) if tp + fn else np.nan, "FPR": fp / (fp + tn), "precision": tp / (tp + fp) if tp + fp else np.nan})
    fair = pd.DataFrame(rows)
    dpd = fair["selection rate"].max() - fair["selection rate"].min()
    eod = fair["TPR"].max() - fair["TPR"].min()
    ratio = fair["selection rate"].min() / fair["selection rate"].max()
    print(f"fairness: DPD {dpd:.4f}, EOD {eod:.4f}, selection ratio {ratio:.3f}")
    rep.h("3. Responsible AI")
    rep.h(f"(i) Fairness by city at the cost threshold {thr:.2f} (test set)", 3)
    rep.table(fair)
    rep.table(pd.DataFrame([{"demographic parity difference": dpd, "equal-opportunity difference (TPR)": eod,
                             "selection ratio (min/max)": ratio, "flag (< 0.80)": "FLAGGED" if ratio < 0.8 else "ok"}]))
    hi_c = fair.loc[fair["selection rate"].idxmax()]
    lo_c = fair.loc[fair["selection rate"].idxmin()]
    rep.p(f"Interpretation: the selection ratio is {ratio:.2f} - {'below 0.80, so it is **flagged**' if ratio < 0.8 else 'above 0.80'}: "
          f"{hi_c.city} orders are flagged most often ({hi_c['selection rate']:.1%}) and {lo_c.city} least ({lo_c['selection rate']:.1%}). "
          f"City is not a model input, so differences come only through correlated inputs (distance, basket value, payment mix) and through "
          f"different base rates. Each city has only about {int(fair.positives.mean())} cancelled orders in the test set, so the TPR gap of {eod:.2f} "
          "corresponds to a handful of orders and is within sampling noise; it must be re-checked on months of live data before concluding bias. "
          "Mitigation: monitor the selection ratio and TPR per city monthly and, if a city stays below 0.80, use per-city thresholds chosen to "
          "equalise TPR. Trade-off: per-city thresholds raise total business cost (they move away from the single cost-optimal threshold) and "
          "treat otherwise identical orders differently by location.")

    rep.h("(ii) Privacy - classification of every column of every generated data file", 3)
    rows_priv = [(f, c.strip(), cls, why) for f, cols, cls, why in PRIVACY for c in cols.split(",")]
    rep.table(pd.DataFrame(rows_priv, columns=["file", "column / key", "class", "reason"]))
    rep.p("**Pseudonymisation** replaces identifiers with a consistent token (e.g. keyed hash) so records can still be linked by whoever holds the key; "
          "the data remain personal data. **Anonymisation** irreversibly removes the ability to identify anyone, even by combining with other data.")
    rep.p("Decision: prediction logs store **no identifiers at all** (no customer_id, order_id, request body or question text) - only timestamp, model "
          "version, endpoint, prediction, confidence and latency. Monitoring and drift need aggregate distributions, not people; a log that cannot "
          "identify anyone cannot leak anyone. If per-order debugging is ever needed, a keyed-hash order token (pseudonymised, key held by security, "
          "30-day retention) would be added - never the raw id.")

    # ---------------- oversight bands ----------------
    oof = pd.read_csv(MODELS / "cancel_oof_proba.csv")
    t_call = cost_sweep(oof.cancelled.to_numpy(), oof.oof_proba.to_numpy(), COST_CALL)
    t_call = max(t_call, thr + 0.01)
    bands = [("low", 0.0, thr, "no action", 0), ("medium", thr, t_call, "proactive confirmation message", COST_CONFIRM),
             ("high", t_call, 1.01, "human support call", COST_CALL)]
    brows = []
    for name, lo, hi, action, unit in bands:
        m = (p >= lo) & (p < hi)
        per1000 = m.mean() * 1000
        cancels = test.cancelled[m].mean() if m.any() else 0.0
        action_cost = per1000 * unit
        missed = per1000 * cancels * COST_FN if unit == 0 else 0.0
        brows.append({"band": name, "probability range": f"[{lo:.2f}, {min(hi, 1):.2f})", "action": action, "orders per 1,000": per1000,
                      "observed cancel rate": cancels, "action cost INR / 1,000": action_cost, "unflagged-cancel cost INR / 1,000": missed})
    bdf = pd.DataFrame(brows)
    print(bdf[["band", "probability range", "orders per 1,000"]].to_string(index=False))
    rep.h("(iv) Human oversight - cancel-risk bands", 3)
    rep.p(f"Lower cut = cost-optimal threshold from the Stage 2 sweep ({thr:.2f}, FP cost INR 15 per message). Upper cut = the threshold the same OOF sweep "
          f"selects when a flag costs a human call (assumed INR {COST_CALL}) instead of a message: {t_call:.2f}. Volumes and costs use the test set.")
    rep.table(bdf)
    rep.p(f"Total expected handling cost: {bdf['action cost INR / 1,000'].sum() + bdf['unflagged-cancel cost INR / 1,000'].sum():.0f} INR per 1,000 orders. "
          "A human reviews every high-band order before any action affecting the customer (no automatic cancellation).")
    rep.p("(iii) Documentation: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`.")
    rep.save()


if __name__ == "__main__":
    main()
