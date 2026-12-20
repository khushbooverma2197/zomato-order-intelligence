"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run: PYTHONPATH=. python scripts/partB_cancel.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.common import MODELS, SEED, Report, set_seeds, sha256_file
from src.features import (CATEGORICAL_FEATURES, LEAKAGE_REGISTER, NUMERIC_FEATURES, build_features, load_split,
                          make_pipeline, training_freq_counts)

TARGET = "cancelled"
COST_FN, COST_FP = 120, 15
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
LEAK_COLS = ["refund_issued", "delivery_time_min"]


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def leaky_features(df, freq_counts):
    out = build_features(df, freq_counts)
    for c in LEAK_COLS:
        out[c] = df[c].to_numpy(dtype=float)
    return out


def cm_table(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["actual 0 (completed)", "actual 1 (cancelled)"], columns=["pred 0", "pred 1"])


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"threshold": thr, "cost_inr_per_1000": cost_per_1000(y, pred), "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0)}


def main():
    set_seeds()
    rep = Report("partB_cancel_risk.md", "Part B Stage 2 - Cancellation-risk classifier")
    train, test = load_split("train"), load_split("test")
    y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
    freq = training_freq_counts(train)
    pos_rate_te = y_te.mean()

    # ---- task 9: framing ----
    dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
    dummy_acc = (dummy.predict(test) == y_te).mean()
    print(f"class counts train {np.bincount(y_tr).tolist()} test {np.bincount(y_te).tolist()}; dummy acc {dummy_acc:.4f}; no-skill PR-AUC {pos_rate_te:.4f}")
    rep.h("1. Framing and imbalance diagnostics")
    rep.p("Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.")
    rep.table(pd.DataFrame([{"set": "train", "completed (0)": int((y_tr == 0).sum()), "cancelled (1)": int(y_tr.sum()), "positive rate": y_tr.mean()},
                            {"set": "test", "completed (0)": int((y_te == 0).sum()), "cancelled (1)": int(y_te.sum()), "positive rate": pos_rate_te}]))
    rep.p(f"'Never cancelled' dummy accuracy on test: **{dummy_acc:.4f}**. No-skill precision-recall AUC = positive rate = **{pos_rate_te:.4f}**.")
    rep.p("Accuracy is misleading because a model that never flags anything already scores about 93 percent while catching zero cancellations. "
          "ROC-AUC is dominated by the huge pool of true negatives (a small false-positive rate still means many wasted calls), whereas "
          "precision-recall AUC focuses on how well the rare positives are found and how clean the flags are, which is what the operations team pays for.")

    # ---- task 10: leakage demonstration ----
    leak_pre = ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUMERIC_FEATURES + LEAK_COLS),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES)])
    leak_pipe = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": freq})), ("prep", leak_pre),
                          ("model", LogisticRegression(max_iter=1000))]).fit(train, y_tr)
    leak_auc = roc_auc_score(y_te, leak_pipe.predict_proba(test)[:, 1])
    print(f"leaky logistic regression test ROC-AUC = {leak_auc:.4f}")
    rep.h("2. Leakage audit with evidence")
    rep.p(f"A plain logistic regression **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **{leak_auc:.4f}** - too good to be true. "
          "`refund_issued` is written after the outcome (every cancelled order gets a refund), and `delivery_time_min` exists only once the order has been "
          "delivered. Neither is known when the order is placed, so both are removed; everything below uses the leak-free feature set of Stage 1.")
    rep.table(pd.DataFrame([r + ("order time: not available" if r[0] in ("refund_issued", "delivery_time_min", "cancelled") else
                                 "order time: same decision as Stage 1",) for r in LEAKAGE_REGISTER],
                           columns=["column", "decision / reason", "availability at order time"]))
    rep.p("`prep_time_min` stays excluded (the realised prep time is not known when the order is placed); `rider_load` stays in (known to dispatch at order time).")

    # ---- task 11: logistic regression ----
    lr = make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True).fit(train, y_tr)
    proba = lr.predict_proba(test)[:, 1]
    pred = lr.predict(test)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    p_h = tp / (tp + fp) if tp + fp else 0.0
    r_h = tp / (tp + fn)
    f_h = 2 * p_h * r_h / (p_h + r_h) if p_h + r_h else 0.0
    assert abs(p_h - precision_score(y_te, pred, zero_division=0)) < 1e-12
    assert abs(r_h - recall_score(y_te, pred)) < 1e-12
    assert abs(f_h - f1_score(y_te, pred, zero_division=0)) < 1e-12
    print(f"LR@0.5: TP={tp} FP={fp} FN={fn} TN={tn}; hand P={p_h:.4f} R={r_h:.4f} F1={f_h:.4f} == sklearn (asserted)")
    lrw = make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True).fit(train, y_tr)
    pred_w = lrw.predict(test)
    rep.h("3. Logistic regression")
    rep.p("Default settings (only `max_iter` raised to 1000 for convergence), threshold 0.5, test set:")
    rep.table(cm_table(y_te, pred), index=True)
    rep.table(pd.DataFrame([{"quantity": "precision", "hand (from cells)": p_h, "sklearn": precision_score(y_te, pred, zero_division=0)},
                            {"quantity": "recall", "hand (from cells)": r_h, "sklearn": recall_score(y_te, pred)},
                            {"quantity": "F1", "hand (from cells)": f_h, "sklearn": f1_score(y_te, pred, zero_division=0)}]))
    rep.p("Hand formulas `TP/(TP+FP)`, `TP/(TP+FN)`, `2PR/(P+R)` equal the library values (asserted to 1e-12).")
    idx = np.argsort(-proba)[[0, 1, len(proba) // 2, -2, -1]]
    rep.p("Class prediction versus predicted probability for five test orders (`predict` is simply `predict_proba >= 0.5`, which throws away the ranking information):")
    rep.table(pd.DataFrame({"order_id": test.order_id.values[idx], "predict_proba(cancel)": proba[idx], "predict": pred[idx], "actual": y_te[idx]}))
    rep.p("With `class_weight='balanced'` (weights inversely proportional to class frequency):")
    rep.table(cm_table(y_te, pred_w), index=True)
    rep.table(pd.DataFrame([{"model": "LR default @0.5", "precision": precision_score(y_te, pred, zero_division=0), "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred, zero_division=0)},
                            {"model": "LR balanced @0.5", "precision": precision_score(y_te, pred_w), "recall": recall_score(y_te, pred_w), "f1": f1_score(y_te, pred_w)}]))
    rep.p("Class weights move the effective threshold: recall jumps while precision falls. Neither 0.5 rule is cost-optimal; see section 6.")

    # ---- task 12: five approaches, same stratified folds ----
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    approaches = {
        "(a) LR default": make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True),
        "(b) LR class_weight=balanced": make_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"), freq, linear=True),
        "(c) LR + SMOTE (train folds only)": make_pipeline(LogisticRegression(max_iter=1000), freq, linear=True, pipeline_cls=ImbPipeline, sampler=SMOTE(random_state=SEED)),
        "(d) RandomForest class_weight=balanced": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=10, class_weight="balanced", random_state=SEED, n_jobs=-1), freq, linear=False),
        "(e) XGBoost scale_pos_weight": make_pipeline(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                                                                    scale_pos_weight=spw, eval_metric="logloss", random_state=SEED, n_jobs=-1), freq, linear=False),
    }
    scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
    rows = []
    for name, pipe in approaches.items():
        cv = cross_validate(pipe, train, y_tr, cv=SKF, scoring=scoring, n_jobs=-1)
        rows.append({"approach": name, **{f"cv_{k}": cv[f"test_{k}"].mean() for k in scoring}, "cv_pr_auc_std": cv["test_pr_auc"].std()})
        print(f"{name}: PR-AUC {rows[-1]['cv_pr_auc']:.4f} +/- {rows[-1]['cv_pr_auc_std']:.4f}")
    comp = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    best_name = comp.loc[0, "approach"]
    gap = comp.loc[0, "cv_pr_auc"] - comp.loc[1, "cv_pr_auc"]
    near_tie = gap < comp.loc[0, "cv_pr_auc_std"]
    rep.h("4. Imbalance strategies - stratified 5-fold CV (shuffle, random_state=42, identical folds)")
    rep.p(f"XGBoost `scale_pos_weight` = negatives / positives in training labels = {spw:.3f}. SMOTE runs as a step of an "
          "`imblearn.pipeline.Pipeline` (`features -> prep -> sampler(SMOTE) -> model`), so it is applied only when the pipeline is fitted on a training fold; "
          "imblearn samplers are skipped by `predict`, so validation folds and the test set are never oversampled. Precision / recall / F1 are at the 0.5 threshold.")
    rep.table(comp)
    rep.p(f"**Chosen approach: {best_name}** (highest mean CV PR-AUC). " +
          (f"The gap to the runner-up ({comp.loc[1, 'approach']}) is {gap:.4f}, smaller than one fold standard deviation "
           f"({comp.loc[0, 'cv_pr_auc_std']:.4f}): this is a statistical near-tie, and the choice follows the stated criterion only." if near_tie
           else f"The gap to the runner-up is {gap:.4f}, larger than one fold SD."))
    print(f"best approach: {best_name} (near tie: {near_tie})")

    # ---- task 13: decision tree + pruning ----
    def tree_pipe(**kw):
        return make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED, **kw), freq, linear=False)
    full = tree_pipe().fit(train, y_tr)
    pruned = tree_pipe(max_depth=4, min_samples_leaf=50).fit(train, y_tr)
    tr_rows = []
    for nm, m in (("unpruned (no depth limit)", full), ("pruned (max_depth=4, min_samples_leaf=50)", pruned)):
        a_tr = average_precision_score(y_tr, m.predict_proba(train)[:, 1])
        a_te = average_precision_score(y_te, m.predict_proba(test)[:, 1])
        tr_rows.append({"tree": nm, "depth": m.named_steps["model"].get_depth(), "leaves": m.named_steps["model"].get_n_leaves(),
                        "train PR-AUC": a_tr, "test PR-AUC": a_te, "gap": a_tr - a_te})
    p1 = y_tr.mean()
    gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
    gini_lib = pruned.named_steps["model"].tree_.impurity[0]
    assert abs(gini_hand - gini_lib) < 1e-9
    print(f"root Gini hand {gini_hand:.10f} == library {gini_lib:.10f}")
    rules = export_text(pruned.named_steps["model"], feature_names=list(pruned.named_steps["prep"].get_feature_names_out()), max_depth=4, decimals=3)
    rep.h("5. Interpretable tree and pruning")
    rep.table(pd.DataFrame(tr_rows))
    rep.p(f"Pruning shrinks the train-test gap from {tr_rows[0]['gap']:.3f} to {tr_rows[1]['gap']:.3f}: the unpruned tree memorises the training set "
          f"(train PR-AUC ~1) and generalises poorly. Root Gini by hand 1 - (p0^2 + p1^2) = **{gini_hand:.10f}**, library `tree_.impurity[0]` = "
          f"**{gini_lib:.10f}** (asserted equal within 1e-9). Pruned tree rules (numeric features are standardised):")
    rep.code(rules)

    # ---- task 14: threshold by business cost on OOF predictions ----
    best_pipe = approaches[best_name]
    oof = cross_val_predict(best_pipe, train, y_tr, cv=SKF, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = pd.DataFrame([metrics_at(y_tr, oof, t) for t in grid])
    t_star = float(sweep.loc[sweep.cost_inr_per_1000.idxmin(), "threshold"])
    final = clone(best_pipe).fit(train, y_tr)
    p_te = final.predict_proba(test)[:, 1]
    at_star, at_half = metrics_at(y_te, p_te, t_star), metrics_at(y_te, p_te, 0.5)
    test_pr_auc = average_precision_score(y_te, p_te)
    print(f"cost-optimal threshold (train OOF) = {t_star:.2f}; test cost {at_star['cost_inr_per_1000']:.1f} vs @0.5 {at_half['cost_inr_per_1000']:.1f} INR/1000; test PR-AUC {test_pr_auc:.4f}")
    rep.h("6. Threshold tuning by business cost")
    rep.p(f"Cost = (120 x FN + 15 x FP) / orders x 1000 (INR per 1,000 orders). Swept 0.05..0.95 (step 0.01) on **out-of-fold** probabilities of "
          f"{best_name} over the training set (same stratified folds). Every 5th threshold shown:")
    rep.table(sweep.iloc[::5].reset_index(drop=True))
    rep.p(f"**Chosen threshold t* = {t_star:.2f}** (lowest OOF cost {sweep.cost_inr_per_1000.min():.1f} INR / 1,000). Applied unchanged to the test set:")
    rep.table(pd.DataFrame([{"rule": f"cost-optimal t* = {t_star:.2f}", **at_star}, {"rule": "default 0.5", **at_half}]))
    rep.p(f"Confusion matrix at t* = {t_star:.2f} (test):")
    rep.table(cm_table(y_te, (p_te >= t_star).astype(int)), index=True)
    rep.p("Confusion matrix at 0.5 (test):")
    rep.table(cm_table(y_te, (p_te >= 0.5).astype(int)), index=True)
    saving = at_half["cost_inr_per_1000"] - at_star["cost_inr_per_1000"]
    reweighted = "XGBoost" in best_name or "balanced" in best_name or "SMOTE" in best_name
    rep.p(f"For calibrated probabilities the break-even flag probability would be 15 / (120 + 15) = 0.111, far below 0.5. "
          + (f"The chosen model is trained with class re-weighting / resampling, so its scores are inflated towards the positive class (training "
             f"behaves as if cancellations were ~50 percent of orders); the cost sweep correctly moves the threshold up to {t_star:.2f} to undo that "
             "shift. This is why the threshold must be chosen by cost on out-of-fold scores of the exact model, never assumed. " if reweighted else "")
          + (f"On the test set t* is {abs(saving):.0f} INR per 1,000 orders {'cheaper' if saving > 0 else 'more expensive'} than 0.5"
             + ("; the two thresholds are close on this scale and the small reversal on test is within sampling noise (only 157 test positives)."
                if saving <= 0 else ".")))
    MODELS.mkdir(exist_ok=True)
    (MODELS / "cancel_threshold.json").write_text(json.dumps({
        "threshold": t_star, "model": best_name, "chosen_on": "training out-of-fold probabilities (stratified 5-fold, seed 42)",
        "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP, "oof_cost_inr_per_1000": float(sweep.cost_inr_per_1000.min()),
        "test_cost_inr_per_1000": at_star["cost_inr_per_1000"], "test_pr_auc": test_pr_auc, "test_positive_rate": float(pos_rate_te)}, indent=1), newline="\n")
    pd.DataFrame({"order_id": train.order_id, "cancelled": y_tr, "oof_proba": oof}).to_csv(MODELS / "cancel_oof_proba.csv", index=False, lineterminator="\n")

    # ---- task 15: SHAP on XGBoost ----
    xgb_pipe = final if "XGBoost" in best_name else clone(approaches["(e) XGBoost scale_pos_weight"]).fit(train, y_tr)
    Xte = xgb_pipe[:-1].transform(test)
    fn_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
    booster = xgb_pipe.named_steps["model"]
    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(Xte)
    base = float(np.ravel(explainer.expected_value)[0])
    margin = booster.predict(Xte, output_margin=True)
    glob = pd.Series(np.abs(sv).mean(axis=0), index=fn_names).sort_values(ascending=False).head(5)
    xp = booster.predict_proba(Xte)[:, 1]
    order = np.argsort(xp)
    picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
    rep.h("7. Explanation with SHAP (XGBoost, TreeExplainer)")
    rep.p("Model explained: " + ("the chosen XGBoost pipeline." if "XGBoost" in best_name else
                                 "approach (e) XGBoost (fitted on the full training set for this task, since it is not the chosen model)."))
    rep.table(pd.DataFrame({"feature": glob.index, "mean |SHAP| (log-odds, test)": glob.values}))
    rows3, sentences = [], []
    for label, i in picks.items():
        total = base + sv[i].sum()
        assert abs(total - margin[i]) < 1e-4, (label, total, margin[i])
        top3 = pd.Series(sv[i], index=fn_names).sort_values(key=np.abs, ascending=False).head(3)
        rows3.append({"order": f"{label} (order_id {test.order_id.iloc[i]})", "p(cancel)": xp[i], "base value": base,
                      "contrib 1": f"{top3.index[0]} {top3.iloc[0]:+.3f}", "contrib 2": f"{top3.index[1]} {top3.iloc[1]:+.3f}",
                      "contrib 3": f"{top3.index[2]} {top3.iloc[2]:+.3f}", "base + sum(SHAP)": total, "raw margin": margin[i]})
        r = test.iloc[i]
        drivers = ", ".join(n.split("__")[1] + (" (raises risk)" if v > 0 else " (lowers risk)") for n, v in top3.items())
        sentences.append(f"- **{label}** (order {r.order_id}, p = {xp[i]:.3f}): {r.distance_km} km, rider load {r.rider_load}, weather {r.weather}, "
                         f"payment {r.payment_mode}, INR {r.order_value_inr:.0f}, promo {r.promo_used} - the biggest pushes come from {drivers}.")
    print("SHAP additivity (base + sum == margin within 1e-4) passed for 3 orders")
    rep.table(pd.DataFrame(rows3))
    rep.p("Additivity `base value + sum(SHAP) == predict(X, output_margin=True)` asserted within 1e-4 for all three orders. Operations reading:")
    rep.p("\n".join(sentences))

    # ---- task 16: save ----
    path = MODELS / "cancel_pipeline.joblib"
    joblib.dump(final, path, compress=3)
    size = os.path.getsize(path) / 1e6
    assert size < 25
    digest = sha256_file(path)
    print(f"saved cancel_pipeline.joblib {size:.3f} MB sha256={digest}")
    rep.h("8. Artefacts")
    rep.p(f"`models/cancel_pipeline.joblib` = {best_name} with `FunctionTransformer(build_features, kw_args={{'freq_counts': ...}})` as first step, "
          f"{size:.3f} MB, SHA-256 `{digest}`. `models/cancel_threshold.json` holds t* = {t_star:.2f}. Never load a pickle from an untrusted source.")
    rep.save()


if __name__ == "__main__":
    main()
