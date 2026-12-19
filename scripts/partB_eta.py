"""Part B Stage 1: delivery-time (ETA) regression.

Run: PYTHONPATH=. python scripts/partB_eta.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBRegressor

from src.common import DATA, MODELS, ROOT, SEED, Report, set_seeds, sha256_file
from src.features import (CATEGORICAL_FEATURES, DISTANCE_BINS, LEAKAGE_REGISTER, NUMERIC_FEATURES, eta_val_split,
                          load_split, make_pipeline, training_freq_counts)

TARGET = "delivery_time_min"
KF = KFold(n_splits=5, shuffle=True, random_state=SEED)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


class Tracker:
    def __init__(self, train, tr80, val20, data_version):
        self.train, self.tr80, self.val20, self.dv = train, tr80, val20, data_version
        self.rows = []

    def run(self, run_id, model_name, pipe, params, notes=""):
        cv = cross_validate(pipe, self.train, self.train[TARGET], cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1)
        fitted = clone(pipe).fit(self.tr80, self.tr80[TARGET])
        val = rmse(self.val20[TARGET], fitted.predict(self.val20))
        row = {"run_id": run_id, "model": model_name, "data_version": self.dv, "params_json": json.dumps(params, default=str),
               "cv_rmse_mean": -cv["test_score"].mean(), "cv_rmse_std": cv["test_score"].std(), "val_rmse": val,
               "test_rmse": np.nan, "test_mae": np.nan, "test_r2": np.nan, "notes": notes}
        self.rows.append({**row, "_pipe": pipe})
        print(f"[{run_id}] {model_name}: cv_rmse={row['cv_rmse_mean']:.3f}+/-{row['cv_rmse_std']:.3f} val_rmse={val:.3f}")
        return row


def main():
    set_seeds()
    rep = Report("partB_eta_model.md", "Part B Stage 1 - Delivery-time (ETA) regression")
    train, test = load_split("train"), load_split("test")
    y_tr, y_te = train[TARGET], test[TARGET]
    freq = training_freq_counts(train)
    data_version = sha256_file(DATA / "train.csv")
    tr80, val20 = eta_val_split(train)
    trk = Tracker(train, tr80, val20, data_version)

    # ---- task 1: framing + baseline ----
    base_pred = np.full(len(test), y_tr.mean())
    base_rmse = rmse(y_te, base_pred)
    target_rmse = 0.7 * base_rmse
    print(f"baseline (train mean {y_tr.mean():.3f}) test RMSE = {base_rmse:.3f}; target <= {target_rmse:.3f}")
    rep.h("1. Problem framing")
    rep.p(f"""Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of
`delivery_time_min` (minutes from order to door) from information available when the estimate is shown. Success metric:
**RMSE in minutes** (penalises large misses, which destroy trust most); MAE and R-squared are reported alongside.
Baseline: predict the training-set mean ({y_tr.mean():.2f} min) for every order. **Baseline test RMSE = {base_rmse:.3f} min**
(reporting figure only). Success criterion: final model test RMSE <= 70 percent of baseline, i.e. **<= {target_rmse:.3f} min** (30 percent reduction).""")

    # ---- task 2: features, rank, leakage register ----
    lin_feat = make_pipeline(LinearRegression(), freq, linear=True)[:-1].fit(train)
    X = lin_feat.transform(train)
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])))
    print(f"linear design matrix rank = {rank}, columns incl. intercept = {X.shape[1] + 1}")
    assert rank == X.shape[1] + 1
    rep.h("2. Feature engineering and leakage register")
    rep.p("""`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (rating, avg_prep_min, price_tier, cuisine),
extracts the hour and a peak flag (19-21 inclusive), encodes the hour cyclically (sin, cos), frequency-encodes `restaurant_id`
from `freq_counts`, adds the interaction `dist_x_rain = distance_km x 1[weather in {rain, heavy_rain}]` and the binned feature
`distance_band` (short < 3 km, medium 3-7 km, long >= 7 km, plus `missing`). It is the first step of every pipeline as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`; then a `ColumnTransformer` does median imputation +
standard scaling (numeric) and most-frequent imputation + one-hot (categorical, `handle_unknown="ignore"`), fitted inside each
training fold only. `freq_counts = train["restaurant_id"].value_counts()` is computed once on the whole training set: it uses no
target, so it cannot leak the label, and it travels inside the pickled pipeline so serving never recomputes it.
Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.""")
    rep.p(f"Rank check (linear preprocessing, training set, intercept column added): **rank = {rank}, columns = {X.shape[1] + 1}** -> full column rank.")
    rep.table(pd.DataFrame(LEAKAGE_REGISTER, columns=["column", "decision / reason"]))

    # ---- task 3: linear regression + kNN ----
    lr_pipe = make_pipeline(LinearRegression(), freq, linear=True)
    trk.run("R01", "LinearRegression", lr_pipe, {})
    lr_full = clone(lr_pipe).fit(train, y_tr)
    names = lr_full.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(lr_full.named_steps["model"].coef_, index=names)
    scaler = lr_full.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    sd = dict(zip([f"num__{c}" for c in NUMERIC_FEATURES], scaler.scale_))
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
    cats = lr_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    baseline_cat = {f: c[0] for f, c in zip(CATEGORICAL_FEATURES, cats.categories_)}
    coef_rows = []
    for n_, c in top.items():
        if n_ in sd:
            meaning = f"+1 SD ({sd[n_]:.3f}) -> {c:+.2f} min, i.e. {c / sd[n_]:+.3f} min per unit"
        else:
            var = n_.split("__")[1].rsplit("_", 1)[0]
            for f in baseline_cat:
                if n_.split("__")[1].startswith(f + "_"):
                    var = f
            meaning = f"{c:+.2f} min relative to baseline category '{baseline_cat.get(var)}' of {var}"
        coef_rows.append({"feature": n_, "coefficient": c, "meaning": meaning})
    knn_rows = []
    for k in range(3, 32, 2):
        p = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq, linear=False)
        s = cross_validate(p, train, y_tr, cv=KF, scoring="neg_root_mean_squared_error", n_jobs=-1)["test_score"]
        knn_rows.append({"k": k, "cv_rmse_mean": -s.mean(), "cv_rmse_std": s.std()})
    knn_df = pd.DataFrame(knn_rows)
    best_k = int(knn_df.loc[knn_df.cv_rmse_mean.idxmin(), "k"])
    print(f"best k = {best_k}")
    trk.run("R02", "KNeighborsRegressor", make_pipeline(KNeighborsRegressor(n_neighbors=5), freq, linear=False), {"n_neighbors": 5}, "default k")
    trk.run("R03", "KNeighborsRegressor", make_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, linear=False), {"n_neighbors": best_k}, "k chosen by 5-fold CV")
    rep.h("3. Linear regression and k-nearest neighbours")
    rep.p("Three largest linear-regression coefficients (numeric features are standardised, so a coefficient is minutes per training SD):")
    rep.table(pd.DataFrame(coef_rows))
    rep.p("5-fold CV (shuffle, seed 42) RMSE for k in 3..31 (odd), features scaled:")
    rep.table(knn_df)
    rep.p(f"Chosen k = **{best_k}** (lowest mean CV RMSE). kNN is clearly worse than the linear model: the target is close to additive in the features, "
          "and distances in a ~30-dimensional one-hot space are dominated by irrelevant dimensions.")

    # ---- task 4: regularisation ----
    reg_rows, chosen = [], {}
    grids = {"Ridge": (Ridge(), np.logspace(-3, 3, 13)), "Lasso": (Lasso(max_iter=50000), np.logspace(-4, 1, 11)),
             "ElasticNet": (ElasticNet(l1_ratio=0.5, max_iter=50000), np.logspace(-4, 1, 11))}
    for name, (est, alphas) in grids.items():
        gs = GridSearchCV(make_pipeline(est, freq, linear=True), {"model__alpha": alphas}, cv=KF,
                          scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y_tr)
        for a, m, s in zip(alphas, gs.cv_results_["mean_test_score"], gs.cv_results_["std_test_score"]):
            reg_rows.append({"model": name, "alpha": a, "cv_rmse_mean": -m, "cv_rmse_std": s})
        chosen[name] = (gs.best_params_["model__alpha"], gs.best_estimator_)
        print(f"{name} best alpha = {chosen[name][0]:.4g}")
    trk.run("R04", "Ridge", make_pipeline(Ridge(alpha=chosen["Ridge"][0]), freq, linear=True), {"alpha": chosen["Ridge"][0]}, "alpha by GridSearchCV (13 values)")
    trk.run("R05", "Lasso", make_pipeline(Lasso(alpha=chosen["Lasso"][0], max_iter=50000), freq, linear=True), {"alpha": chosen["Lasso"][0]}, "alpha by GridSearchCV (11 values)")
    trk.run("R06", "ElasticNet", make_pipeline(ElasticNet(alpha=chosen["ElasticNet"][0], l1_ratio=0.5, max_iter=50000), freq, linear=True),
            {"alpha": chosen["ElasticNet"][0], "l1_ratio": 0.5}, "alpha by GridSearchCV (11 values)")
    lasso_fit = chosen["Lasso"][1]
    lnames = lasso_fit.named_steps["prep"].get_feature_names_out()
    zeroed = [n_ for n_, c in zip(lnames, lasso_fit.named_steps["model"].coef_) if c == 0.0]
    # also show how many become zero at a stronger, still-reasonable penalty
    strong_alpha = 0.1
    lasso_strong = make_pipeline(Lasso(alpha=strong_alpha, max_iter=50000), freq, linear=True).fit(train, y_tr)
    zeroed_strong = [n_ for n_, c in zip(lnames, lasso_strong.named_steps["model"].coef_) if c == 0.0]
    ridge_zero = int((chosen["Ridge"][1].named_steps["model"].coef_ == 0).sum())
    print(f"Lasso zero coefficients at chosen alpha: {len(zeroed)}; at alpha={strong_alpha}: {len(zeroed_strong)}; Ridge zeros: {ridge_zero}")
    rep.h("4. Regularisation (Ridge, Lasso, ElasticNet)")
    rep.table(pd.DataFrame(reg_rows), floatfmt=".4g")
    rep.p(f"Chosen strengths: Ridge alpha = {chosen['Ridge'][0]:.4g}, Lasso alpha = {chosen['Lasso'][0]:.4g}, "
          f"ElasticNet alpha = {chosen['ElasticNet'][0]:.4g} (l1_ratio 0.5).")
    rep.p(f"At the chosen Lasso alpha **{len(zeroed)} coefficient(s) are exactly zero**: {', '.join(zeroed) if zeroed else 'none'}. "
          f"For illustration, at alpha = {strong_alpha} Lasso zeroes {len(zeroed_strong)}: {', '.join(zeroed_strong) if zeroed_strong else 'none'}. "
          f"Ridge sets {ridge_zero} coefficients to zero. A zeroed dummy means that category is no different from the dropped baseline category.")
    rep.p("Why: the L1 penalty |w| has a kink at 0, so for a weak feature the optimum (soft-thresholding) lands exactly on 0; the L2 penalty w^2 is "
          "smooth with zero gradient at 0, so Ridge only shrinks coefficients proportionally and never makes them exactly zero.")

    # ---- task 5: tree ensembles on the ETA validation split ----
    rf_params = dict(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=SEED, n_jobs=-1)
    rf_pipe = make_pipeline(RandomForestRegressor(oob_score=True, **rf_params), freq, linear=False).fit(tr80, tr80[TARGET])
    rf = rf_pipe.named_steps["model"]
    oob_r2 = rf.oob_score_
    val_r2 = r2_score(val20[TARGET], rf_pipe.predict(val20))
    rf_test_r2 = r2_score(y_te, rf_pipe.predict(test))
    print(f"RF OOB R2={oob_r2:.4f} val R2={val_r2:.4f} (test R2 {rf_test_r2:.4f}, reporting only)")
    trk.run("R07", "RandomForestRegressor", make_pipeline(RandomForestRegressor(**rf_params), freq, linear=False), rf_params, "reference forest")

    feat_only = make_pipeline(XGBRegressor(), freq, linear=False)[:-1].fit(tr80)
    Xtr80, Xval = feat_only.transform(tr80), feat_only.transform(val20)
    xgb_es = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          early_stopping_rounds=100, eval_metric="rmse", random_state=SEED, n_jobs=-1)
    xgb_es.fit(Xtr80, tr80[TARGET], eval_set=[(Xval, val20[TARGET])], verbose=False)
    best_iter = int(xgb_es.best_iteration)
    print(f"XGBoost early stopping best_iteration = {best_iter}")
    xgb_params = dict(n_estimators=best_iter + 1, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1)
    trk.run("R08", "XGBRegressor", make_pipeline(XGBRegressor(**xgb_params), freq, linear=False), xgb_params,
            f"n_estimators from early stopping on ETA validation split (best_iteration={best_iter}); no early stopping inside CV")

    fnames = rf_pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.feature_importances_, index=fnames).sort_values(ascending=False).head(5)
    Xval_rf = rf_pipe[:-1].transform(val20)
    perm = permutation_importance(rf, Xval_rf, val20[TARGET], n_repeats=10, random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=fnames).sort_values(ascending=False).head(5)
    rep.h("5. Tree ensembles (ETA validation split = 80/20 of training, seed 42)")
    rep.table(pd.DataFrame([{"model": "RandomForest (200 trees, min_samples_leaf=5, max_features=0.5)", "OOB R2 (80% part)": oob_r2,
                             "R2 on ETA validation split": val_r2, "test R2 (reporting only)": rf_test_r2}]))
    rep.p(f"OOB and validation R-squared agree closely, so the OOB estimate is a trustworthy free validation. XGBoost with early stopping "
          f"(patience 100, learning rate 0.03, depth 4) on the same validation split: **best iteration = {best_iter}**.")
    rep.table(pd.DataFrame({"rank": range(1, 6), "impurity importance": imp.index, "impurity": imp.values,
                            "permutation importance (val)": perm_s.index, "RMSE increase": perm_s.values}))
    rep.p("They can disagree because impurity importance is computed on training data and favours continuous / high-cardinality features with many "
          "split points (and splits credit among correlated features arbitrarily), while permutation importance measures the actual loss in "
          "held-out accuracy when a feature's link to the target is broken.")

    # ---- task 6: tuning (grid + randomised) ----
    rf_grid = {"model__max_depth": [None, 14], "model__min_samples_leaf": [3, 10], "model__max_features": [0.5, 1.0]}
    gs = GridSearchCV(make_pipeline(RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1), freq, linear=False), rf_grid,
                      cv=KF, scoring="neg_root_mean_squared_error", n_jobs=1).fit(train, y_tr)
    rf_res = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score")
    for i, (_, r) in enumerate(rf_res.head(2).iterrows()):
        p = {k.replace("model__", ""): v for k, v in r["params"].items()}
        trk.run(f"R{9 + i:02d}", "RandomForestRegressor", make_pipeline(RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=-1, **p), freq, linear=False),
                {"n_estimators": 150, **p}, f"GridSearchCV (8 configs) rank {i + 1}")
    xgb_dist = {"model__n_estimators": randint(200, 900), "model__learning_rate": loguniform(0.01, 0.2), "model__max_depth": randint(2, 7),
                "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5), "model__reg_lambda": loguniform(0.1, 20),
                "model__min_child_weight": randint(1, 20)}
    rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), freq, linear=False), xgb_dist, n_iter=24, cv=KF,
                            scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(train, y_tr)
    xgb_res = pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")
    for i, (_, r) in enumerate(xgb_res.head(3).iterrows()):
        p = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in r["params"].items()}
        trk.run(f"R{11 + i:02d}", "XGBRegressor", make_pipeline(XGBRegressor(random_state=SEED, n_jobs=-1, **p), freq, linear=False), p,
                f"RandomizedSearchCV (24 configs) rank {i + 1}")
    print(f"grid search best cv RMSE {-gs.best_score_:.3f}; random search best cv RMSE {-rs.best_score_:.3f}")

    # ---- select by CV, evaluate once on test ----
    log = pd.DataFrame(trk.rows)
    best = log.loc[log.cv_rmse_mean.idxmin()]
    final_pipe = clone(best["_pipe"]).fit(train, y_tr)
    pred = final_pipe.predict(test)
    t_rmse, t_mae, t_r2 = rmse(y_te, pred), mean_absolute_error(y_te, pred), r2_score(y_te, pred)
    final_row = {**{k: best[k] for k in ["model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]},
                 "run_id": "FINAL", "test_rmse": t_rmse, "test_mae": t_mae, "test_r2": t_r2,
                 "notes": f"chosen by lowest cv_rmse_mean = run {best['run_id']}; refit on full training set; test evaluated once"}
    log = pd.concat([log.drop(columns="_pipe"), pd.DataFrame([final_row])], ignore_index=True)
    cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
    (ROOT / "experiments").mkdir(exist_ok=True)
    log[cols].to_csv(ROOT / "experiments" / "experiment_log.csv", index=False, lineterminator="\n")
    reduction = 1 - t_rmse / base_rmse
    print(f"FINAL {best['model']} ({best['run_id']}): test RMSE={t_rmse:.3f} MAE={t_mae:.3f} R2={t_r2:.4f}; reduction vs baseline {reduction:.1%}")
    rep.h("6. Validation protocol, tuning and experiment log")
    rep.p(f"""Protocol: 5-fold CV (shuffle, seed 42) on the training set for every candidate, plus `val_rmse` from a fit on the 80 percent
part of the ETA validation split. Exhaustive **GridSearchCV** over 8 random-forest configurations and **RandomizedSearchCV** over 24 sampled
XGBoost configurations (no `early_stopping_rounds` inside any cross-validated estimator). The model is chosen by lowest `cv_rmse_mean`;
the test set is touched exactly once, for the chosen model. `data_version` = SHA-256 of `data/train.csv` = `{data_version}`.""")
    rep.table(log[cols].drop(columns=["data_version"]), floatfmt=".4f")
    rep.p(f"**Chosen model: {best['model']} (run {best['run_id']}).** Test RMSE **{t_rmse:.3f} min** vs baseline {base_rmse:.3f} min = "
          f"**{reduction:.1%} reduction** -> the 30 percent target is **{'met' if reduction >= 0.30 else 'NOT met'}**. Test MAE {t_mae:.3f} min, R-squared {t_r2:.4f}.")

    # ---- task 7: residuals and segments ----
    res = y_te - pred
    seg = test.assign(pred=pred, res=res)
    band = pd.cut(seg.distance_km, bins=DISTANCE_BINS, labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"], right=False)
    seg["band"] = band.astype(object).where(band.notna(), "distance missing")

    def agg(g):
        return pd.Series({"orders": len(g), "rmse": rmse(g[TARGET], g.pred), "residual_mean": g.res.mean(), "residual_std": g.res.std()})

    by_city = seg.groupby("city").apply(agg, include_groups=False).reset_index()
    by_band = seg.groupby("band").apply(agg, include_groups=False).reindex(["short (<3 km)", "medium (3-7 km)", "long (>=7 km)", "distance missing"]).reset_index()
    for t in (by_city, by_band):
        t["orders"] = t["orders"].astype(int)
    print("RMSE by distance band:", dict(zip(by_band.band, by_band.rmse.round(3))))
    widening = by_band.iloc[:3].residual_std.is_monotonic_increasing
    worst_city = by_city.loc[by_city.rmse.idxmax(), "city"]
    rep.h("7. Residual and segment analysis (test set)")
    rep.p(f"Residual (actual - predicted): mean **{res.mean():.3f} min**, standard deviation **{res.std():.3f} min**.")
    rep.table(by_city)
    rep.p("Distance bands: short < 3 km, medium 3 to < 7 km, long >= 7 km; orders with missing distance_km form their own row.")
    rep.table(by_band)
    rep.p(f"The residual spread {'grows' if widening else 'does not grow monotonically'} with distance "
          f"({', '.join(f'{b}: {s:.2f}' for b, s in zip(by_band.band[:3], by_band.residual_std[:3]))} min SD). "
          + ("Longer trips carry more uncertainty, so the app should show a range that widens with distance (e.g. estimate +/- 1 SD of its band) "
             "rather than a single number." if widening else "A single symmetric range is adequate."))
    rep.p(f"In business terms: a typical estimate is off by about **{t_mae:.1f} minutes** (MAE), and roughly two in three orders land within "
          f"+/- {res.std():.1f} minutes of the estimate. Limitations: the model cannot see the realised kitchen time or live traffic, so errors "
          f"are largest on long trips and on orders with missing distance (RMSE {by_band.iloc[3].rmse:.2f} min, where the median distance is imputed); "
          f"among cities, {worst_city} has the highest RMSE, but the city differences are small compared with the distance effect.")

    # ---- task 8: artefact ----
    MODELS.mkdir(exist_ok=True)
    path = MODELS / "eta_pipeline.joblib"
    joblib.dump(final_pipe, path, compress=3)
    size_mb = os.path.getsize(path) / 1e6
    digest = sha256_file(path)
    loaded = joblib.load(path)
    five = loaded.predict(test.head(5))
    assert np.allclose(five, final_pipe.predict(test.head(5)))
    assert size_mb < 25
    print(f"saved {path.name}: {size_mb:.3f} MB sha256={digest}; first step = {type(loaded.steps[0][1]).__name__}({loaded.steps[0][1].func.__name__})")
    rep.h("8. Artefact")
    rep.p(f"`models/eta_pipeline.joblib` (joblib, compress=3): **{size_mb:.3f} MB**, SHA-256 `{digest}`. First step: "
          f"`FunctionTransformer(build_features, kw_args={{'freq_counts': ...}})`. Reloaded and used to predict five test rows: "
          f"{', '.join(f'{v:.2f}' for v in five)} min.")
    rep.p("**Security note:** a joblib/pickle file executes code when loaded. Never load a model file from an untrusted source; verify the SHA-256 above first.")
    rep.save()
    (MODELS / "eta_metrics.json").write_text(json.dumps({"baseline_test_rmse": base_rmse, "test_rmse": t_rmse, "test_mae": t_mae,
                                                         "test_r2": t_r2, "model": best["model"], "run_id": best["run_id"], "sha256": digest}, indent=1), newline="\n")


if __name__ == "__main__":
    main()
