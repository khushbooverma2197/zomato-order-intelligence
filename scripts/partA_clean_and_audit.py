"""Part A: clean, audit, split, flag outliers, impute, merge, NumPy check, EDA and hypothesis tests.

Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, assert_clean, clean_orders, flag_outliers, impute_train_test,
                          load_raw_orders, parse_order_ts, TS_MIN, TS_MAX)
from src.common import DATA, SEED, Report, set_seeds

WEATHERS = ["clear", "rain", "heavy_rain"]
TS_FMT = "%Y-%m-%d %H:%M:%S"


def main():
    set_seeds()
    rep = Report("partA_data_audit.md", "Part A - Data foundation and statistical audit")
    rep.p("All numbers below are produced by `scripts/partA_clean_and_audit.py` (seed 42). "
          "Every statistic after the split (outlier fences, medians, mode, skewness, correlations, test statistics) "
          "is computed on the **training set only**; the test set is only transformed with training-set values.")

    # ---------------- task 2/3: cleaning + assertions ----------------
    raw = load_raw_orders(DATA / "orders.csv")
    clean, log = clean_orders(raw)
    assert_clean(clean)
    print(f"cleaned rows: {len(clean)} (assertions passed)")

    # ---------------- task 4: split, outliers, imputation ----------------
    train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    train, test, fences = flag_outliers(train, test)
    for df, name in ((train, "train.csv"), (test, "test.csv")):
        out = df.copy()
        out["order_ts"] = out["order_ts"].dt.strftime(TS_FMT)
        out.to_csv(DATA / name, index=False, lineterminator="\n")
    tr_imp, te_imp, imp_values = impute_train_test(train, test)
    for df, name in ((tr_imp, "train_imputed.csv"), (te_imp, "test_imputed.csv")):
        out = df.copy()
        out["order_ts"] = out["order_ts"].dt.strftime(TS_FMT)
        out.to_csv(DATA / name, index=False, lineterminator="\n")
    n_out_tr, n_out_te = int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())
    log.append({"step": "outlier flag", "description": f"is_value_outlier added (IQR fences from train: {fences['lower_fence']:.1f} .. {fences['upper_fence']:.1f}); rows kept",
                "rows": f"{len(train)} train / {len(test)} test", "missing_cells": f"{int(train[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())} train / {int(test[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())} test"})
    log.append({"step": "imputation", "description": "train medians (distance_km, prep_time_min, rider_load) + train mode (weather) applied to both",
                "rows": f"{len(tr_imp)} train / {len(te_imp)} test", "missing_cells": f"{int(tr_imp.isna().sum().sum())} train / {int(te_imp.isna().sum().sum())} test"})
    print(f"split: train {len(train)} / test {len(test)}; outliers flagged train {n_out_tr} / test {n_out_te}")
    print(f"imputation values (train only): {imp_values}; missing after imputation = 0")

    rep.h("1. Cleaning-step log")
    rep.p("Missing cells = total missing across `distance_km`, `prep_time_min`, `rider_load` and `weather`. "
          "The raw file is loaded with `keep_default_na=False, na_values=['']` so the text `NA` survives until step 2.")
    rep.table(pd.DataFrame(log))
    rep.p(f"**Cleaned row count: {len(clean):,}.** All task-3 assertions passed (no duplicates; city in exactly "
          f"{', '.join(CITIES)}; items >= 1; distance_km > 0 where present; every order_ts parsed and inside "
          f"{TS_MIN} .. {TS_MAX}; order_value_inr numeric).")

    rep.h("2. Split, outlier flags and imputation")
    rep.p(f"Stratified 80/20 split on `cancelled` with `random_state=42`: **{len(train):,} training rows, {len(test):,} test rows** "
          f"(cancel rate train {train.cancelled.mean():.4f}, test {test.cancelled.mean():.4f}). The split was made before any statistic below.")
    rep.table(pd.DataFrame([
        {"set": "train", "rows": len(train), "is_value_outlier = 1": n_out_tr, "share": n_out_tr / len(train)},
        {"set": "test", "rows": len(test), "is_value_outlier = 1": n_out_te, "share": n_out_te / len(test)},
    ]))
    rep.p(f"IQR fences learned on the training set: lower {fences['lower_fence']:.2f}, upper {fences['upper_fence']:.2f} INR. "
          "Flagged rows are kept unchanged (Part C needs the extreme baskets).")
    rep.table(pd.DataFrame([{"column": k, "fill value (train only)": v} for k, v in imp_values.items()]))
    rep.p("`data/train.csv` / `data/test.csv` keep their missing values (Part B imputes inside cross-validation); "
          "`data/train_imputed.csv` / `data/test_imputed.csv` have zero missing values (asserted).")

    # ---------------- task 5: merge + pandas tables ----------------
    rest = pd.read_csv(DATA / "restaurants.csv")
    cust = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])
    merged = tr_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
    n_left_r = int((merged["_merge_restaurant"] == "left_only").sum())
    n_left_c = int((merged["_merge_customer"] == "left_only").sum())
    assert n_left_r == 0 and n_left_c == 0, "unmatched rows in merge"
    print(f"merge: {len(merged)} rows, left_only restaurant={n_left_r}, customer={n_left_c}")

    cw = (merged.groupby(["city", "weather"])
          .agg(mean_delivery_time_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
               cancel_rate=("cancelled", "mean")).reset_index())
    pct60 = (merged.assign(late=merged.delivery_time_min > 60).groupby("city")["late"].mean() * 100).rename("pct_over_60").reset_index()

    rep.h("3. Merge and aggregate tables (imputed training set)")
    rep.p(f"Left joins with `indicator='_merge_restaurant'` then `indicator='_merge_customer'` (customers.city dropped first). "
          f"Rows: {len(merged):,}; `left_only` rows: restaurant {n_left_r}, customer {n_left_c}.")
    rep.table(cw)
    rep.table(pct60)

    # ---------------- task 6: NumPy recomputation ----------------
    eta = merged["delivery_time_min"].to_numpy(dtype=float)
    city = merged["city"].to_numpy(dtype=str)
    weather = merged["weather"].to_numpy(dtype=str)
    cities = np.array(sorted(CITIES))
    weathers = np.array(WEATHERS)
    cm = city[:, None] == cities[None, :]                       # (n, 5)
    wm = weather[:, None] == weathers[None, :]                  # (n, 3)
    pct_np = (cm & (eta > 60)[:, None]).sum(axis=0) / cm.sum(axis=0) * 100
    cell = cm[:, :, None] & wm[:, None, :]                      # (n, 5, 3)
    mat_np = (cell * eta[:, None, None]).sum(axis=0) / cell.sum(axis=0)

    pct_pd = pct60.set_index("city").loc[cities, "pct_over_60"].to_numpy()
    mat_pd = cw.pivot(index="city", columns="weather", values="mean_delivery_time_min").loc[cities, weathers].to_numpy()
    d1, d2 = float(np.max(np.abs(pct_np - pct_pd))), float(np.max(np.abs(mat_np - mat_pd)))
    assert d1 < 1e-6 and d2 < 1e-6
    print(f"numpy vs pandas max abs diff: pct>60 {d1:.2e}, 5x3 matrix {d2:.2e}")
    rep.h("4. NumPy recomputation (no row loops)")
    rep.p("Boolean masks `city[:, None] == cities` (n x 5) and `weather[:, None] == weathers` (n x 3) are combined by broadcasting into an "
          "n x 5 x 3 cube; sums along axis 0 give counts and totals.")
    rep.table(pd.DataFrame({"city": cities, "pct_over_60 (NumPy)": pct_np, "pct_over_60 (pandas)": pct_pd}))
    rep.table(pd.DataFrame(mat_np, columns=weathers).assign(city=cities)[["city", *weathers]])
    rep.p(f"Maximum absolute difference: per-city percentage **{d1:.2e}**, 5x3 matrix **{d2:.2e}** (both asserted < 1e-6).")

    # ---------------- task 7: EDA on training set ----------------
    rep.h("5. Exploratory analysis (training set only)")
    sk = []
    for col in ["delivery_time_min", "order_value_inr"]:
        x = train[col].dropna()
        sk.append({"column": col, "skew (raw)": float(stats.skew(x)), "skew (log)": float(stats.skew(np.log(x)))})
    rep.table(pd.DataFrame(sk))
    print("skewness:", {r["column"]: round(r["skew (raw)"], 3) for r in sk})
    rep.p(f"`order_value_inr` is extremely right-skewed ({sk[1]['skew (raw)']:.2f}) because of the injected very large baskets; the log transform "
          f"reduces the skew to {sk[1]['skew (log)']:.2f} (the extreme baskets still form a right tail). `delivery_time_min` is moderately right-skewed "
          f"({sk[0]['skew (raw)']:.2f}, gamma-shaped distance) and the log transform brings it to {sk[0]['skew (log)']:.2f}, i.e. roughly symmetric.")

    num = merged.select_dtypes("number").drop(columns=["order_id", "customer_id", "restaurant_id", "delivery_time_min"])
    corr = num.corrwith(merged["delivery_time_min"]).dropna().sort_values(key=np.abs, ascending=False)
    top3 = corr.head(3)
    rep.p("Top three numeric features by absolute Pearson correlation with `delivery_time_min` (merged, imputed training set):")
    rep.table(pd.DataFrame({"feature": top3.index, "pearson_r": top3.values}))
    print("top-3 correlations:", {k: round(v, 3) for k, v in top3.items()})

    dedup = raw.drop_duplicates()
    ts_s = dedup["order_ts"].astype(str).str.strip()
    n_dayfirst = int(ts_s.str.match(r"^\d{2}/\d{2}/\d{4}").sum())
    c_s = dedup["city"].astype(str)
    n_city = int((~c_s.isin(CITIES)).sum())
    n_txt = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
    n_items0 = int((dedup["items"] == 0).sum())
    n_neg = int((dedup["distance_km"] < 0).sum())
    n_nan = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
    n_na_txt = int((dedup["weather"] == "NA").sum())
    parsed = parse_order_ts(dedup["order_ts"])
    n_out = int((~parsed.between(TS_MIN, TS_MAX)).sum())
    n_future = int((parsed > pd.Timestamp.now()).sum())
    dq = pd.DataFrame([
        {"dimension": "accuracy", "defect found": "items = 0 (impossible) and distance_km = -1.0 (negative)",
         "rows affected": f"{n_items0} + {n_neg} = {n_items0 + n_neg}", "fixed by": "step 4 (rows removed)"},
        {"dimension": "completeness", "defect found": "empty cells in distance_km / prep_time_min / rider_load; weather stored as the text 'NA'",
         "rows affected": f"{n_nan} empty cells + {n_na_txt} 'NA' texts", "fixed by": "step 2 ('NA' -> missing); values imputed after split (train medians/mode)"},
        {"dimension": "consistency", "defect found": "two date formats; city case/space/'Bangalore' variants; order value stored as 'INR 1,240' text",
         "rows affected": f"{n_dayfirst} day-first dates; {n_city} city variants; {n_txt} text values", "fixed by": "step 2 (city), step 3 (dates, values)"},
        {"dimension": "timeliness", "defect found": "timestamps outside 2026-01-01..2026-04-30 or in the future",
         "rows affected": f"none found, {n_out} rows outside window, {n_future} in the future", "fixed by": "n/a (asserted after step 3)"},
    ])
    rep.p("Data-quality table (counts on the raw file after exact duplicates are removed, so each defect is counted once):")
    rep.table(dq)

    # ---------------- task 8: hypothesis tests on imputed training set ----------------
    rep.h("6. Hypothesis tests (imputed training set, alpha = 0.05)")
    alpha = 0.05
    clear = tr_imp.loc[tr_imp.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
    rain = tr_imp.loc[tr_imp.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
    sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
    normal = sw_c.pvalue > alpha and sw_r.pvalue > alpha
    if normal:
        t = stats.ttest_ind(rain, clear, equal_var=False)
        test_name, stat, p = "Welch two-sample t-test", t.statistic, t.pvalue
    else:
        u = stats.mannwhitneyu(rain, clear, alternative="two-sided")
        test_name, stat, p = "Mann-Whitney U", u.statistic, u.pvalue
    print(f"Shapiro clear p={sw_c.pvalue:.3g}, rain p={sw_r.pvalue:.3g} -> {test_name}: stat={stat:.3f}, p={p:.3g}")
    rep.h("Test 1 - delivery time, clear vs rain", 3)
    rep.table(pd.DataFrame([
        {"sample (n=500, seed 42)": "clear", "mean": clear.mean(), "Shapiro W": sw_c.statistic, "Shapiro p": sw_c.pvalue},
        {"sample (n=500, seed 42)": "rain", "mean": rain.mean(), "Shapiro W": sw_r.statistic, "Shapiro p": sw_r.pvalue},
    ]), floatfmt=".4g")
    rep.p(f"Normality: {'both p > 0.05, normality not rejected, so a t-test is appropriate' if normal else 'at least one Shapiro-Wilk p < 0.05, so normality is rejected and the rank-based Mann-Whitney U test is used instead of the t-test'}.")
    rep.table(pd.DataFrame([{"H0": "delivery-time distributions (location) are equal for clear and rain",
                             "H1": "they differ", "test": test_name, "statistic": stat, "p-value": p, "alpha": alpha,
                             "decision": "reject H0" if p < alpha else "fail to reject H0"}]), floatfmt=".4g")
    rep.p(f"Business decision: {'rain orders take measurably longer than clear-weather orders, so the ETA must account for weather.' if p < alpha else 'no evidence that rain changes delivery time.'}")

    groups = [tr_imp.loc[tr_imp.city == c, "delivery_time_min"] for c in sorted(CITIES)]
    if normal:
        r = stats.f_oneway(*groups); name2 = "one-way ANOVA"
    else:
        r = stats.kruskal(*groups); name2 = "Kruskal-Wallis H"
    print(f"{name2} across cities: stat={r.statistic:.3f}, p={r.pvalue:.3g}")
    rep.h("Test 2 - delivery time across five cities", 3)
    rep.p(f"Because test 1 rejected normality, the {name2} test is used." if not normal else "Normality held, so one-way ANOVA is used.")
    rep.table(pd.DataFrame([{"H0": "delivery time has the same distribution in all five cities", "H1": "at least one city differs",
                             "test": name2, "statistic": r.statistic, "p-value": r.pvalue, "alpha": alpha,
                             "decision": "reject H0" if r.pvalue < alpha else "fail to reject H0"}]), floatfmt=".4g")
    rep.p("Business meaning: " + ("delivery times differ by city, so city-specific ETA calibration or staffing is justified." if r.pvalue < alpha
          else "no city is systematically slower; one national ETA model without city adjustments is defensible, and city differences in the tables above are sampling noise."))

    obs = pd.crosstab(tr_imp.payment_mode, tr_imp.cancelled)
    chi2, p3, dof, exp = stats.chi2_contingency(obs)
    expdf = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    print(f"chi-square payment_mode x cancelled: chi2={chi2:.3f}, dof={dof}, p={p3:.3g}")
    rep.h("Test 3 - payment mode vs cancellation (chi-square independence)", 3)
    rep.p("Observed frequencies:")
    rep.table(obs.rename(columns={0: "completed (0)", 1: "cancelled (1)"}), index=True)
    rep.p("Expected frequencies under independence:")
    rep.table(expdf.rename(columns={0: "completed (0)", 1: "cancelled (1)"}), index=True, floatfmt=".1f")
    rep.table(pd.DataFrame([{"H0": "payment mode and cancellation are independent", "H1": "they are associated", "test": "chi-square",
                             "statistic": chi2, "dof": dof, "p-value": p3, "alpha": alpha,
                             "decision": "reject H0" if p3 < alpha else "fail to reject H0"}]), floatfmt=".4g")
    rates = tr_imp.groupby("payment_mode").cancelled.mean().sort_values(ascending=False)
    rep.table(rates.rename("cancel rate").reset_index())
    rep.p(("Business decision: cancellation rates differ by payment mode "
           f"(highest: {rates.index[0]} at {rates.iloc[0]:.1%}, lowest: {rates.index[-1]} at {rates.iloc[-1]:.1%}), so payment mode is a useful risk signal. "
           if p3 < alpha else "Business decision: no evidence that cancellation depends on payment mode. ") +
          "Even a significant association does not prove causation: customers who choose a payment mode may differ in other ways (basket size, distance, "
          "intent) that themselves drive cancellation, and no intervention was randomised.")

    x = tr_imp["delivery_time_min"]
    n, xbar, s = len(x), x.mean(), x.std(ddof=1)
    half = 1.96 * s / np.sqrt(n)
    print(f"95% CI mean delivery time: {xbar:.3f} +/- {half:.3f}")
    rep.h("Test 4 - 95% confidence interval of mean delivery time", 3)
    rep.table(pd.DataFrame([{"n": n, "mean": xbar, "std (s)": s, "half-width 1.96 s / sqrt(n)": half,
                             "CI lower": xbar - half, "CI upper": xbar + half}]))
    rep.p("Interpretation: if we repeated the sampling many times, 95 percent of intervals built this way would contain the true mean delivery time; "
          "it is a statement about the procedure, not a 95 percent probability for this one interval, and not a range for individual orders.")
    rep.p("Type I error (test 1): concluding that rain changes delivery time when in reality it does not (e.g. adding an unnecessary rain buffer to ETAs). "
          "Type II error (test 1): concluding there is no rain effect when there really is one (ETAs would then be systematically too optimistic in rain).")
    rep.save()


if __name__ == "__main__":
    main()
