"""Part C: customer segmentation, anomaly detection and item-based collaborative filtering.

Run: PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import iqr_fences
from src.common import DATA, SEED, Report, set_seeds

BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
ANOM_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]


def dunn_index(D: np.ndarray, labels: np.ndarray) -> float:
    same = labels[:, None] == labels[None, :]
    max_intra = D[same].max()
    min_inter = D[~same].min()
    return float(min_inter / max_intra)


def score(flags: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((flags & truth).sum())
    n = int(flags.sum())
    p = tp / n if n else 0.0
    r = tp / truth.sum()
    return {"flagged": n, "true_positives": tp, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def name_segment(z: pd.Series):
    """Business name + action from the segment's standardised centroid."""
    if z["late_night_share"] > 0.5 and z["avg_order_value_inr"] > 0.5:
        return ("Late-night premium spenders",
                "Extend late-night restaurant coverage and rider supply after 11 pm; promote premium/party menus instead of discounts.")
    if z["monthly_orders"] > 0.5 and z["promo_share"] > 0.5:
        return ("Frequent deal-seeking regulars",
                "Move them from one-off promo codes to a subscription (Gold) with free delivery, cutting per-order discount cost while keeping frequency.")
    if z["monthly_orders"] < 0 and z["avg_order_value_inr"] < 0:
        return ("Occasional budget orderers",
                "Win-back nudges with a time-boxed first-order-of-the-month offer and value combos to lift frequency.")
    top = z.abs().idxmax()
    return (f"Segment driven by {top}", "Run a targeted A/B test on the dominant behaviour before committing budget.")


def predict_item_based(u_idx, i_idx, R_mask, C, S, user_mean, global_mean, k=10):
    """mean_u + sum(sim * centred) / sum(|sim|) over the <=k most similar positively-similar rated items."""
    if np.isnan(user_mean[u_idx]):
        return global_mean
    rated = np.flatnonzero(R_mask[u_idx])
    sims = S[i_idx, rated]
    keep = sims > 0
    rated, sims = rated[keep], sims[keep]
    if len(rated) == 0:
        return float(user_mean[u_idx])
    order = np.lexsort((rated, -sims))[:k]  # highest similarity first, ties -> smaller restaurant index
    rated, sims = rated[order], sims[order]
    return float(user_mean[u_idx] + (sims * C[u_idx, rated]).sum() / np.abs(sims).sum())


def fit_cf(ratings: pd.DataFrame, n_users: int, n_items: int):
    R = np.zeros((n_users, n_items))
    M = np.zeros((n_users, n_items), dtype=bool)
    R[ratings.user_id - 1, ratings.restaurant_id - 1] = ratings.rating
    M[ratings.user_id - 1, ratings.restaurant_id - 1] = True
    cnt = M.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        user_mean = np.where(cnt > 0, R.sum(1) / cnt, np.nan)
    C = np.where(M, R - np.nan_to_num(user_mean)[:, None], 0.0)
    norms = np.linalg.norm(C, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = (C.T @ C) / np.outer(norms, norms)
    S = np.nan_to_num(S)
    np.fill_diagonal(S, 0.0)
    return M, C, S, user_mean, float(ratings.rating.mean())


def main():
    set_seeds()
    rep = Report("partC_customer_intelligence.md", "Part C - Segmentation, anomaly detection and recommendation")

    # ---------------- task 1: K-Means ----------------
    cust = pd.read_csv(DATA / "customers.csv")
    scaler = StandardScaler().fit(cust[BEHAVIOUR])
    Z = scaler.transform(cust[BEHAVIOUR])
    D = cdist(Z, Z)
    krows, fits = [], {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        fits[k] = km
        krows.append({"K": k, "WCSS (inertia)": km.inertia_, "Dunn index": dunn_index(D, km.labels_)})
    kdf = pd.DataFrame(krows)
    w = kdf["WCSS (inertia)"].to_numpy()
    drops = -np.diff(w)                        # drop from K to K+1
    kdf["WCSS drop to next K"] = np.append(drops, np.nan)
    curvature = drops[:-1] - drops[1:]         # second difference, indexed by K = 3..7
    elbow_k = int(np.argmax(curvature) + 3)
    dunn_k = int(kdf.loc[kdf["Dunn index"].idxmax(), "K"])
    chosen_k = elbow_k
    print(f"elbow K={elbow_k}, max-Dunn K={dunn_k}, chosen K={chosen_k}")
    rep.h("1. Segmentation - K-Means on standardised behaviour (n_init=10, seed 42)")
    rep.table(kdf)
    rep.p(f"Elbow: the WCSS drop from K-1 to K is large up to K = {elbow_k} and the curve flattens afterwards (largest second difference at K = {elbow_k}). "
          f"The Dunn index (min between-cluster point distance / max within-cluster diameter, computed from the full 1,800 x 1,800 distance matrix) "
          f"is highest at K = {dunn_k}. " +
          (f"Both criteria agree, so **K = {chosen_k}**." if elbow_k == dunn_k else
           f"The criteria disagree; Dunn on raw points is driven by a single closest pair and a single widest cluster, so it is noisy, while the elbow "
           f"reflects all points. **K = {chosen_k}** is chosen from the elbow; its Dunn value ({kdf.loc[kdf.K == chosen_k, 'Dunn index'].iloc[0]:.4f}) is "
           "noted as weak separation at the cluster edges."))

    # ---------------- task 2: profiles + PCA ----------------
    km = fits[chosen_k]
    cust["segment"] = km.labels_
    prof = cust.groupby("segment")[BEHAVIOUR].mean()
    prof.insert(0, "size", cust.segment.value_counts().sort_index())
    zc = pd.DataFrame(km.cluster_centers_, columns=BEHAVIOUR)
    named = [name_segment(zc.loc[s]) for s in prof.index]
    prof["business name"] = [n for n, _ in named]
    prof["recommended action"] = [a for _, a in named]
    rep.h(f"2. Segment profiles (K = {chosen_k}, unscaled means)")
    rep.table(prof, index=True, floatfmt=".3f")
    pca = PCA().fit(Z)
    evr = pca.explained_variance_ratio_
    n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
    assert abs(evr.sum() - 1) < 1e-6
    cent2 = pca.transform(km.cluster_centers_)[:, :2]
    print(f"PCA explained variance ratio {np.round(evr, 4).tolist()}; components for 95% = {n95}")
    rep.p("PCA on the four standardised features:")
    rep.table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr, "cumulative": np.cumsum(evr)}))
    rep.p(f"Sum of ratios = {evr.sum():.6f}. Components needed for 95 percent of variance: **{n95}**.")
    rep.table(pd.DataFrame({"segment": prof.index, "business name": prof["business name"].values, "PC1": cent2[:, 0], "PC2": cent2[:, 1]}))
    rep.p("Limitation: PCA only captures linear structure and maximises variance, not cluster separation, so two segments that differ along a "
          "low-variance direction can overlap in the 2-D view. With only four features, components mix all of them, so the axes are harder to "
          f"explain to marketing than the original columns and dropping to two components discards {1 - evr[:2].sum():.0%} of the variance.")

    # ---------------- task 3/4: anomalies ----------------
    orders = pd.concat([pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")], ignore_index=True)
    for c in ANOM_FEATURES:
        orders[c] = orders[c].fillna(orders[c].median())
    truth_ids = set(pd.read_csv(DATA / "anomaly_truth.csv").order_id)
    truth = orders.order_id.isin(truth_ids).to_numpy()
    v = orders.order_value_inr.to_numpy()
    z_flags = np.abs((v - v.mean()) / v.std()) > 3
    lo, hi = iqr_fences(orders.order_value_inr)
    iqr_flags = (v < lo) | (v > hi)
    results = [{"method": "z-score |z| > 3 (order_value_inr)", **score(z_flags, truth)},
               {"method": f"IQR rule (order_value_inr; fences {lo:.0f}..{hi:.0f})", **score(iqr_flags, truth)}]
    sens = []
    for c in (0.005, 0.01, 0.02):
        iso = IsolationForest(contamination=c, random_state=SEED).fit(orders[ANOM_FEATURES])
        f = iso.predict(orders[ANOM_FEATURES]) == -1
        sens.append({"contamination": c, **score(f, truth)})
        if c == 0.01:
            results.append({"method": "Isolation forest (contamination 0.01, 5 features)", **score(f, truth)})
    res = pd.DataFrame(results)
    sens = pd.DataFrame(sens)
    print(res[["method", "flagged", "true_positives", "precision", "recall", "f1"]].to_string(index=False))
    rep.h("3. Anomaly detection (cleaned orders, train + test, missing numerics median-imputed)")
    rep.p(f"{len(orders):,} cleaned orders; {int(truth.sum())} of the 120 injected anomalies survived cleaning "
          f"({120 - int(truth.sum())} were among rows removed by cleaning step 4). Scores are against `anomaly_truth.csv`.")
    rep.table(res)
    rep.h("4. Sensitivity and limits", 2)
    rep.table(sens)
    skew_v = float(stats.skew(pd.read_csv(DATA / "train.csv").order_value_inr))
    best = res.loc[res.f1.idxmax()]
    rep.p(f"""**Deployment choice: {best['method'].split(' (')[0]}** - best F1 ({best['f1']:.3f}) in my table. A z-score rule fails on strongly
skewed data (mean and SD are poor centre and scale) and when many extreme values inflate the SD and shift the mean, masking themselves
below |z| = 3. Both conditions are present here: training skewness of order_value_inr is {skew_v:.2f} (Part A) and the ~1 percent injected
baskets inflate the SD. It still works only because these anomalies are extremely far out (INR 14,000+ against a median of a few hundred);
a larger share of extremes would mask them. The isolation forest is the robust fallback, but its recall is capped by the contamination setting.""")

    # ---------------- task 5: item-based CF ----------------
    ratings = pd.read_csv(DATA / "interactions.csv")
    n_users, n_items = 3000, 80
    sparsity = 1 - len(ratings) / (n_users * n_items)
    obs_users = ratings.user_id.nunique()
    tr, te = train_test_split(ratings, test_size=0.2, random_state=SEED)
    M, C, S, umean, gmean = fit_cf(tr, n_users, n_items)
    pred_cf = np.array([predict_item_based(u - 1, i - 1, M, C, S, umean, gmean) for u, i in zip(te.user_id, te.restaurant_id)])
    rmse_g = float(np.sqrt(((te.rating - gmean) ** 2).mean()))
    rmse_cf = float(np.sqrt(((te.rating - pred_cf) ** 2).mean()))
    print(f"sparsity {sparsity:.4f}; RMSE global-mean {rmse_g:.4f}, item-based {rmse_cf:.4f}")
    rep.h("5. Item-based collaborative filtering")
    rep.p(f"`interactions.csv`: {len(ratings):,} ratings, {obs_users:,} of 3,000 panel users, {n_items} restaurants. "
          f"Sparsity = 1 - {len(ratings):,} / (3,000 x 80) = **{sparsity:.4f}** ({1 - len(ratings) / (obs_users * n_items):.4f} over the observed users).")
    rep.p("Hold-out: 20 percent of ratings (`train_test_split`, seed 42). User means and item-item cosine similarities (between mean-centred restaurant columns, "
          "unrated = 0) are fitted on the 80 percent only. Prediction for (u, i): neighbours = restaurants u rated in training with similarity to i > 0; keep "
          "at most the 10 most similar (ties -> smaller restaurant_id); prediction = mean_u + sum(sim x centred rating) / sum(|sim|); no neighbour -> mean_u; "
          "no training rating -> global training mean.")
    rep.table(pd.DataFrame([{"predictor": "global training mean", "test RMSE": rmse_g}, {"predictor": "item-based CF (k <= 10)", "test RMSE": rmse_cf}]))
    rep.p(f"The item-based predictor is **{'lower' if rmse_cf < rmse_g else 'higher'}** ({rmse_cf:.3f} vs {rmse_g:.3f}). Even at {sparsity:.1%} sparsity each "
          f"restaurant column still has about {len(tr) / n_items:.0f} training ratings, enough to estimate stable item-item similarities, and the taste groups "
          "make similar restaurants co-rated consistently; the global mean ignores both the user's own bias and their taste group.")
    M2, C2, S2, um2, gm2 = fit_cf(ratings, n_users, n_items)
    recs = []
    for u in (1, 2, 3):
        cand = [i for i in range(n_items) if not M2[u - 1, i]]
        preds = [(i + 1, predict_item_based(u - 1, i, M2, C2, S2, um2, gm2)) for i in cand]
        top = sorted(preds, key=lambda t: (-round(t[1], 6), t[0]))[:5]
        print(f"user {u}: {[r for r, _ in top]}")
        recs.append({"user_id": u, "ratings given": int(M2[u - 1].sum()), "user mean": um2[u - 1],
                     "top-5 restaurant_id (predicted rating)": ", ".join(f"{r} ({p:.3f})" for r, p in top)})
    rep.p("Top-5 recommendations after refitting on all ratings (already-rated restaurants excluded; ordered by predicted rating rounded to 6 decimals, ties -> smaller id):")
    rep.table(pd.DataFrame(recs))
    rep.save()


if __name__ == "__main__":
    main()
