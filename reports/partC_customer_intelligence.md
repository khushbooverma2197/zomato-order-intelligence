# Part C - Segmentation, anomaly detection and recommendation


## 1. Segmentation - K-Means on standardised behaviour (n_init=10, seed 42)

| K | WCSS (inertia) | Dunn index | WCSS drop to next K |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 | 2686.3999 |
| 3 | 900.6426 | 0.3342 | 88.8521 |
| 4 | 811.7905 | 0.0108 | 70.0392 |
| 5 | 741.7513 | 0.0138 | 39.6027 |
| 6 | 702.1487 | 0.0282 | 34.9356 |
| 7 | 667.2131 | 0.0282 |  |

Elbow: the WCSS drop from K-1 to K is large up to K = 3 and the curve flattens afterwards (largest second difference at K = 3). The Dunn index (min between-cluster point distance / max within-cluster diameter, computed from the full 1,800 x 1,800 distance matrix) is highest at K = 3. Both criteria agree, so **K = 3**.


## 2. Segment profiles (K = 3, unscaled means)

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Late-night premium spenders | Extend late-night restaurant coverage and rider supply after 11 pm; promote premium/party menus instead of discounts. |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Occasional budget orderers | Win-back nudges with a time-boxed first-order-of-the-month offer and value combos to lift frequency. |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Frequent deal-seeking regulars | Move them from one-off promo codes to a subscription (Gold) with free delivery, cutting per-order discount cost while keeping frequency. |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of ratios = 1.000000. Components needed for 95 percent of variance: **3**.

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium spenders | 1.4340 | 2.2305 |
| 1 | Occasional budget orderers | -1.5106 | 0.0398 |
| 2 | Frequent deal-seeking regulars | 1.2697 | -1.2700 |

Limitation: PCA only captures linear structure and maximises variance, not cluster separation, so two segments that differ along a low-variance direction can overlap in the 2-D view. With only four features, components mix all of them, so the axes are harder to explain to marketing than the original columns and dropping to two components discards 6% of the variance.


## 3. Anomaly detection (cleaned orders, train + test, missing numerics median-imputed)

11,960 cleaned orders; 120 of the 120 injected anomalies survived cleaning (0 were among rows removed by cleaning step 4). Scores are against `anomaly_truth.csv`.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order_value_inr; fences -584..2052) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (contamination 0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |


## 4. Sensitivity and limits

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment choice: z-score |z| > 3** - best F1 (1.000) in my table. A z-score rule fails on strongly
skewed data (mean and SD are poor centre and scale) and when many extreme values inflate the SD and shift the mean, masking themselves
below |z| = 3. Both conditions are present here: training skewness of order_value_inr is 10.58 (Part A) and the ~1 percent injected
baskets inflate the SD. It still works only because these anomalies are extremely far out (INR 14,000+ against a median of a few hundred);
a larger share of extremes would mask them. The isolation forest is the robust fallback, but its recall is capped by the contamination setting.


## 5. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings, 2,996 of 3,000 panel users, 80 restaurants. Sparsity = 1 - 19,694 / (3,000 x 80) = **0.9179** (0.9178 over the observed users).

Hold-out: 20 percent of ratings (`train_test_split`, seed 42). User means and item-item cosine similarities (between mean-centred restaurant columns, unrated = 0) are fitted on the 80 percent only. Prediction for (u, i): neighbours = restaurants u rated in training with similarity to i > 0; keep at most the 10 most similar (ties -> smaller restaurant_id); prediction = mean_u + sum(sim x centred rating) / sum(|sim|); no neighbour -> mean_u; no training rating -> global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF (k <= 10) | 1.0055 |

The item-based predictor is **lower** (1.005 vs 1.175). Even at 91.8% sparsity each restaurant column still has about 197 training ratings, enough to estimate stable item-item similarities, and the taste groups make similar restaurants co-rated consistently; the global mean ignores both the user's own bias and their taste group.

Top-5 recommendations after refitting on all ratings (already-rated restaurants excluded; ordered by predicted rating rounded to 6 decimals, ties -> smaller id):

| user_id | ratings given | user mean | top-5 restaurant_id (predicted rating) |
|---|---|---|---|
| 1 | 7 | 2.1429 | 71 (2.469), 58 (2.344), 56 (2.289), 46 (2.282), 6 (2.279) |
| 2 | 6 | 3.0000 | 42 (4.782), 68 (4.724), 10 (4.699), 8 (4.680), 59 (4.645) |
| 3 | 3 | 2.6667 | 1 (4.000), 11 (4.000), 12 (4.000), 13 (4.000), 14 (4.000) |
