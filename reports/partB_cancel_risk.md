# Part B Stage 2 - Cancellation-risk classifier


## 1. Framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled before delivery). Prediction is made at order time.

| set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

'Never cancelled' dummy accuracy on test: **0.9344**. No-skill precision-recall AUC = positive rate = **0.0656**.

Accuracy is misleading because a model that never flags anything already scores about 93 percent while catching zero cancellations. ROC-AUC is dominated by the huge pool of true negatives (a small false-positive rate still means many wasted calls), whereas precision-recall AUC focuses on how well the rare positives are found and how clean the flags are, which is what the operations team pays for.


## 2. Leakage audit with evidence

A plain logistic regression **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **0.9978** - too good to be true. `refund_issued` is written after the outcome (every cancelled order gets a refund), and `delivery_time_min` exists only once the order has been delivered. Neither is known when the order is placed, so both are removed; everything below uses the leak-free feature set of Stage 1.

| column | decision / reason | availability at order time |
|---|---|---|
| order_id | identifier; no causal information, would let a model memorise rows | order time: same decision as Stage 1 |
| customer_id | identifier; high-cardinality, personal (quasi-)identifier, not needed | order time: same decision as Stage 1 |
| restaurant_id | raw id replaced by restaurant attributes (joined) and a training-set frequency encoding | order time: same decision as Stage 1 |
| order_ts | raw timestamp replaced by hour, cyclical hour and peak flag | order time: same decision as Stage 1 |
| delivery_time_min | Stage 1 target; recorded after delivery, so also a leak for Stage 2 | order time: not available |
| cancelled | Stage 2 target; outcome known only after the order ends | order time: not available |
| refund_issued | recorded after the order outcome (1 for every cancelled order) - direct target leak | order time: not available |
| prep_time_min | EXCLUDED: realised kitchen time of this order, only known when the food is ready, i.e. after the ETA is shown; the restaurant's historical avg_prep_min (restaurants.csv) is used instead | order time: same decision as Stage 1 |
| rider_load | KEPT (listed for the decision): number of orders already assigned to the rider is known by dispatch at order time | order time: same decision as Stage 1 |
| is_value_outlier | Part A audit flag derived from order_value_inr; redundant with the raw value | order time: same decision as Stage 1 |

`prep_time_min` stays excluded (the realised prep time is not known when the order is placed); `rider_load` stays in (known to dispatch at order time).


## 3. Logistic regression

Default settings (only `max_iter` raised to 1000 for convergence), threshold 0.5, test set:

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 2229 | 6 |
| actual 1 (cancelled) | 142 | 15 |

| quantity | hand (from cells) | sklearn |
|---|---|---|
| precision | 0.7143 | 0.7143 |
| recall | 0.0955 | 0.0955 |
| F1 | 0.1685 | 0.1685 |

Hand formulas `TP/(TP+FP)`, `TP/(TP+FN)`, `2PR/(P+R)` equal the library values (asserted to 1e-12).

Class prediction versus predicted probability for five test orders (`predict` is simply `predict_proba >= 0.5`, which throws away the ranking information):

| order_id | predict_proba(cancel) | predict | actual |
|---|---|---|---|
| 108498 | 0.8136 | 1 | 1 |
| 106784 | 0.7660 | 1 | 1 |
| 105474 | 0.0358 | 0 | 0 |
| 100527 | 0.0002 | 0 | 0 |
| 107441 | 0.0001 | 0 | 0 |

With `class_weight='balanced'` (weights inversely proportional to class frequency):

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1660 | 575 |
| actual 1 (cancelled) | 42 | 115 |

| model | precision | recall | f1 |
|---|---|---|---|
| LR default @0.5 | 0.7143 | 0.0955 | 0.1685 |
| LR balanced @0.5 | 0.1667 | 0.7325 | 0.2715 |

Class weights move the effective threshold: recall jumps while precision falls. Neither 0.5 rule is cost-optimal; see section 6.


## 4. Imbalance strategies - stratified 5-fold CV (shuffle, random_state=42, identical folds)

XGBoost `scale_pos_weight` = negatives / positives in training labels = 14.284. SMOTE runs as a step of an `imblearn.pipeline.Pipeline` (`features -> prep -> sampler(SMOTE) -> model`), so it is applied only when the pipeline is fitted on a training fold; imblearn samplers are skipped by `predict`, so validation folds and the test set are never oversampled. Precision / recall / F1 are at the 0.5 threshold.

| approach | cv_precision | cv_recall | cv_f1 | cv_pr_auc | cv_roc_auc | cv_pr_auc_std |
|---|---|---|---|---|---|---|
| (e) XGBoost scale_pos_weight | 0.1727 | 0.6135 | 0.2694 | 0.2615 | 0.7726 | 0.0303 |
| (a) LR default | 0.5164 | 0.0527 | 0.0950 | 0.2603 | 0.7790 | 0.0349 |
| (d) RandomForest class_weight=balanced | 0.2022 | 0.5430 | 0.2944 | 0.2593 | 0.7762 | 0.0413 |
| (c) LR + SMOTE (train folds only) | 0.1526 | 0.6822 | 0.2494 | 0.2482 | 0.7740 | 0.0311 |
| (b) LR class_weight=balanced | 0.1507 | 0.6806 | 0.2467 | 0.2469 | 0.7763 | 0.0301 |

**Chosen approach: (e) XGBoost scale_pos_weight** (highest mean CV PR-AUC). The gap to the runner-up ((a) LR default) is 0.0012, smaller than one fold standard deviation (0.0303): this is a statistical near-tie, and the choice follows the stated criterion only.


## 5. Interpretable tree and pruning

| tree | depth | leaves | train PR-AUC | test PR-AUC | gap |
|---|---|---|---|---|---|
| unpruned (no depth limit) | 21 | 742 | 1.0000 | 0.0857 | 0.9143 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2041 | -0.0008 |

Pruning shrinks the train-test gap from 0.914 to -0.001: the unpruned tree memorises the training set (train PR-AUC ~1) and generalises poorly. Root Gini by hand 1 - (p0^2 + p1^2) = **0.1222916096**, library `tree_.impurity[0]` = **0.1222916096** (asserted equal within 1e-9). Pruned tree rules (numeric features are standardised):

```text
|--- num__distance_km <= 1.517
|   |--- cat__payment_mode_cod <= 0.500
|   |   |--- num__order_value_inr <= 0.021
|   |   |   |--- num__rider_load <= 0.361
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.361
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.021
|   |   |   |--- num__rider_load <= 1.073
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.073
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.500
|   |   |--- num__rider_load <= 1.784
|   |   |   |--- num__order_value_inr <= 0.049
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.049
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.784
|   |   |   |--- class: 0
|--- num__distance_km >  1.517
|   |--- num__rider_load <= 0.361
|   |   |--- cat__payment_mode_cod <= 0.500
|   |   |   |--- num__order_value_inr <= -0.001
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.001
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.500
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.361
|   |   |--- num__order_value_inr <= -0.161
|   |   |   |--- num__avg_prep_min <= 0.052
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.052
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.161
|   |   |   |--- num__hour_cos <= -1.082
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.082
|   |   |   |   |--- class: 0
```


## 6. Threshold tuning by business cost

Cost = (120 x FN + 15 x FP) / orders x 1000 (INR per 1,000 orders). Swept 0.05..0.95 (step 0.01) on **out-of-fold** probabilities of (e) XGBoost scale_pos_weight over the training set (same stratified folds). Every 5th threshold shown:

| threshold | cost_inr_per_1000 | recall | precision | f1 |
|---|---|---|---|---|
| 0.0500 | 13087.3746 | 0.9904 | 0.0695 | 0.1299 |
| 0.1000 | 11618.4156 | 0.9601 | 0.0769 | 0.1425 |
| 0.1500 | 10273.3069 | 0.9201 | 0.0856 | 0.1566 |
| 0.2000 | 9146.1120 | 0.8802 | 0.0952 | 0.1719 |
| 0.2500 | 8103.5744 | 0.8466 | 0.1075 | 0.1908 |
| 0.3000 | 7357.3370 | 0.8035 | 0.1194 | 0.2079 |
| 0.3500 | 6918.3737 | 0.7476 | 0.1294 | 0.2206 |
| 0.4000 | 6507.6296 | 0.6997 | 0.1420 | 0.2361 |
| 0.4500 | 6148.6204 | 0.6613 | 0.1568 | 0.2535 |
| 0.5000 | 5918.1647 | 0.6134 | 0.1727 | 0.2696 |
| 0.5500 | 5849.1848 | 0.5511 | 0.1887 | 0.2812 |
| 0.6000 | 5831.9398 | 0.4872 | 0.2093 | 0.2928 |
| 0.6500 | 5932.2742 | 0.4233 | 0.2283 | 0.2966 |
| 0.7000 | 5957.3579 | 0.3674 | 0.2668 | 0.3091 |
| 0.7500 | 6082.7759 | 0.3099 | 0.3139 | 0.3119 |
| 0.8000 | 6452.7592 | 0.2236 | 0.3804 | 0.2817 |
| 0.8500 | 6995.1923 | 0.1310 | 0.4271 | 0.2005 |
| 0.9000 | 7435.7232 | 0.0591 | 0.5441 | 0.1066 |
| 0.9500 | 7844.8997 | 0.0016 | 0.2000 | 0.0032 |

**Chosen threshold t* = 0.62** (lowest OOF cost 5799.0 INR / 1,000). Applied unchanged to the test set:

| rule | threshold | cost_inr_per_1000 | recall | precision | f1 |
|---|---|---|---|---|---|
| cost-optimal t* = 0.62 | 0.6200 | 5625.0000 | 0.5159 | 0.2189 | 0.3074 |
| default 0.5 | 0.5000 | 5568.5619 | 0.6688 | 0.1820 | 0.2861 |

Confusion matrix at t* = 0.62 (test):

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1946 | 289 |
| actual 1 (cancelled) | 76 | 81 |

Confusion matrix at 0.5 (test):

| index | pred 0 | pred 1 |
|---|---|---|
| actual 0 (completed) | 1763 | 472 |
| actual 1 (cancelled) | 52 | 105 |

For calibrated probabilities the break-even flag probability would be 15 / (120 + 15) = 0.111, far below 0.5. The chosen model is trained with class re-weighting / resampling, so its scores are inflated towards the positive class (training behaves as if cancellations were ~50 percent of orders); the cost sweep correctly moves the threshold up to 0.62 to undo that shift. This is why the threshold must be chosen by cost on out-of-fold scores of the exact model, never assumed. On the test set t* is 56 INR per 1,000 orders more expensive than 0.5; the two thresholds are close on this scale and the small reversal on test is within sampling noise (only 157 test positives).


## 7. Explanation with SHAP (XGBoost, TreeExplainer)

Model explained: the chosen XGBoost pipeline.

| feature | mean |SHAP| (log-odds, test) |
|---|---|
| num__rider_load | 0.5024 |
| num__order_value_inr | 0.4431 |
| num__distance_km | 0.4346 |
| cat__payment_mode_cod | 0.4315 |
| num__promo_used | 0.2627 |

| order | p(cancel) | base value | contrib 1 | contrib 2 | contrib 3 | base + sum(SHAP) | raw margin |
|---|---|---|---|---|---|---|---|
| highest risk (order_id 107570) | 0.9587 | 0.1205 | num__distance_km +0.849 | cat__weather_heavy_rain +0.836 | cat__payment_mode_cod +0.552 | 3.1458 | 3.1458 |
| median risk (order_id 101809) | 0.2656 | 0.1205 | cat__payment_mode_cod -0.379 | num__avg_prep_min -0.328 | num__rider_load -0.185 | -1.0170 | -1.0170 |
| lowest risk (order_id 100533) | 0.0053 | 0.1205 | num__order_value_inr -1.748 | num__rider_load -1.020 | num__rest_rating -0.854 | -5.2293 | -5.2293 |

Additivity `base value + sum(SHAP) == predict(X, output_margin=True)` asserted within 1e-4 for all three orders. Operations reading:

- **highest risk** (order 107570, p = 0.959): 10.66 km, rider load 3.0, weather heavy_rain, payment cod, INR 1353, promo 0 - the biggest pushes come from distance_km (raises risk), weather_heavy_rain (raises risk), payment_mode_cod (raises risk).
- **median risk** (order 101809, p = 0.266): 4.57 km, rider load 2.0, weather clear, payment upi, INR 905, promo 0 - the biggest pushes come from payment_mode_cod (lowers risk), avg_prep_min (lowers risk), rider_load (lowers risk).
- **lowest risk** (order 100533, p = 0.005): 1.93 km, rider load 0.0, weather clear, payment card, INR 124, promo 0 - the biggest pushes come from order_value_inr (lowers risk), rider_load (lowers risk), rest_rating (lowers risk).


## 8. Artefacts

`models/cancel_pipeline.joblib` = (e) XGBoost scale_pos_weight with `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` as first step, 0.068 MB, SHA-256 `497d951ff445f76cb139c72cdf1680718d6d3008d4fee72c3db6e9b9049732af`. `models/cancel_threshold.json` holds t* = 0.62. Never load a pickle from an untrusted source.
