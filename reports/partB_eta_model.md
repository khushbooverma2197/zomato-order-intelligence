# Part B Stage 1 - Delivery-time (ETA) regression


## 1. Problem framing

Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of
`delivery_time_min` (minutes from order to door) from information available when the estimate is shown. Success metric:
**RMSE in minutes** (penalises large misses, which destroy trust most); MAE and R-squared are reported alongside.
Baseline: predict the training-set mean (53.92 min) for every order. **Baseline test RMSE = 14.750 min**
(reporting figure only). Success criterion: final model test RMSE <= 70 percent of baseline, i.e. **<= 10.325 min** (30 percent reduction).


## 2. Feature engineering and leakage register

`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (rating, avg_prep_min, price_tier, cuisine),
extracts the hour and a peak flag (19-21 inclusive), encodes the hour cyclically (sin, cos), frequency-encodes `restaurant_id`
from `freq_counts`, adds the interaction `dist_x_rain = distance_km x 1[weather in {rain, heavy_rain}]` and the binned feature
`distance_band` (short < 3 km, medium 3-7 km, long >= 7 km, plus `missing`). It is the first step of every pipeline as
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`; then a `ColumnTransformer` does median imputation +
standard scaling (numeric) and most-frequent imputation + one-hot (categorical, `handle_unknown="ignore"`), fitted inside each
training fold only. `freq_counts = train["restaurant_id"].value_counts()` is computed once on the whole training set: it uses no
target, so it cannot leak the label, and it travels inside the pickled pipeline so serving never recomputes it.
Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.

Rank check (linear preprocessing, training set, intercept column added): **rank = 31, columns = 31** -> full column rank.

| column | decision / reason |
|---|---|
| order_id | identifier; no causal information, would let a model memorise rows |
| customer_id | identifier; high-cardinality, personal (quasi-)identifier, not needed |
| restaurant_id | raw id replaced by restaurant attributes (joined) and a training-set frequency encoding |
| order_ts | raw timestamp replaced by hour, cyclical hour and peak flag |
| delivery_time_min | Stage 1 target; recorded after delivery, so also a leak for Stage 2 |
| cancelled | Stage 2 target; outcome known only after the order ends |
| refund_issued | recorded after the order outcome (1 for every cancelled order) - direct target leak |
| prep_time_min | EXCLUDED: realised kitchen time of this order, only known when the food is ready, i.e. after the ETA is shown; the restaurant's historical avg_prep_min (restaurants.csv) is used instead |
| rider_load | KEPT (listed for the decision): number of orders already assigned to the rider is known by dispatch at order time |
| is_value_outlier | Part A audit flag derived from order_value_inr; redundant with the raw value |


## 3. Linear regression and k-nearest neighbours

Three largest linear-regression coefficients (numeric features are standardised, so a coefficient is minutes per training SD):

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.9012 | +13.90 min relative to baseline category 'clear' of weather |
| num__distance_km | 11.1135 | +1 SD (2.711) -> +11.11 min, i.e. +4.099 min per unit |
| cat__weather_rain | 5.8273 | +5.83 min relative to baseline category 'clear' of weather |

5-fold CV (shuffle, seed 42) RMSE for k in 3..31 (odd), features scaled:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.0724 | 0.1421 |
| 5 | 7.6379 | 0.2034 |
| 7 | 7.4467 | 0.2357 |
| 9 | 7.3564 | 0.2354 |
| 11 | 7.3110 | 0.2411 |
| 13 | 7.3024 | 0.2516 |
| 15 | 7.2965 | 0.2516 |
| 17 | 7.3022 | 0.2352 |
| 19 | 7.3175 | 0.2309 |
| 21 | 7.3364 | 0.2267 |
| 23 | 7.3479 | 0.2336 |
| 25 | 7.3519 | 0.2308 |
| 27 | 7.3642 | 0.2319 |
| 29 | 7.3762 | 0.2304 |
| 31 | 7.3847 | 0.2211 |

Chosen k = **15** (lowest mean CV RMSE). kNN is clearly worse than the linear model: the target is close to additive in the features, and distances in a ~30-dimensional one-hot space are dominated by irrelevant dimensions.


## 4. Regularisation (Ridge, Lasso, ElasticNet)

| model | alpha | cv_rmse_mean | cv_rmse_std |
|---|---|---|---|
| Ridge | 0.001 | 5.41 | 0.1649 |
| Ridge | 0.003162 | 5.41 | 0.1649 |
| Ridge | 0.01 | 5.41 | 0.1649 |
| Ridge | 0.03162 | 5.41 | 0.1649 |
| Ridge | 0.1 | 5.41 | 0.1649 |
| Ridge | 0.3162 | 5.41 | 0.1649 |
| Ridge | 1 | 5.409 | 0.1649 |
| Ridge | 3.162 | 5.409 | 0.165 |
| Ridge | 10 | 5.41 | 0.1652 |
| Ridge | 31.62 | 5.418 | 0.166 |
| Ridge | 100 | 5.47 | 0.1686 |
| Ridge | 316.2 | 5.644 | 0.1739 |
| Ridge | 1000 | 5.998 | 0.1816 |
| Lasso | 0.0001 | 5.409 | 0.1649 |
| Lasso | 0.0003162 | 5.409 | 0.1649 |
| Lasso | 0.001 | 5.409 | 0.1648 |
| Lasso | 0.003162 | 5.408 | 0.1647 |
| Lasso | 0.01 | 5.407 | 0.165 |
| Lasso | 0.03162 | 5.41 | 0.1666 |
| Lasso | 0.1 | 5.461 | 0.1707 |
| Lasso | 0.3162 | 5.779 | 0.1742 |
| Lasso | 1 | 6.488 | 0.1658 |
| Lasso | 3.162 | 8.674 | 0.1828 |
| Lasso | 10 | 13.5 | 0.313 |
| ElasticNet | 0.0001 | 5.409 | 0.1649 |
| ElasticNet | 0.0003162 | 5.409 | 0.1649 |
| ElasticNet | 0.001 | 5.409 | 0.165 |
| ElasticNet | 0.003162 | 5.41 | 0.1652 |
| ElasticNet | 0.01 | 5.422 | 0.1664 |
| ElasticNet | 0.03162 | 5.498 | 0.1705 |
| ElasticNet | 0.1 | 5.733 | 0.1773 |
| ElasticNet | 0.3162 | 6.217 | 0.1842 |
| ElasticNet | 1 | 7.586 | 0.2052 |
| ElasticNet | 3.162 | 10.64 | 0.2392 |
| ElasticNet | 10 | 13.65 | 0.277 |

Chosen strengths: Ridge alpha = 1, Lasso alpha = 0.01, ElasticNet alpha = 0.001 (l1_ratio 0.5).

At the chosen Lasso alpha **10 coefficient(s) are exactly zero**: num__items, num__hour_sin, num__rest_rating, num__restaurant_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza. For illustration, at alpha = 0.1 Lasso zeroes 23: num__items, num__order_value_inr, num__promo_used, num__hour_sin, num__hour_cos, num__rest_rating, num__price_tier, num__restaurant_freq, cat__city_Delhi, cat__city_Hyderabad, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_upi, cat__payment_mode_wallet, cat__cuisine_Chinese, cat__cuisine_Desserts, cat__cuisine_North Indian, cat__cuisine_Pizza, cat__cuisine_South Indian, cat__distance_band_medium, cat__distance_band_missing, cat__distance_band_short. Ridge sets 0 coefficients to zero. A zeroed dummy means that category is no different from the dropped baseline category.

Why: the L1 penalty |w| has a kink at 0, so for a weak feature the optimum (soft-thresholding) lands exactly on 0; the L2 penalty w^2 is smooth with zero gradient at 0, so Ridge only shrinks coefficients proportionally and never makes them exactly zero.


## 5. Tree ensembles (ETA validation split = 80/20 of training, seed 42)

| model | OOB R2 (80% part) | R2 on ETA validation split | test R2 (reporting only) |
|---|---|---|---|
| RandomForest (200 trees, min_samples_leaf=5, max_features=0.5) | 0.8398 | 0.8371 | 0.8359 |

OOB and validation R-squared agree closely, so the OOB estimate is a trustworthy free validation. XGBoost with early stopping (patience 100, learning rate 0.03, depth 4) on the same validation split: **best iteration = 304**.

| rank | impurity importance | impurity | permutation importance (val) | RMSE increase |
|---|---|---|---|---|
| 1 | num__distance_km | 0.4112 | num__distance_km | 5.7345 |
| 2 | cat__distance_band_long | 0.1330 | num__avg_prep_min | 2.7524 |
| 3 | num__avg_prep_min | 0.1252 | num__dist_x_rain | 0.9571 |
| 4 | cat__distance_band_short | 0.0795 | num__rider_load | 0.6683 |
| 5 | num__dist_x_rain | 0.0738 | cat__distance_band_long | 0.6623 |

They can disagree because impurity importance is computed on training data and favours continuous / high-cardinality features with many split points (and splits credit among correlated features arbitrarily), while permutation importance measures the actual loss in held-out accuracy when a feature's link to the target is broken.


## 6. Validation protocol, tuning and experiment log

Protocol: 5-fold CV (shuffle, seed 42) on the training set for every candidate, plus `val_rmse` from a fit on the 80 percent
part of the ETA validation split. Exhaustive **GridSearchCV** over 8 random-forest configurations and **RandomizedSearchCV** over 24 sampled
XGBoost configurations (no `early_stopping_rounds` inside any cross-validated estimator). The model is chosen by lowest `cv_rmse_mean`;
the test set is touched exactly once, for the chosen model. `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|
| R01 | LinearRegression | {} | 5.4095 | 0.1649 | 5.4208 |  |  |  |  |
| R02 | KNeighborsRegressor | {"n_neighbors": 5} | 7.6379 | 0.2034 | 7.5596 |  |  |  | default k |
| R03 | KNeighborsRegressor | {"n_neighbors": 15} | 7.2965 | 0.2516 | 7.2195 |  |  |  | k chosen by 5-fold CV |
| R04 | Ridge | {"alpha": 1.0} | 5.4095 | 0.1649 | 5.4203 |  |  |  | alpha by GridSearchCV (13 values) |
| R05 | Lasso | {"alpha": 0.01} | 5.4066 | 0.1650 | 5.4110 |  |  |  | alpha by GridSearchCV (11 values) |
| R06 | ElasticNet | {"alpha": 0.001, "l1_ratio": 0.5} | 5.4093 | 0.1650 | 5.4185 |  |  |  | alpha by GridSearchCV (11 values) |
| R07 | RandomForestRegressor | {"n_estimators": 200, "min_samples_leaf": 5, "max_features": 0.5, "random_state": 42, "n_jobs": -1} | 5.8218 | 0.1721 | 5.7748 |  |  |  | reference forest |
| R08 | XGBRegressor | {"n_estimators": 305, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42, "n_jobs": -1} | 5.5377 | 0.1809 | 5.5002 |  |  |  | n_estimators from early stopping on ETA validation split (best_iteration=304); no early stopping inside CV |
| R09 | RandomForestRegressor | {"n_estimators": 150, "max_depth": null, "max_features": 0.5, "min_samples_leaf": 3} | 5.8271 | 0.1672 | 5.7790 |  |  |  | GridSearchCV (8 configs) rank 1 |
| R10 | RandomForestRegressor | {"n_estimators": 150, "max_depth": 14, "max_features": 0.5, "min_samples_leaf": 3} | 5.8318 | 0.1748 | 5.7868 |  |  |  | GridSearchCV (8 configs) rank 2 |
| R11 | XGBRegressor | {"colsample_bytree": 0.7486242529461927, "learning_rate": 0.02462927943506523, "max_depth": 2, "min_child_weight": 17, "n_estimators": 898, "reg_lambda": 2.527119720355109, "subsample": 0.8010716092915446} | 5.4913 | 0.1899 | 5.4751 |  |  |  | RandomizedSearchCV (24 configs) rank 1 |
| R12 | XGBRegressor | {"colsample_bytree": 0.5115312125207079, "learning_rate": 0.04816677553256256, "max_depth": 3, "min_child_weight": 16, "n_estimators": 389, "reg_lambda": 0.16161740291498997, "subsample": 0.8473544037332349} | 5.4998 | 0.1822 | 5.4793 |  |  |  | RandomizedSearchCV (24 configs) rank 2 |
| R13 | XGBRegressor | {"colsample_bytree": 0.7593953108716831, "learning_rate": 0.08215779086695435, "max_depth": 2, "min_child_weight": 17, "n_estimators": 641, "reg_lambda": 16.391552721668933, "subsample": 0.7007129183301457} | 5.5147 | 0.2014 | 5.4844 |  |  |  | RandomizedSearchCV (24 configs) rank 3 |
| FINAL | Lasso | {"alpha": 0.01} | 5.4066 | 0.1650 | 5.4110 | 5.5700 | 4.1532 | 0.8574 | chosen by lowest cv_rmse_mean = run R05; refit on full training set; test evaluated once |

**Chosen model: Lasso (run R05).** Test RMSE **5.570 min** vs baseline 14.750 min = **62.2% reduction** -> the 30 percent target is **met**. Test MAE 4.153 min, R-squared 0.8574.


## 7. Residual and segment analysis (test set)

Residual (actual - predicted): mean **0.012 min**, standard deviation **5.571 min**.

| city | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.3221 | 0.0004 | 5.3273 |
| Delhi | 450 | 5.4180 | 0.1979 | 5.4204 |
| Hyderabad | 426 | 5.4214 | -0.0595 | 5.4274 |
| Mumbai | 525 | 5.4145 | 0.2066 | 5.4157 |
| Pune | 473 | 6.2402 | -0.3059 | 6.2393 |

Distance bands: short < 3 km, medium 3 to < 7 km, long >= 7 km; orders with missing distance_km form their own row.

| band | orders | rmse | residual_mean | residual_std |
|---|---|---|---|---|
| short (<3 km) | 943 | 4.3488 | 0.1160 | 4.3496 |
| medium (3-7 km) | 1027 | 4.9567 | -0.1615 | 4.9565 |
| long (>=7 km) | 331 | 6.2951 | 0.2022 | 6.3014 |
| distance missing | 91 | 14.0755 | 0.1891 | 14.1522 |

The residual spread grows with distance (short (<3 km): 4.35, medium (3-7 km): 4.96, long (>=7 km): 6.30 min SD). Longer trips carry more uncertainty, so the app should show a range that widens with distance (e.g. estimate +/- 1 SD of its band) rather than a single number.

In business terms: a typical estimate is off by about **4.2 minutes** (MAE), and roughly two in three orders land within +/- 5.6 minutes of the estimate. Limitations: the model cannot see the realised kitchen time or live traffic, so errors are largest on long trips and on orders with missing distance (RMSE 14.08 min, where the median distance is imputed); among cities, Pune has the highest RMSE, but the city differences are small compared with the distance effect.


## 8. Artefact

`models/eta_pipeline.joblib` (joblib, compress=3): **0.003 MB**, SHA-256 `1c0d063a47746c202f41e4ea280932e04767fcfbc23a276937e0a8636e720f41`. First step: `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`. Reloaded and used to predict five test rows: 49.99, 59.00, 57.41, 37.45, 58.15 min.

**Security note:** a joblib/pickle file executes code when loaded. Never load a model file from an untrusted source; verify the SHA-256 above first.
