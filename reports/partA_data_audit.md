# Part A - Data foundation and statistical audit

All numbers below are produced by `scripts/partA_clean_and_audit.py` (seed 42). Every statistic after the split (outlier fences, medians, mode, skewness, correlations, test statistics) is computed on the **training set only**; the test set is only transformed with training-set values.


## 1. Cleaning-step log

Missing cells = total missing across `distance_km`, `prep_time_min`, `rider_load` and `weather`. The raw file is loaded with `keep_default_na=False, na_values=['']` so the text `NA` survives until step 2.

| step | description | rows | missing_cells |
|---|---|---|---|
| raw | raw file as loaded | 12400 | 1245 |
| 1 | remove exact duplicate rows (keep first) | 12000 | 1200 |
| 2 | strip strings, title-case city, Bangalore->Bengaluru, weather 'NA'->missing | 12000 | 1440 |
| 3 | order_value_inr text->float; order_ts parsed per explicit format | 12000 | 1440 |
| 4 | remove items == 0 and distance_km < 0 | 11960 | 1437 |
| outlier flag | is_value_outlier added (IQR fences from train: -589.0 .. 2059.0); rows kept | 9568 train / 2392 test | 1148 train / 289 test |
| imputation | train medians (distance_km, prep_time_min, rider_load) + train mode (weather) applied to both | 9568 train / 2392 test | 0 train / 0 test |

**Cleaned row count: 11,960.** All task-3 assertions passed (no duplicates; city in exactly Bengaluru, Mumbai, Delhi, Hyderabad, Pune; items >= 1; distance_km > 0 where present; every order_ts parsed and inside 2026-01-01 00:00:00 .. 2026-04-30 23:59:00; order_value_inr numeric).


## 2. Split, outlier flags and imputation

Stratified 80/20 split on `cancelled` with `random_state=42`: **9,568 training rows, 2,392 test rows** (cancel rate train 0.0654, test 0.0656). The split was made before any statistic below.

| set | rows | is_value_outlier = 1 | share |
|---|---|---|---|
| train | 9568 | 124 | 0.0130 |
| test | 2392 | 30 | 0.0125 |

IQR fences learned on the training set: lower -589.00, upper 2059.00 INR. Flagged rows are kept unchanged (Part C needs the extreme baskets).

| column | fill value (train only) |
|---|---|
| distance_km | 3.5600 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather | clear |

`data/train.csv` / `data/test.csv` keep their missing values (Part B imputes inside cross-validation); `data/train_imputed.csv` / `data/test_imputed.csv` have zero missing values (asserted).


## 3. Merge and aggregate tables (imputed training set)

Left joins with `indicator='_merge_restaurant'` then `indicator='_merge_customer'` (customers.city dropped first). Rows: 9,568; `left_only` rows: restaurant 0, customer 0.

| city | weather | mean_delivery_time_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |


## 4. NumPy recomputation (no row loops)

Boolean masks `city[:, None] == cities` (n x 5) and `weather[:, None] == weathers` (n x 3) are combined by broadcasting into an n x 5 x 3 cube; sums along axis 0 give counts and totals.

| city | pct_over_60 (NumPy) | pct_over_60 (pandas) |
|---|---|---|
| Bengaluru | 30.2854 | 30.2854 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Mumbai | 30.1085 | 30.1085 |
| Pune | 30.0204 | 30.0204 |

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference: per-city percentage **0.00e+00**, 5x3 matrix **1.07e-13** (both asserted < 1e-6).


## 5. Exploratory analysis (training set only)

| column | skew (raw) | skew (log) |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

`order_value_inr` is extremely right-skewed (10.58) because of the injected very large baskets; the log transform reduces the skew to 0.67 (the extreme baskets still form a right tail). `delivery_time_min` is moderately right-skewed (0.72, gamma-shaped distance) and the log transform brings it to -0.09, i.e. roughly symmetric.

Top three numeric features by absolute Pearson correlation with `delivery_time_min` (merged, imputed training set):

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Data-quality table (counts on the raw file after exact duplicates are removed, so each defect is counted once):

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | items = 0 (impossible) and distance_km = -1.0 (negative) | 25 + 15 = 40 | step 4 (rows removed) |
| completeness | empty cells in distance_km / prep_time_min / rider_load; weather stored as the text 'NA' | 1200 empty cells + 240 'NA' texts | step 2 ('NA' -> missing); values imputed after split (train medians/mode) |
| consistency | two date formats; city case/space/'Bangalore' variants; order value stored as 'INR 1,240' text | 2400 day-first dates; 1438 city variants; 1200 text values | step 2 (city), step 3 (dates, values) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | none found, 0 rows outside window, 0 in the future | n/a (asserted after step 3) |


## 6. Hypothesis tests (imputed training set, alpha = 0.05)


### Test 1 - delivery time, clear vs rain

| sample (n=500, seed 42) | mean | Shapiro W | Shapiro p |
|---|---|---|---|
| clear | 51.5 | 0.9658 | 2.175e-09 |
| rain | 58.28 | 0.9823 | 9.232e-06 |

Normality: at least one Shapiro-Wilk p < 0.05, so normality is rejected and the rank-based Mann-Whitney U test is used instead of the t-test.

| H0 | H1 | test | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|
| delivery-time distributions (location) are equal for clear and rain | they differ | Mann-Whitney U | 1.609e+05 | 3.996e-15 | 0.05 | reject H0 |

Business decision: rain orders take measurably longer than clear-weather orders, so the ETA must account for weather.


### Test 2 - delivery time across five cities

Because test 1 rejected normality, the Kruskal-Wallis H test is used.

| H0 | H1 | test | statistic | p-value | alpha | decision |
|---|---|---|---|---|---|---|
| delivery time has the same distribution in all five cities | at least one city differs | Kruskal-Wallis H | 2.994 | 0.5589 | 0.05 | fail to reject H0 |

Business meaning: no city is systematically slower; one national ETA model without city adjustments is defensible, and city differences in the tables above are sampling noise.


### Test 3 - payment mode vs cancellation (chi-square independence)

Observed frequencies:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | completed (0) | cancelled (1) |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

| H0 | H1 | test | statistic | dof | p-value | alpha | decision |
|---|---|---|---|---|---|---|---|
| payment mode and cancellation are independent | they are associated | chi-square | 182.2 | 3 | 2.917e-39 | 0.05 | reject H0 |

| payment_mode | cancel rate |
|---|---|
| cod | 0.1356 |
| upi | 0.0500 |
| card | 0.0496 |
| wallet | 0.0417 |

Business decision: cancellation rates differ by payment mode (highest: cod at 13.6%, lowest: wallet at 4.2%), so payment mode is a useful risk signal. Even a significant association does not prove causation: customers who choose a payment mode may differ in other ways (basket size, distance, intent) that themselves drive cancellation, and no intervention was randomised.


### Test 4 - 95% confidence interval of mean delivery time

| n | mean | std (s) | half-width 1.96 s / sqrt(n) | CI lower | CI upper |
|---|---|---|---|---|---|
| 9568 | 53.9166 | 14.5575 | 0.2917 | 53.6249 | 54.2083 |

Interpretation: if we repeated the sampling many times, 95 percent of intervals built this way would contain the true mean delivery time; it is a statement about the procedure, not a 95 percent probability for this one interval, and not a range for individual orders.

Type I error (test 1): concluding that rain changes delivery time when in reality it does not (e.g. adding an unnecessary rain buffer to ETAs). Type II error (test 1): concluding there is no rain effect when there really is one (ETAs would then be systematically too optimistic in rain).
