# Part E - Serving, MLOps, monitoring and responsible AI


## 1. API, packaging, gates, logging

`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
Pydantic validates every body (e.g. `items >= 1`, `weather` in clear/rain/heavy_rain, `city` in the five cities). Both pipelines are loaded once in the
lifespan start-up hook and start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so serving runs exactly the training
feature code with the training-set frequency counts (no training-serving skew). `/support/ask` = input guard (injection levels 1+2, harmful-content
policy) -> similarity-threshold guard -> retrieval + generation -> output guard. Evidence (API checks, Docker, gates, latency, log lines) is in
`docs/verification_log.md`. The minority-share gate threshold is configurable (`--min-minority`, default 0.05) because cancellations are a naturally rare
event: a generic class-balance rule would block every release of a correct model.


## 2. Drift detection (reference = data/train.csv)

KS two-sample test and PSI (10 bins at reference quantiles, duplicate edges dropped, open outer bins, 1e-4 for empty bins; PSI = sum (a - e) ln(a / e)). Weather PSI uses four categories with missing as its own category (missing: 193 of 9,568 reference rows, 46 of 2,392 test rows). Status: < 0.1 no drift, 0.1-0.2 monitor, > 0.2 significant.


### (a) train vs test

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.008048 | 0.9996 | 0.0007438 | no drift |
| order_value_inr | yes | 10 | 0.01327 | 0.8861 | 0.001676 | no drift |
| distance_km | yes | 10 | 0.01418 | 0.8471 | 0.003085 | no drift |
| prep_time_min | not a model feature | 10 | 0.01436 | 0.8324 | 0.002971 | no drift |
| rider_load | yes | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | yes | 1 | 0.008048 | 0.9996 | 0 | no drift |
| weather (clear/rain/heavy_rain/missing) | yes | 4 |  |  | 0.0006817 | no drift |


### (b) train vs shifted test (distance_km + 4; weather relabelled to 25% heavy_rain, seed 42)

heavy_rain rows: 184 -> 598 of 2,392 (414 rows relabelled, including rows with missing weather).

| feature | model feature? | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.008048 | 0.9996 | 0.0007438 | no drift |
| order_value_inr | yes | 10 | 0.01327 | 0.8861 | 0.001676 | no drift |
| distance_km | yes | 10 | 0.6178 | 3.409e-321 | 4.895 | significant drift |
| prep_time_min | not a model feature | 10 | 0.01436 | 0.8324 | 0.002971 | no drift |
| rider_load | yes | 5 | 0.004769 | 1 | 0.000899 | no drift |
| promo_used | yes | 1 | 0.008048 | 0.9996 | 0 | no drift |
| weather (clear/rain/heavy_rain/missing) | yes | 4 |  |  | 0.2326 | significant drift |

Retraining rule: any model feature with PSI > 0.2 (or two consecutive weekly checks in the 0.1-0.2 band) triggers an investigation and a retrain on the latest 120 days, which is released only if it passes all three gates. Independently, if live ETA RMSE (from delivered orders) exceeds the Part B test RMSE by 15 percent for a week, retrain even without input drift (concept drift).


## 3. Responsible AI


### (i) Fairness by city at the cost threshold 0.62 (test set)

| city | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1486 | 0.3939 | 0.1320 | 0.1688 |
| Delhi | 450 | 25 | 0.1311 | 0.5600 | 0.1059 | 0.2373 |
| Hyderabad | 426 | 29 | 0.1502 | 0.5517 | 0.1209 | 0.2500 |
| Mumbai | 525 | 29 | 0.1886 | 0.6207 | 0.1633 | 0.1818 |
| Pune | 473 | 41 | 0.1501 | 0.4878 | 0.1181 | 0.2817 |

| demographic parity difference | equal-opportunity difference (TPR) | selection ratio (min/max) | flag (< 0.80) |
|---|---|---|---|
| 0.0575 | 0.2268 | 0.6953 | FLAGGED |

Interpretation: the selection ratio is 0.70 - below 0.80, so it is **flagged**: Mumbai orders are flagged most often (18.9%) and Delhi least (13.1%). City is not a model input, so differences come only through correlated inputs (distance, basket value, payment mix) and through different base rates. Each city has only about 31 cancelled orders in the test set, so the TPR gap of 0.23 corresponds to a handful of orders and is within sampling noise; it must be re-checked on months of live data before concluding bias. Mitigation: monitor the selection ratio and TPR per city monthly and, if a city stays below 0.80, use per-city thresholds chosen to equalise TPR. Trade-off: per-city thresholds raise total business cost (they move away from the single cost-optimal threshold) and treat otherwise identical orders differently by location.


### (ii) Privacy - classification of every column of every generated data file

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv / train*.csv / test*.csv | order_id | quasi-identifier | unique order key; links to a person through customer_id |
| orders.csv / train*.csv / test*.csv | customer_id | direct identifier (pseudonymous) | persistent per-person key; re-identifies a customer across systems |
| orders.csv / train*.csv / test*.csv | restaurant_id | non-identifying (for customers) | business identifier |
| orders.csv / train*.csv / test*.csv | order_ts | quasi-identifier | exact time of activity; combined with city/value it can single out a person |
| orders.csv / train*.csv / test*.csv | city | quasi-identifier | coarse location |
| orders.csv / train*.csv / test*.csv | items | quasi-identifier | basket details are distinctive, especially extreme baskets |
| orders.csv / train*.csv / test*.csv | order_value_inr | quasi-identifier | basket details are distinctive, especially extreme baskets |
| orders.csv / train*.csv / test*.csv | distance_km | quasi-identifier | distance from a known restaurant narrows the home location |
| orders.csv / train*.csv / test*.csv | prep_time_min | non-identifying | operational context |
| orders.csv / train*.csv / test*.csv | rider_load | non-identifying | operational context |
| orders.csv / train*.csv / test*.csv | weather | non-identifying | operational context |
| orders.csv / train*.csv / test*.csv | payment_mode | quasi-identifier | behavioural/financial attributes |
| orders.csv / train*.csv / test*.csv | promo_used | quasi-identifier | behavioural/financial attributes |
| orders.csv / train*.csv / test*.csv | delivery_time_min | non-identifying | outcomes |
| orders.csv / train*.csv / test*.csv | cancelled | non-identifying | outcomes |
| orders.csv / train*.csv / test*.csv | refund_issued | non-identifying | outcomes |
| train.csv / test.csv | is_value_outlier | non-identifying | derived audit flag |
| restaurants.csv | restaurant_id | non-identifying | business data, no individuals |
| restaurants.csv | cuisine | non-identifying | business data, no individuals |
| restaurants.csv | rating | non-identifying | business data, no individuals |
| restaurants.csv | avg_prep_min | non-identifying | business data, no individuals |
| restaurants.csv | price_tier | non-identifying | business data, no individuals |
| customers.csv | customer_id | direct identifier (pseudonymous) | person key |
| customers.csv | city | quasi-identifier | coarse location |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile; a combination can be unique |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile; a combination can be unique |
| customers.csv | promo_share | quasi-identifier | behavioural profile; a combination can be unique |
| customers.csv | late_night_share | quasi-identifier | behavioural profile; a combination can be unique |
| anomaly_truth.csv | order_id | quasi-identifier | order key (links back to orders) |
| interactions.csv | user_id | direct identifier (pseudonymous) | person key of the rating panel |
| interactions.csv | restaurant_id | non-identifying | business id |
| interactions.csv | rating | quasi-identifier | taste profile; many ratings together can fingerprint a user |
| tickets.csv | ticket_id | quasi-identifier | case key linking to a customer in a real system |
| tickets.csv | text | quasi-identifier (may contain direct identifiers) | free text can contain names, phones, emails - must be masked |
| tickets.csv | category | non-identifying | label |
| help_center.json | doc_id | non-identifying | public policy content |
| help_center.json | text | non-identifying | public policy content |
| golden_set.json | question | non-identifying | synthetic evaluation questions |
| golden_set.json | expected_doc_id | non-identifying | synthetic evaluation questions |
| oos_questions.json | question | non-identifying | synthetic evaluation questions |
| oos_questions.json | type | non-identifying | synthetic evaluation questions |

**Pseudonymisation** replaces identifiers with a consistent token (e.g. keyed hash) so records can still be linked by whoever holds the key; the data remain personal data. **Anonymisation** irreversibly removes the ability to identify anyone, even by combining with other data.

Decision: prediction logs store **no identifiers at all** (no customer_id, order_id, request body or question text) - only timestamp, model version, endpoint, prediction, confidence and latency. Monitoring and drift need aggregate distributions, not people; a log that cannot identify anyone cannot leak anyone. If per-order debugging is ever needed, a keyed-hash order token (pseudonymised, key held by security, 30-day retention) would be added - never the raw id.


### (iv) Human oversight - cancel-risk bands

Lower cut = cost-optimal threshold from the Stage 2 sweep (0.62, FP cost INR 15 per message). Upper cut = the threshold the same OOF sweep selects when a flag costs a human call (assumed INR 60) instead of a message: 0.87. Volumes and costs use the test set.

| band | probability range | action | orders per 1,000 | observed cancel rate | action cost INR / 1,000 | unflagged-cancel cost INR / 1,000 |
|---|---|---|---|---|---|---|
| low | [0.00, 0.62) | no action | 845.3177 | 0.0376 | 0.0000 | 3812.7090 |
| medium | [0.62, 0.87) | proactive confirmation message | 133.7793 | 0.1688 | 2006.6890 | 0.0000 |
| high | [0.87, 1.00) | human support call | 20.9030 | 0.5400 | 1254.1806 | 0.0000 |

Total expected handling cost: 7074 INR per 1,000 orders. A human reviews every high-band order before any action affecting the customer (no automatic cancellation).

(iii) Documentation: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`.
