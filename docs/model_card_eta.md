# Model card - Delivery-time (ETA) model

| Field | Value |
|---|---|
| Artefact | `models/eta_pipeline.joblib` (SHA-256 in `reports/partB_eta_model.md`) |
| Model | Lasso regression (alpha = 0.01) inside a scikit-learn pipeline: `FunctionTransformer(build_features)` -> median imputation + standard scaling (numeric), most-frequent imputation + one-hot with `drop="first"` (categorical) -> Lasso |
| Version | `eta-<first 12 hex of SHA-256>` as reported by `GET /info` |
| Owner | Order Intelligence team |

## Intended use
Estimate the minutes from order placement to delivery, shown to the customer at checkout and used by dispatch for planning. Inputs are only fields known when the estimate is shown (restaurant, time, city, basket, distance, rider load, weather, payment, promo). **Not** intended for rider performance evaluation, pay decisions, or any judgement about individual riders or customers.

## Training data
`data/train.csv`: 9,568 cleaned synthetic orders (1 January - 30 April 2026, five cities), the 80 percent stratified split of Part A. Restaurant attributes are joined from `restaurants.csv`; the restaurant frequency encoding is computed once on the training set and stored inside the pipeline. `prep_time_min` is excluded (only known after the kitchen finishes); `rider_load` is kept.

## Metrics (test set, 2,392 orders, evaluated once)

| Metric | Value |
|---|---|
| Baseline RMSE (training mean) | 14.750 min |
| Test RMSE | 5.570 min (62.2 percent below baseline; target was 30 percent) |
| Test MAE | 4.153 min |
| Test R-squared | 0.857 |
| 5-fold CV RMSE (training) | 5.407 +/- 0.165 min |

By segment (test RMSE, minutes):

| Segment | RMSE |
|---|---|
| Bengaluru / Delhi / Hyderabad / Mumbai / Pune | 5.32 / 5.42 / 5.42 / 5.41 / 6.24 |
| distance < 3 km / 3-7 km / >= 7 km | 4.35 / 4.96 / 6.30 |
| distance missing (91 orders, median imputed) | 14.08 |

## Limitations
- Error grows with distance; long trips should be shown as a range, not a point estimate.
- When `distance_km` is missing the model falls back to the training median and the estimate is poor (RMSE about 14 minutes); the API therefore requires distance.
- No live traffic, rider location or realised kitchen time; sudden events (road closures, festivals) are invisible.
- Trained on four months of synthetic data; seasonality outside January-April (e.g. monsoon) is not represented.

## Ethical considerations
- A systematically optimistic ETA in some cities would mislead those customers; residual means by city are within +/- 0.31 minutes, and Pune has the widest spread, which is monitored.
- The ETA must not be used to penalise riders: it does not observe factors outside their control.
- No personal identifiers are model inputs, and prediction logs store no identifiers (see `docs/decisions.md`, DR-5).
- Drift on `distance_km` or `weather` (PSI > 0.2) triggers review and retraining (Part E report).
