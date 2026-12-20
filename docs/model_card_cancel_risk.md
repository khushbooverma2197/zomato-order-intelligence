# Model card - Cancellation-risk model

| Field | Value |
|---|---|
| Artefact | `models/cancel_pipeline.joblib` + `models/cancel_threshold.json` (SHA-256 in `reports/partB_cancel_risk.md`) |
| Model | XGBoost classifier (300 trees, depth 3, learning rate 0.05, `scale_pos_weight` = negatives/positives = 14.28) inside a pipeline starting with `FunctionTransformer(build_features)` then imputation + scaling + full one-hot |
| Decision rule | flag when predicted score >= 0.62 (threshold minimising 120 x FN + 15 x FP on training out-of-fold scores) |
| Version | `cancel-<first 12 hex of SHA-256>` as reported by `GET /info` |

## Intended use
Score each order at placement for the risk that it will be cancelled, so operations can send a proactive confirmation message (medium band) or a human support call (high band). Not intended to refuse, delay or price orders, and never to cancel an order automatically.

## Training data
`data/train.csv`: 9,568 cleaned synthetic orders, 626 cancelled (6.54 percent). Leaky columns `refund_issued` and `delivery_time_min` are excluded (a leaky logistic regression reached test ROC-AUC 0.998 with them); `prep_time_min` is excluded, `rider_load` kept.

## Metrics

| Metric | Value |
|---|---|
| 5-fold CV PR-AUC (training) | 0.2615 +/- 0.0303 (near-tie with logistic regression 0.2603 and random forest 0.2593) |
| Test PR-AUC | 0.321 (no-skill = positive rate 0.066) |
| Test ROC-AUC (CV mean) | 0.773 |
| At t = 0.62 (test) | recall 0.516, precision 0.219, cost INR 5,625 per 1,000 orders |
| At t = 0.5 (test, comparison) | recall 0.669, precision 0.182, cost INR 5,569 per 1,000 orders |

By city at t = 0.62 (test): selection rate 13.1-18.9 percent, TPR 0.39 (Bengaluru) to 0.62 (Mumbai); selection ratio 0.70 (flagged below 0.80, but each city has only 25-41 positives). Top drivers by mean |SHAP|: rider_load, order_value_inr, distance_km, payment_mode = cod, promo_used.

## Limitations
- Weak signal overall: about half of cancellations are missed at the cost-optimal threshold.
- Scores are not calibrated probabilities (class re-weighting inflates them); only the threshold-based flag should be used for decisions.
- The threshold depends on the INR 120 / INR 15 cost assumptions; change them and the sweep must be re-run.
- On the test set the 0.5 threshold was marginally cheaper than 0.62 (difference within sampling noise of 157 positives); monitor live cost.

## Ethical considerations
- Cash-on-delivery customers are flagged more often (payment mode is a strong driver). Flags lead only to a confirmation message or a support call, never to refusing service, so the burden is low, but the message wording must not be accusatory.
- City is not an input, yet selection rates differ by city; the selection ratio and per-city TPR are monitored monthly (Part E).
- No personal identifiers are model inputs; prediction logs contain no identifiers.
- A human reviews every high-band order before any action (human oversight table in the Part E report).
