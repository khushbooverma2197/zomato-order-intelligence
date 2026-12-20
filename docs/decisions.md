# Decision records and risk register

## DR-1 Exclude `prep_time_min`, keep `rider_load`
- **Context.** The ETA is shown when the customer places the order. `prep_time_min` in `orders.csv` is the realised kitchen time of that order, which is only known once the food is ready; `rider_load` (orders already assigned to the rider) is known to dispatch at that moment.
- **Decision.** Exclude `prep_time_min` from every model and use the restaurant's historical `avg_prep_min` (from `restaurants.csv`) instead; keep `rider_load`.
- **Consequence.** The ETA model gives up the variance explained by kitchen noise around each restaurant's average (a small rise in RMSE) but cannot be inflated by information that does not exist at serving time. The API request schema has no `prep_time_min` field, and drift monitoring still watches it, marked "not a model feature".

## DR-2 Cancellation threshold set by business cost, not 0.5
- **Context.** Missing a cancellation costs INR 120 (wasted rider dispatch); a needless confirmation message costs INR 15. Only about 6.5 percent of orders cancel.
- **Decision.** Choose the threshold that minimises (120 x FN + 15 x FP) per 1,000 orders on training out-of-fold probabilities, store it in `models/cancel_threshold.json`, and have the API read it at start-up.
- **Consequence.** The chosen XGBoost model is trained with `scale_pos_weight`, so its scores are shifted upwards; the sweep therefore lands at 0.62 rather than near the calibrated break-even of 0.11. At 0.62 about half of all cancellations are caught on the test set (recall 0.52, precision 0.22). The threshold is data, not code: if the confirmation cost or the model changes, the sweep must be re-run before release.

## DR-3 Serve the scikit-learn/XGBoost cancellation pipeline, not the PyTorch MLP
- **Context.** Stage 3 trained a neural challenger on the same preprocessing.
- **Decision.** Serve the Stage 2 pipeline; keep the MLP offline as a challenger (`reports/partB_neural_challenger.md`).
- **Consequence.** One serving artefact type (joblib pipeline with `build_features` first), explanations through SHAP, no PyTorch in the request path.

## DR-4 Local open-source LLM path with a deterministic fallback
- **Context.** No paid APIs are allowed and graders must be able to reproduce results offline. On the build network huggingface.co returned 403, so no model could be downloaded.
- **Decision.** Keep the Qwen2.5-0.5B-Instruct code path (`ZOMATO_LLM=qwen`, greedy decoding), but produce the committed results with the brief's deterministic stubs (prompt-driven triage matcher, top-policy answer, intent-pattern guard, overlap judge) and TF-IDF as the dense stand-in.
- **Consequence.** Every Part D number is reproducible byte-for-byte; answer fluency is limited to quoting the policy verbatim, and the judge measures lexical overlap rather than meaning. Answers are always gated by the similarity threshold and the output guard.

## DR-5 Prediction logs contain no identifiers
- **Context.** Logs are needed for latency, volume and drift monitoring, not for identifying people.
- **Decision.** Log only timestamp, model version, endpoint, prediction, confidence and latency; never the request body, question text, customer or order ids.
- **Consequence.** Logs cannot leak personal data; per-order debugging would need a separately approved pseudonymised token.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Input drift (longer distances, monsoon weather) degrades ETA accuracy | medium | high | weekly PSI/KS (`mlops/drift.py`); retraining rule in the Part E report | ML engineer |
| R2 | Cancellation model under-flags in one city (fairness) | low-medium | medium | monthly per-city selection ratio and TPR check; per-city thresholds as fallback | ML engineer + operations |
| R3 | Assistant states a policy that does not exist (hallucination) | medium | high | similarity-threshold refusal, "answer only from context" prompt, judge evaluation, human escalation | Support lead |
| R4 | Prompt injection / data exfiltration through `/support/ask` | medium | high | two-level input guard, no secrets in prompts, output guard masks PII and strips links | Security |
| R5 | Tampered model file executed on load (pickle) | low | critical | load only from the repository/registry and verify the SHA-256 recorded in the reports | Platform |
| R6 | Training-serving skew | low | high | one `build_features` function inside both saved pipelines; API-vs-offline equality test to 1e-9 | ML engineer |
| R7 | Release of a broken model | low | high | data/model/output gates with non-zero exit status | ML engineer |
