# Part B Stage 3 - Neural-network challenger (PyTorch)


## 1. Architecture

Input = 35 preprocessed features (the fitted Stage 2 `features -> prep` steps, dense float32). `Linear(n,64) -> BatchNorm1d(64) -> ReLU -> Linear(64,32) -> BatchNorm1d(32) -> ReLU -> Linear(32,1)` (logit; no BN/ReLU on the output). Linear weights use He/Kaiming normal initialisation (`nonlinearity='relu'`), biases zero.

| part | params |
|---|---|
| Linear 35->64 | 2304 |
| BatchNorm 64 (gamma, beta) | 128 |
| Linear 64->32 | 2080 |
| BatchNorm 32 (gamma, beta) | 64 |
| Linear 32->1 | 33 |
| TOTAL by formula | 4609 |
| sum(p.numel() for p in model.parameters()) | 4609 |

The two counts are asserted equal. (BatchNorm running mean/var are buffers, not parameters.)


## 2. Training (BCEWithLogitsLoss with pos_weight, Adam, ReduceLROnPlateau, early stopping)

Validation = 20 percent of the training set (stratified, seed 42). `pos_weight` = negatives/positives = 14.277. Mini-batches of 256, shuffled. Per batch: zero_grad -> forward -> loss -> backward -> step. Evaluation under `torch.no_grad()` in `eval()` mode. Scheduler: ReduceLROnPlateau(mode='max', factor 0.5, patience 3) on validation PR-AUC (the `lr` column shows each halving). Early stopping on validation PR-AUC, patience 8, cap 60 epochs.

| epoch | train_loss | val_loss | val_pr_auc | lr | note |
|---|---|---|---|---|---|
| 1 | 1.2606 | 1.1397 | 0.19544 | 0.001 | best (saved) |
| 2 | 1.1298 | 1.0786 | 0.22851 | 0.001 | best (saved) |
| 3 | 1.075 | 1.0564 | 0.23895 | 0.001 | best (saved) |
| 4 | 1.043 | 1.0408 | 0.25192 | 0.001 | best (saved) |
| 5 | 1.0094 | 1.0353 | 0.25257 | 0.001 | best (saved) |
| 6 | 0.98492 | 1.0271 | 0.26188 | 0.001 | best (saved) |
| 7 | 0.96274 | 1.0236 | 0.25674 | 0.001 | no improvement 1/8 |
| 8 | 0.94356 | 1.0292 | 0.25331 | 0.001 | no improvement 2/8 |
| 9 | 0.92242 | 1.0339 | 0.24721 | 0.001 | no improvement 3/8 |
| 10 | 0.91137 | 1.038 | 0.24445 | 0.001 | no improvement 4/8 |
| 11 | 0.89473 | 1.036 | 0.24569 | 0.0005 | no improvement 5/8 |
| 12 | 0.88577 | 1.0475 | 0.24221 | 0.0005 | no improvement 6/8 |
| 13 | 0.87489 | 1.0513 | 0.24334 | 0.0005 | no improvement 7/8 |
| 14 | 0.8676 | 1.0558 | 0.23799 | 0.0005 | no improvement 8/8 -> early stop |

Best epoch **6** (val PR-AUC 0.2619); training stopped at epoch 14.

Checkpoint `models/cancel_mlp.pt` reloaded into a freshly constructed `CancelMLP`; max absolute logit difference on the validation set = **0.00e+00** (asserted < 1e-6).


## 3. Test-set comparison with the Stage 2 model

Both thresholds use the same cost rule (120 x FN + 15 x FP), chosen without the test set.

| model | threshold | threshold chosen on | test PR-AUC | recall | precision | cost INR / 1,000 |
|---|---|---|---|---|---|---|
| Stage 2: (e) XGBoost scale_pos_weight | 0.6200 | training OOF | 0.3213 | 0.5159 | 0.2189 | 5625.0000 |
| Stage 3: CancelMLP | 0.6600 | validation split | 0.2798 | 0.4395 | 0.2355 | 5819.3980 |


### Recommendation

Serve the Stage 2 model. On the same test orders it matches or beats the MLP on PR-AUC (0.321 vs 0.280) and on business cost (5625 vs 5819 INR per 1,000 orders). The data are tabular, small and close to additive in log-odds, which is exactly where a neural network has no structural advantage. The Stage 2 pipeline is also explainable (coefficients, SHAP) for operations staff, cheaper to run (no PyTorch runtime, microsecond CPU inference) and already covered by the release gates. Keep the MLP as an offline challenger only.
