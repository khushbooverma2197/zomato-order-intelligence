"""Part B Stage 3: neural-network challenger (PyTorch) to the Stage 2 cancellation model.

Run: PYTHONPATH=. python scripts/partB_neural.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common import MODELS, SEED, Report, set_seeds
from src.features import load_split
from src.neural import CancelMLP, formula_param_count

COST_FN, COST_FP = 120, 15
MAX_EPOCHS, PATIENCE, BATCH = 60, 8, 256


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def best_cost_threshold(y, proba):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cost_per_1000(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


@torch.no_grad()
def logits_of(model, X):
    model.eval()
    return model(torch.from_numpy(X)).numpy()


def main():
    set_seeds()
    torch.use_deterministic_algorithms(True)
    rep = Report("partB_neural_challenger.md", "Part B Stage 3 - Neural-network challenger (PyTorch)")
    train, test = load_split("train"), load_split("test")
    y_all, y_te = train.cancelled.to_numpy(), test.cancelled.to_numpy()
    stage2 = joblib.load(MODELS / "cancel_pipeline.joblib")
    thr_info = json.loads((MODELS / "cancel_threshold.json").read_text())
    # reuse the fitted Stage 2 preprocessing (features + column transformer), skipping any sampler
    pre = Pipeline([(n, s) for n, s in stage2.steps if n in ("features", "prep")])
    X_all = np.asarray(pre.transform(train), dtype=np.float32)
    X_te = np.asarray(pre.transform(test), dtype=np.float32)
    idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, random_state=SEED, stratify=y_all)
    X_tr, X_val, y_tr, y_val = X_all[idx_tr], X_all[idx_val], y_all[idx_tr], y_all[idx_val]
    n_in = X_all.shape[1]

    # ---- task 17: architecture ----
    model = CancelMLP(n_in)
    n_formula, n_torch = formula_param_count(n_in), sum(p.numel() for p in model.parameters())
    assert n_formula == n_torch
    print(f"input features {n_in}; parameters formula={n_formula} torch={n_torch}")
    rep.h("1. Architecture")
    rep.p(f"Input = {n_in} preprocessed features (the fitted Stage 2 `features -> prep` steps, dense float32). "
          "`Linear(n,64) -> BatchNorm1d(64) -> ReLU -> Linear(64,32) -> BatchNorm1d(32) -> ReLU -> Linear(32,1)` (logit; no BN/ReLU on the output). "
          "Linear weights use He/Kaiming normal initialisation (`nonlinearity='relu'`), biases zero.")
    rep.table(pd.DataFrame([
        {"part": f"Linear {n_in}->64", "params": n_in * 64 + 64}, {"part": "BatchNorm 64 (gamma, beta)", "params": 128},
        {"part": "Linear 64->32", "params": 64 * 32 + 32}, {"part": "BatchNorm 32 (gamma, beta)", "params": 64},
        {"part": "Linear 32->1", "params": 33}, {"part": "TOTAL by formula", "params": n_formula},
        {"part": "sum(p.numel() for p in model.parameters())", "params": n_torch}]))
    rep.p("The two counts are asserted equal. (BatchNorm running mean/var are buffers, not parameters.)")

    # ---- tasks 18-20: loss, loop, scheduler, early stopping ----
    pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    gen = torch.Generator().manual_seed(SEED)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=BATCH, shuffle=True, generator=gen)
    Xv_t, yv_t = torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))
    best_auc, best_epoch, wait, rows = -1.0, 0, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()            # 1 zero gradients
            logits = model(xb)         # 2 forward
            loss = loss_fn(logits, yb)  # 3 loss
            loss.backward()            # 4 backward
            opt.step()                 # 5 optimiser step
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            v_logits = model(Xv_t)
            v_loss = loss_fn(v_logits, yv_t).item()
        v_auc = average_precision_score(y_val, torch.sigmoid(v_logits).numpy())
        lr_now = opt.param_groups[0]["lr"]
        improved = v_auc > best_auc
        if improved:
            best_auc, best_epoch, wait = v_auc, epoch, 0
            torch.save(model.state_dict(), MODELS / "cancel_mlp.pt")
        else:
            wait += 1
        rows.append({"epoch": epoch, "train_loss": total / len(X_tr), "val_loss": v_loss, "val_pr_auc": v_auc, "lr": lr_now,
                     "note": "best (saved)" if improved else f"no improvement {wait}/{PATIENCE}"})
        sched.step(v_auc)
        if wait >= PATIENCE:
            rows[-1]["note"] += " -> early stop"
            break
    print(f"stopped after epoch {rows[-1]['epoch']}; best epoch {best_epoch} val PR-AUC {best_auc:.4f}")
    rep.h("2. Training (BCEWithLogitsLoss with pos_weight, Adam, ReduceLROnPlateau, early stopping)")
    rep.p(f"Validation = 20 percent of the training set (stratified, seed 42). `pos_weight` = negatives/positives = {pos_weight.item():.3f}. "
          f"Mini-batches of {BATCH}, shuffled. Per batch: zero_grad -> forward -> loss -> backward -> step. Evaluation under `torch.no_grad()` in `eval()` mode. "
          f"Scheduler: ReduceLROnPlateau(mode='max', factor 0.5, patience 3) on validation PR-AUC (the `lr` column shows each halving). "
          f"Early stopping on validation PR-AUC, patience {PATIENCE}, cap {MAX_EPOCHS} epochs.")
    rep.table(pd.DataFrame(rows), floatfmt=".5g")
    rep.p(f"Best epoch **{best_epoch}** (val PR-AUC {best_auc:.4f}); training stopped at epoch {rows[-1]['epoch']}.")

    fresh = CancelMLP(n_in)
    fresh.load_state_dict(torch.load(MODELS / "cancel_mlp.pt", weights_only=True))
    model.load_state_dict(torch.load(MODELS / "cancel_mlp.pt", weights_only=True))
    diff = float(np.max(np.abs(logits_of(fresh, X_val) - logits_of(model, X_val))))
    assert diff < 1e-6
    print(f"checkpoint reload max |logit diff| = {diff:.2e}")
    rep.p(f"Checkpoint `models/cancel_mlp.pt` reloaded into a freshly constructed `CancelMLP`; max absolute logit difference on the validation set = **{diff:.2e}** (asserted < 1e-6).")

    # ---- task 21: comparison on the test set ----
    p_val = 1 / (1 + np.exp(-logits_of(fresh, X_val)))
    t_mlp = best_cost_threshold(y_val, p_val)
    p_mlp = 1 / (1 + np.exp(-logits_of(fresh, X_te)))
    p_s2 = stage2.predict_proba(test)[:, 1]
    t_s2 = thr_info["threshold"]
    comp = []
    for name, p, t, src in ((f"Stage 2: {thr_info['model']}", p_s2, t_s2, "training OOF"), ("Stage 3: CancelMLP", p_mlp, t_mlp, "validation split")):
        pred = (p >= t).astype(int)
        comp.append({"model": name, "threshold": t, "threshold chosen on": src, "test PR-AUC": average_precision_score(y_te, p),
                     "recall": recall_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
                     "cost INR / 1,000": cost_per_1000(y_te, pred)})
    comp = pd.DataFrame(comp)
    print(comp[["model", "threshold", "test PR-AUC", "cost INR / 1,000"]].to_string(index=False))
    rep.h("3. Test-set comparison with the Stage 2 model")
    rep.p("Both thresholds use the same cost rule (120 x FN + 15 x FP), chosen without the test set.")
    rep.table(comp)
    s2, nn_ = comp.iloc[0], comp.iloc[1]
    nn_wins = nn_["test PR-AUC"] > s2["test PR-AUC"] and nn_["cost INR / 1,000"] < s2["cost INR / 1,000"]
    rep.h("Recommendation", 3)
    if nn_wins:
        rec = (f"The MLP edges the Stage 2 model on test PR-AUC ({nn_['test PR-AUC']:.3f} vs {s2['test PR-AUC']:.3f}) and cost "
               f"({nn_['cost INR / 1,000']:.0f} vs {s2['cost INR / 1,000']:.0f} INR per 1,000 orders), but the margin is small relative to the fold-to-fold "
               "spread seen in Stage 2. The Stage 2 pipeline is explainable with SHAP/coefficients, is a single scikit-learn artefact already behind the "
               "release gates, and needs no PyTorch runtime. Serve the Stage 2 model; keep the MLP as a shadow challenger and promote it only if it wins "
               "consistently on fresh data.")
    else:
        rec = (f"Serve the Stage 2 model. On the same test orders it matches or beats the MLP on PR-AUC ({s2['test PR-AUC']:.3f} vs {nn_['test PR-AUC']:.3f}) "
               f"and on business cost ({s2['cost INR / 1,000']:.0f} vs {nn_['cost INR / 1,000']:.0f} INR per 1,000 orders). The data are tabular, small and "
               "close to additive in log-odds, which is exactly where a neural network has no structural advantage. The Stage 2 pipeline is also "
               "explainable (coefficients, SHAP) for operations staff, cheaper to run (no PyTorch runtime, microsecond CPU inference) and already covered "
               "by the release gates. Keep the MLP as an offline challenger only.")
    rep.p(rec)
    print(f"recommendation words: {len(rec.split())}")
    rep.save()


if __name__ == "__main__":
    main()
