# coding=utf-8
"""Example script demonstrating DARN (PVLDB 2025) in DataPrep.

Demonstrates:
  1. Federated incomplete tabular prediction across complementary MNAR clients
     (`predict_target`, `predict_proba`, `evaluate_prediction`);
  2. Standard `BaseImputer` missing-value imputation (`train_and_predict`, `estimate`).
"""
import os
import sys
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from dataprep.tabular.imputation.DARN import DARN
except ImportError:
    from tabular.imputation.DARN import DARN


def run_darn_example():
    print("======================================================")
    print("   DARN: Federated Incomplete Tabular Prediction      ")
    print("======================================================")

    rng = np.random.RandomState(42)
    n, d = 600, 6
    X_full = rng.randn(n, d)
    logits = 1.5 * X_full[:, 0] - 1.2 * X_full[:, 1] + 0.8 * X_full[:, 2]
    y = (logits > 0.0).astype(int)

    df_full = pd.DataFrame(X_full, columns=[f"feat_{i}" for i in range(d)])
    df_full["label"] = y

    # Create 4 federated clients with rank-proportional MNAR missingness (BC scenario, Paper Section 5.1):
    # Clients 0 & 1 follow MNAR-High (50%); Clients 2 & 3 follow MNAR-Low (50%)
    splits = np.array_split(rng.permutation(n), 4)
    clients = []
    for cid, idx in enumerate(splits):
        cdf = df_full.iloc[idx].reset_index(drop=True).copy()
        m = len(cdf)
        for col in [f"feat_{i}" for i in range(d)]:
            vals = cdf[col].to_numpy()
            order = np.argsort(vals)
            ranks = np.empty(m, dtype=np.float64)
            if cid < 2:
                ranks[order] = np.arange(1, m + 1, dtype=np.float64)
            else:
                ranks[order] = np.arange(m, 0, -1, dtype=np.float64)
            probs = ranks / ranks.sum()
            miss_idx = rng.choice(m, size=m // 2, replace=False, p=probs)
            cdf.loc[miss_idx, col] = np.nan
        clients.append(cdf)

    model = DARN(
        n_clients=4,
        max_communication_rounds=8,
        local_epochs=3,
        batch_size=64,
        lr=1e-3,
        alpha=0.5,
        beta=0.8,
        gamma=0.5,
        label_column="label",
        verbose=True,
    )

    imputed_all = model.train_and_predict(clients, label_column="label")
    pred_metrics = model.evaluate_prediction()
    print(f"\n[Prediction Metrics] Union Test Accuracy: {pred_metrics['accuracy']:.4f}, AUROC: {pred_metrics['auroc']:.4f}")
    print(f"[Imputed Output] Shape: {imputed_all.shape}, Remaining NaNs: {int(imputed_all.isna().sum().sum())}")


if __name__ == "__main__":
    run_darn_example()
