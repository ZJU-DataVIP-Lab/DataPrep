# coding=utf-8
import os
import sys
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from dataprep.tabular.imputation.DARN import DARN
except ImportError:
    from tabular.imputation.DARN import DARN


def simulate_bc_complementary_clients(df: pd.DataFrame, feature_cols, n_clients: int = 4, rate: float = 0.5, seed: int = 42):
    """Simulate DARN's Balanced Complementarity (BC) MNAR-High / MNAR-Low client partitions."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))
    splits = np.array_split(perm, n_clients)
    clients = [df.iloc[idx].reset_index(drop=True).copy() for idx in splits]

    for col in feature_cols:
        high_clients = set(rng.choice(n_clients, size=n_clients // 2, replace=False))
        for cid, cdf in enumerate(clients):
            s = cdf[col]
            obs_idx = np.where(s.notna().to_numpy())[0]
            if len(obs_idx) <= 2:
                continue
            order = np.argsort(s.iloc[obs_idx].astype(str).to_numpy())
            ranks = np.empty_like(order, dtype=np.float64)
            if cid in high_clients:
                ranks[order] = np.arange(1, len(obs_idx) + 1, dtype=np.float64)
            else:
                ranks[order] = np.arange(len(obs_idx), 0, -1, dtype=np.float64)
            probs = ranks / ranks.sum()
            n_miss = min(len(obs_idx) - 1, max(1, int(round(rate * len(obs_idx)))))
            chosen = rng.choice(obs_idx, size=n_miss, replace=False, p=probs)
            cdf.loc[chosen, col] = np.nan
    return clients


def test_darn():
    print("========================================")
    print("      Testing DARN Algorithm            ")
    print("========================================")

    # 1. Test BaseImputer contract on datasets/imputation/weather_*.csv
    imputation_dir = os.path.join(project_root, "dataprep", "datasets", "imputation")
    if not os.path.exists(imputation_dir):
        imputation_dir = os.path.join(project_root, "datasets", "imputation")

    weather_raw_path = os.path.join(imputation_dir, "weather_raw.csv")
    weather_mask_path = os.path.join(imputation_dir, "weather_missing_mask.csv")
    weather_gt_path = os.path.join(imputation_dir, "weather_ground_truth.csv")

    if os.path.exists(weather_raw_path):
        print("\n[Part 1] Running DARN on real weather incomplete dataset...")
        data_missing = pd.read_csv(weather_raw_path).values
        missing_mask = pd.read_csv(weather_mask_path).values
        data_true = pd.read_csv(weather_gt_path).values

        darn_weather = DARN(
            n_clients=5,
            max_communication_rounds=5,
            local_epochs=3,
            batch_size=128,
            embedding_size=32,
            transformer_depth=3,
            attention_heads=4,
            task="regression",
            random_state=42,
            verbose=True,
        )
        imputed_weather = darn_weather.train_and_predict(data_missing, missing_mask=missing_mask)
        assert imputed_weather.shape == data_true.shape
        assert not np.isnan(imputed_weather).any()

        observed = missing_mask.astype(bool)
        np.testing.assert_allclose(imputed_weather[observed], data_missing[observed], atol=1e-4)

        imp_metrics = darn_weather.estimate(data_true, imputed_weather, missing_mask)
        pred_metrics = darn_weather.evaluate_prediction()
        print(
            f"[Weather Result] Imputation RMSE={imp_metrics['rmse']:.4f}, MAE={imp_metrics['mae']:.4f} | "
            f"Target Prediction RMSE={pred_metrics['rmse']:.4f}, R2={pred_metrics['r2']:.4f}"
        )

    # 2. Test Federated Incomplete Tabular Classification on real-world incomplete Beers dataset (Paper Section 5.5)
    beers_path = os.path.join(project_root, "dataprep", "datasets", "beers", "beers_clean.csv")
    if not os.path.exists(beers_path):
        beers_path = os.path.join(project_root, "datasets", "beers", "beers_clean.csv")

    if os.path.exists(beers_path):
        print("\n[Part 2] Running DARN federated multi-class prediction on real-world incomplete Beers dataset...")
        beers_df = pd.read_csv(beers_path)
        target_col = "style" if "style" in beers_df.columns else beers_df.columns[-1]
        beers_df = beers_df[beers_df[target_col].notna()].copy()
        # Filter to top-16 beer styles matching Paper Section 5.5 (16 styles)
        top_styles = beers_df[target_col].value_counts().head(16).index
        sub_df = beers_df[beers_df[target_col].isin(top_styles)].reset_index(drop=True)
        drop_id_cols = [c for c in ("index", "id") if c in sub_df.columns and c != target_col]
        if drop_id_cols:
            sub_df = sub_df.drop(columns=drop_id_cols)

        darn_beers = DARN(
            n_clients=10,
            max_communication_rounds=10,
            local_epochs=3,
            batch_size=128,
            embedding_size=32,
            transformer_depth=4,
            attention_heads=4,
            task="multiclass",
            label_column=target_col,
            random_state=42,
            verbose=True,
        )
        imputed_beers = darn_beers.train_and_predict(sub_df, label_column=target_col)
        assert imputed_beers.shape == sub_df.shape
        assert not imputed_beers.isna().any().any()
        union_metrics = darn_beers.evaluate_prediction()
        print(
            f"[Beers Real-World Incomplete Result] Union Test Accuracy={union_metrics['accuracy']:.4f}, "
            f"AUROC={union_metrics['auroc']:.4f}"
        )
        assert 0.0 <= union_metrics["accuracy"] <= 1.0
        assert 0.0 <= union_metrics["auroc"] <= 1.0

    print("\n[Result] DARN Integration Test Passed!")


if __name__ == "__main__":
    test_darn()
