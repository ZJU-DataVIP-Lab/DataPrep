# coding=utf-8
import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from dataprep.tabular.imputation.DARN import DARN
    import dataprep.tabular.imputation.DARN_modules as dm
except ImportError:
    from tabular.imputation.DARN import DARN
    import tabular.imputation.DARN_modules as dm


class TestDARNModules(unittest.TestCase):
    """Unit tests for core components in DARN_modules.py."""

    def test_missing_aware_attention_masks_missing_keys(self):
        torch.manual_seed(0)
        attn = dm.Attention(dim=16, heads=4, dim_head=4, dropout=0.0)
        attn.eval()

        x = torch.randn(2, 5, 16)
        mask = torch.tensor(
            [
                [1, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],  # all-missing row fallback check
            ],
            dtype=torch.long,
        )
        out = attn(x, key_padding_mask=mask)
        self.assertEqual(tuple(out.shape), (2, 5, 16))
        self.assertFalse(torch.isnan(out).any().item())

        # Perturbing features at masked columns 2 & 4 in row 0 must have zero effect on any observed query token [0, 1, 3]
        x_perturbed = x.clone()
        x_perturbed[0, 2, :] += 100.0
        x_perturbed[0, 4, :] -= 100.0
        out_perturbed = attn(x_perturbed, key_padding_mask=mask)
        torch.testing.assert_close(out[0, [0, 1, 3]], out_perturbed[0, [0, 1, 3]], atol=1e-5, rtol=1e-5)

        # Full SAINT pipeline (embed_data_mask + Missing-Aware Transformer) must be 100% invariant across ALL tokens
        saint = dm.SAINT(categories=(1, 3), num_continuous=2, dim=16, depth=1, heads=4, y_dim=2)
        saint.eval()
        x_cat = torch.tensor([[0, 1]], dtype=torch.long)
        x_con = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
        cat_m = torch.tensor([[1, 1]], dtype=torch.long)
        con_m = torch.tensor([[1, 0]], dtype=torch.long)
        _, c_enc1, n_enc1 = dm.embed_data_mask(x_cat, x_con, cat_m, con_m, saint)
        reps1 = saint.transformer(c_enc1, n_enc1, cont_mask=con_m, cat_mask=cat_m)

        x_con_pert = x_con.clone()
        x_con_pert[0, 1] = 9999.0  # perturb missing continuous cell
        _, c_enc2, n_enc2 = dm.embed_data_mask(x_cat, x_con_pert, cat_m, con_m, saint)
        reps2 = saint.transformer(c_enc2, n_enc2, cont_mask=con_m, cat_mask=cat_m)
        torch.testing.assert_close(reps1, reps2, atol=1e-5, rtol=1e-5)

    def test_compute_ips_trans_handles_complementary_single_class_columns(self):
        rng = np.random.RandomState(42)
        X_a = rng.randn(30, 3)
        X_b = rng.randn(30, 3)
        # Client A: col 0 completely observed, col 1 completely missing, col 2 mixed
        M_a = np.column_stack([np.ones(30), np.zeros(30), (rng.rand(30) > 0.5).astype(int)])
        # Client B: col 0 completely missing, col 1 completely observed, col 2 mixed
        M_b = np.column_stack([np.zeros(30), np.ones(30), (rng.rand(30) > 0.5).astype(int)])

        theta_a = dm.compute_ips_trans(X_a, M_a)
        theta_b = dm.compute_ips_trans(X_b, M_b)
        self.assertEqual(theta_a.shape, (3 * 4,))
        self.assertEqual(theta_b.shape, (3 * 4,))
        self.assertFalse(np.isnan(theta_a).any())

        size_scores, comp_mat, weight_mat = dm.compute_darn_weights(
            observed_counts={0: float(M_a.sum()), 1: float(M_b.sum())},
            lr_weights={0: theta_a, 1: theta_b},
            client_ids=[0, 1],
            beta=0.8,
        )
        self.assertGreater(comp_mat[0, 1], 0.5)
        self.assertLessEqual(comp_mat[0, 1], 1.0)
        expected_w01 = 0.8 * size_scores[1] + 0.2 * comp_mat[0, 1]
        self.assertAlmostEqual(weight_mat[0, 1], expected_w01, places=6)

    def test_personalized_weight_averaging_and_dp_noise(self):
        torch.manual_seed(0)
        base = dm.SAINT(categories=(1, 3), num_continuous=2, dim=8, depth=1, heads=2, y_dim=2)
        m0 = dm.SAINT(categories=(1, 3), num_continuous=2, dim=8, depth=1, heads=2, y_dim=2)
        m1 = dm.SAINT(categories=(1, 3), num_continuous=2, dim=8, depth=1, heads=2, y_dim=2)

        with torch.no_grad():
            for p in m0.parameters():
                p.fill_(1.0)
            for p in m1.parameters():
                p.fill_(3.0)

        models = {0: m0, 1: m1}
        obs = {0: 100.0, 1: 100.0}
        # Opposite missingness vectors -> cos = -1 -> S_01 = 1.0, C_0 = C_1 = 1.0 -> w_01 = w_10 = 1.0
        lr_w = {0: np.array([1.0, -1.0]), 1: np.array([-1.0, 1.0])}
        sample_w = {0: 0.5, 1: 0.5}

        dm.personalized_weight_averaging(
            model_avg=base,
            model_all=models,
            observed_counts=obs,
            lr_weights=lr_w,
            client_ids=[0, 1],
            client_sample_weights=sample_w,
            beta=0.8,
            gamma=0.5,
            dp_noise_scale=0.0,
        )
        # Verify no in-place corruption:
        # m0_new = 0.5 * 1.0 + 0.5 * (1.0 * 3.0) = 2.0
        # m1_new = 0.5 * 3.0 + 0.5 * (1.0 * 1.0) = 2.0
        for p0, p1 in zip(models[0].parameters(), models[1].parameters()):
            self.assertTrue(torch.allclose(p0, torch.full_like(p0, 2.0), atol=1e-5))
            self.assertTrue(torch.allclose(p1, torch.full_like(p1, 2.0), atol=1e-5))

        # Test with Laplace DP noise > 0
        dm.personalized_weight_averaging(
            model_avg=base,
            model_all=models,
            observed_counts=obs,
            lr_weights=lr_w,
            client_ids=[0, 1],
            client_sample_weights=sample_w,
            beta=0.8,
            gamma=0.5,
            dp_noise_scale=0.1,
            rng=np.random.RandomState(7),
        )
        p0_sample = next(models[0].parameters())
        self.assertFalse(torch.allclose(p0_sample, torch.full_like(p0_sample, 2.0), atol=1e-4))


class TestDARNEstimator(unittest.TestCase):
    """End-to-end offline tests for the DARN BaseImputer wrapper."""

    def test_predict_without_train_raises(self):
        model = DARN(device="cpu")
        with self.assertRaises(RuntimeError):
            model.predict(np.ones((5, 3)))
        with self.assertRaises(RuntimeError):
            model.predict_target(np.ones((5, 3)))

    def test_multiclass_classification_and_imputation_dataframe(self):
        rng = np.random.RandomState(123)
        n = 90
        x1 = rng.randn(n)
        x2 = rng.randn(n)
        cat = np.where(x1 > 0, "high_grp", "low_grp")
        y = np.where(x1 + x2 > 0.6, "cls_A", np.where(x1 + x2 < -0.6, "cls_B", "cls_C"))

        df = pd.DataFrame({"num1": x1, "num2": x2, "grp": cat, "label": y})
        # Inject complementary missingness across first and second halves
        df.loc[:44, "num1"] = np.where(rng.rand(45) < 0.4, np.nan, df.loc[:44, "num1"])
        df.loc[45:, "num2"] = np.where(rng.rand(45) < 0.4, np.nan, df.loc[45:, "num2"])
        df.loc[rng.choice(n, 15, replace=False), "grp"] = np.nan

        darn = DARN(
            n_clients=3,
            max_communication_rounds=2,
            local_epochs=2,
            batch_size=32,
            embedding_size=16,
            transformer_depth=2,
            attention_heads=4,
            train_mask_prob=0.2,
            device="cpu",
            random_state=42,
        )
        imputed_df = darn.train_and_predict(df, label_column="label")

        self.assertIsInstance(imputed_df, pd.DataFrame)
        self.assertEqual(imputed_df.shape, df.shape)
        self.assertFalse(imputed_df.isna().any().any())

        # Observed entries must remain strictly unchanged
        obs_num1 = df["num1"].notna()
        np.testing.assert_allclose(imputed_df.loc[obs_num1, "num1"], df.loc[obs_num1, "num1"])
        obs_grp = df["grp"].notna()
        self.assertTrue((imputed_df.loc[obs_grp, "grp"] == df.loc[obs_grp, "grp"]).all())

        # Direct downstream prediction & probability output
        preds = darn.predict_target(df.drop(columns=["label"]))
        probs = darn.predict_proba(df.drop(columns=["label"]))
        self.assertEqual(len(preds), n)
        self.assertEqual(probs.shape, (n, 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(n), atol=1e-5)

        metrics = darn.evaluate_prediction(df, label_column="label")
        self.assertIn("accuracy", metrics)
        self.assertIn("auroc", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)

    def test_regression_and_base_imputer_ndarray_contract(self):
        rng = np.random.RandomState(7)
        n, d = 72, 4
        X_true = rng.randn(n, d)
        X_true[:, -1] = 2.0 * X_true[:, 0] - 1.5 * X_true[:, 1] + 0.1 * rng.randn(n)
        mask = (rng.rand(n, d) > 0.25).astype(float)
        # Keep at least 2 observed cells per column
        mask[:4, :] = 1.0

        X_miss = X_true.copy()
        X_miss[mask == 0] = np.nan

        darn = DARN(
            n_clients=3,
            max_communication_rounds=2,
            local_epochs=2,
            batch_size=24,
            embedding_size=16,
            transformer_depth=2,
            attention_heads=4,
            task="regression",
            device="cpu",
            random_state=7,
        )
        imputed_arr = darn.train_and_predict(X_miss, missing_mask=mask)
        self.assertIsInstance(imputed_arr, np.ndarray)
        self.assertEqual(imputed_arr.shape, X_true.shape)
        self.assertFalse(np.isnan(imputed_arr).any())

        obs = mask.astype(bool)
        np.testing.assert_allclose(imputed_arr[obs], X_miss[obs], atol=1e-5)

        imp_metrics = darn.estimate(X_true, imputed_arr, mask)
        self.assertIn("rmse", imp_metrics)
        self.assertIn("mae", imp_metrics)

        reg_metrics = darn.evaluate_prediction()
        self.assertIn("rmse", reg_metrics)
        self.assertIn("r2", reg_metrics)

    def test_prepartitioned_clients_dirichlet_and_save_load(self):
        rng = np.random.RandomState(99)
        clients = []
        for cid in range(3):
            x = rng.randn(24, 3)
            y = (x[:, 0] + x[:, 1] > 0).astype(int)
            cdf = pd.DataFrame(x, columns=["f0", "f1", "f2"])
            # Each client misses a different column (complementary missingness)
            miss_col = f"f{cid}"
            cdf.loc[rng.choice(24, 10, replace=False), miss_col] = np.nan
            cdf["target"] = y
            clients.append(cdf)

        darn = DARN(
            max_communication_rounds=2,
            local_epochs=1,
            batch_size=16,
            embedding_size=16,
            transformer_depth=1,
            attention_heads=2,
            dp_noise_scale=0.05,
            device="cpu",
            random_state=99,
        )
        darn.train(clients, label_column="target")
        client0_preds = darn.predict_target(clients[0], client_id=0)
        self.assertEqual(len(client0_preds), 24)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "darn_model.pkl")
            darn.save_model(save_path)
            loaded = DARN.load_model(save_path)
            loaded_preds = loaded.predict_target(clients[0], client_id=0)
            np.testing.assert_array_equal(client0_preds, loaded_preds)


if __name__ == "__main__":
    unittest.main()
