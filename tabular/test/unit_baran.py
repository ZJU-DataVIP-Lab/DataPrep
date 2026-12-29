# -*- coding: utf-8 -*-
"""Unit tests for Baran error correction modules and BaseEstimator wrapper."""

import json
import os
import shutil
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
dataprep_dir = os.path.abspath(os.path.join(current_dir, "../.."))

for p in (dataprep_dir, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.correction.Baran import Baran
    import dataprep.tabular.correction.Baran_modules as mo
    from dataprep.tabular.detection.Raha import Raha
except ModuleNotFoundError:
    from tabular.correction.Baran import Baran
    import tabular.correction.Baran_modules as mo
    from tabular.detection.Raha import Raha


def _build_synthetic_repair_dataset():
    """Create a dataset testing Value (format/typo), Vicinity (FD), and Domain repairs."""
    clean_rows = []
    for idx in range(20):
        if idx % 2 == 0:
            clean_rows.append({
                "zip": "10001",
                "city": "NewYork",
                "date": "16.11.1990",
                "country": "Netherlands",
            })
        else:
            clean_rows.append({
                "zip": "90001",
                "city": "LosAngeles",
                "date": "25.12.1995",
                "country": "Netherlands",
            })
    clean_df = pd.DataFrame(clean_rows)
    dirty_df = clean_df.copy()

    # 1. Syntactic date formatting errors ("/" -> ".") fixable via Unicode + Replacer VaM
    for r in (0, 3, 6, 9, 12, 15):
        dirty_df.loc[r, "date"] = dirty_df.loc[r, "date"].replace(".", "/")

    # 2. Semantic swapper errors ("Holland" -> "Netherlands") fixable via VaM + DoM
    for r in (1, 4, 8, 13, 17):
        dirty_df.loc[r, "country"] = "Holland"

    # 3. Vicinity FD errors (zip -> city) fixable via ViM
    for r in (2, 5, 10, 14):
        dirty_df.loc[r, "city"] = "WRONG_CITY"

    return dirty_df, clean_df


class TestBaranModules(unittest.TestCase):
    """Test Baran_modules low-level corrector models and utilities."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="baran_unit_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_value_encoders(self):
        enc_id = json.loads(mo.value_encoder("5th", "identity"))
        self.assertEqual(enc_id, ["5", "t", "h"])
        enc_uni = json.loads(mo.value_encoder("5th", "unicode"))
        self.assertEqual(enc_uni, ["Nd", "Ll", "Ll"])

    def test_value_based_models_generalize_unicode_and_swapper(self):
        # Paper Example 1, 2, 4, 7:
        # Learn "5th Str" -> "5th Street" (adder) and "16/11/1990" -> "16.11.1990" (replacer)
        # and "Holland" -> "Netherlands" (swapper)
        models = [{}, {}, {}, {}]
        mo.value_based_models_updater(models, "5th Str", "5th Street")
        mo.value_based_models_updater(models, "16/11/1990", "16.11.1990")
        mo.value_based_models_updater(models, "Holland", "Netherlands")

        # Generalize via Unicode category adder to unseen "9th Str" -> "9th Street"
        cands_str = mo.value_based_corrector(models, "9th Str")
        all_proposed_str = {k for d in cands_str for k in d}
        self.assertIn("9th Street", all_proposed_str)

        # Generalize via Unicode category replacer to unseen "25/12/1995" -> "25.12.1995"
        cands_date = mo.value_based_corrector(models, "25/12/1995")
        all_proposed_date = {k for d in cands_date for k in d}
        self.assertIn("25.12.1995", all_proposed_date)

        # Swapper proposes "Netherlands" for "Holland"
        cands_swap = mo.value_based_corrector(models, "Holland")
        all_proposed_swap = {k for d in cands_swap for k in d}
        self.assertIn("Netherlands", all_proposed_swap)

    def test_vicinity_and_domain_correctors(self):
        dirty_df, clean_df = _build_synthetic_repair_dataset()
        det_mask = dirty_df.ne(clean_df)
        det_cells = mo.parse_detection_mask_to_cells(det_mask, dirty_df)
        d = mo.BaranDataset(dirty_df, clean_data=clean_df, detected_cells=det_cells)
        mo.initialize_models(d)

        # Row 2 has zip="10001" and dirty city="WRONG_CITY" -> ViM must propose "NewYork" with P=1.0
        vic_res = mo.vicinity_based_corrector(d.vicinity_models, column=1, vicinity=d.dataframe.iloc[2].tolist())
        self.assertEqual(vic_res[0].get("NewYork"), 1.0)

        # Country column clean values are all "Netherlands" -> DoM must propose "Netherlands" with P=1.0
        dom_res = mo.domain_based_corrector(d.domain_models, column=3)
        self.assertEqual(dom_res[0].get("Netherlands"), 1.0)

    def test_pretrain_and_load_value_models(self):
        save_path = os.path.join(self.tmp_dir, "mini_pretrained.dictionary")
        pairs = [
            ("Chris", "Christopher"),
            ("Chris", "Christopher"),
            ("30/07/1970", "30.07.1970"),
            ("30/07/1970", "30.07.1970"),
        ]
        mo.pretrain_value_based_models_from_pairs(pairs, min_occurrence=2, save_path=save_path)
        loaded = mo.load_pretrained_value_models(save_path)
        self.assertEqual(len(loaded), 4)
        cands = mo.value_based_corrector(loaded, "Chris")
        all_cands = {k for d in cands for k in d}
        self.assertIn("Christopher", all_cands)


class TestBaranEstimator(unittest.TestCase):
    """Test Baran BaseEstimator end-to-end workflows."""

    def setUp(self):
        self.dirty_df, self.clean_df = _build_synthetic_repair_dataset()
        self.tmp_dir = tempfile.mkdtemp(prefix="baran_est_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_validation_errors(self):
        corrector = Baran()
        with self.assertRaises(RuntimeError):
            corrector.predict(self.dirty_df)

        # Missing detection mask when use_perfect_detection=False
        with self.assertRaises(ValueError):
            Baran(clean_df=self.clean_df, use_perfect_detection=False).train(self.dirty_df)

        # Missing supervision source
        mask = self.dirty_df.ne(self.clean_df)
        with self.assertRaises(ValueError):
            Baran(detection_mask=mask, labeling_budget=5).train(self.dirty_df)

    def test_perfect_ed_plus_baran_and_index_preservation(self):
        custom_idx = pd.Index([f"id_{i}" for i in range(len(self.dirty_df))])
        dirty_idx = self.dirty_df.copy()
        dirty_idx.index = custom_idx
        clean_idx = self.clean_df.copy()
        clean_idx.index = custom_idx

        corrector = Baran(
            labeling_budget=6,
            classification_model="ABC",
            use_perfect_detection=True,
            clean_df=clean_idx,
            random_state=42,
        )
        repaired = corrector.train_and_predict(dirty_idx)

        self.assertIsInstance(repaired, pd.DataFrame)
        self.assertEqual(repaired.shape, dirty_idx.shape)
        self.assertEqual(list(repaired.index), list(custom_idx))
        self.assertEqual(list(repaired.columns), list(dirty_idx.columns))

        metrics = corrector.evaluate()
        self.assertGreater(metrics["repair_f1"], 0.90)
        self.assertGreater(metrics["edr"], 0.85)

    def test_raha_plus_baran_integrated_pipeline(self):
        # End-to-end Raha + Baran (In) without extra user labels beyond Raha's budget
        detector = Raha(
            labeling_budget=6,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            od_backend="native",
            clean_df=self.clean_df,
            n_jobs=1,
            random_state=42,
        )
        detector.train(self.dirty_df)

        corrector = Baran(
            labeling_budget=6,
            raha_detector=detector,
            integrated_raha=True,
            clean_df=self.clean_df,
            random_state=42,
        )
        repaired = corrector.train_and_predict(self.dirty_df)
        self.assertEqual(repaired.shape, self.dirty_df.shape)
        metrics = corrector.evaluate()
        self.assertGreater(metrics["repair_f1"], 0.70)

    def test_callback_and_save_load(self):
        mask = self.dirty_df.ne(self.clean_df)

        def repair_cb(row_idx, _row_series, _det_cols):
            return self.clean_df.iloc[row_idx].to_dict()

        corrector = Baran(
            labeling_budget=5,
            classification_model="DTC",
            detection_mask=mask,
            correction_func=repair_cb,
            random_state=7,
        )
        repaired = corrector.train_and_predict(self.dirty_df)
        model_path = os.path.join(self.tmp_dir, "baran.pkl")
        corrector.save_model(model_path)
        loaded = Baran.load_model(model_path)
        pd.testing.assert_frame_equal(repaired, loaded.predict(self.dirty_df))


if __name__ == "__main__":
    unittest.main()
