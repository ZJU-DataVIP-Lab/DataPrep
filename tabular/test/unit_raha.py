# -*- coding: utf-8 -*-
"""Unit tests for Raha error detection modules and BaseEstimator wrapper."""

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
    from dataprep.tabular.detection.Raha import Raha
    import dataprep.tabular.detection.Raha_modules as mo
except ModuleNotFoundError:
    from tabular.detection.Raha import Raha
    import tabular.detection.Raha_modules as mo


def _build_synthetic_dataset():
    """Create a deterministic dataset containing outlier, pattern, and FD errors."""
    clean_rows = []
    for idx in range(24):
        if idx % 2 == 0:
            clean_rows.append({"zip": "10001", "city": "NewYork", "age": "30", "code": "AA-10"})
        else:
            clean_rows.append({"zip": "90001", "city": "LosAngeles", "age": "32", "code": "AA-20"})
    clean_df = pd.DataFrame(clean_rows)
    dirty_df = clean_df.copy()

    # Inject errors:
    # 1. Outlier + pattern errors in age
    dirty_df.loc[2, "age"] = "9999"
    dirty_df.loc[5, "age"] = "-500"
    # 2. Pattern violation (brackets/special regex chars) in code
    dirty_df.loc[4, "code"] = "AA[10]"
    dirty_df.loc[9, "code"] = "AA/20"
    # 3. Functional dependency violation (zip -> city)
    dirty_df.loc[7, "city"] = "Chicago"
    dirty_df.loc[12, "city"] = "Boston"

    return dirty_df, clean_df


class TestRahaModules(unittest.TestCase):
    """Test Raha_modules low-level building blocks."""

    def setUp(self):
        self.dirty_df, self.clean_df = _build_synthetic_dataset()
        self.tmp_dir = tempfile.mkdtemp(prefix="raha_unit_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_value_normalizer_and_dataframe(self):
        self.assertEqual(mo.value_normalizer("  a\t\nb &amp; c "), "a b & c")
        self.assertEqual(mo.value_normalizer(np.nan), "")
        df = pd.DataFrame({"a": ["  x  ", None, "y\tz"]})
        norm = mo.normalize_dataframe(df)
        self.assertEqual(norm["a"].tolist(), ["x", "", "y z"])

    def test_pvd_handles_special_regex_characters(self):
        # '[' and ']' would break unescaped character classes in regex
        res_open = mo.execute_single_strategy((self.dirty_df, "syn", "PVD", ["code", "["], "native"))
        self.assertIn((4, 3), res_open["output"])
        res_close = mo.execute_single_strategy((self.dirty_df, "syn", "PVD", ["code", "]"], "native"))
        self.assertIn((4, 3), res_close["output"])

    def test_rvd_detects_functional_dependency_violations(self):
        res = mo.execute_single_strategy((self.dirty_df, "syn", "RVD", ["zip", "city"], "native"))
        # Both zip=10001 and zip=90001 have conflicting cities in dirty_df
        self.assertGreater(len(res["output"]), 0)
        flagged_cols = {c for (_, c) in res["output"]}
        self.assertEqual(flagged_cols, {0, 1})

    def test_od_native_and_dboost(self):
        res_native = mo.execute_single_strategy(
            (self.dirty_df, "syn", "OD", ["gaussian", "2.0"], "native")
        )
        # Rows 2 ('9999') and 5 ('-500') in column 2 ('age') are > 2 std away
        self.assertIn((2, 2), res_native["output"])

        res_dboost = mo.execute_single_strategy(
            (self.dirty_df, "syn", "OD", ["gaussian", "2.0"], "dboost")
        )
        self.assertIsInstance(res_dboost["output"], list)

    def test_kbvd_with_mini_kb_file(self):
        kb_file = os.path.join(self.tmp_dir, "zip_hasCity_city.tsv")
        with open(kb_file, "w", encoding="utf-8") as f:
            f.write("10001\thasCity\tNewYork\n")
            f.write("90001\thasCity\tLosAngeles\n")
        res = mo.execute_single_strategy((self.dirty_df, "syn", "KBVD", kb_file, "native"))
        # Rows 7 and 12 violate the zip -> city KB relation
        self.assertIn((7, 1), res["output"])
        self.assertIn((12, 1), res["output"])

    def test_safe_cosine_clustering_with_zero_vectors(self):
        # Rows 0, 1 are all-zero vectors; rows 2, 3 are non-zero
        fv = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        condensed = mo._safe_cosine_condensed_distance(fv)
        self.assertTrue(np.all(np.isfinite(condensed)))
        d = mo.RahaDataset(pd.DataFrame({"col": ["a", "b", "c", "d"]}))
        d.column_features = [fv]
        mo.build_clusters(d, labeling_budget=2)
        # At k=2, rows (0,1) and (2,3) should form 2 clean clusters without NaN failure
        self.assertEqual(len(d.clusters_k_j_c_ce[2][0]), 2)

    def test_label_propagation_homogeneity_vs_majority(self):
        d = mo.RahaDataset(pd.DataFrame({"col": ["a", "b", "c", "d"]}))
        # Put all 4 cells in a single cluster 0 at k=3
        d.clusters_k_j_c_ce = {3: {0: {0: {(0, 0): 1, (1, 0): 1, (2, 0): 1, (3, 0): 1}}}}
        d.cells_clusters_k_j_ce = {3: {0: {(0, 0): 0, (1, 0): 0, (2, 0): 0, (3, 0): 0}}}
        # Mixed labels: two dirty (1) and one clean (0)
        d.labeled_tuples = {0: 1, 1: 1}
        d.labeled_cells = {(0, 0): [1, ""], (1, 0): [1, ""], (2, 0): [0, ""]}

        ext_homo = mo.propagate_labels(d, True, "homogeneity")
        # Homogeneity must NOT propagate to unlabeled cell (3, 0) due to conflict
        self.assertNotIn((3, 0), ext_homo)

        ext_maj = mo.propagate_labels(d, True, "majority")
        # Majority (2 vs 1) propagates label 1 to cell (3, 0)
        self.assertEqual(ext_maj[(3, 0)], 1)

    def test_historical_strategy_filtering(self):
        hist_dirty, hist_clean = _build_synthetic_dataset()
        new_dirty = hist_dirty.rename(columns={"zip": "postal", "city": "town"})
        selected = mo.select_strategies_via_historical_data(
            new_df=new_dirty,
            historical_datasets=[
                {"name": "hist_city", "dirty_df": hist_dirty, "clean_df": hist_clean}
            ],
            algorithms=["OD", "PVD", "RVD"],
            od_backend="native",
            n_jobs=1,
        )
        self.assertGreater(len(selected), 0)
        # Verify adapted PVD/RVD column names belong to new_dirty schema
        for alg, cfg in selected:
            if alg == "PVD":
                self.assertIn(cfg[0], new_dirty.columns)
            elif alg == "RVD":
                self.assertIn(cfg[0], new_dirty.columns)
                self.assertIn(cfg[1], new_dirty.columns)


class TestRahaEstimator(unittest.TestCase):
    """Test Raha BaseEstimator end-to-end workflows."""

    def setUp(self):
        self.dirty_df, self.clean_df = _build_synthetic_dataset()
        self.tmp_dir = tempfile.mkdtemp(prefix="raha_est_")

    def tearDown(self):
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def test_predict_before_train_raises(self):
        detector = Raha()
        with self.assertRaises(RuntimeError):
            detector.predict(self.dirty_df)

    def test_missing_label_source_raises_clear_error(self):
        detector = Raha(
            labeling_budget=5,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            od_backend="native",
            n_jobs=1,
        )
        with self.assertRaises(ValueError):
            detector.train_and_predict(self.dirty_df)

    def test_oracle_clean_df_end_to_end_and_index_preservation(self):
        custom_index = pd.Index([f"row_{i}" for i in range(len(self.dirty_df))])
        dirty_indexed = self.dirty_df.copy()
        dirty_indexed.index = custom_index
        clean_indexed = self.clean_df.copy()
        clean_indexed.index = custom_index

        detector = Raha(
            labeling_budget=10,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            classification_model="GBC",
            od_backend="native",
            clean_df=clean_indexed,
            n_jobs=1,
            random_state=42,
        )
        mask = detector.train_and_predict(dirty_indexed)

        self.assertIsInstance(mask, pd.DataFrame)
        self.assertEqual(mask.shape, dirty_indexed.shape)
        self.assertEqual(list(mask.index), list(custom_index))
        self.assertEqual(list(mask.columns), list(dirty_indexed.columns))
        self.assertTrue(mask.dtypes.apply(lambda dt: dt == bool).all())

        metrics = detector.evaluate()
        self.assertGreater(metrics["f1"], 0.7)
        self.assertEqual(metrics["labeled_tuples"], 10)

    def test_callback_and_prelabeled_cells_modes(self):
        gt_diff = (self.dirty_df != self.clean_df)

        def oracle_callback(row_idx, _row_series):
            return [int(gt_diff.iloc[row_idx, j]) for j in range(gt_diff.shape[1])]

        det_cb = Raha(
            labeling_budget=8,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            classification_model="DTC",
            od_backend="native",
            label_func=oracle_callback,
            n_jobs=1,
            random_state=7,
        )
        mask_cb = det_cb.train_and_predict(self.dirty_df)
        self.assertEqual(mask_cb.shape, self.dirty_df.shape)
        self.assertEqual(len(det_cb.labeled_tuples_), 8)

        # Pre-supplied labeled_cells dictionary (with budget matching pre-labeled rows)
        pre_labels = {}
        for r in range(6):
            for c_name in self.dirty_df.columns:
                pre_labels[(r, c_name)] = int(gt_diff.loc[r, c_name])

        det_pre = Raha(
            labeling_budget=6,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            classification_model="SGDC",
            od_backend="native",
            labeled_cells=pre_labels,
            n_jobs=1,
            random_state=7,
        )
        mask_pre = det_pre.train_and_predict(self.dirty_df)
        self.assertEqual(mask_pre.shape, self.dirty_df.shape)

    def test_save_and_load_model(self):
        detector = Raha(
            labeling_budget=6,
            error_detection_algorithms=["OD", "PVD", "RVD"],
            od_backend="native",
            clean_df=self.clean_df,
            n_jobs=1,
            random_state=42,
        )
        mask_orig = detector.train_and_predict(self.dirty_df)
        save_path = os.path.join(self.tmp_dir, "raha_model.pkl")
        detector.save_model(save_path)
        loaded = Raha.load_model(save_path)
        mask_loaded = loaded.predict(self.dirty_df)
        pd.testing.assert_frame_equal(mask_orig, mask_loaded)


if __name__ == "__main__":
    unittest.main()
