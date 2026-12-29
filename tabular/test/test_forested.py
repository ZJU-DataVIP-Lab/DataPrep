# -*- coding: utf-8 -*-
"""Live API integration test for ForestED using environment OPENAI_API_KEY."""

import os
import sys
import time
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
    from dataprep.tabular.detection.ForestED import ForestED
    import dataprep.tabular.detection.ForestED_modules as mo
except ModuleNotFoundError:
    from tabular.detection.ForestED import ForestED
    import tabular.detection.ForestED_modules as mo


class TestForestEDLiveAPI(unittest.TestCase):
    """End-to-end integration test with real LLM endpoint and original ForestED logic."""

    def test_live_beers_300(self):
        api_key, base_url = mo.resolve_api_credentials()
        if not api_key or api_key == "EMPTY":
            self.skipTest("No OPENAI_API_KEY configured in environment.")

        dirty_path = os.path.join(dataprep_dir, "datasets/beers/beers_dirty_300.csv")
        clean_path = os.path.join(dataprep_dir, "datasets/beers/beers_clean_300.csv")

        df_dirty = pd.read_csv(dirty_path, dtype=str, keep_default_na=False)
        df_clean = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
        if "index" in df_dirty.columns:
            df_dirty = df_dirty.drop(columns=["index"])
        if "index" in df_clean.columns:
            df_clean = df_clean.drop(columns=["index"])

        t0 = time.perf_counter()
        detector = ForestED(
            n_trees=2,
            partition_size=5,
            gnn_epochs=10,
            max_workers=2,
            verbose=True,
        )
        mask = detector.train_and_predict(df_dirty)
        elapsed = time.perf_counter() - t0
        metrics = detector.evaluate(clean_data=df_clean)
        proba = detector.predict_proba()

        print(
            f"\n[Live ForestED] beers_300 | P={metrics['precision']:.2%} | "
            f"R={metrics['recall']:.2%} | F1={metrics['f1']:.2%} | "
            f"Tuple_F1={metrics['tuple_f1']:.2%} | detected={metrics['detected_cells']} | "
            f"tokens={metrics['total_tokens']} | time={elapsed:.2f}s"
        )
        self.assertEqual(mask.shape, df_dirty.shape)
        self.assertEqual(proba.shape, df_dirty.shape)
        self.assertEqual(mask.dtypes.unique().tolist(), [np.dtype("bool")])
        self.assertGreater(metrics["detected_cells"], 0)

        err_coords = list(zip(*mask.to_numpy().nonzero()))
        r0, c0 = int(err_coords[0][0]), int(err_coords[0][1])
        exp = detector.explain_cell(r0, c0)
        self.assertTrue(exp["is_error"])
        self.assertEqual(len(exp["tree_explanations"]), 2)


if __name__ == "__main__":
    unittest.main()
