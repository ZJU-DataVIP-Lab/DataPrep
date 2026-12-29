# -*- coding: utf-8 -*-
"""Live API integration test for ZeroDC (Detection + Coupled Correction) on server-1529."""
import os
import sys
import time
import unittest
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
dataprep_dir = os.path.abspath(os.path.join(current_dir, "../.."))
for p in (dataprep_dir, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    import dataprep.tabular.detection.ZeroDC_modules as det_mo
    from dataprep.tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC
except ModuleNotFoundError:
    from tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    import tabular.detection.ZeroDC_modules as det_mo
    from tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC


class TestZeroDCLiveAPI(unittest.TestCase):
    """End-to-end live test of ZeroDC Detection -> Coupled Correction on Beers."""

    def test_live_zerodc_beers_small(self):
        api_key, _ = det_mo.resolve_api_credentials()
        if not api_key or api_key == "EMPTY":
            self.skipTest("No OPENAI_API_KEY configured in environment.")

        dirty_path = os.path.join(dataprep_dir, "datasets/beers/beers_dirty_small.csv")
        clean_path = os.path.join(dataprep_dir, "datasets/beers/beers_clean_small.csv")
        if not (os.path.exists(dirty_path) and os.path.exists(clean_path)):
            dirty_path = os.path.join(dataprep_dir, "datasets/beers/beers_dirty_300.csv")
            clean_path = os.path.join(dataprep_dir, "datasets/beers/beers_clean_300.csv")

        df_dirty = pd.read_csv(dirty_path, dtype=str).head(80).reset_index(drop=True)
        df_clean = pd.read_csv(clean_path, dtype=str).head(80).reset_index(drop=True)
        # Select representative columns containing formatting/missing/FD errors for fast live verification
        keep_cols = [c for c in ("ounces", "abv", "brewery_id", "city", "state") if c in df_dirty.columns]
        if len(keep_cols) >= 3:
            df_dirty = df_dirty[keep_cols].copy()
            df_clean = df_clean[keep_cols].copy()

        t0 = time.perf_counter()
        detector = DetectionZeroDC(
            feedback_rounds=2,
            clean_df=df_clean,
            max_workers=3,
            verbose=True,
        )
        det_mask = detector.train_and_predict(df_dirty)
        det_metrics = detector.evaluate(clean_data=df_clean)

        corrector = CorrectionZeroDC(
            detector=detector,
            clean_df=df_clean,
            max_workers=3,
            verbose=True,
        )
        repaired_df = corrector.train_and_predict(df_dirty)
        cor_metrics = corrector.evaluate(clean_data=df_clean)
        elapsed = time.perf_counter() - t0

        print(
            f"\n[Live ZeroDC Detection]  P={det_metrics['precision']:.2%} | "
            f"R={det_metrics['recall']:.2%} | F1={det_metrics['f1']:.2%} | TP={det_metrics['TP']}"
        )
        print(
            f"[Live ZeroDC Correction] P={cor_metrics['precision']:.2%} | "
            f"R={cor_metrics['recall']:.2%} | F1={cor_metrics['f1']:.2%} | "
            f"repaired={cor_metrics['repaired_cells']}/{cor_metrics['dirty_cells']} | time={elapsed:.2f}s"
        )

        self.assertEqual(det_mask.shape, df_dirty.shape)
        self.assertEqual(repaired_df.shape, df_dirty.shape)
        self.assertGreater(det_metrics["TP"], 0)
        self.assertGreater(cor_metrics["correctly_repaired_cells"], 0)


if __name__ == "__main__":
    unittest.main()
