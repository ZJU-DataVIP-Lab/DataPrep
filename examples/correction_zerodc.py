# -*- coding: utf-8 -*-
"""Example script demonstrating ZeroDC Coupled Detection + Error Correction in DataPrep."""
import os
import sys
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
dataprep_dir = os.path.abspath(os.path.join(current_dir, "../"))
for p in (dataprep_dir, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    from dataprep.tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC
except ModuleNotFoundError:
    from tabular.detection.ZeroDC import ZeroDC as DetectionZeroDC
    from tabular.correction.ZeroDC import ZeroDC as CorrectionZeroDC


def run_correction_example():
    dirty_path = os.path.join(dataprep_dir, "datasets/beers/beers_dirty_small.csv")
    clean_path = os.path.join(dataprep_dir, "datasets/beers/beers_clean_small.csv")

    df_dirty = pd.read_csv(dirty_path, dtype=str)
    df_clean = pd.read_csv(clean_path, dtype=str)

    # Coupled ZeroDC workflow: run detection first, then reuse its active-feedback samples for repair
    detector = DetectionZeroDC(feedback_rounds=5, clean_df=df_clean, verbose=True)
    detector.train_and_predict(df_dirty)

    corrector = CorrectionZeroDC(detector=detector, clean_df=df_clean, verbose=True)
    repaired_df = corrector.train_and_predict(df_dirty)
    metrics = corrector.evaluate(clean_data=df_clean)
    print(
        f"[ZeroDC Correction] Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
    )
    return repaired_df


if __name__ == "__main__":
    run_correction_example()
