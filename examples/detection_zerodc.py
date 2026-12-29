# -*- coding: utf-8 -*-
"""Example script demonstrating ZeroDC Error Detection in DataPrep."""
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
    from dataprep.tabular.detection.ZeroDC import ZeroDC
except ModuleNotFoundError:
    from tabular.detection.ZeroDC import ZeroDC


def run_detection_example():
    dirty_path = os.path.join(dataprep_dir, "datasets/beers/beers_dirty_small.csv")
    clean_path = os.path.join(dataprep_dir, "datasets/beers/beers_clean_small.csv")

    df_dirty = pd.read_csv(dirty_path, dtype=str)
    df_clean = pd.read_csv(clean_path, dtype=str)

    detector = ZeroDC(
        feedback_rounds=5,
        clean_df=df_clean,
        verbose=True,
    )
    error_mask = detector.train_and_predict(df_dirty)
    metrics = detector.evaluate(clean_data=df_clean)
    print(
        f"[ZeroDC Detection] Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}"
    )
    return error_mask


if __name__ == "__main__":
    run_detection_example()
