# -*- coding: utf-8 -*-
"""Functional smoke test for Raha error detection in DataPrep."""

import os
import sys
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
dataprep_dir = os.path.abspath(os.path.join(current_dir, "../.."))

for p in (dataprep_dir, project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.detection.Raha import Raha
except ModuleNotFoundError:
    from tabular.detection.Raha import Raha


def setup_data():
    clean_df = pd.DataFrame({
        "name": ["Alice", "Bob", "Carol", "Charlie", "David", "Frank", "Grace", "Hebe", "Ivy", "Jack"],
        "age": ["25", "30", "27", "35", "40", "28", "22", "45", "33", "29"],
        "zip": ["10001", "90001", "10001", "94101", "10001", "90001", "94101", "10001", "90001", "94101"],
        "city": ["NY", "LA", "NY", "SF", "NY", "LA", "SF", "NY", "LA", "SF"],
    })
    dirty_df = clean_df.copy()
    dirty_df.loc[2, "age"] = "999"
    dirty_df.loc[2, "city"] = "Unknown_123"
    dirty_df.loc[7, "city"] = "LA"  # Violates FD zip=10001 -> NY
    return dirty_df, clean_df


def print_errors_nicely(df_data, df_mask):
    print("\n" + "=" * 40)
    print("      Raha 错误检测报告")
    print("=" * 40)
    error_count = 0
    for col in df_mask.columns:
        for idx, is_error in df_mask[col].items():
            if is_error:
                val = df_data.at[idx, col]
                print(f"[发现错误] 第 {idx} 行, 列 '{col}' -> 异常值: {val}")
                error_count += 1
    if error_count == 0:
        print("未发现任何错误。")
    else:
        print("-" * 40)
        print(f"总计发现 {error_count} 个错误。")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    dirty_df, clean_df = setup_data()
    detector = Raha(
        labeling_budget=4,
        error_detection_algorithms=["OD", "PVD", "RVD"],
        clean_df=clean_df,
        n_jobs=1,
        random_state=42,
        verbose=True,
    )
    res_mask = detector.train_and_predict(dirty_df)
    print_errors_nicely(dirty_df, res_mask)
    print("Metrics:", detector.evaluate())
