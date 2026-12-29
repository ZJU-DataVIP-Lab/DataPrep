# -*- coding: utf-8 -*-
"""Runnable CLI example for Raha error detection in DataPrep."""

import argparse
import os
import sys
import time
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
parent_root = os.path.abspath(os.path.join(project_root, ".."))

for p in (project_root, parent_root):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.detection.Raha import Raha
    import dataprep.tabular.detection.Raha_modules as raha_mo
except ModuleNotFoundError:
    from tabular.detection.Raha import Raha
    import tabular.detection.Raha_modules as raha_mo


def evaluate_detection(name, df_clean, df_dirty, pred_mask, labeled_tuples, time_cost):
    clean_norm = raha_mo.normalize_dataframe(df_clean)
    dirty_norm = raha_mo.normalize_dataframe(df_dirty)

    common_idx = clean_norm.index.intersection(dirty_norm.index).intersection(pred_mask.index)
    common_col = clean_norm.columns.intersection(dirty_norm.columns).intersection(pred_mask.columns)

    clean = clean_norm.loc[common_idx, common_col]
    dirty = dirty_norm.loc[common_idx, common_col]
    pred = pred_mask.loc[common_idx, common_col].astype(bool)

    true_mask = dirty != clean

    tp = int((pred & true_mask).sum().sum())
    fp = int((pred & ~true_mask).sum().sum())
    fn = int((~pred & true_mask).sum().sum())
    tn = int((~pred & ~true_mask).sum().sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    true_row_dirty = true_mask.any(axis=1)
    pred_row_dirty = pred.any(axis=1)
    r_tp = int((pred_row_dirty & true_row_dirty).sum())
    r_prec = r_tp / int(pred_row_dirty.sum()) if int(pred_row_dirty.sum()) > 0 else 0.0
    r_rec = r_tp / int(true_row_dirty.sum()) if int(true_row_dirty.sum()) > 0 else 0.0
    r_f1 = 2 * r_prec * r_rec / (r_prec + r_rec) if (r_prec + r_rec) > 0 else 0.0

    return {
        "Model": name,
        "Precision": f"{precision:.2%}",
        "Recall": f"{recall:.2%}",
        "F1": f"{f1:.2%}",
        "Tuple_F1": f"{r_f1:.2%}",
        "Labeled Tuples": labeled_tuples,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Detected Cells": int(pred.sum().sum()),
        "True Error Cells": int(true_mask.sum().sum()),
        "Time(s)": round(time_cost, 2),
    }


def save_detected_detail(df_dirty, pred_mask, save_path, df_clean=None):
    dirty_norm = raha_mo.normalize_dataframe(df_dirty)
    pred_mask = pred_mask.astype(bool)
    clean_norm = raha_mo.normalize_dataframe(df_clean) if df_clean is not None else None

    common_idx = dirty_norm.index.intersection(pred_mask.index)
    common_col = dirty_norm.columns.intersection(pred_mask.columns)

    records = []
    for i in common_idx:
        for col in common_col:
            if pred_mask.loc[i, col]:
                record = {
                    "row": i,
                    "column": col,
                    "dirty_value": dirty_norm.loc[i, col],
                }
                if clean_norm is not None and col in clean_norm.columns and i in clean_norm.index:
                    clean_value = clean_norm.loc[i, col]
                    record["clean_value"] = clean_value
                    record["is_true_error"] = dirty_norm.loc[i, col] != clean_value
                records.append(record)

    detail_df = pd.DataFrame(records)
    detail_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return detail_df


if __name__ == "__main__":
    default_dirty = os.path.join(project_root, "datasets", "beers", "beers_dirty_300.csv")
    default_clean = os.path.join(project_root, "datasets", "beers", "beers_clean_300.csv")

    parser = argparse.ArgumentParser(description="Run Raha configuration-free error detection.")
    parser.add_argument("--dirty_path", default=default_dirty, help="Path to dirty CSV.")
    parser.add_argument("--clean_path", default=default_clean, help="Path to clean CSV for oracle labeling & evaluation.")
    parser.add_argument("--labeling_budget", type=int, default=20, help="Tuple labeling budget (theta_labels).")
    parser.add_argument(
        "--algorithms",
        default="OD,PVD,RVD,KBVD",
        help="Comma-separated strategy families from OD,PVD,RVD,KBVD,TFIDF.",
    )
    parser.add_argument(
        "--classification_model",
        default="GBC",
        choices=["GBC", "ABC", "DTC", "GNB", "KNC", "SGDC", "SVC"],
        help="Per-column classifier.",
    )
    parser.add_argument(
        "--label_propagation_method",
        default="homogeneity",
        choices=["homogeneity", "majority"],
        help="Cluster label propagation conflict resolution.",
    )
    parser.add_argument(
        "--od_backend",
        default="dboost",
        choices=["dboost", "native"],
        help="Outlier detection strategy backend.",
    )
    parser.add_argument("--user_labeling_accuracy", type=float, default=1.0, help="Simulated user label accuracy.")
    parser.add_argument("--n_jobs", type=int, default=4, help="Parallel worker processes for strategy execution.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", default="./temp/runs_raha_detection", help="Output directory.")
    parser.add_argument("--interactive", action="store_true", help="Interactively label tuples if clean_path omitted.")
    parser.add_argument("--verbose", action="store_true", help="Print verbose Raha progress logs.")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    mask_path = os.path.join(args.output_dir, "error_mask_raha.csv")
    result_path = os.path.join(args.output_dir, "raha_detection_result.csv")
    detail_path = os.path.join(args.output_dir, "raha_detected_detail.csv")

    print("Loading Data...")
    df_dirty = raha_mo.read_csv_normalized(args.dirty_path)
    df_clean = None
    if args.clean_path and os.path.exists(args.clean_path):
        df_clean = raha_mo.read_csv_normalized(args.clean_path)
        common_cols = [c for c in df_dirty.columns if c in df_clean.columns]
        if len(common_cols) == df_dirty.shape[1]:
            df_clean = df_clean[common_cols]
        min_len = min(len(df_clean), len(df_dirty))
        df_clean = df_clean.iloc[:min_len].reset_index(drop=True)
        df_dirty = df_dirty.iloc[:min_len].reset_index(drop=True)

    algorithms = [x.strip() for x in args.algorithms.split(",") if x.strip()]
    print(f"Data ready. Shape: {df_dirty.shape}, Algorithms: {algorithms}, Budget: {args.labeling_budget}")

    detector = Raha(
        labeling_budget=args.labeling_budget,
        error_detection_algorithms=algorithms,
        classification_model=args.classification_model,
        label_propagation_method=args.label_propagation_method,
        user_labeling_accuracy=args.user_labeling_accuracy,
        od_backend=args.od_backend,
        clean_df=df_clean,
        interactive=args.interactive,
        n_jobs=args.n_jobs,
        result_dir=args.output_dir,
        random_state=args.seed,
        verbose=args.verbose,
    )

    t0 = time.time()
    error_mask = detector.train_and_predict(df_dirty)
    cost = time.time() - t0

    error_mask.to_csv(mask_path, index=False)
    detail_df = save_detected_detail(df_dirty, error_mask, detail_path, df_clean=df_clean)

    print("-" * 80)
    if df_clean is not None:
        summary = evaluate_detection(
            name="Raha",
            df_clean=df_clean,
            df_dirty=df_dirty,
            pred_mask=error_mask,
            labeled_tuples=len(detector.labeled_tuples_),
            time_cost=cost,
        )
        result_df = pd.DataFrame([summary])
        result_df.to_csv(result_path, index=False, encoding="utf-8-sig")
        print(result_df.to_string(index=False))
        print("-" * 80)
        print(f"Detection result saved to: {result_path}")
    else:
        print(f"Detected cells: {int(error_mask.sum().sum())}")
        print(f"Time(s)       : {round(cost, 2)}")
        print("-" * 80)

    print(f"Error mask saved to     : {mask_path}")
    print(f"Detected detail saved to: {detail_path}")
    print(f"Detected detail number  : {len(detail_df)}")
    print("-" * 80)
    print("\nRaha detection finished.")
