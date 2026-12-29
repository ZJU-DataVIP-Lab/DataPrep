# -*- coding: utf-8 -*-
"""Runnable CLI example for Baran error correction (and Raha + Baran) in DataPrep."""

import argparse
import os
import sys
import time
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
PARENT_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, ".."))

for p in (PROJECT_ROOT, PARENT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from dataprep.tabular.correction.Baran import Baran
    import dataprep.tabular.correction.Baran_modules as baran_mo
    from dataprep.tabular.detection.Raha import Raha
except ModuleNotFoundError:
    from tabular.correction.Baran import Baran
    import tabular.correction.Baran_modules as baran_mo
    from tabular.detection.Raha import Raha


def evaluate_correction(name, df_clean, df_dirty, df_corrected, labeled_tuples, time_cost):
    gt = baran_mo.normalize_dataframe(df_clean)
    dirty = baran_mo.normalize_dataframe(df_dirty)
    pred = baran_mo.normalize_dataframe(df_corrected)

    common_idx = gt.index.intersection(dirty.index).intersection(pred.index)
    common_col = gt.columns.intersection(dirty.columns).intersection(pred.columns)

    gt = gt.loc[common_idx, common_col]
    dirty = dirty.loc[common_idx, common_col]
    pred = pred.loc[common_idx, common_col]

    gt_error_mask = dirty.ne(gt)
    repaired_error_mask = pred.ne(gt)
    changed_mask = pred.ne(dirty)

    total_errors = int(gt_error_mask.values.sum())
    fixed_count = int((gt_error_mask & pred.eq(gt)).values.sum())
    changed_count = int(changed_mask.values.sum())
    remaining_errors = int(repaired_error_mask.values.sum())
    new_errors = int((changed_mask & ~gt_error_mask & pred.ne(gt)).values.sum())

    repair_precision = fixed_count / changed_count if changed_count > 0 else 0.0
    repair_recall = fixed_count / total_errors if total_errors > 0 else 0.0
    repair_f1 = (
        2 * repair_precision * repair_recall / (repair_precision + repair_recall)
        if (repair_precision + repair_recall) > 0
        else 0.0
    )
    edr = (total_errors - remaining_errors) / total_errors if total_errors > 0 else 0.0

    return {
        "Model": name,
        "Repair Precision": f"{repair_precision:.2%}",
        "Repair Recall": f"{repair_recall:.2%}",
        "Repair F1": f"{repair_f1:.2%}",
        "EDR": f"{edr:.2%}",
        "Labeled Tuples": labeled_tuples,
        "Fixed/Total": f"{fixed_count}/{total_errors}",
        "Changed Cells": changed_count,
        "New Errors": new_errors,
        "Time(s)": round(time_cost, 2),
    }


def save_changed_detail(df_dirty, df_corrected, save_path, df_clean=None):
    dirty = baran_mo.normalize_dataframe(df_dirty)
    pred = baran_mo.normalize_dataframe(df_corrected)
    gt = baran_mo.normalize_dataframe(df_clean) if df_clean is not None else None

    common_idx = dirty.index.intersection(pred.index)
    common_col = dirty.columns.intersection(pred.columns)

    records = []
    for i in common_idx:
        for col in common_col:
            dirty_val = dirty.loc[i, col]
            pred_val = pred.loc[i, col]
            if dirty_val != pred_val:
                rec = {
                    "row": i,
                    "column": col,
                    "dirty_value": dirty_val,
                    "repaired_value": pred_val,
                }
                if gt is not None and i in gt.index and col in gt.columns:
                    gt_val = gt.loc[i, col]
                    rec["clean_value"] = gt_val
                    rec["is_dirty_error"] = dirty_val != gt_val
                    rec["is_correct"] = pred_val == gt_val
                    rec["is_new_error"] = (dirty_val == gt_val) and (pred_val != gt_val)
                records.append(rec)

    detail_df = pd.DataFrame(records)
    detail_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    return detail_df


if __name__ == "__main__":
    default_dirty = os.path.join(PROJECT_ROOT, "datasets", "beers", "beers_dirty_300.csv")
    default_clean = os.path.join(PROJECT_ROOT, "datasets", "beers", "beers_clean_300.csv")

    parser = argparse.ArgumentParser(description="Run Baran configuration-free error correction.")
    parser.add_argument("--dirty_path", default=default_dirty, help="Path to dirty CSV.")
    parser.add_argument("--clean_path", default=default_clean, help="Path to clean CSV for oracle labeling & evaluation.")
    parser.add_argument("--detection_mask_path", default=None, help="Path to external boolean detection mask CSV.")
    parser.add_argument(
        "--use_perfect_detection_mask",
        action="store_true",
        help="Use oracle detection mask (dirty != clean) for Perfect ED + Baran benchmarking.",
    )
    parser.add_argument(
        "--run_raha",
        action="store_true",
        help="Run Raha error detection upstream before Baran.",
    )
    parser.add_argument(
        "--integrated_raha",
        action="store_true",
        help="Reuse Raha's 20 labeled tuples directly in Baran (Raha + Baran (In)).",
    )
    parser.add_argument("--labeling_budget", type=int, default=20, help="Tuple labeling budget (theta_Labels).")
    parser.add_argument(
        "--models",
        default="VaM,ViM,DoM",
        help="Comma-separated corrector model families from VaM,ViM,DoM.",
    )
    parser.add_argument(
        "--classification_model",
        default="ABC",
        choices=["ABC", "DTC", "GBC", "GNB", "KNC", "SGDC", "SVC"],
        help="Per-column binary classifier.",
    )
    parser.add_argument(
        "--use_pretrained_value_models",
        action="store_true",
        help="Enable Wikipedia transfer learning for Value-based models (Baran with TL).",
    )
    parser.add_argument(
        "--tuple_sampling",
        default="baran",
        choices=["baran", "uniform"],
        help="Tuple sampling strategy.",
    )
    parser.add_argument("--apply_only_detected", action="store_true", help="Strictly modify only detected cells.")
    parser.add_argument("--n_jobs", type=int, default=4, help="Parallel workers if --run_raha is used.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", default="./temp/runs_baran_correction", help="Output directory.")
    parser.add_argument("--interactive", action="store_true", help="Interactive CLI tuple labeling.")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging.")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    repaired_path = os.path.join(args.output_dir, "repaired_baran.csv")
    result_path = os.path.join(args.output_dir, "baran_correction_result.csv")
    detail_path = os.path.join(args.output_dir, "baran_changed_detail.csv")
    repair_mask_path = os.path.join(args.output_dir, "baran_repair_mask.csv")

    print("Loading Data...")
    df_dirty = baran_mo.read_csv_normalized(args.dirty_path)
    df_clean = None
    if args.clean_path and os.path.exists(args.clean_path):
        df_clean = baran_mo.read_csv_normalized(args.clean_path)
        common_cols = [c for c in df_dirty.columns if c in df_clean.columns]
        if len(common_cols) == df_dirty.shape[1]:
            df_clean = df_clean[common_cols]
        min_len = min(len(df_clean), len(df_dirty))
        df_clean = df_clean.iloc[:min_len].reset_index(drop=True)
        df_dirty = df_dirty.iloc[:min_len].reset_index(drop=True)

    # Default to --run_raha if neither detection_mask_path nor use_perfect_detection_mask was specified
    use_perfect = args.use_perfect_detection_mask
    run_raha = args.run_raha or (args.detection_mask_path is None and not use_perfect)

    t0 = time.time()
    raha_detector = None
    mode_label = "Baran"

    if run_raha:
        print(f"Running upstream Raha detector (budget={args.labeling_budget})...")
        raha_detector = Raha(
            labeling_budget=args.labeling_budget,
            clean_df=df_clean,
            interactive=args.interactive,
            n_jobs=args.n_jobs,
            random_state=args.seed,
            verbose=args.verbose,
        )
        raha_detector.train(df_dirty)
        mode_label = "Raha+Baran(In)" if args.integrated_raha else "Raha+Baran"
    elif use_perfect:
        mode_label = "PerfectED+Baran"

    if args.use_pretrained_value_models:
        mode_label += "(TL)"

    corrector_families = [x.strip() for x in args.models.split(",") if x.strip()]
    print(f"Running {mode_label} on shape {df_dirty.shape} with models={corrector_families}...")

    corrector = Baran(
        labeling_budget=args.labeling_budget,
        classification_model=args.classification_model,
        error_corrector_models=corrector_families,
        use_pretrained_value_models=args.use_pretrained_value_models,
        tuple_sampling=args.tuple_sampling,
        detection_path=args.detection_mask_path,
        raha_detector=raha_detector,
        integrated_raha=args.integrated_raha,
        use_perfect_detection=use_perfect,
        apply_only_detected=args.apply_only_detected,
        clean_df=df_clean,
        interactive=args.interactive,
        result_dir=args.output_dir,
        random_state=args.seed,
        verbose=args.verbose,
    )

    repaired_df = corrector.train_and_predict(df_dirty)
    cost = time.time() - t0

    repaired_df.to_csv(repaired_path, index=False, encoding="utf-8-sig")
    corrector.repair_mask_.to_csv(repair_mask_path, index=False, encoding="utf-8-sig")
    detail_df = save_changed_detail(df_dirty, repaired_df, detail_path, df_clean=df_clean)

    print("-" * 80)
    if df_clean is not None:
        summary = evaluate_correction(
            name=mode_label,
            df_clean=df_clean,
            df_dirty=df_dirty,
            df_corrected=repaired_df,
            labeled_tuples=len(corrector.labeled_tuples_),
            time_cost=cost,
        )
        result_df = pd.DataFrame([summary])
        result_df.to_csv(result_path, index=False, encoding="utf-8-sig")
        print(result_df.to_string(index=False))
        print("-" * 80)
        print(f"Correction result saved to: {result_path}")
    else:
        print(f"Changed cells: {int(corrector.repair_mask_.values.sum())}")
        print(f"Time(s)      : {round(cost, 2)}")
        print("-" * 80)

    print(f"Repaired data saved to    : {repaired_path}")
    print(f"Repair mask saved to      : {repair_mask_path}")
    print(f"Changed detail saved to   : {detail_path} ({len(detail_df)} cells)")
    print("-" * 80)
    print("\nBaran correction finished.")
