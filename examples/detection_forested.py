# -*- coding: utf-8 -*-
"""Runnable CLI example for ForestED error detection in DataPrep."""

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
    from dataprep.tabular.detection.ForestED import ForestED
except ModuleNotFoundError:
    from tabular.detection.ForestED import ForestED


def main():
    parser = argparse.ArgumentParser(
        description="Run ForestED (LLM-induced hybrid decision forest) error detection."
    )
    parser.add_argument(
        "--dirty",
        type=str,
        default=os.path.join(project_root, "datasets/hospital/hospital_dirty.csv"),
        help="Path to dirty CSV file.",
    )
    parser.add_argument(
        "--clean",
        type=str,
        default=os.path.join(project_root, "datasets/hospital/hospital_clean.csv"),
        help="Optional path to clean ground-truth CSV file for evaluation.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model name (defaults to FORESTED_MODEL / ZEROED_MODEL / gpt-5.6-terra).",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key (defaults to OPENAI_API_KEY in environment).",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (defaults to OPENAI_BASE_URL in environment).",
    )
    parser.add_argument(
        "--n_trees",
        type=int,
        default=3,
        help="Number of induced decision trees R (default: 3 for quick demo, paper uses 5-10).",
    )
    parser.add_argument(
        "--partition_size",
        type=int,
        default=10,
        help="Sampled tuples per tree partition (default: 10).",
    )
    parser.add_argument(
        "--consensus",
        type=str,
        default="dawid_skene",
        choices=["dawid_skene", "majority", "unanimous"],
        help="Ensemble consensus strategy.",
    )
    parser.add_argument(
        "--pred_model",
        type=str,
        default="gnn",
        choices=["gnn", "mlp", "rule_only"],
        help="Relational node model type.",
    )
    parser.add_argument(
        "--result_dir",
        type=str,
        default=os.path.join(project_root, "temp/forested_demo"),
        help="Directory for saving induced tree specs and masks.",
    )
    parser.add_argument(
        "--save_results",
        action="store_true",
        help="Persist catalog, induced tree specs, and reliability scores.",
    )
    args = parser.parse_args()

    df_dirty = pd.read_csv(args.dirty, dtype=str, keep_default_na=False)
    if "index" in df_dirty.columns:
        df_dirty = df_dirty.drop(columns=["index"])

    df_clean = None
    if args.clean and os.path.isfile(args.clean):
        df_clean = pd.read_csv(args.clean, dtype=str, keep_default_na=False)
        if "index" in df_clean.columns:
            df_clean = df_clean.drop(columns=["index"])

    t0 = time.perf_counter()
    detector = ForestED(
        model_name=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        n_trees=args.n_trees,
        partition_size=args.partition_size,
        consensus_strategy=args.consensus,
        pred_model=args.pred_model,
        result_dir=args.result_dir,
        save_results=args.save_results,
        verbose=True,
    )
    pred_mask = detector.train_and_predict(df_dirty)
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 72)
    print(f"ForestED Detection Summary (time={elapsed:.2f}s, tokens={detector.token_usage_['total']})")
    print("=" * 72)
    print("Tree reliabilities (EM):", detector.tree_reliabilities_)

    if df_clean is not None:
        metrics = detector.evaluate(clean_data=df_clean)
        print(
            f"Cell  Precision={metrics['precision']:.2%}, "
            f"Recall={metrics['recall']:.2%}, F1={metrics['f1']:.2%}"
        )
        print(
            f"Tuple Precision={metrics['tuple_precision']:.2%}, "
            f"Recall={metrics['tuple_recall']:.2%}, F1={metrics['tuple_f1']:.2%}"
        )
        print(
            f"Detected={metrics['detected_cells']} / TrueErrors={metrics['true_errors']} "
            f"(TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']})"
        )

    # Print one sample explanation for an identified erroneous cell
    err_coords = list(zip(*pred_mask.to_numpy().nonzero()))
    if err_coords:
        r0, c0 = int(err_coords[0][0]), int(err_coords[0][1])
        exp = detector.explain_cell(r0, c0)
        print(
            f"\nSample explanation for cell (row={r0}, col='{exp['column']}', "
            f"val='{exp['value']}') -> P(error)={exp['error_probability']:.4f}:"
        )
        for tr in exp["tree_explanations"]:
            path_str = " -> ".join(step["node_id"] for step in tr["trace"])
            print(
                f"  Tree {tr['tree_id']} (rel={tr['reliability']:.4f}): "
                f"pred={tr['prediction']} | path: {path_str}"
            )


if __name__ == "__main__":
    main()
