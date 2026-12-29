# -*- coding: utf-8 -*-
"""Functional smoke test for Baran (and Raha + Baran) in DataPrep."""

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
    from dataprep.tabular.correction.Baran import Baran
except ModuleNotFoundError:
    from tabular.correction.Baran import Baran


def setup_paper_example_data():
    # Table 1 from Baran PVLDB 2020 + repeated patterns
    clean_df = pd.DataFrame({
        "ID": ["1", "2", "3", "4", "5", "6"],
        "Name": ["Hana", "Hana", "Gandom", "Christopher", "Gandom", "Hana"],
        "Address": ["5th Street", "5th Street", "7th Street", "9th Street", "7th Street", "5th Street"],
    })
    dirty_df = pd.DataFrame({
        "ID": ["1", "2", "3", "4", "5", "6"],
        "Name": ["H", "Hana", "Gandom", "Chris", "Gandom", "Hana"],
        "Address": ["5th Str", "-", "7th Street", "9th Str", "-", "5th Str"],
    })
    return dirty_df, clean_df


if __name__ == "__main__":
    dirty_df, clean_df = setup_paper_example_data()
    corrector = Baran(
        labeling_budget=2,
        use_pretrained_value_models=True,
        use_perfect_detection=True,
        clean_df=clean_df,
        random_state=42,
        verbose=True,
    )
    repaired_df = corrector.train_and_predict(dirty_df)
    print("\n=== Dirty DataFrame ===")
    print(dirty_df)
    print("\n=== Repaired DataFrame ===")
    print(repaired_df)
    print("\n=== Metrics ===")
    print(corrector.evaluate())
