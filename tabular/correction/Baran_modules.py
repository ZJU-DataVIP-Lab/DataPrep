# -*- coding: utf-8 -*-
"""Core algorithms and helper pipelines for Baran error correction (PVLDB 2020).

Reference:
    Mohammad Mahdavi and Ziawasch Abedjan, "Baran: Effective Error Correction
    via a Unified Context Representation and Transfer Learning", PVLDB 13(11), 2020.
"""

from __future__ import annotations

import bz2
import copy
import difflib
import html
import io
import json
import math
import multiprocessing
import os
import pickle
import random
import re
import unicodedata
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import sklearn.ensemble
import sklearn.linear_model
import sklearn.naive_bayes
import sklearn.neighbors
import sklearn.svm
import sklearn.tree


DEFAULT_PRETRAINED_MODELS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Baran_tools",
    "pretrained_value_based_models.dictionary",
)

IGNORE_SIGN = "<<<IGNORE_THIS_VALUE>>>"


class Logger:
    """Simple logger supporting optional file output and console printing."""

    def __init__(self, result_dir: Optional[str] = None, verbose: bool = False):
        self.verbose = verbose
        self.log_path: Optional[str] = None
        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
            self.log_path = os.path.join(result_dir, "baran.log")

    def info(self, msg: str) -> None:
        if self.verbose:
            print(f"[Baran] {msg}")
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{msg}\n")


def value_normalizer(value: Any) -> str:
    """Normalize a cell value to string matching Raha/Baran Dataset normalizer."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    text = html.unescape(text)
    text = re.sub(r"[\t\n ]+", " ", text, flags=re.UNICODE)
    return text.strip("\t\n ")


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize all cell values in a DataFrame across pandas 1.x / 2.x."""
    df_clean = df.fillna("")
    if hasattr(df_clean, "map"):
        return df_clean.map(value_normalizer)
    return df_clean.applymap(value_normalizer)


def read_csv_normalized(csv_path: str) -> pd.DataFrame:
    """Read CSV as strings and normalize whitespace/HTML entities."""
    df = pd.read_csv(
        csv_path,
        sep=",",
        header="infer",
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    return normalize_dataframe(df)


def parse_detection_mask_to_cells(
    detection_source: Union[pd.DataFrame, np.ndarray, str, Dict[Tuple[int, Any], Any]],
    dirty_df: pd.DataFrame,
) -> Dict[Tuple[int, int], str]:
    """Convert a mask DataFrame/ndarray/CSV path or cell dict to {(row_idx, col_idx): ''}."""
    n_rows, n_cols = dirty_df.shape
    col_to_idx = {str(col): idx for idx, col in enumerate(dirty_df.columns)}
    detected_cells: Dict[Tuple[int, int], str] = {}

    if isinstance(detection_source, dict):
        for (r_key, c_key), val in detection_source.items():
            r_idx = int(r_key)
            c_idx = col_to_idx[str(c_key)] if not isinstance(c_key, (int, np.integer)) and str(c_key) in col_to_idx else int(c_key)
            if 0 <= r_idx < n_rows and 0 <= c_idx < n_cols:
                detected_cells[(r_idx, c_idx)] = str(val) if val is not None else ""
        return detected_cells

    if isinstance(detection_source, str):
        mask_df = pd.read_csv(detection_source)
        for drop_col in ("index", "Unnamed: 0"):
            if drop_col in mask_df.columns and drop_col not in dirty_df.columns:
                mask_df = mask_df.drop(columns=[drop_col])
    elif isinstance(detection_source, pd.DataFrame):
        mask_df = detection_source.copy()
    elif isinstance(detection_source, np.ndarray):
        if detection_source.shape != (n_rows, n_cols):
            raise ValueError(
                f"detection_mask shape {detection_source.shape} does not match dirty_df shape {(n_rows, n_cols)}."
            )
        rows, cols = np.where(detection_source.astype(bool))
        return {(int(r), int(c)): "" for r, c in zip(rows, cols)}
    else:
        raise TypeError("Unsupported detection_mask type.")

    # Align columns if shared names match
    common_cols = [c for c in dirty_df.columns if c in mask_df.columns]
    if len(common_cols) == n_cols:
        mask_df = mask_df[common_cols]
    elif mask_df.shape[1] != n_cols:
        raise ValueError(
            f"detection_mask columns ({mask_df.shape[1]}) do not match dirty_df columns ({n_cols})."
        )

    min_rows = min(n_rows, len(mask_df))
    true_tokens = {"true", "1", "yes", "y", "t", "1.0"}
    raw_vals = mask_df.iloc[:min_rows].to_numpy()
    for r in range(min_rows):
        for c in range(n_cols):
            v = raw_vals[r, c]
            if isinstance(v, (bool, np.bool_)):
                flag = bool(v)
            elif isinstance(v, (int, float, np.number)):
                flag = (not math.isnan(float(v))) and (float(v) != 0.0)
            else:
                flag = str(v).strip().lower() in true_tokens
            if flag:
                detected_cells[(r, c)] = ""
    return detected_cells


class BaranDataset:
    """In-memory dataset state container for Baran error correction."""

    def __init__(
        self,
        dirty_data: Union[pd.DataFrame, str],
        clean_data: Optional[Union[pd.DataFrame, str]] = None,
        detected_cells: Optional[Dict[Tuple[int, int], Any]] = None,
        name: str = "dataset",
    ):
        self.name = name
        self.path: Optional[str] = dirty_data if isinstance(dirty_data, str) else None
        self.clean_path: Optional[str] = clean_data if isinstance(clean_data, str) else None

        if isinstance(dirty_data, str):
            raw_dirty = read_csv_normalized(dirty_data)
            self.original_index = raw_dirty.index
            self.original_columns = raw_dirty.columns
            self.dataframe = raw_dirty.reset_index(drop=True)
        elif isinstance(dirty_data, pd.DataFrame):
            self.original_index = dirty_data.index
            self.original_columns = dirty_data.columns
            self.dataframe = normalize_dataframe(dirty_data.copy()).reset_index(drop=True)
        else:
            raise TypeError("dirty_data must be a pandas DataFrame or CSV file path.")

        self.clean_dataframe: Optional[pd.DataFrame] = None
        self.has_ground_truth = False
        if clean_data is not None:
            if isinstance(clean_data, str):
                raw_clean = read_csv_normalized(clean_data)
            elif isinstance(clean_data, pd.DataFrame):
                raw_clean = normalize_dataframe(clean_data.copy())
            else:
                raise TypeError("clean_data must be a pandas DataFrame or CSV file path.")

            if list(raw_clean.columns) != list(self.dataframe.columns):
                common_cols = [c for c in self.dataframe.columns if c in raw_clean.columns]
                if len(common_cols) == self.dataframe.shape[1]:
                    raw_clean = raw_clean[common_cols]

            if raw_clean.shape != self.dataframe.shape:
                min_rows = min(len(raw_clean), len(self.dataframe))
                if raw_clean.shape[1] == self.dataframe.shape[1]:
                    raw_clean = raw_clean.iloc[:min_rows]
                    self.dataframe = self.dataframe.iloc[:min_rows]
                    self.original_index = self.original_index[:min_rows]
                else:
                    raise ValueError(
                        f"clean_data shape {raw_clean.shape} does not match dirty_data shape {self.dataframe.shape}."
                    )
            self.clean_dataframe = raw_clean.reset_index(drop=True)
            self.has_ground_truth = True

        self.detected_cells: Dict[Tuple[int, int], Any] = dict(detected_cells) if detected_cells else {}
        self.column_errors: Dict[int, Dict[Tuple[int, int], float]] = {}
        for cell in self.detected_cells:
            to_model_adder(self.column_errors, cell[1], cell)

        self.value_models: List[Dict[str, Dict[str, float]]] = [{}, {}, {}, {}]
        self.vicinity_models: Dict[int, Dict[int, Dict[str, Dict[str, float]]]] = {}
        self.domain_models: Dict[int, Dict[str, float]] = {}

        self.labeled_tuples: Dict[int, int] = {}
        self.labeled_cells: Dict[Tuple[int, int], List[Any]] = {}
        self.corrected_cells: Dict[Tuple[int, int], str] = {}
        self.repaired_dataframe: Optional[pd.DataFrame] = None
        self.sampled_tuple: Optional[int] = None

    @staticmethod
    def get_dataframes_difference(df_1: pd.DataFrame, df_2: pd.DataFrame) -> Dict[Tuple[int, int], str]:
        if df_1.shape != df_2.shape:
            raise ValueError(f"Compared DataFrames have different shapes: {df_1.shape} vs {df_2.shape}")
        diff_mask = df_1.to_numpy() != df_2.to_numpy()
        rows, cols = np.where(diff_mask)
        arr_2 = df_2.to_numpy()
        return {(int(r), int(c)): str(arr_2[r, c]) for r, c in zip(rows, cols)}

    def get_actual_errors_dictionary(self) -> Dict[Tuple[int, int], str]:
        if self.clean_dataframe is None:
            raise RuntimeError("Ground truth clean_dataframe is not available on this dataset.")
        return self.get_dataframes_difference(self.dataframe, self.clean_dataframe)

    def create_repaired_dataframe(self) -> pd.DataFrame:
        repaired = self.dataframe.copy()
        n_rows, n_cols = repaired.shape
        for (r_idx, c_idx), corr_val in self.corrected_cells.items():
            if 0 <= r_idx < n_rows and 0 <= c_idx < n_cols:
                repaired.iat[r_idx, c_idx] = value_normalizer(corr_val)
        repaired.index = self.original_index
        repaired.columns = self.original_columns
        self.repaired_dataframe = repaired
        return repaired

    def get_error_correction_evaluation(
        self, corrected_cells: Optional[Dict[Tuple[int, int], str]] = None
    ) -> Dict[str, float]:
        """Compute Repair Precision, Recall, F1 (Section 6.1) and Error Drop Rate (EDR)."""
        if self.clean_dataframe is None:
            raise RuntimeError("Ground truth clean_dataframe is required for evaluation.")
        corr = self.corrected_cells if corrected_cells is None else corrected_cells
        actual_errors = self.get_actual_errors_dictionary()

        # Only count actual modifications (repaired_val != dirty_val) or Baran's corrected_cells output
        repaired_df = self.dataframe.copy()
        for (r_idx, c_idx), val in corr.items():
            if 0 <= r_idx < repaired_df.shape[0] and 0 <= c_idx < repaired_df.shape[1]:
                repaired_df.iat[r_idx, c_idx] = value_normalizer(val)

        # Baran paper metric (matches Dataset.get_data_cleaning_evaluation[-3:])
        ec_tp = 0.0
        output_size = float(len(corr))
        for cell, val in corr.items():
            if cell in actual_errors and value_normalizer(val) == actual_errors[cell]:
                ec_tp += 1.0
        ec_p = 0.0 if output_size == 0.0 else ec_tp / output_size
        ec_r = 0.0 if len(actual_errors) == 0 else ec_tp / len(actual_errors)
        ec_f1 = 0.0 if (ec_p + ec_r) == 0.0 else (2.0 * ec_p * ec_r) / (ec_p + ec_r)

        # Modified-cell repair precision/recall/F1 & EDR (DataPrep standard)
        dirty_arr = self.dataframe.to_numpy()
        clean_arr = self.clean_dataframe.to_numpy()
        rep_arr = repaired_df.to_numpy()

        dirty_wrong = dirty_arr != clean_arr
        rep_wrong = rep_arr != clean_arr
        changed = rep_arr != dirty_arr

        total_errors = int(dirty_wrong.sum())
        fixed_errors = int((dirty_wrong & ~rep_wrong).sum())
        changed_cells = int(changed.sum())
        remaining_errors = int(rep_wrong.sum())

        mod_p = fixed_errors / changed_cells if changed_cells > 0 else 0.0
        mod_r = fixed_errors / total_errors if total_errors > 0 else 0.0
        mod_f1 = (2.0 * mod_p * mod_r) / (mod_p + mod_r) if (mod_p + mod_r) > 0 else 0.0
        edr = (total_errors - remaining_errors) / total_errors if total_errors > 0 else 0.0

        return {
            "precision": ec_p,
            "recall": ec_r,
            "f1": ec_f1,
            "repair_precision": mod_p,
            "repair_recall": mod_r,
            "repair_f1": mod_f1,
            "edr": edr,
            "labeled_tuples": len(self.labeled_tuples),
            "detected_cells": len(self.detected_cells),
            "corrected_cells": len(corr),
            "changed_cells": changed_cells,
            "total_true_errors": total_errors,
        }


# ==============================================================================
# Section 4.1: Value-Based, Vicinity-Based, and Domain-Based Corrector Models
# ==============================================================================

def to_model_adder(model: Dict[Any, Dict[Any, float]], key: Any, value: Any) -> None:
    """Incrementally increment count(value | key) in a nested dictionary model."""
    bucket = model.get(key)
    if bucket is None:
        model[key] = {value: 1.0}
    else:
        bucket[value] = bucket.get(value, 0.0) + 1.0


def value_encoder(value: str, encoding: str) -> str:
    """Encode an erroneous value via 'identity' or 'unicode' category sequence."""
    if encoding == "identity":
        return json.dumps(list(value))
    if encoding == "unicode":
        return json.dumps([unicodedata.category(c) for c in value])
    raise ValueError(f"Unsupported value encoding '{encoding}'. Use 'identity' or 'unicode'.")


def value_based_models_updater(
    models: List[Dict[str, Dict[str, float]]],
    old_value: str,
    new_value: str,
    value_encodings: Sequence[str] = ("identity", "unicode"),
    online_phase: bool = True,
    max_value_length: int = 50,
) -> None:
    """Update [remover, adder, replacer, swapper] models with an (old_value -> new_value) pair."""
    allow = online_phase or (
        bool(new_value)
        and len(new_value) <= max_value_length
        and bool(old_value)
        and len(old_value) <= max_value_length
        and old_value != new_value
        and old_value.lower() != "n/a"
        and not old_value[0].isdigit()
    )
    if not allow:
        return

    remover_tf: Dict[str, str] = {}
    adder_tf: Dict[str, str] = {}
    replacer_tf: Dict[str, str] = {}

    matcher = difflib.SequenceMatcher(None, old_value, new_value)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        idx_range = json.dumps([i1, i2])
        if tag == "delete":
            remover_tf[idx_range] = ""
        elif tag == "insert":
            adder_tf[idx_range] = new_value[j1:j2]
        elif tag == "replace":
            replacer_tf[idx_range] = new_value[j1:j2]

    rem_json = json.dumps(remover_tf) if remover_tf else None
    add_json = json.dumps(adder_tf) if adder_tf else None
    rep_json = json.dumps(replacer_tf) if replacer_tf else None

    for encoding in value_encodings:
        enc_old = value_encoder(old_value, encoding)
        if rem_json is not None:
            to_model_adder(models[0], enc_old, rem_json)
        if add_json is not None:
            to_model_adder(models[1], enc_old, add_json)
        if rep_json is not None:
            to_model_adder(models[2], enc_old, rep_json)
        to_model_adder(models[3], enc_old, new_value)


def vicinity_based_models_updater(
    models: Dict[int, Dict[int, Dict[str, Dict[str, float]]]],
    column: int,
    new_value: str,
    vicinity: Sequence[str],
    ignore_sign: str = IGNORE_SIGN,
) -> None:
    """Update pairwise column FD conditional counts count(new_value_col | vicinity_j)."""
    for j, cv in enumerate(vicinity):
        if cv != ignore_sign:
            to_model_adder(models[j][column], cv, new_value)


def domain_based_model_updater(
    model: Dict[int, Dict[str, float]],
    column: int,
    new_value: str,
) -> None:
    """Update active domain clean-value frequency count(new_value | column)."""
    to_model_adder(model, column, new_value)


def load_pretrained_value_models(path: str) -> List[Dict[str, Dict[str, float]]]:
    """Load bz2-compressed or plain pickled pretrained value-based models safely."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Pretrained value-based models file not found: {path}")
    try:
        with bz2.BZ2File(path, "rb") as f:
            loaded = pickle.load(f)
    except OSError:
        with open(path, "rb") as f:
            loaded = pickle.load(f)
    if not isinstance(loaded, list) or len(loaded) != 4:
        raise ValueError("Invalid pretrained value-based models format (expected list of 4 dicts).")
    return copy.deepcopy(loaded)


def initialize_models(
    d: BaranDataset,
    pretrained_path: Optional[str] = None,
    error_corrector_models: Sequence[str] = ("VaM", "ViM", "DoM"),
    ignore_sign: str = IGNORE_SIGN,
    logger: Optional[Logger] = None,
) -> None:
    """Initialize value-based, vicinity-based, and domain-based corrector models."""
    active = set(error_corrector_models)
    n_rows, n_cols = d.dataframe.shape

    d.value_models = [{}, {}, {}, {}]
    if "VaM" in active and pretrained_path and os.path.isfile(pretrained_path):
        d.value_models = load_pretrained_value_models(pretrained_path)
        if logger:
            logger.info(f"Loaded pretrained value-based models from {pretrained_path}.")

    d.vicinity_models = {j: {jj: {} for jj in range(n_cols)} for j in range(n_cols)}
    d.domain_models = {j: {} for j in range(n_cols)}

    if "ViM" in active or "DoM" in active:
        arr = d.dataframe.to_numpy()
        detected = d.detected_cells
        use_vim = "ViM" in active
        use_dom = "DoM" in active

        for i in range(n_rows):
            row_vals = arr[i]
            vicinity_list = [
                row_vals[cj] if (i, cj) not in detected else ignore_sign
                for cj in range(n_cols)
            ]
            for j in range(n_cols):
                if (i, j) not in detected:
                    val = row_vals[j]
                    if use_dom:
                        domain_based_model_updater(d.domain_models, j, val)
                    if use_vim:
                        prev = vicinity_list[j]
                        vicinity_list[j] = ignore_sign
                        vicinity_based_models_updater(
                            d.vicinity_models, j, val, vicinity_list, ignore_sign=ignore_sign
                        )
                        vicinity_list[j] = prev

    if logger:
        logger.info("Error corrector models initialized.")


def value_based_corrector(
    models: List[Dict[str, Dict[str, float]]],
    old_value: str,
    value_encodings: Sequence[str] = ("identity", "unicode"),
    min_prob: float = 0.0,
) -> List[Dict[str, float]]:
    """Propose candidate repairs and P(c | e_val) across 4 operators x encodings."""
    results_list: List[Dict[str, float]] = []
    operator_names = ("remover", "adder", "replacer", "swapper")

    encoded_cache = {enc: value_encoder(old_value, enc) for enc in value_encodings}
    old_len = len(old_value)

    for m_idx, op_name in enumerate(operator_names):
        model = models[m_idx]
        for enc in value_encodings:
            res_dict: Dict[str, float] = {}
            enc_str = encoded_cache[enc]
            if enc_str in model:
                op_counts = model[enc_str]
                sum_scores = sum(op_counts.values())
                if sum_scores > 0:
                    if op_name != "swapper":
                        for tf_str, cnt in op_counts.items():
                            pr = cnt / sum_scores
                            if pr < min_prob:
                                continue
                            chars = {idx: ch for idx, ch in enumerate(old_value)}
                            transformation = json.loads(tf_str)
                            for range_str, ins_text in transformation.items():
                                r_start, r_end = json.loads(range_str)
                                if op_name in ("remover", "replacer"):
                                    for idx in range(r_start, min(r_end, old_len)):
                                        chars[idx] = ""
                                if op_name in ("adder", "replacer"):
                                    ov = chars.get(r_start, "")
                                    chars[r_start] = ins_text + ov
                            new_val = "".join(chars[k] for k in sorted(chars.keys()))
                            # Keep max probability if multiple transformations yield identical string
                            if new_val not in res_dict or pr > res_dict[new_val]:
                                res_dict[new_val] = pr
                    else:
                        for new_val, cnt in op_counts.items():
                            pr = cnt / sum_scores
                            if pr >= min_prob:
                                res_dict[new_val] = pr
            results_list.append(res_dict)
    return results_list


def vicinity_based_corrector(
    models: Dict[int, Dict[int, Dict[str, Dict[str, float]]]],
    column: int,
    vicinity: Sequence[str],
    min_prob: float = 0.0,
) -> List[Dict[str, float]]:
    """Propose candidate repairs and P(c | d[i, j_other]) across all sibling columns."""
    results_list: List[Dict[str, float]] = []
    for j, cv in enumerate(vicinity):
        res_dict: Dict[str, float] = {}
        if j != column and cv in models[j][column]:
            cand_counts = models[j][column][cv]
            sum_scores = sum(cand_counts.values())
            if sum_scores > 0:
                for new_val, cnt in cand_counts.items():
                    pr = cnt / sum_scores
                    if pr >= min_prob:
                        res_dict[new_val] = pr
        results_list.append(res_dict)
    return results_list


def domain_based_corrector(
    model: Dict[int, Dict[str, float]],
    column: int,
    min_prob: float = 0.0,
) -> List[Dict[str, float]]:
    """Propose candidate repairs and P(c | column) from active domain frequencies."""
    res_dict: Dict[str, float] = {}
    col_counts = model.get(column, {})
    if col_counts:
        sum_scores = sum(col_counts.values())
        if sum_scores > 0:
            for new_val, cnt in col_counts.items():
                pr = cnt / sum_scores
                if pr >= min_prob:
                    res_dict[new_val] = pr
    return [res_dict]


# ==============================================================================
# Section 4.2: Tuple Sampling, Model Fine-Tuning, Feature Generation & Ensemble
# ==============================================================================

def sample_tuple(
    d: BaranDataset,
    tuple_sampling: str = "baran",
    rng: Optional[np.random.Generator] = None,
    logger: Optional[Logger] = None,
) -> Optional[int]:
    """Sample next informative tuple via Eq. 2 (in overflow-safe log-space) or uniformly."""
    n_rows = d.dataframe.shape[0]
    unlabeled_rows = [i for i in range(n_rows) if i not in d.labeled_tuples]
    if not unlabeled_rows:
        return None

    if tuple_sampling == "uniform":
        err_unlabeled = [
            i for i in unlabeled_rows
            if any((i, j) in d.detected_cells for j in range(d.dataframe.shape[1]))
        ]
        pool = err_unlabeled if err_unlabeled else unlabeled_rows
        sampled = int(rng.choice(pool)) if rng is not None else int(np.random.choice(pool))
        d.sampled_tuple = sampled
        if logger:
            logger.info(f"Tuple {sampled} sampled (uniform).")
        return sampled

    # Baran Eq. 2 scoring in log-space: log(prod exp(a)*exp(b)) = sum(a + b)
    remaining_col_cells: Dict[int, List[Tuple[int, int]]] = {}
    remaining_col_val_counts: Dict[int, Dict[str, int]] = {}
    arr = d.dataframe.to_numpy()

    for j, col_err_dict in d.column_errors.items():
        for cell in col_err_dict:
            if cell not in d.corrected_cells:
                remaining_col_cells.setdefault(j, []).append(cell)
                val = arr[cell[0], cell[1]]
                v_bucket = remaining_col_val_counts.setdefault(j, {})
                v_bucket[val] = v_bucket.get(val, 0) + 1

    log_scores = np.full(n_rows, -np.inf, dtype=float)
    for i in unlabeled_rows:
        log_scores[i] = 0.0

    for j, rem_cells in remaining_col_cells.items():
        total_col_errs = len(d.column_errors[j])
        rem_len = len(rem_cells)
        if total_col_errs == 0 or rem_len == 0:
            continue
        col_term = rem_len / float(total_col_errs)
        val_counts = remaining_col_val_counts[j]
        for r_idx, c_idx in rem_cells:
            if r_idx not in d.labeled_tuples:
                val = arr[r_idx, c_idx]
                cell_term = val_counts[val] / float(rem_len)
                log_scores[r_idx] += col_term + cell_term

    max_log_score = float(np.max(log_scores))
    best_candidates = np.where(np.isclose(log_scores, max_log_score, rtol=1e-12, atol=1e-12))[0]
    sampled = int(rng.choice(best_candidates)) if rng is not None else int(np.random.choice(best_candidates))
    d.sampled_tuple = sampled
    if logger:
        logger.info(f"Tuple {sampled} sampled.")
    return sampled


def label_tuple_with_ground_truth(
    d: BaranDataset,
    user_labeling_accuracy: float = 1.0,
    py_rng: Optional[random.Random] = None,
    logger: Optional[Logger] = None,
) -> None:
    """Annotate d.sampled_tuple with clean ground-truth values."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    if d.clean_dataframe is None:
        raise RuntimeError("clean_dataframe is required for ground-truth labeling.")

    row_idx = d.sampled_tuple
    d.labeled_tuples[row_idx] = 1
    for j in range(d.dataframe.shape[1]):
        cell = (row_idx, j)
        dirty_val = d.dataframe.iat[row_idx, j]
        clean_val = d.clean_dataframe.iat[row_idx, j]
        rand_val = py_rng.random() if py_rng is not None else random.random()
        if rand_val > user_labeling_accuracy:
            # Simulate human mistake by leaving dirty value unchanged
            provided_val = dirty_val
        else:
            provided_val = clean_val
        err_label = 1 if dirty_val != provided_val else 0
        d.labeled_cells[cell] = [err_label, provided_val]

    if logger:
        logger.info(f"Tuple {row_idx} labeled with ground truth.")


def label_tuple_with_callback(
    d: BaranDataset,
    correction_func: Callable[[int, pd.Series, List[str]], Union[Dict[Union[int, str], str], Sequence[str]]],
    logger: Optional[Logger] = None,
) -> None:
    """Annotate d.sampled_tuple using a caller-provided Python callback."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    row_idx = d.sampled_tuple
    row_series = d.dataframe.iloc[row_idx]
    detected_cols = [
        d.dataframe.columns[j]
        for j in range(d.dataframe.shape[1])
        if (row_idx, j) in d.detected_cells
    ]
    feedback = correction_func(row_idx, row_series, detected_cols)
    d.labeled_tuples[row_idx] = 1

    if isinstance(feedback, dict):
        for j, col_name in enumerate(d.dataframe.columns):
            dirty_val = d.dataframe.iat[row_idx, j]
            if col_name in feedback:
                corr_val = value_normalizer(feedback[col_name])
            elif j in feedback:
                corr_val = value_normalizer(feedback[j])
            else:
                corr_val = dirty_val
            d.labeled_cells[(row_idx, j)] = [int(corr_val != dirty_val), corr_val]
    else:
        seq = list(feedback)
        for j in range(d.dataframe.shape[1]):
            dirty_val = d.dataframe.iat[row_idx, j]
            corr_val = value_normalizer(seq[j]) if j < len(seq) else dirty_val
            d.labeled_cells[(row_idx, j)] = [int(corr_val != dirty_val), corr_val]

    if logger:
        logger.info(f"Tuple {row_idx} labeled via callback.")


def label_tuple_interactively(d: BaranDataset) -> None:
    """Interactive CLI prompt for correcting cells in d.sampled_tuple."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    row_idx = d.sampled_tuple
    print(f"\n[Baran] Please provide corrections for tuple #{row_idx} (press Enter if value is clean):")
    for j, col_name in enumerate(d.dataframe.columns):
        dirty_val = d.dataframe.iat[row_idx, j]
        flag_str = " [DETECTED]" if (row_idx, j) in d.detected_cells else ""
        ans = input(f"  Column '{col_name}' = '{dirty_val}'{flag_str} -> correction: ")
        if ans == "":
            corr_val = dirty_val
        else:
            corr_val = value_normalizer(ans)
        d.labeled_cells[(row_idx, j)] = [int(corr_val != dirty_val), corr_val]
    d.labeled_tuples[row_idx] = 1


def update_models_with_tuple(
    d: BaranDataset,
    tuple_idx: int,
    error_corrector_models: Sequence[str] = ("VaM", "ViM", "DoM"),
    value_encodings: Sequence[str] = ("identity", "unicode"),
    ignore_sign: str = IGNORE_SIGN,
    logger: Optional[Logger] = None,
) -> None:
    """Fine-tune value, vicinity, and domain models with user-corrected tuple `tuple_idx`."""
    active = set(error_corrector_models)
    n_cols = d.dataframe.shape[1]

    cleaned_tuple = []
    cell_flags = []
    for j in range(n_cols):
        cell = (tuple_idx, j)
        if cell in d.labeled_cells:
            flag, corr_val = d.labeled_cells[cell][0], value_normalizer(d.labeled_cells[cell][1])
        else:
            flag, corr_val = 0, d.dataframe.iat[tuple_idx, j]
            d.labeled_cells[cell] = [0, corr_val]
        cleaned_tuple.append(corr_val)
        cell_flags.append(int(bool(flag)))

    for j in range(n_cols):
        cell = (tuple_idx, j)
        old_val = d.dataframe.iat[tuple_idx, j]
        new_val = cleaned_tuple[j]
        if cell_flags[j] == 1:
            if cell not in d.detected_cells:
                d.detected_cells[cell] = ignore_sign
                to_model_adder(d.column_errors, j, cell)
            d.corrected_cells[cell] = new_val
            if "VaM" in active:
                value_based_models_updater(
                    d.value_models,
                    old_value=old_val,
                    new_value=new_val,
                    value_encodings=value_encodings,
                    online_phase=True,
                )
            if "DoM" in active:
                domain_based_model_updater(d.domain_models, j, new_val)
            vicinity = [cv if j != cj else ignore_sign for cj, cv in enumerate(cleaned_tuple)]
        else:
            vicinity = [
                cv if (j != cj and cell_flags[cj] == 1) else ignore_sign
                for cj, cv in enumerate(cleaned_tuple)
            ]

        if "ViM" in active:
            vicinity_based_models_updater(
                d.vicinity_models, j, new_val, vicinity, ignore_sign=ignore_sign
            )

    if logger:
        logger.info(f"Error corrector models updated with labeled tuple {tuple_idx}.")


def generate_cell_candidate_features(
    d: BaranDataset,
    cell: Tuple[int, int],
    error_corrector_models: Sequence[str] = ("VaM", "ViM", "DoM"),
    value_encodings: Sequence[str] = ("identity", "unicode"),
    min_prob: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Generate {candidate_str: feature_vector} for one detected error cell (Eq. 3)."""
    active = set(error_corrector_models)
    r_idx, c_idx = cell
    old_val = d.dataframe.iat[r_idx, c_idx]
    vicinity = d.dataframe.iloc[r_idx].tolist()

    models_corrections: List[Dict[str, float]] = []
    if "VaM" in active:
        models_corrections.extend(
            value_based_corrector(
                d.value_models,
                old_value=old_val,
                value_encodings=value_encodings,
                min_prob=min_prob,
            )
        )
    if "ViM" in active:
        models_corrections.extend(
            vicinity_based_corrector(
                d.vicinity_models,
                column=c_idx,
                vicinity=vicinity,
                min_prob=min_prob,
            )
        )
    if "DoM" in active:
        models_corrections.extend(
            domain_based_corrector(
                d.domain_models,
                column=c_idx,
                min_prob=min_prob,
            )
        )

    n_models = len(models_corrections)
    candidate_features: Dict[str, np.ndarray] = {}
    for m_idx, model_out in enumerate(models_corrections):
        for cand_str, prob in model_out.items():
            vec = candidate_features.get(cand_str)
            if vec is None:
                vec = np.zeros(n_models, dtype=float)
                candidate_features[cand_str] = vec
            vec[m_idx] = prob
    return candidate_features


def build_classifier(model_code: str, random_state: Optional[int] = None):
    """Instantiate binary classifier matching Baran's supported model codes."""
    code = model_code.upper()
    if code == "ABC":
        return sklearn.ensemble.AdaBoostClassifier(n_estimators=100, random_state=random_state)
    if code == "DTC":
        return sklearn.tree.DecisionTreeClassifier(criterion="gini", random_state=random_state)
    if code == "GBC":
        return sklearn.ensemble.GradientBoostingClassifier(n_estimators=100, random_state=random_state)
    if code == "GNB":
        return sklearn.naive_bayes.GaussianNB()
    if code == "KNC":
        return sklearn.neighbors.KNeighborsClassifier(n_neighbors=1)
    if code == "SGDC":
        return sklearn.linear_model.SGDClassifier(loss="hinge", penalty="l2", random_state=random_state)
    if code == "SVC":
        return sklearn.svm.SVC(kernel="sigmoid", random_state=random_state)
    raise ValueError(
        f"Unsupported classification_model '{model_code}'. "
        "Choose from ['ABC', 'DTC', 'GBC', 'GNB', 'KNC', 'SGDC', 'SVC']."
    )


def predict_corrections(
    d: BaranDataset,
    classification_model: str = "ABC",
    use_prediction_confidence: bool = True,
    error_corrector_models: Sequence[str] = ("VaM", "ViM", "DoM"),
    value_encodings: Sequence[str] = ("identity", "unicode"),
    min_prob: float = 0.0,
    random_state: Optional[int] = None,
    logger: Optional[Logger] = None,
) -> Dict[int, Any]:
    """Train one binary classifier per column and predict final repairs for detected cells."""
    trained_classifiers: Dict[int, Any] = {}

    for j in sorted(d.column_errors.keys()):
        used_cells_train: List[Tuple[int, int]] = []
        used_cells_test: List[Tuple[int, int]] = []

        for cell in d.column_errors[j]:
            if cell in d.detected_cells:
                if cell in d.labeled_cells and d.labeled_cells[cell][0] == 1:
                    used_cells_train.append(cell)
                else:
                    used_cells_test.append(cell)

        x_train: List[np.ndarray] = []
        y_train: List[int] = []

        for cell in used_cells_train:
            true_corr = value_normalizer(d.labeled_cells[cell][1])
            d.corrected_cells[cell] = true_corr
            cand_feats = generate_cell_candidate_features(
                d,
                cell,
                error_corrector_models=error_corrector_models,
                value_encodings=value_encodings,
                min_prob=min_prob,
            )
            for cand_str, feat_vec in cand_feats.items():
                x_train.append(feat_vec)
                y_train.append(int(cand_str == true_corr))

        if not x_train:
            continue

        pos_sum = sum(y_train)
        if pos_sum == 0:
            trained_classifiers[j] = ("constant", 0)
            continue
        active = set(error_corrector_models)
        use_vam = "VaM" in active
        use_vim = "ViM" in active
        use_dom = "DoM" in active
        dom_dict = (
            domain_based_corrector(d.domain_models, column=j, min_prob=min_prob)[0]
            if use_dom
            else {}
        )
        n_non_dom = (4 * len(value_encodings) if use_vam else 0) + (
            d.dataframe.shape[1] if use_vim else 0
        )
        n_models = n_non_dom + (1 if use_dom else 0)

        if pos_sum == len(y_train):
            trained_classifiers[j] = ("constant", 1)
            dom_first = next(iter(dom_dict.keys()), None)
            non_dom_models = tuple(m for m in error_corrector_models if m != "DoM")
            for cell in used_cells_test:
                if cell[0] in d.labeled_tuples and cell in d.labeled_cells:
                    if d.labeled_cells[cell][0] == 1:
                        d.corrected_cells[cell] = value_normalizer(d.labeled_cells[cell][1])
                    continue
                if non_dom_models:
                    s_feats = generate_cell_candidate_features(
                        d,
                        cell,
                        error_corrector_models=non_dom_models,
                        value_encodings=value_encodings,
                        min_prob=min_prob,
                    )
                    if s_feats:
                        d.corrected_cells[cell] = next(iter(s_feats.keys()))
                        continue
                if dom_first is not None:
                    d.corrected_cells[cell] = dom_first
            continue

        clf = build_classifier(classification_model, random_state=random_state)
        clf.fit(np.asarray(x_train), np.asarray(y_train))
        trained_classifiers[j] = ("model", clf)

        if not used_cells_test or n_models == 0:
            continue

        has_decision = hasattr(clf, "decision_function") and use_prediction_confidence
        has_proba = (not has_decision) and hasattr(clf, "predict_proba") and use_prediction_confidence

        # Pre-score pure domain-only candidates [0, ..., 0, p_dom] once for column j
        sorted_pos_dom: List[Tuple[str, float]] = []
        if use_dom and dom_dict:
            dom_keys = list(dom_dict.keys())
            x_dom = np.zeros((len(dom_keys), n_models), dtype=float)
            x_dom[:, -1] = list(dom_dict.values())
            if has_decision:
                dom_scores = np.atleast_1d(clf.decision_function(x_dom))
                pos_dom_idx = np.where(dom_scores > 0)[0]
                if len(pos_dom_idx) > 0:
                    order = np.argsort(-dom_scores[pos_dom_idx], kind="mergesort")
                    sorted_pos_dom = [
                        (dom_keys[int(pos_dom_idx[k])], float(dom_scores[int(pos_dom_idx[k])]))
                        for k in order
                    ]
            elif has_proba:
                dom_preds = clf.predict(x_dom)
                pos_dom_idx = np.where(dom_preds == 1)[0]
                if len(pos_dom_idx) > 0:
                    dom_probas = clf.predict_proba(x_dom)[:, 1]
                    order = np.argsort(-dom_probas[pos_dom_idx], kind="mergesort")
                    sorted_pos_dom = [
                        (dom_keys[int(pos_dom_idx[k])], float(dom_probas[int(pos_dom_idx[k])]))
                        for k in order
                    ]
            else:
                dom_preds = clf.predict(x_dom)
                pos_dom_idx = np.where(dom_preds == 1)[0]
                sorted_pos_dom = [(dom_keys[int(idx)], 1.0) for idx in pos_dom_idx]

        # Collect cell-specific (VaM + ViM) candidates and batch-score them once per column
        cell_records: List[Tuple[Tuple[int, int], List[str], int, int]] = []
        batch_rows: List[np.ndarray] = []

        for cell in used_cells_test:
            # Never overwrite user-provided annotations on labeled tuples
            if cell[0] in d.labeled_tuples and cell in d.labeled_cells:
                if d.labeled_cells[cell][0] == 1:
                    d.corrected_cells[cell] = value_normalizer(d.labeled_cells[cell][1])
                continue

            r_idx, c_idx = cell
            s_models: List[Dict[str, float]] = []
            if use_vam:
                s_models.extend(
                    value_based_corrector(
                        d.value_models,
                        old_value=d.dataframe.iat[r_idx, c_idx],
                        value_encodings=value_encodings,
                        min_prob=min_prob,
                    )
                )
            if use_vim:
                s_models.extend(
                    vicinity_based_corrector(
                        d.vicinity_models,
                        column=c_idx,
                        vicinity=d.dataframe.iloc[r_idx].tolist(),
                        min_prob=min_prob,
                    )
                )

            s_feats: Dict[str, np.ndarray] = {}
            for m_idx, model_out in enumerate(s_models):
                for cand_str, prob in model_out.items():
                    vec = s_feats.get(cand_str)
                    if vec is None:
                        vec = np.zeros(n_models, dtype=float)
                        if use_dom and cand_str in dom_dict:
                            vec[-1] = dom_dict[cand_str]
                        s_feats[cand_str] = vec
                    vec[m_idx] = prob

            start_idx = len(batch_rows)
            s_keys = list(s_feats.keys())
            if s_keys:
                batch_rows.extend(s_feats.values())
            end_idx = len(batch_rows)
            cell_records.append((cell, s_keys, start_idx, end_idx))

        batch_scores: Optional[np.ndarray] = None
        batch_preds: Optional[np.ndarray] = None
        if batch_rows:
            x_batch = np.asarray(batch_rows)
            if has_decision:
                batch_scores = np.atleast_1d(clf.decision_function(x_batch))
            elif has_proba:
                batch_preds = clf.predict(x_batch)
                batch_scores = clf.predict_proba(x_batch)[:, 1]
            else:
                batch_preds = clf.predict(x_batch)

        for cell, s_keys, start_idx, end_idx in cell_records:
            best_s_cand: Optional[str] = None
            best_s_score: float = -np.inf

            if end_idx > start_idx:
                if has_decision and batch_scores is not None:
                    sub_scores = batch_scores[start_idx:end_idx]
                    pos_idx = np.where(sub_scores > 0)[0]
                    if len(pos_idx) > 0:
                        rel_best = int(pos_idx[np.argmax(sub_scores[pos_idx])])
                        best_s_cand = s_keys[rel_best]
                        best_s_score = float(sub_scores[rel_best])
                elif has_proba and batch_preds is not None and batch_scores is not None:
                    sub_preds = batch_preds[start_idx:end_idx]
                    pos_idx = np.where(sub_preds == 1)[0]
                    if len(pos_idx) > 0:
                        sub_scores = batch_scores[start_idx:end_idx]
                        rel_best = int(pos_idx[np.argmax(sub_scores[pos_idx])])
                        best_s_cand = s_keys[rel_best]
                        best_s_score = float(sub_scores[rel_best])
                elif batch_preds is not None:
                    sub_preds = batch_preds[start_idx:end_idx]
                    pos_idx = np.where(sub_preds == 1)[0]
                    if len(pos_idx) > 0:
                        best_s_cand = s_keys[int(pos_idx[0])]
                        best_s_score = 1.0

            best_dom_cand: Optional[str] = None
            best_dom_score: float = -np.inf
            if sorted_pos_dom:
                s_key_set = set(s_keys) if s_keys else set()
                for dom_cand, dom_score in sorted_pos_dom:
                    if dom_cand not in s_key_set:
                        best_dom_cand = dom_cand
                        best_dom_score = dom_score
                        break

            if has_decision or has_proba:
                if best_s_cand is not None and (best_dom_cand is None or best_s_score >= best_dom_score):
                    d.corrected_cells[cell] = best_s_cand
                elif best_dom_cand is not None:
                    d.corrected_cells[cell] = best_dom_cand
            else:
                if best_s_cand is not None:
                    d.corrected_cells[cell] = best_s_cand
                elif best_dom_cand is not None:
                    d.corrected_cells[cell] = best_dom_cand

    if logger and d.detected_cells:
        pct = 100.0 * len(d.corrected_cells) / max(1, len(d.detected_cells))
        logger.info(f"{pct:.1f}% ({len(d.corrected_cells)} / {len(d.detected_cells)}) of detected errors corrected.")

    return trained_classifiers


# ==============================================================================
# Section 5: Optional Offline Wikipedia Revision Pretraining Utilities
# ==============================================================================

def pretrain_value_based_models_from_pairs(
    revision_pairs: Sequence[Tuple[str, str]],
    value_encodings: Sequence[str] = ("identity", "unicode"),
    min_occurrence: int = 2,
    max_value_length: int = 50,
    save_path: Optional[str] = None,
) -> List[Dict[str, Dict[str, float]]]:
    """Pretrain value-based models from (old_value, new_value) pairs and optionally save."""
    models: List[Dict[str, Dict[str, float]]] = [{}, {}, {}, {}]
    for old_raw, new_raw in revision_pairs:
        old_val = value_normalizer(old_raw)
        new_val = value_normalizer(new_raw)
        value_based_models_updater(
            models,
            old_value=old_val,
            new_value=new_val,
            value_encodings=value_encodings,
            online_phase=False,
            max_value_length=max_value_length,
        )

    if min_occurrence > 1:
        for m in models:
            for k in list(m.keys()):
                for v in list(m[k].keys()):
                    if m[k][v] < min_occurrence:
                        m[k].pop(v)
                if not m[k]:
                    m.pop(k)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with bz2.BZ2File(save_path, "wb") as f:
            pickle.dump(models, f)

    return models
