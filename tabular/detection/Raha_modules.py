# -*- coding: utf-8 -*-
"""Core algorithms and helper pipelines for Raha (SIGMOD 2019).

Reference:
    Mohammad Mahdavi et al., "Raha: A Configuration-Free Error Detection System",
    ACM SIGMOD 2019.
"""

from __future__ import annotations

import hashlib
import html
import itertools
import json
import math
import multiprocessing
import operator
import os
import pickle
import random
import re
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import scipy.cluster.hierarchy
import scipy.spatial.distance
import sklearn.ensemble
import sklearn.feature_extraction.text
import sklearn.linear_model
import sklearn.naive_bayes
import sklearn.neighbors
import sklearn.svm
import sklearn.tree

try:
    from dataprep.tabular.detection.Raha_tools.dBoost.dboost import imported_dboost
    from dataprep.tabular.detection.Raha_tools.KATARA import katara
except ModuleNotFoundError:
    try:
        from tabular.detection.Raha_tools.dBoost.dboost import imported_dboost
        from tabular.detection.Raha_tools.KATARA import katara
    except ModuleNotFoundError:
        from Raha_tools.dBoost.dboost import imported_dboost
        from Raha_tools.KATARA import katara


DEFAULT_KB_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Raha_tools",
    "KATARA",
    "knowledge-base",
)

HISTOGRAM_THRESHOLDS = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
DBOOST_HIST_GRID = ["0.1", "0.3", "0.5", "0.7", "0.9"]
GAUSSIAN_THRESHOLDS = ["1.0", "1.3", "1.5", "1.7", "2.0", "2.3", "2.5", "2.7", "3.0"]


class Logger:
    """Simple logger supporting optional file output and console printing."""

    def __init__(self, result_dir: Optional[str] = None, verbose: bool = False):
        self.verbose = verbose
        self.log_path: Optional[str] = None
        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
            self.log_path = os.path.join(result_dir, "raha.log")

    def info(self, msg: str) -> None:
        if self.verbose:
            print(f"[Raha] {msg}")
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{msg}\n")


def value_normalizer(value: Any) -> str:
    """Normalize a cell value to string following Raha's Dataset normalizer."""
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
    """Read CSV with string dtype and apply Raha's value normalizer."""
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


class RahaDataset:
    """In-memory and file-compatible dataset container for Raha."""

    def __init__(
        self,
        dirty_data: Union[pd.DataFrame, str],
        clean_data: Optional[Union[pd.DataFrame, str]] = None,
        ground_truth_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        name: str = "dataset",
        results_folder: Optional[str] = None,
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
        self.ground_truth_mask: Optional[np.ndarray] = None
        self.has_ground_truth = False

        if clean_data is not None:
            if isinstance(clean_data, str):
                raw_clean = read_csv_normalized(clean_data)
            elif isinstance(clean_data, pd.DataFrame):
                raw_clean = normalize_dataframe(clean_data.copy())
            else:
                raise TypeError("clean_data must be a pandas DataFrame or CSV file path.")
            # Align shared columns if extra index col exists, otherwise positional check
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

        if ground_truth_mask is not None:
            mask_arr = np.asarray(ground_truth_mask, dtype=bool)
            if mask_arr.shape != self.dataframe.shape:
                raise ValueError(
                    f"ground_truth_mask shape {mask_arr.shape} does not match dirty_data shape {self.dataframe.shape}."
                )
            self.ground_truth_mask = mask_arr
            self.has_ground_truth = True

        self.results_folder = results_folder
        self.strategy_profiles: List[Dict[str, Any]] = []
        self.column_features: List[np.ndarray] = []
        self.column_non_constant_masks: List[Optional[np.ndarray]] = []
        self.column_tfidf_vectorizers: List[Any] = []
        self.clusters_k_j_c_ce: Dict[int, Dict[int, Dict[int, Dict[Tuple[int, int], int]]]] = {}
        self.cells_clusters_k_j_ce: Dict[int, Dict[int, Dict[Tuple[int, int], int]]] = {}
        self.labeled_tuples: Dict[int, int] = {}
        self.labeled_cells: Dict[Tuple[int, int], List[Any]] = {}
        self.labels_per_cluster: Dict[Tuple[int, int], Dict[Tuple[int, int], int]] = {}
        self.extended_labeled_cells: Dict[Tuple[int, int], int] = {}
        self.detected_cells: Dict[Tuple[int, int], Any] = {}
        self.sampled_tuple: Optional[int] = None

    @staticmethod
    def write_csv_dataset(dataset_path: str, dataframe: pd.DataFrame) -> None:
        dataframe.to_csv(dataset_path, sep=",", header=True, index=False, encoding="utf-8")

    @staticmethod
    def get_dataframes_difference(df_1: pd.DataFrame, df_2: pd.DataFrame) -> Dict[Tuple[int, int], str]:
        if df_1.shape != df_2.shape:
            raise ValueError(f"Compared DataFrames have different shapes: {df_1.shape} vs {df_2.shape}")
        diff_mask = df_1.to_numpy() != df_2.to_numpy()
        rows, cols = np.where(diff_mask)
        arr_2 = df_2.to_numpy()
        return {(int(r), int(c)): str(arr_2[r, c]) for r, c in zip(rows, cols)}

    def get_actual_errors_dictionary(self) -> Dict[Tuple[int, int], str]:
        if self.ground_truth_mask is not None:
            rows, cols = np.where(self.ground_truth_mask)
            return {(int(r), int(c)): "GROUND_TRUTH_ERROR" for r, c in zip(rows, cols)}
        if self.clean_dataframe is not None:
            return self.get_dataframes_difference(self.dataframe, self.clean_dataframe)
        raise RuntimeError("Ground truth (clean_data or ground_truth_mask) is not available on this dataset.")

    def get_error_detection_evaluation(
        self, detected_cells: Dict[Tuple[int, int], Any]
    ) -> Tuple[float, float, float]:
        """Compute cell-wise (precision, recall, f1)."""
        actual_errors = self.get_actual_errors_dictionary()
        tp = float(sum(1 for cell in detected_cells if cell in actual_errors))
        precision = 0.0 if len(detected_cells) == 0 else tp / len(detected_cells)
        recall = 0.0 if len(actual_errors) == 0 else tp / len(actual_errors)
        f1 = 0.0 if (precision + recall) == 0.0 else (2.0 * precision * recall) / (precision + recall)
        return precision, recall, f1

    def get_tuple_wise_evaluation(
        self, detected_cells: Dict[Tuple[int, int], Any]
    ) -> Tuple[float, float, float]:
        """Compute tuple-wise (precision, recall, f1) as in Section 6.2 of the paper."""
        actual_errors = self.get_actual_errors_dictionary()
        actual_dirty_tuples = {i for (i, _) in actual_errors}
        predicted_dirty_tuples = {i for (i, _) in detected_cells}
        tp = float(len(actual_dirty_tuples & predicted_dirty_tuples))
        precision = 0.0 if not predicted_dirty_tuples else tp / len(predicted_dirty_tuples)
        recall = 0.0 if not actual_dirty_tuples else tp / len(actual_dirty_tuples)
        f1 = 0.0 if (precision + recall) == 0.0 else (2.0 * precision * recall) / (precision + recall)
        return precision, recall, f1


# ==============================================================================
# Step 1 & 2: Strategy Generation and Execution
# ==============================================================================

def enumerate_strategies(
    df: pd.DataFrame,
    algorithms: Sequence[str],
    od_backend: str = "dboost",
    kb_dir: str = DEFAULT_KB_DIR,
) -> List[Tuple[str, Any]]:
    """Generate (algorithm_name, configuration) pairs for a DataFrame."""
    strategies: List[Tuple[str, Any]] = []
    columns = df.columns.tolist()

    for alg in algorithms:
        if alg == "OD":
            if od_backend == "dboost":
                configs = [
                    list(a)
                    for a in (
                        list(itertools.product(["histogram"], DBOOST_HIST_GRID, DBOOST_HIST_GRID))
                        + list(itertools.product(["gaussian"], GAUSSIAN_THRESHOLDS))
                    )
                ]
            else:
                configs = (
                    [["histogram", th] for th in HISTOGRAM_THRESHOLDS]
                    + [["gaussian", th] for th in GAUSSIAN_THRESHOLDS]
                )
            for cfg in configs:
                strategies.append(("OD", cfg))
        elif alg == "PVD":
            for col_name in columns:
                distinct_chars = list(dict.fromkeys("".join(df[col_name].tolist())))
                for ch in distinct_chars:
                    strategies.append(("PVD", [col_name, ch]))
        elif alg == "RVD":
            for col_a, col_b in itertools.product(columns, columns):
                if col_a != col_b:
                    strategies.append(("RVD", [col_a, col_b]))
        elif alg == "KBVD":
            if kb_dir and os.path.isdir(kb_dir):
                for pat in sorted(os.listdir(kb_dir)):
                    full_pat = os.path.join(kb_dir, pat)
                    if os.path.isfile(full_pat):
                        strategies.append(("KBVD", full_pat))
        elif alg == "TFIDF":
            # Handled directly during feature generation
            continue
        else:
            raise ValueError(
                f"Unknown error detection algorithm '{alg}'. "
                "Supported: 'OD', 'PVD', 'RVD', 'KBVD', 'TFIDF'."
            )
    return strategies


def _run_native_od(df: pd.DataFrame, configuration: Sequence[str]) -> Dict[Tuple[int, int], str]:
    """Paper Section 4.1 Histogram and Gaussian outlier strategies in pure NumPy."""
    outputted_cells: Dict[Tuple[int, int], str] = {}
    mode = configuration[0]
    n_rows, n_cols = df.shape
    if n_rows == 0:
        return outputted_cells

    if mode == "histogram":
        # Support either ["histogram", theta_tf] or dboost-style ["histogram", peak, theta_tf]
        theta_tf = float(configuration[-1])
        for j in range(n_cols):
            col_series = df.iloc[:, j]
            value_counts = col_series.value_counts()
            norm_freq = col_series.map(value_counts) / float(n_rows)
            flagged_rows = np.where(norm_freq.to_numpy() < theta_tf)[0]
            for r in flagged_rows:
                outputted_cells[(int(r), j)] = ""
    elif mode == "gaussian":
        theta_dist = float(configuration[1])
        for j in range(n_cols):
            numeric_col = pd.to_numeric(df.iloc[:, j], errors="coerce").to_numpy(dtype=float)
            valid_mask = ~np.isnan(numeric_col)
            if np.sum(valid_mask) < 2:
                continue
            mean_val = float(np.mean(numeric_col[valid_mask]))
            std_val = float(np.std(numeric_col[valid_mask]))
            if std_val <= 1e-12:
                continue
            z_scores = np.zeros(n_rows, dtype=float)
            z_scores[valid_mask] = np.abs(numeric_col[valid_mask] - mean_val) / std_val
            flagged_rows = np.where(valid_mask & (z_scores > theta_dist))[0]
            for r in flagged_rows:
                outputted_cells[(int(r), j)] = ""
    return outputted_cells


def _run_dboost_od(
    df: pd.DataFrame,
    dataset_name: str,
    strategy_hash: str,
    configuration: List[str],
) -> Dict[Tuple[int, int], str]:
    """Run dBoost outlier detector safely with PID-isolated temporary files."""
    outputted_cells: Dict[Tuple[int, int], str] = {}
    fd, dataset_path = tempfile.mkstemp(
        prefix=f"{dataset_name}-{os.getpid()}-{strategy_hash[:10]}-",
        suffix=".csv",
    )
    os.close(fd)
    algorithm_results_path = dataset_path + "-dboost_output.csv"
    try:
        df.to_csv(dataset_path, sep=",", header=True, index=False, encoding="utf-8")
        params = (
            ["-F", ",", "--statistical", "0.5"]
            + ["--" + configuration[0]]
            + list(configuration[1:])
            + [dataset_path]
        )
        imported_dboost.run(params)
        if os.path.exists(algorithm_results_path):
            if os.path.getsize(algorithm_results_path) > 0:
                ocdf = pd.read_csv(
                    algorithm_results_path,
                    sep=",",
                    header=None,
                    encoding="utf-8",
                    dtype=str,
                    keep_default_na=False,
                    low_memory=False,
                )
                for row_vals in ocdf.to_numpy().tolist():
                    if len(row_vals) >= 2:
                        r_idx = int(str(row_vals[0]).strip())
                        c_idx = int(str(row_vals[1]).strip())
                        if r_idx > 0:
                            outputted_cells[(r_idx - 1, c_idx)] = ""
    finally:
        for p in (algorithm_results_path, dataset_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
    return outputted_cells


def execute_single_strategy(task: Tuple[pd.DataFrame, str, str, Any, str]) -> Dict[str, Any]:
    """Worker entrypoint executing one (algorithm, configuration) strategy."""
    df, dataset_name, algorithm, configuration, od_backend = task
    start_time = time.time()
    strategy_name = json.dumps([algorithm, configuration])
    strategy_hash = hashlib.sha1(strategy_name.encode("utf-8")).hexdigest()
    outputted_cells: Dict[Tuple[int, int], str] = {}

    if algorithm == "OD":
        if od_backend == "dboost":
            try:
                outputted_cells = _run_dboost_od(df, dataset_name, strategy_hash, configuration)
            except Exception:
                outputted_cells = _run_native_od(df, configuration)
        else:
            outputted_cells = _run_native_od(df, configuration)

    elif algorithm == "PVD":
        attribute, ch = configuration
        if attribute in df.columns and ch:
            j = int(df.columns.get_loc(attribute))
            col_vals = df.iloc[:, j].tolist()
            for i, value in enumerate(col_vals):
                if value and (ch in value):
                    outputted_cells[(i, j)] = ""

    elif algorithm == "RVD":
        l_attribute, r_attribute = configuration
        if l_attribute in df.columns and r_attribute in df.columns:
            l_j = int(df.columns.get_loc(l_attribute))
            r_j = int(df.columns.get_loc(r_attribute))
            l_vals = df.iloc[:, l_j].tolist()
            r_vals = df.iloc[:, r_j].tolist()
            value_dictionary: Dict[str, set] = {}
            for lv, rv in zip(l_vals, r_vals):
                if lv:
                    bucket = value_dictionary.setdefault(lv, set())
                    if rv:
                        bucket.add(rv)
            violating_lhs = {lv for lv, rset in value_dictionary.items() if len(rset) > 1}
            if violating_lhs:
                for i, lv in enumerate(l_vals):
                    if lv in violating_lhs:
                        outputted_cells[(i, l_j)] = ""
                        outputted_cells[(i, r_j)] = ""

    elif algorithm == "KBVD":
        if isinstance(configuration, str) and os.path.isfile(configuration):
            outputted_cells = katara.run(df.to_numpy().tolist(), configuration)

    return {
        "name": strategy_name,
        "output": list(outputted_cells.keys()),
        "runtime": time.time() - start_time,
    }


def run_strategies_on_dataframe(
    df: pd.DataFrame,
    strategies: Sequence[Tuple[str, Any]],
    dataset_name: str = "dataset",
    od_backend: str = "dboost",
    n_jobs: int = 1,
    cache_dir: Optional[str] = None,
    save_results: bool = False,
    logger: Optional[Logger] = None,
) -> List[Dict[str, Any]]:
    """Run a list of strategies (optionally cached or parallelized)."""
    sp_folder = os.path.join(cache_dir, "strategy-profiling") if cache_dir else None
    if sp_folder and os.path.isdir(sp_folder) and os.listdir(sp_folder):
        if logger:
            logger.info(f"Loading cached strategy profiles from {sp_folder}")
        loaded = []
        for fname in sorted(os.listdir(sp_folder)):
            if fname.endswith(".pkl") or fname.endswith(".dictionary"):
                with open(os.path.join(sp_folder, fname), "rb") as f:
                    loaded.append(pickle.load(f))
        if loaded:
            return loaded

    tasks = [(df, dataset_name, alg, cfg, od_backend) for alg, cfg in strategies]
    if not tasks:
        return []

    resolved_jobs = (os.cpu_count() or 1) if n_jobs == -1 else max(1, int(n_jobs))
    if resolved_jobs == 1 or len(tasks) <= 2:
        profiles = [execute_single_strategy(t) for t in tasks]
    else:
        resolved_jobs = min(resolved_jobs, len(tasks))
        with multiprocessing.Pool(processes=resolved_jobs) as pool:
            profiles = pool.map(execute_single_strategy, tasks)

    if save_results and sp_folder:
        os.makedirs(sp_folder, exist_ok=True)
        for idx, prof in enumerate(profiles):
            h = hashlib.sha1(prof["name"].encode("utf-8")).hexdigest()[:16]
            with open(os.path.join(sp_folder, f"{idx:05d}_{h}.pkl"), "wb") as f:
                pickle.dump(prof, f)

    if logger:
        logger.info(f"{len(profiles)} strategy profiles collected.")
    return profiles


# ==============================================================================
# Section 5: Strategy Filtering via Historical Data (Algorithm 2)
# ==============================================================================

def compute_column_profile(series: pd.Series) -> Dict[str, Dict[str, float]]:
    """Compute character and value probability distributions (Eq. 4 & 5)."""
    n = len(series)
    if n == 0:
        return {"characters": {}, "values": {}}
    char_counts: Dict[str, float] = {}
    val_counts: Dict[str, float] = {}
    for val in series.tolist():
        for ch in set(val):
            char_counts[ch] = char_counts.get(ch, 0.0) + 1.0
        val_counts[val] = val_counts.get(val, 0.0) + 1.0
    return {
        "characters": {k: v / n for k, v in char_counts.items()},
        "values": {k: v / n for k, v in val_counts.items()},
    }


def compute_profile_similarity(
    prof_a: Dict[str, Dict[str, float]],
    prof_b: Dict[str, Dict[str, float]],
) -> float:
    """Cosine similarity over concatenated character and value distributions."""
    char_keys = list(set(prof_a["characters"]) | set(prof_b["characters"]))
    val_keys = list(set(prof_a["values"]) | set(prof_b["values"]))
    if not char_keys and not val_keys:
        return 0.0
    vec_a = [prof_a["characters"].get(k, 0.0) for k in char_keys] + [
        prof_a["values"].get(k, 0.0) for k in val_keys
    ]
    vec_b = [prof_b["characters"].get(k, 0.0) for k in char_keys] + [
        prof_b["values"].get(k, 0.0) for k in val_keys
    ]
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(x * x for x in vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    dist = scipy.spatial.distance.cosine(vec_a, vec_b)
    if math.isnan(dist):
        return 0.0
    return max(0.0, float(1.0 - dist))


def select_strategies_via_historical_data(
    new_df: pd.DataFrame,
    historical_datasets: Sequence[Dict[str, Any]],
    algorithms: Sequence[str],
    od_backend: str = "dboost",
    kb_dir: str = DEFAULT_KB_DIR,
    n_jobs: int = 1,
    logger: Optional[Logger] = None,
) -> List[Tuple[str, Any]]:
    """Paper Algorithm 2: select and adapt promising strategies BEFORE running on new_df."""
    if not historical_datasets:
        return enumerate_strategies(new_df, algorithms, od_backend=od_backend, kb_dir=kb_dir)

    new_cols = new_df.columns.tolist()
    new_profiles = {col: compute_column_profile(new_df[col]) for col in new_cols}
    strategies_score: Dict[str, Dict[str, float]] = {col: {} for col in new_cols}

    for idx, h_spec in enumerate(historical_datasets):
        h_name = h_spec.get("name", f"hist_{idx}")
        h_dirty = h_spec.get("dirty_df", h_spec.get("path"))
        h_clean = h_spec.get("clean_df", h_spec.get("clean_path"))
        h_mask = h_spec.get("ground_truth_mask")
        if h_dirty is None or (h_clean is None and h_mask is None):
            continue

        hd = RahaDataset(h_dirty, clean_data=h_clean, ground_truth_mask=h_mask, name=h_name)
        h_cols = hd.dataframe.columns.tolist()
        h_col_profiles = {hc: compute_column_profile(hd.dataframe[hc]) for hc in h_cols}

        # Column similarities between new_df and historical dataset
        col_sim: Dict[Tuple[str, str], float] = {}
        for nc in new_cols:
            for hc in h_cols:
                col_sim[(nc, hc)] = compute_profile_similarity(new_profiles[nc], h_col_profiles[hc])

        # Run or reuse strategy profiles on historical dataset
        if "strategy_profiles" in h_spec and h_spec["strategy_profiles"]:
            h_strategy_profiles = h_spec["strategy_profiles"]
        else:
            h_strats = enumerate_strategies(hd.dataframe, algorithms, od_backend=od_backend, kb_dir=kb_dir)
            h_strategy_profiles = run_strategies_on_dataframe(
                hd.dataframe,
                h_strats,
                dataset_name=h_name,
                od_backend=od_backend,
                n_jobs=n_jobs,
            )

        actual_errors = hd.get_actual_errors_dictionary()
        actual_by_col: Dict[int, set] = {j: set() for j in range(len(h_cols))}
        for r, c in actual_errors:
            actual_by_col[c].add((r, c))

        # F1 of each strategy on each historical column
        f1_by_col: Dict[str, Dict[str, float]] = {hc: {} for hc in h_cols}
        for prof in h_strategy_profiles:
            s_name = prof["name"]
            out_by_col: Dict[int, int] = {}
            tp_by_col: Dict[int, int] = {}
            for r, c in prof["output"]:
                if 0 <= c < len(h_cols):
                    out_by_col[c] = out_by_col.get(c, 0) + 1
                    if (r, c) in actual_by_col[c]:
                        tp_by_col[c] = tp_by_col.get(c, 0) + 1
            for j, hc in enumerate(h_cols):
                tp = float(tp_by_col.get(j, 0))
                if tp <= 0.0:
                    f1_by_col[hc][s_name] = 0.0
                else:
                    p = tp / out_by_col[j]
                    r = tp / len(actual_by_col[j])
                    f1_by_col[hc][s_name] = (2.0 * p * r) / (p + r)

        # Adapt strategies to new_df schema and score via Eq. 6
        for nc in new_cols:
            for hc in h_cols:
                sim = col_sim[(nc, hc)]
                if sim <= 0.0:
                    continue
                for s_name, f1_val in f1_by_col[hc].items():
                    score = sim * f1_val
                    if score <= 0.0:
                        continue
                    alg_name, cfg = json.loads(s_name)
                    if alg_name in ("OD", "KBVD"):
                        adapted = json.dumps([alg_name, cfg])
                    elif alg_name == "PVD":
                        adapted = json.dumps(["PVD", [nc, cfg[1]]])
                    elif alg_name == "RVD":
                        if hc not in cfg or len(new_cols) < 2:
                            continue
                        this_idx = cfg.index(hc)
                        other_hc = cfg[1 - this_idx]
                        best_other_nc = max(
                            (cand for cand in new_cols if cand != nc),
                            key=lambda cand: col_sim[(cand, other_hc)],
                        )
                        new_pair = [None, None]
                        new_pair[this_idx] = nc
                        new_pair[1 - this_idx] = best_other_nc
                        adapted = json.dumps(["RVD", new_pair])
                    else:
                        continue
                    if adapted not in strategies_score[nc] or score > strategies_score[nc][adapted]:
                        strategies_score[nc][adapted] = score

    # Select promising strategies per column maximizing Gain function (Eq. 7)
    selected_names: Dict[str, None] = {}
    for nc in new_cols:
        sorted_strats = sorted(strategies_score[nc].items(), key=operator.itemgetter(1), reverse=True)
        good_strategies: Dict[str, float] = {}
        previous_gain = 0.0
        for s_name, s_score in sorted_strats:
            candidate = dict(good_strategies)
            candidate[s_name] = s_score
            vals = list(candidate.values())
            first_sum = sum(vals)
            second_sum = sum(
                abs(vals[a] - vals[b])
                for a in range(len(vals))
                for b in range(a + 1, len(vals))
            )
            gain = first_sum - second_sum
            if gain < previous_gain:
                break
            previous_gain = gain
            good_strategies = candidate
        for s_name in good_strategies:
            selected_names[s_name] = None

    if not selected_names:
        if logger:
            logger.info("No historical strategies matched with positive gain; falling back to full strategy set.")
        return enumerate_strategies(new_df, algorithms, od_backend=od_backend, kb_dir=kb_dir)

    selected = [tuple(json.loads(s)) for s in selected_names]
    if logger:
        logger.info(f"Selected {len(selected)} promising strategies via historical data.")
    return selected


# ==============================================================================
# Step 3 & 4: Feature Vector Generation and Hierarchical Clustering
# ==============================================================================

def generate_features(
    d: RahaDataset,
    algorithms: Sequence[str],
    logger: Optional[Logger] = None,
) -> List[np.ndarray]:
    """Build per-column cell feature matrices and drop constant columns."""
    n_rows, n_cols = d.dataframe.shape
    n_strats = len(d.strategy_profiles)
    allowed = set(algorithms)

    # Pre-bucket strategy outputs by column for O(nnz) construction
    col_hits: List[List[Tuple[int, int]]] = [[] for _ in range(n_cols)]
    for s_idx, prof in enumerate(d.strategy_profiles):
        alg_name = json.loads(prof["name"])[0]
        if alg_name in allowed:
            for r_idx, c_idx in prof["output"]:
                if 0 <= r_idx < n_rows and 0 <= c_idx < n_cols:
                    col_hits[c_idx].append((r_idx, s_idx))

    columns_features: List[np.ndarray] = []
    non_constant_masks: List[Optional[np.ndarray]] = []
    tfidf_vectorizers: List[Any] = []
    for j in range(n_cols):
        fv = np.zeros((n_rows, n_strats), dtype=float)
        for r_idx, s_idx in col_hits[j]:
            fv[r_idx, s_idx] = 1.0

        vec_used = None
        if "TFIDF" in allowed and n_rows > 0:
            vectorizer = sklearn.feature_extraction.text.TfidfVectorizer(min_df=1, stop_words="english")
            corpus = d.dataframe.iloc[:, j].tolist()
            try:
                tfidf = vectorizer.fit_transform(corpus).toarray()
                fv = np.column_stack((fv, tfidf)) if fv.size else tfidf
                vec_used = vectorizer
            except ValueError:
                pass
        tfidf_vectorizers.append(vec_used)

        if n_rows > 1 and fv.shape[1] > 0:
            non_constant = np.any(fv != fv[0, :], axis=0)
            fv = fv[:, non_constant]
            non_constant_masks.append(non_constant)
        elif fv.shape[1] > 0:
            non_constant_masks.append(np.zeros(fv.shape[1], dtype=bool))
            fv = np.zeros((n_rows, 0), dtype=float)
        else:
            non_constant_masks.append(None)

        if logger:
            logger.info(f"{fv.shape[1]} informative features generated for column {j} ('{d.dataframe.columns[j]}').")
        columns_features.append(fv)

    d.column_features = columns_features
    d.column_non_constant_masks = non_constant_masks
    d.column_tfidf_vectorizers = tfidf_vectorizers
    return columns_features


def _safe_cosine_condensed_distance(feature_vectors: np.ndarray) -> np.ndarray:
    """Compute condensed cosine distance matrix safely when zero vectors exist."""
    norms = np.linalg.norm(feature_vectors, axis=1, keepdims=True)
    zero_mask = (norms[:, 0] <= 1e-12)
    safe_norms = np.where(norms <= 1e-12, 1.0, norms)
    unit = feature_vectors / safe_norms

    # Cosine similarity for non-zero vectors
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    dist_mat = 1.0 - sim

    # Two zero vectors have distance 0; zero vs non-zero has distance 1
    if np.any(zero_mask):
        both_zero = np.outer(zero_mask, zero_mask)
        xor_zero = np.logical_xor(zero_mask[:, None], zero_mask[None, :])
        dist_mat[both_zero] = 0.0
        dist_mat[xor_zero] = 1.0

    np.fill_diagonal(dist_mat, 0.0)
    dist_mat = np.maximum(0.0, dist_mat)
    return scipy.spatial.distance.squareform(dist_mat, checks=False)


def build_clusters(
    d: RahaDataset,
    labeling_budget: int,
    logger: Optional[Logger] = None,
) -> None:
    """Cluster cells per column using hierarchical agglomerative clustering."""
    n_rows, n_cols = d.dataframe.shape
    max_k = max(2, labeling_budget + 2)
    k_range = range(2, max_k)

    clustering_results = []
    for j in range(n_cols):
        fv = d.column_features[j]
        clusters_k_c_ce: Dict[int, Dict[int, Dict[Tuple[int, int], int]]] = {k: {} for k in k_range}
        cells_clusters_k_ce: Dict[int, Dict[Tuple[int, int], int]] = {k: {} for k in k_range}

        if n_rows >= 2 and fv.shape[1] > 0:
            condensed = _safe_cosine_condensed_distance(fv)
            linkage_mat = scipy.cluster.hierarchy.linkage(condensed, method="average")
            for k in k_range:
                eff_k = min(k, n_rows)
                labels = scipy.cluster.hierarchy.fcluster(linkage_mat, eff_k, criterion="maxclust")
                for row_idx, c_label in enumerate(labels):
                    c = int(c_label) - 1
                    cell = (row_idx, j)
                    clusters_k_c_ce[k].setdefault(c, {})[cell] = 1
                    cells_clusters_k_ce[k][cell] = c
        else:
            # Degenerate column (constant features or <2 rows): single cluster 0
            for k in k_range:
                clusters_k_c_ce[k][0] = {(row_idx, j): 1 for row_idx in range(n_rows)}
                for row_idx in range(n_rows):
                    cells_clusters_k_ce[k][(row_idx, j)] = 0

        if logger:
            logger.info(f"Hierarchical clustering built for column {j}.")
        clustering_results.append((clusters_k_c_ce, cells_clusters_k_ce))

    d.clusters_k_j_c_ce = {
        k: {j: clustering_results[j][0][k] for j in range(n_cols)} for k in k_range
    }
    d.cells_clusters_k_j_ce = {
        k: {j: clustering_results[j][1][k] for j in range(n_cols)} for k in k_range
    }


# ==============================================================================
# Step 5, 6, 7: Tuple Sampling, Labeling, and Label Propagation
# ==============================================================================

def sample_tuple(
    d: RahaDataset,
    clustering_based_sampling: bool = True,
    rng: Optional[np.random.Generator] = None,
    logger: Optional[Logger] = None,
) -> int:
    """Sample one unlabeled tuple using Raha's softmax cluster-coverage score (Eq. 3)."""
    n_rows, n_cols = d.dataframe.shape
    unlabeled_rows = [i for i in range(n_rows) if i not in d.labeled_tuples]
    if not unlabeled_rows:
        raise RuntimeError("All tuples in the dataset have already been labeled.")

    max_configured_k = max(d.clusters_k_j_c_ce.keys())
    k = min(len(d.labeled_tuples) + 2, max_configured_k)

    for j in range(n_cols):
        for c, cluster_cells in d.clusters_k_j_c_ce[k][j].items():
            d.labels_per_cluster[(j, c)] = {
                cell: d.labeled_cells[cell][0]
                for cell in cluster_cells
                if cell in d.labeled_cells
            }

    if clustering_based_sampling:
        raw_exponents = np.full(n_rows, -np.inf, dtype=float)
        for i in unlabeled_rows:
            score = 0.0
            for j in range(n_cols):
                if d.clusters_k_j_c_ce[k][j]:
                    cell = (i, j)
                    c = d.cells_clusters_k_j_ce[k][j][cell]
                    score += math.exp(-len(d.labels_per_cluster[(j, c)]))
            raw_exponents[i] = score
        # Numerically stable softmax over unlabeled rows
        max_score = float(np.max(raw_exponents[unlabeled_rows]))
        tuple_score = np.zeros(n_rows, dtype=float)
        for i in unlabeled_rows:
            tuple_score[i] = math.exp(raw_exponents[i] - max_score)
    else:
        tuple_score = np.zeros(n_rows, dtype=float)
        for i in unlabeled_rows:
            tuple_score[i] = 1.0

    total = float(np.sum(tuple_score))
    if total <= 0.0 or not math.isfinite(total):
        probs = None
        sampled = int(rng.choice(unlabeled_rows)) if rng is not None else int(np.random.choice(unlabeled_rows))
    else:
        probs = tuple_score / total
        if rng is not None:
            sampled = int(rng.choice(np.arange(n_rows), p=probs))
        else:
            sampled = int(np.random.choice(np.arange(n_rows), p=probs))

    d.sampled_tuple = sampled
    if logger:
        logger.info(f"Tuple {sampled} sampled.")
    return sampled


def label_tuple_with_ground_truth(
    d: RahaDataset,
    user_labeling_accuracy: float = 1.0,
    py_rng: Optional[random.Random] = None,
    logger: Optional[Logger] = None,
) -> None:
    """Label d.sampled_tuple using ground truth (with optional simulated noise)."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    row_idx = d.sampled_tuple
    d.labeled_tuples[row_idx] = 1
    actual_errors = d.get_actual_errors_dictionary()

    for j in range(d.dataframe.shape[1]):
        cell = (row_idx, j)
        user_label = int(cell in actual_errors)
        rand_val = py_rng.random() if py_rng is not None else random.random()
        if rand_val > user_labeling_accuracy:
            user_label = 1 - user_label
        clean_val = (
            d.clean_dataframe.iloc[row_idx, j]
            if d.clean_dataframe is not None
            else ""
        )
        d.labeled_cells[cell] = [user_label, clean_val]

    if logger:
        logger.info(f"Tuple {row_idx} labeled with ground truth.")


def ingest_user_provided_labels(
    d: RahaDataset,
    labeled_cells: Union[Dict[Tuple[int, Union[int, str]], Any], pd.DataFrame],
) -> None:
    """Populate d.labeled_cells and d.labeled_tuples from pre-supplied labels."""
    n_rows, n_cols = d.dataframe.shape
    col_to_idx = {col: idx for idx, col in enumerate(d.dataframe.columns)}

    if isinstance(labeled_cells, pd.DataFrame):
        # Expect boolean or {0, 1} entries, NaN / -1 for unlabeled
        for r in range(min(n_rows, len(labeled_cells))):
            row_has_label = False
            for c_idx, col_name in enumerate(d.dataframe.columns):
                if col_name not in labeled_cells.columns:
                    continue
                val = labeled_cells.iloc[r][col_name]
                if pd.isna(val) or val == -1:
                    continue
                d.labeled_cells[(r, c_idx)] = [int(bool(val)), ""]
                row_has_label = True
            if row_has_label:
                d.labeled_tuples[r] = 1
        return

    for (r_key, c_key), label_val in labeled_cells.items():
        r_idx = int(r_key)
        c_idx = col_to_idx[c_key] if isinstance(c_key, str) else int(c_key)
        if not (0 <= r_idx < n_rows and 0 <= c_idx < n_cols):
            continue
        if isinstance(label_val, (list, tuple)):
            lbl = int(bool(label_val[0]))
            corr = str(label_val[1]) if len(label_val) > 1 else ""
        else:
            lbl = int(bool(label_val))
            corr = ""
        d.labeled_cells[(r_idx, c_idx)] = [lbl, corr]
        d.labeled_tuples[r_idx] = 1


def label_tuple_with_callback(
    d: RahaDataset,
    label_func: Callable[[int, pd.Series], Union[Dict[Union[int, str], int], Sequence[int]]],
    logger: Optional[Logger] = None,
) -> None:
    """Label d.sampled_tuple via a user-supplied Python callback."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    row_idx = d.sampled_tuple
    row_series = d.dataframe.iloc[row_idx]
    feedback = label_func(row_idx, row_series)
    d.labeled_tuples[row_idx] = 1

    if isinstance(feedback, dict):
        for j, col_name in enumerate(d.dataframe.columns):
            if col_name in feedback:
                lbl = int(bool(feedback[col_name]))
            elif j in feedback:
                lbl = int(bool(feedback[j]))
            else:
                lbl = 0
            d.labeled_cells[(row_idx, j)] = [lbl, ""]
    else:
        seq = list(feedback)
        for j in range(d.dataframe.shape[1]):
            lbl = int(bool(seq[j])) if j < len(seq) else 0
            d.labeled_cells[(row_idx, j)] = [lbl, ""]

    if logger:
        logger.info(f"Tuple {row_idx} labeled via callback.")


def label_tuple_interactively(d: RahaDataset) -> None:
    """Interactive CLI prompt for labeling a sampled tuple."""
    if d.sampled_tuple is None:
        raise RuntimeError("No sampled_tuple set on dataset.")
    row_idx = d.sampled_tuple
    print(f"\n[Raha] Please label tuple #{row_idx} (enter 1 for dirty, 0/Enter for clean):")
    for j, col_name in enumerate(d.dataframe.columns):
        val = d.dataframe.iloc[row_idx, j]
        ans = input(f"  Column '{col_name}' = '{val}' -> dirty? [0/1]: ").strip()
        user_label = 1 if ans in ("1", "y", "yes", "true", "True", "dirty") else 0
        d.labeled_cells[(row_idx, j)] = [user_label, ""]
    d.labeled_tuples[row_idx] = 1


def propagate_labels(
    d: RahaDataset,
    clustering_based_sampling: bool = True,
    label_propagation_method: str = "homogeneity",
    logger: Optional[Logger] = None,
) -> Dict[Tuple[int, int], int]:
    """Propagate user labels within clusters using homogeneity or majority resolution."""
    d.extended_labeled_cells = {cell: d.labeled_cells[cell][0] for cell in d.labeled_cells}
    if not d.labeled_cells or not d.clusters_k_j_c_ce:
        return d.extended_labeled_cells

    max_configured_k = max(d.clusters_k_j_c_ce.keys())
    k = min(max(2, len(d.labeled_tuples) + 1), max_configured_k)

    for j in range(d.dataframe.shape[1]):
        for c, cluster_cells in d.clusters_k_j_c_ce[k][j].items():
            d.labels_per_cluster[(j, c)] = {
                cell: d.labeled_cells[cell][0]
                for cell in cluster_cells
                if cell in d.labeled_cells
            }

    if clustering_based_sampling:
        for j, clusters_c in d.clusters_k_j_c_ce[k].items():
            for c, cluster_cells in clusters_c.items():
                c_labels = list(d.labels_per_cluster[(j, c)].values())
                if not c_labels:
                    continue
                if label_propagation_method == "homogeneity":
                    if sum(c_labels) in (0, len(c_labels)):
                        cluster_label = c_labels[0]
                        for cell in cluster_cells:
                            if cell not in d.labeled_cells:
                                d.extended_labeled_cells[cell] = cluster_label
                elif label_propagation_method == "majority":
                    cluster_label = round(sum(c_labels) / len(c_labels))
                    for cell in cluster_cells:
                        d.extended_labeled_cells[cell] = cluster_label
                else:
                    raise ValueError(
                        f"Unknown label_propagation_method '{label_propagation_method}'. "
                        "Use 'homogeneity' or 'majority'."
                    )

    if logger:
        logger.info(
            f"Labeled data cells expanded from {len(d.labeled_cells)} to {len(d.extended_labeled_cells)}."
        )
    return d.extended_labeled_cells


# ==============================================================================
# Step 8 & 9: Per-Column Classifier Training and Prediction
# ==============================================================================

def build_classifier(model_code: str, random_state: Optional[int] = None):
    """Instantiate per-column classifier matching Raha's supported model codes."""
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


def train_and_predict_columns(
    d: RahaDataset,
    classification_model: str = "GBC",
    random_state: Optional[int] = None,
    logger: Optional[Logger] = None,
) -> Tuple[Dict[Tuple[int, int], str], Dict[int, Any]]:
    """Train one classifier per column and predict dirty cells across all rows."""
    n_rows, n_cols = d.dataframe.shape
    detected_cells: Dict[Tuple[int, int], str] = {}
    trained_models: Dict[int, Any] = {}

    for j in range(n_cols):
        fv = d.column_features[j]
        train_rows = [i for i in range(n_rows) if (i, j) in d.extended_labeled_cells]
        x_train = [fv[i, :] for i in train_rows]
        y_train = [d.extended_labeled_cells[(i, j)] for i in train_rows]

        if not y_train or fv.shape[1] == 0:
            predicted_labels = np.zeros(n_rows, dtype=int)
            trained_models[j] = ("constant", 0)
        elif sum(y_train) == len(y_train):
            predicted_labels = np.ones(n_rows, dtype=int)
            trained_models[j] = ("constant", 1)
        elif sum(y_train) == 0:
            predicted_labels = np.zeros(n_rows, dtype=int)
            trained_models[j] = ("constant", 0)
        else:
            clf = build_classifier(classification_model, random_state=random_state)
            clf.fit(x_train, y_train)
            predicted_labels = clf.predict(fv)
            trained_models[j] = ("model", clf)

        for i in range(n_rows):
            if i in d.labeled_tuples and (i, j) in d.extended_labeled_cells:
                is_dirty = bool(d.extended_labeled_cells[(i, j)])
            elif (i, j) in d.labeled_cells:
                is_dirty = bool(d.labeled_cells[(i, j)][0])
            else:
                is_dirty = bool(predicted_labels[i])
            if is_dirty:
                detected_cells[(i, j)] = "DETECTED_ERROR"

        if logger:
            logger.info(f"Classifier trained and applied on column {j} ('{d.dataframe.columns[j]}').")

    d.detected_cells = detected_cells
    return detected_cells, trained_models


def detected_cells_to_mask(
    detected_cells: Dict[Tuple[int, int], Any],
    index: pd.Index,
    columns: pd.Index,
) -> pd.DataFrame:
    """Convert {(row_idx, col_idx): ...} dictionary into a boolean DataFrame mask."""
    mask_arr = np.zeros((len(index), len(columns)), dtype=bool)
    n_rows, n_cols = mask_arr.shape
    for r_idx, c_idx in detected_cells:
        if 0 <= r_idx < n_rows and 0 <= c_idx < n_cols:
            mask_arr[r_idx, c_idx] = True
    return pd.DataFrame(mask_arr, index=index, columns=columns)
