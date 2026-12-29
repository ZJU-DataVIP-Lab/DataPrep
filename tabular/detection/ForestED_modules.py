# -*- coding: utf-8 -*-
"""Core algorithms and helper pipelines for ForestED error detection (Wang et al., 2025).

Reference:
    Mengqi Wang, Jianwei Wang, Qing Liu, Xiwei Xu, Zhenchang Xing, Liming Zhu,
    and Wenjie Zhang, "Ensembling LLM-Induced Decision Trees for Explainable
    and Robust Error Detection", 2025 (https://github.com/T-Lab/ForestED).

This module preserves strict algorithmic and functional fidelity to the official
ForestED implementation (`data_catalog.py`, `gp_sampling.py`, `decision_forest.py`,
`consensus.py`) while fixing engineering, dependency, and runtime stability bugs:
    1. Pure-PyTorch `index_add_` message passing replacing `torch_scatter` and
       `torch_geometric` C++ extensions (mathematically identical to `EdgeSAGEConv`
       + `EdgeGNN`), with sklearn MLP fallback when PyTorch is absent.
    2. Environment-based `OPENAI_API_KEY` / `OPENAI_BASE_URL` resolution and
       automatic CUDA/CPU selection (no hardcoded GPU IDs or plaintext keys).
    3. Thread-safe local `RandomState` for the 108-bucket Gaussian `hash_embed`
       and single-pass whole-table GNN evaluation (identical output to per-cell
       `predict_cell`, avoiding N*M redundant full-graph forward passes).
    4. Version-safe pandas/sklearn handling (`PCA` sparse-input guard, `to_datetime`
       compatibility), cycle/missing-node crash protection, `<think>` / code-fence
       JSON extraction, and exception-safe `rule_fn` execution.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import html
import json
import math
import os
import re
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import check_random_state

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    TORCH_AVAILABLE = False

_CUDA_USABLE_CACHE: Optional[bool] = None


def is_cuda_usable() -> bool:
    """Verify both `torch.cuda.is_available()` and GPU compute-capability kernel compatibility."""
    global _CUDA_USABLE_CACHE
    if _CUDA_USABLE_CACHE is not None:
        return _CUDA_USABLE_CACHE
    if not TORCH_AVAILABLE:
        _CUDA_USABLE_CACHE = False
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not torch.cuda.is_available():
            _CUDA_USABLE_CACHE = False
            return False
        try:
            _probe = torch.zeros(1, device="cuda") + 1.0
            _ = float(_probe.item())
            _CUDA_USABLE_CACHE = True
        except Exception:
            _CUDA_USABLE_CACHE = False
    return _CUDA_USABLE_CACHE


def resolve_torch_device(device: Optional[str] = None) -> str:
    """Resolve safe execution device, falling back to CPU when CUDA kernels lack sm_XXX support."""
    if not TORCH_AVAILABLE:
        return "cpu"
    if device is None:
        return "cuda" if is_cuda_usable() else "cpu"
    if str(device).startswith("cuda"):
        return str(device) if is_cuda_usable() else "cpu"
    return str(device)


# Standard pandas default NA values used by `pd.read_csv(path)` in original `data_catalog.py` & `gp_sampling.py`
_PANDAS_DEFAULT_NA: Set[str] = {
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
}


# ==============================================================================
# Logging & DataFrame Utilities
# ==============================================================================

class Logger:
    """Simple logger supporting optional file output and console printing."""

    def __init__(self, result_dir: Optional[str] = None, verbose: bool = False):
        self.verbose = verbose
        self.log_path: Optional[str] = None
        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
            self.log_path = os.path.join(result_dir, "forested.log")

    def info(self, msg: str) -> None:
        if self.verbose:
            print(f"[ForestED] {msg}", flush=True)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"{msg}\n")


def value_normalizer(value: Any) -> str:
    """Convert cell value to string without mutating internal spacing patterns."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def normalize_for_eval(value: Any) -> str:
    """Standard DataPrep cell normalizer for ground-truth evaluation."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"[\t\n ]+", " ", text, flags=re.UNICODE)
    return text.strip("\t\n ")


def normalize_dataframe_for_eval(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame strings across pandas 1.x / 2.x for evaluation."""
    filled = df.fillna("")
    if hasattr(filled, "map"):
        return filled.map(normalize_for_eval)
    return filled.applymap(normalize_for_eval)


def prepare_string_dataframe(dirty_data: Union[pd.DataFrame, str]) -> Tuple[pd.DataFrame, pd.Index, pd.Index]:
    """Load or copy input table into strict string form (`read_csv_strict` in `decision_forest.py`)."""
    if isinstance(dirty_data, str):
        raw = pd.read_csv(dirty_data, dtype=str, keep_default_na=False, low_memory=False)
    elif isinstance(dirty_data, pd.DataFrame):
        raw = dirty_data.copy()
        raw = raw.fillna("")
        if hasattr(raw, "map"):
            raw = raw.map(value_normalizer)
        else:
            raw = raw.applymap(value_normalizer)
    else:
        raise TypeError("dirty_data must be a pandas DataFrame or CSV file path.")

    orig_index = raw.index.copy()
    orig_columns = raw.columns.copy()
    df_reset = raw.reset_index(drop=True)
    df_reset.columns = [str(c) for c in df_reset.columns]
    return df_reset, orig_index, orig_columns


def coerce_dataframe_like_read_csv(df_str: pd.DataFrame) -> pd.DataFrame:
    """Reproduce `pd.read_csv(csv_path)` default NA & numeric/bool/datetime type inference in memory.

    In the original repository, `data_catalog.py` and `gp_sampling.py` read the CSV via
    `pd.read_csv(csv_path)` (with default NA parsing and automatic dtype inference),
    whereas `decision_forest.py` reads the CSV via `pd.read_csv(..., dtype=str, keep_default_na=False)`.
    This helper bridges in-memory DataFrames so both views match the original repo.
    """
    typed_cols: Dict[str, pd.Series] = {}
    for col in df_str.columns:
        s_raw = df_str[col]
        na_mask = s_raw.isin(_PANDAS_DEFAULT_NA)
        s_na = s_raw.mask(na_mask, np.nan)
        non_na = s_na.dropna()

        if len(non_na) == 0:
            typed_cols[col] = pd.Series(np.nan, index=df_str.index, dtype="float64")
            continue

        lower_vals = set(non_na.str.strip().str.lower().unique())
        if lower_vals <= {"true", "false"} and not na_mask.any():
            typed_cols[col] = non_na.str.strip().str.lower().map({"true": True, "false": False}).astype(bool)
            continue

        num_try = pd.to_numeric(non_na, errors="coerce")
        if int(num_try.notna().sum()) == len(non_na):
            full_num = pd.to_numeric(s_na, errors="coerce")
            typed_cols[col] = full_num
            continue

        if any(k in col.lower() for k in ("date", "time", "timestamp")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt_try = pd.to_datetime(non_na, errors="coerce")
            if int(dt_try.notna().sum()) == len(non_na):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    typed_cols[col] = pd.to_datetime(s_na, errors="coerce")
                continue

        typed_cols[col] = s_na.astype(object)

    return pd.DataFrame(typed_cols, index=df_str.index)


def _stable_hash_int(text: str) -> int:
    """Process-deterministic 64-bit unsigned integer hash independent of PYTHONHASHSEED."""
    digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and non-finite floats into JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return to_json_safe(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 6)
    if isinstance(obj, (pd.Timestamp, pd.Timedelta)):
        return str(obj)
    return obj


# ==============================================================================
# Stage 1: Data Catalog (`data_catalog.py` + `CatalogColumn` in `decision_forest.py`)
# ==============================================================================

@dataclass
class ColumnCatalogEntry:
    """Full 8-part column metadata matching `ColumnCatalog` in original `data_catalog.py`."""

    dataType: str
    isCategorical: bool
    distinctionPercentage: float
    missingPercentage: float
    inDeps: List[str] = field(default_factory=list)
    similarities: List[Tuple[str, float]] = field(default_factory=list)
    correlations: List[Tuple[str, float]] = field(default_factory=list)
    samples: List[Any] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CatalogColumn:
    """Prompt-facing catalog schema matching `CatalogColumn` in original `decision_forest.py`."""

    name: str
    inferred_type: str  # "numeric" | "date" | "category" | "text"
    domain: Optional[List[Any]] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    regex_hint: Optional[str] = None


def _safe_to_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
        return ""
    s = str(val)
    return s if len(s) <= 256 else s[:256]


def _distinct_ratio_typed(series: pd.Series) -> float:
    n = len(series)
    if n == 0:
        return 0.0
    return float(series.dropna().nunique() / n)


def _infer_is_categorical_typed(series: pd.Series) -> bool:
    """Original `data_catalog.py` rule: unique ratio < 0.1 (10%)."""
    return _distinct_ratio_typed(series) < 0.1


def _hash_embedding_300(series: pd.Series, dim: int = 300, seed: int = 13) -> np.ndarray:
    """300-dim column distribution embedding matching `_hash_embedding` in `data_catalog.py`."""
    emb = np.zeros(dim, dtype=np.float64)
    s = series.dropna()
    if len(s) == 0:
        return emb

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        vals = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return emb

        counts, _ = np.histogram(vals, bins=50)
        counts = counts.astype(np.float64)
        if counts.sum() > 0:
            counts /= counts.sum()
        emb[:50] = counts

        std_v = float(np.std(vals))
        stats = np.array(
            [
                float(np.mean(vals)),
                std_v if std_v > 0 else 0.0,
                float(np.min(vals)),
                float(np.median(vals)),
                float(np.max(vals)),
            ],
            dtype=np.float64,
        )
        stats = (stats - stats.mean()) / (stats.std() + 1e-12)
        emb[50:55] = stats

        buckets = np.zeros(dim - 55, dtype=np.float64)
        sample_vals = vals[:20000] if len(vals) > 20000 else vals
        for v in sample_vals:
            token = f"{round(float(v), 3)}"
            buckets[_stable_hash_int(token) % len(buckets)] += 1.0
        if buckets.sum() > 0:
            buckets /= buckets.sum()
        emb[55:] = buckets
        return emb

    buckets = np.zeros(dim, dtype=np.float64)
    sample_vals = s.sample(min(20000, len(s)), random_state=seed) if len(s) > 20000 else s
    for v in sample_vals:
        token = _safe_to_str(v)
        toks = token.split()
        toks.append(token)
        for t in toks:
            if t:
                buckets[_stable_hash_int(t) % dim] += 1.0
    if buckets.sum() > 0:
        buckets /= buckets.sum()
    return buckets


def _pearson_corr(x: pd.Series, y: pd.Series) -> float:
    xn = pd.to_numeric(x, errors="coerce")
    yn = pd.to_numeric(y, errors="coerce")
    mask = ~(xn.isna() | yn.isna())
    if int(mask.sum()) < 2:
        return 0.0
    xv = xn[mask].to_numpy(dtype=np.float64)
    yv = yn[mask].to_numpy(dtype=np.float64)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return 0.0
    val = float(np.corrcoef(xv, yv)[0, 1])
    return 0.0 if math.isnan(val) else val


def _cramers_v_corr(x: pd.Series, y: pd.Series, max_rows: int = 10000, max_cats: int = 500) -> float:
    """Cramer's V matching `data_catalog.py` with memory guard against huge crosstabs."""
    if len(x) > max_rows:
        idx = np.linspace(0, len(x) - 1, max_rows, dtype=int)
        x = x.iloc[idx]
        y = y.iloc[idx]
    if x.dropna().nunique() > max_cats or y.dropna().nunique() > max_cats:
        return 0.0
    tbl = pd.crosstab(x.astype("category"), y.astype("category"))
    if tbl.size == 0:
        return 0.0
    arr = tbl.to_numpy(dtype=np.float64)
    n = arr.sum()
    k = min(arr.shape)
    if n <= 0 or k <= 1:
        return 0.0
    expected = (arr.sum(axis=1, keepdims=True) @ arr.sum(axis=0, keepdims=True)) / n
    mask = expected > 0
    chi2 = float(np.where(mask, (arr - expected) ** 2 / np.where(mask, expected, 1.0), 0.0).sum())
    return float(math.sqrt(max(0.0, chi2 / (n * (k - 1)))))


def _correlation_ratio(categories: pd.Series, measurements: pd.Series, max_cats: int = 500) -> float:
    """Correlation ratio eta matching `_correlation_ratio` in `data_catalog.py`."""
    y = pd.to_numeric(measurements, errors="coerce")
    mask = ~(categories.isna() | y.isna())
    if int(mask.sum()) < 2:
        return 0.0
    cat_s = categories[mask]
    if cat_s.nunique() > max_cats:
        return 0.0
    yv = y[mask].to_numpy(dtype=np.float64)
    grand_mean = float(yv.mean())
    ss_total = float(((yv - grand_mean) ** 2).sum())
    if ss_total <= 0.0:
        return 0.0
    grouped = pd.Series(yv).groupby(cat_s.to_numpy())
    ss_between = float(sum(len(grp) * (float(grp.mean()) - grand_mean) ** 2 for _, grp in grouped))
    return float(math.sqrt(max(0.0, ss_between / ss_total)))


def build_full_data_catalog(
    df_str: pd.DataFrame,
    max_catalog_samples: int = 200,
) -> Dict[str, ColumnCatalogEntry]:
    """Build full 8-part Data Catalog matching `build_data_catalog` in `data_catalog.py`.

    `max_catalog_samples` (default 200) prevents prompt context overflow on 100k+ row
    tables where `<10%` distinct values can still exceed thousands of strings, while
    preserving the complete domain on normal categorical columns.
    """
    df_typed = coerce_dataframe_like_read_csv(df_str)
    cols = list(df_typed.columns)
    embeddings = {c: _hash_embedding_300(df_typed[c]) for c in cols}
    is_cats = {c: _infer_is_categorical_typed(df_typed[c]) for c in cols}

    uniq_str_sets: Dict[str, Set[str]] = {}
    for c in cols:
        vals = df_typed[c].dropna().unique()
        if len(vals) > 5000:
            vals = vals[:5000]
        uniq_str_sets[c] = {_safe_to_str(x) for x in vals if _safe_to_str(x) != ""}

    full_catalog: Dict[str, ColumnCatalogEntry] = {}

    for c in cols:
        s = df_typed[c]
        is_cat = is_cats[c]
        if pd.api.types.is_bool_dtype(s):
            dtype = "bool"
        elif pd.api.types.is_numeric_dtype(s):
            dtype = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            dtype = "datetime"
        else:
            dtype = "string"

        dist_pct = _distinct_ratio_typed(s)
        miss_pct = float(s.isna().mean()) if len(s) > 0 else 0.0

        # Inclusion dependencies (within 2% tolerance, matching `_inclusion_dependencies`)
        in_deps: List[str] = []
        a_set = uniq_str_sets[c]
        if 0 < len(a_set) <= 5000:
            for other in cols:
                if other == c or not uniq_str_sets[other]:
                    continue
                misses = len(a_set - uniq_str_sets[other])
                if misses / max(1, len(a_set)) <= 0.02:
                    in_deps.append(other)

        # Cosine similarities (top 5, matching `getSimilarities`)
        sims: List[Tuple[str, float]] = []
        vec_a = embeddings[c]
        na = float(np.linalg.norm(vec_a))
        for other in cols:
            if other == c:
                continue
            vec_b = embeddings[other]
            nb = float(np.linalg.norm(vec_b))
            cos = float(np.dot(vec_a, vec_b) / (na * nb)) if (na > 0 and nb > 0) else 0.0
            sims.append((other, cos))
        sims.sort(key=lambda x: x[1], reverse=True)
        sims = sims[:5]

        # Pairwise correlations (top 10, matching `getCorrelations`)
        corrs: List[Tuple[str, float]] = []
        for other in cols:
            if other == c:
                continue
            o_cat = is_cats[other]
            if not is_cat and not o_cat:
                cval = _pearson_corr(s, df_typed[other])
            elif is_cat and o_cat:
                cval = _cramers_v_corr(s, df_typed[other])
            elif is_cat and not o_cat:
                cval = _correlation_ratio(s, df_typed[other])
            else:
                cval = _correlation_ratio(df_typed[other], s)
            if math.isnan(cval):
                cval = 0.0
            corrs.append((other, float(cval)))
        corrs.sort(key=lambda x: abs(x[1]), reverse=True)
        corrs = corrs[:10]

        # Samples (matching `getSamples`: all unique values if categorical, capped at `max_catalog_samples` to prevent API overflow; else sample up to 100)
        s_non_na = s.dropna()
        if len(s_non_na) == 0:
            samples: List[Any] = []
        elif is_cat:
            if max_catalog_samples > 0 and s_non_na.nunique() > max_catalog_samples:
                # Keep most frequent distinct values when capping huge domains
                samples = list(s_non_na.value_counts().iloc[:max_catalog_samples].index)
            else:
                samples = list(pd.unique(s_non_na))
        else:
            cap = min(100, max_catalog_samples if max_catalog_samples > 0 else 100, len(s_non_na))
            samples = list(s_non_na.sample(cap, random_state=42))

        # Numerical statistics (matching `getNumericalStatisticValues` when `dtype == "numeric"`)
        stats: Dict[str, Any] = {}
        if dtype == "numeric":
            s_num = pd.to_numeric(s, errors="coerce").dropna()
            if len(s_num) > 0:
                stats = {
                    "min": float(np.min(s_num)),
                    "max": float(np.max(s_num)),
                    "median": float(np.median(s_num)),
                }

        full_catalog[c] = ColumnCatalogEntry(
            dataType=dtype,
            isCategorical=is_cat,
            distinctionPercentage=dist_pct,
            missingPercentage=miss_pct,
            inDeps=in_deps,
            similarities=sims,
            correlations=corrs,
            samples=to_json_safe(samples),
            statistics=stats,
        )

    return full_catalog


def to_prompt_catalog_columns(full_catalog: Dict[str, ColumnCatalogEntry]) -> Dict[str, CatalogColumn]:
    """Convert full catalog to `CatalogColumn` dict matching `load_catalog_from_json` in `decision_forest.py`."""
    catalog: Dict[str, CatalogColumn] = {}
    for col, info in full_catalog.items():
        dtype = info.dataType
        if dtype == "numeric":
            itype = "numeric"
            min_val = info.statistics.get("min")
            max_val = info.statistics.get("max")
        elif dtype == "datetime":
            itype = "date"
            min_val = max_val = None
        elif dtype == "bool":
            itype = "category"
            min_val = max_val = None
        elif dtype == "string":
            itype = "category" if info.isCategorical else "text"
            min_val = max_val = None
        else:
            itype = "text"
            min_val = max_val = None

        domain = info.samples if itype == "category" else None
        catalog[col] = CatalogColumn(
            name=col,
            inferred_type=itype,
            domain=domain,
            min_val=min_val,
            max_val=max_val,
            regex_hint=None,
        )
    return catalog


def build_data_catalog(
    df_str: pd.DataFrame,
    max_catalog_samples: int = 200,
) -> Dict[str, CatalogColumn]:
    """Build prompt-facing `CatalogColumn` dictionary matching original `decision_forest.py`."""
    full_cat = build_full_data_catalog(df_str, max_catalog_samples=max_catalog_samples)
    return to_prompt_catalog_columns(full_cat)


# ==============================================================================
# Stage 2: GP Uncertainty Sampling & Partitioning (`gp_sampling.py`)
# ==============================================================================

def sample_by_gp_uncertainty(
    df_str: pd.DataFrame,
    sample_frac: float = 0.05,
    max_samples: int = 100,
    min_samples: int = 1,
    max_gp_train: int = 2000,
    pca_components: int = 20,
    random_state: int = 42,
) -> np.ndarray:
    """Sample ~5% highest-uncertainty rows via GP predictive std matching `gp_sampling.py`.

    Preserves the exact preprocessing, RBF + WhiteKernel configuration, and GP fitting
    logic of `gp_sampling.py`, while preventing `PCA` sparse-input crashes on older
    `scikit-learn` versions.
    """
    n_rows = len(df_str)
    if n_rows == 0:
        raise ValueError("Cannot sample from an empty DataFrame.")

    k = max(min_samples, int(math.ceil(sample_frac * n_rows)))
    k = min(max_samples, n_rows, k)
    if k >= n_rows:
        return np.arange(n_rows, dtype=int)

    rng = check_random_state(random_state)
    df_typed = coerce_dataframe_like_read_csv(df_str)

    num_cols = [
        c
        for c in df_typed.columns
        if pd.api.types.is_numeric_dtype(df_typed[c]) and not pd.api.types.is_bool_dtype(df_typed[c])
    ]
    cat_cols = [c for c in df_typed.columns if c not in num_cols]

    df_num = df_typed[num_cols].copy() if num_cols else pd.DataFrame(index=df_typed.index)
    df_cat = df_typed[cat_cols].copy() if cat_cols else pd.DataFrame(index=df_typed.index)

    for c in num_cols:
        if df_num[c].isna().any():
            med = df_num[c].median()
            df_num[c] = df_num[c].fillna(0.0 if pd.isna(med) else med)

    for c in cat_cols:
        s_obj = df_cat[c]
        df_cat[c] = s_obj.where(s_obj.notna(), "NA").astype(str)

    work = pd.concat([df_num, df_cat], axis=1)

    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(with_mean=True, with_std=True), num_cols))
    if cat_cols:
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore")
        transformers.append(("cat", ohe, cat_cols))

    ct = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    x_enc = ct.fit_transform(work)

    n_comp = min(pca_components, max(1, min(n_rows - 1, x_enc.shape[1])))
    if x_enc.shape[1] > n_comp and n_comp >= 1:
        if hasattr(x_enc, "toarray") and x_enc.shape[1] > 5000:
            x_low = TruncatedSVD(n_components=n_comp, random_state=random_state).fit_transform(x_enc)
        else:
            dense = x_enc.toarray() if hasattr(x_enc, "toarray") else np.asarray(x_enc, dtype=np.float64)
            x_low = PCA(n_components=n_comp, random_state=random_state).fit_transform(dense)
    else:
        x_low = x_enc.toarray() if hasattr(x_enc, "toarray") else np.asarray(x_enc, dtype=np.float64)

    if x_low.ndim == 1:
        x_low = x_low.reshape(-1, 1)

    n_train = min(max_gp_train, n_rows)
    train_idx = rng.choice(n_rows, size=n_train, replace=False)
    x_train = x_low[train_idx]
    y_train = np.zeros(n_train, dtype=float)

    kernel = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-3)
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        normalize_y=False,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gpr.fit(x_train, y_train)

    std_all = np.zeros(n_rows, dtype=np.float64)
    chunk = 10000
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        _, std_chunk = gpr.predict(x_low[start:end], return_std=True)
        std_all[start:end] = std_chunk

    top_idx = np.argpartition(-std_all, kth=k - 1)[:k]
    top_idx = top_idx[np.argsort(std_all[top_idx])[::-1]]
    return top_idx.astype(int)


def partition_sample_indices(
    sampled_indices: Sequence[int],
    partition_size: int = 10,
    max_trees: Optional[int] = None,
) -> List[List[int]]:
    """Split sampled row indices into disjoint partitions (`batch_size=10` in `decision_forest.py`)."""
    idx_list = [int(i) for i in sampled_indices]
    if not idx_list:
        return []
    psize = max(1, int(partition_size))
    partitions = [idx_list[i : i + psize] for i in range(0, len(idx_list), psize)]
    if max_trees is not None and max_trees > 0:
        partitions = partitions[:max_trees]
    return partitions


# ==============================================================================
# Stage 3: NodeSpec, Rule Compiler & Bipartite EdgeGNN (`decision_forest.py`)
# ==============================================================================

@dataclass
class NodeSpec:
    node_id: str
    kind: str  # "rule" | "gnn" | "leaf"
    name: str = ""
    description: str = ""
    code: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    true_child: Optional[str] = None
    false_child: Optional[str] = None
    leaf_value: Optional[bool] = None


def compile_rule_function(code: Optional[str], node_id: str = "") -> Optional[Callable[[Any, str], bool]]:
    """Compile LLM-generated `def rule_fn(row, col) -> bool` with exception safety."""
    if not code or not isinstance(code, str):
        return None
    cleaned = code.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()

    try:
        ast.parse(cleaned)
    except SyntaxError:
        return None

    global_ns: Dict[str, Any] = {"__builtins__": __builtins__}
    local_ns: Dict[str, Any] = {}
    try:
        exec(cleaned, global_ns, local_ns)
    except Exception:
        return None

    fn = local_ns.get("rule_fn")
    if not callable(fn):
        for val in local_ns.values():
            if callable(val):
                fn = val
                break
    if not callable(fn):
        return None

    global_ns.update(local_ns)

    def _safe_rule(row: Any, col: str) -> bool:
        try:
            return bool(fn(row, col))
        except Exception:
            return False

    return _safe_rule


def validate_and_repair_tree_specs(raw_nodes: List[Dict[str, Any]]) -> List[NodeSpec]:
    """Validate LLM-induced node specs against missing leaves, dangling IDs, and infinite cycles.

    Preserves the LLM's exact routing choices (including when `true_child == false_child`),
    intervening ONLY when a missing pointer or cycle would otherwise crash or hang traversal.
    """
    if not raw_nodes or not isinstance(raw_nodes, list):
        raise ValueError("LLM returned empty or invalid 'nodes' list.")

    specs: List[NodeSpec] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(raw_nodes):
        if not isinstance(item, dict):
            continue
        nid = str(item.get("node_id") or item.get("id") or f"node_{idx}").strip()
        if not nid or nid in seen_ids:
            nid = f"{nid or 'node'}_{idx}"
        seen_ids.add(nid)

        kind = str(item.get("kind") or item.get("type") or "rule").strip().lower()
        if kind not in ("rule", "gnn", "leaf"):
            kind = "leaf" if "leaf_value" in item else "rule"

        leaf_val = item.get("leaf_value")
        if kind == "leaf" and leaf_val is None:
            leaf_val = "err" in nid.lower() or "true" in nid.lower()

        specs.append(
            NodeSpec(
                node_id=nid,
                kind=kind,
                name=str(item.get("name") or nid),
                description=str(item.get("description") or ""),
                code=item.get("code"),
                params=item.get("params") if isinstance(item.get("params"), dict) else None,
                true_child=str(item["true_child"]).strip() if item.get("true_child") else None,
                false_child=str(item["false_child"]).strip() if item.get("false_child") else None,
                leaf_value=bool(leaf_val) if leaf_val is not None else None,
            )
        )

    error_leaf_id: Optional[str] = None
    ok_leaf_id: Optional[str] = None
    for s in specs:
        if s.kind == "leaf":
            if s.leaf_value is True and error_leaf_id is None:
                error_leaf_id = s.node_id
            elif s.leaf_value is False and ok_leaf_id is None:
                ok_leaf_id = s.node_id

    if error_leaf_id is None:
        error_leaf_id = "leaf_error" if "leaf_error" not in seen_ids else "leaf_error_auto"
        specs.append(NodeSpec(node_id=error_leaf_id, kind="leaf", name="leaf_error", leaf_value=True))
        seen_ids.add(error_leaf_id)

    if ok_leaf_id is None:
        ok_leaf_id = "leaf_ok" if "leaf_ok" not in seen_ids else "leaf_ok_auto"
        specs.append(NodeSpec(node_id=ok_leaf_id, kind="leaf", name="leaf_ok", leaf_value=False))
        seen_ids.add(ok_leaf_id)

    if specs[0].kind == "leaf":
        for idx, s in enumerate(specs):
            if s.kind != "leaf":
                specs[0], specs[idx] = specs[idx], specs[0]
                break

    id_to_spec = {s.node_id: s for s in specs}

    # Only repair missing/non-existent target IDs or direct self-loops
    non_leaf_indices = [i for i, s in enumerate(specs) if s.kind != "leaf"]
    for pos, idx in enumerate(non_leaf_indices):
        s = specs[idx]
        next_default = (
            specs[non_leaf_indices[pos + 1]].node_id
            if pos + 1 < len(non_leaf_indices)
            else ok_leaf_id
        )
        if s.true_child not in id_to_spec or s.true_child == s.node_id:
            s.true_child = error_leaf_id
        if s.false_child not in id_to_spec or s.false_child == s.node_id:
            s.false_child = next_default

    # Break directed cycles so traversal never hangs infinitely
    color: Dict[str, int] = {s.node_id: 0 for s in specs}

    def _break_cycles(nid: str) -> None:
        color[nid] = 1
        node = id_to_spec[nid]
        if node.kind != "leaf":
            for attr, fallback in (("true_child", error_leaf_id), ("false_child", ok_leaf_id)):
                cid = getattr(node, attr)
                if cid is not None and cid in id_to_spec:
                    if color[cid] == 1:
                        setattr(node, attr, fallback)
                    elif color[cid] == 0:
                        _break_cycles(cid)
        color[nid] = 2

    for s in specs:
        if color[s.node_id] == 0:
            _break_cycles(s.node_id)

    return specs


def hash_embed_value(value: str, dim: int = 64) -> np.ndarray:
    """Thread-safe equivalent of `hash_embed` in `decision_forest.py` (108-bucket Gaussian embedding).

    Original code:
        h = abs(hash(str(val))) % 108
        np.random.seed(h % 231)
        return np.random.randn(dim)

    Uses a local `np.random.RandomState` seeded by a deterministic hash so parallel
    threads never corrupt global NumPy RNG state.
    """
    h = _stable_hash_int(str(value)) % 108
    rng = np.random.RandomState(h % 231)
    return rng.randn(dim).astype(np.float32)


def encode_table_edge_features(df: pd.DataFrame, feat_dim: int = 64) -> np.ndarray:
    """Encode all cell strings in `df` into shape `(N * M, feat_dim)` float32 array."""
    flat_vals = df.to_numpy().ravel().astype(str)
    uniq_vals, inverse = np.unique(flat_vals, return_inverse=True)
    uniq_feats = np.vstack([hash_embed_value(v, dim=feat_dim) for v in uniq_vals])
    return uniq_feats[inverse]


if TORCH_AVAILABLE:

    class PureTorchEdgeSAGEConv(nn.Module):
        """Exact pure-PyTorch equivalent of `EdgeSAGEConv` in `decision_forest.py` (no `torch_scatter`)."""

        def __init__(self, in_dim: int, edge_dim: int, out_dim: int):
            super().__init__()
            self.msg_mlp = nn.Linear(in_dim + edge_dim, out_dim)
            self.update_mlp = nn.Linear(in_dim + out_dim, out_dim)

        def forward(
            self,
            x: torch.Tensor,
            edge_src: torch.Tensor,
            edge_dst: torch.Tensor,
            edge_attr: torch.Tensor,
            deg_inv: torch.Tensor,
        ) -> torch.Tensor:
            num_nodes = x.size(0)
            m = F.relu(self.msg_mlp(torch.cat([x[edge_src], edge_attr], dim=-1)))
            aggr = torch.zeros((num_nodes, m.size(-1)), dtype=m.dtype, device=m.device)
            aggr.index_add_(0, edge_dst, m)
            aggr = aggr * deg_inv
            return F.relu(self.update_mlp(torch.cat([x, aggr], dim=-1)))


    class PureTorchEdgeGNN(nn.Module):
        """Exact pure-PyTorch equivalent of `EdgeGNN` in `decision_forest.py` (`hidden_dim=32`)."""

        def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 32):
            super().__init__()
            self.conv1 = PureTorchEdgeSAGEConv(node_dim, edge_dim, hidden_dim)
            self.conv2 = PureTorchEdgeSAGEConv(hidden_dim, edge_dim, hidden_dim)
            self.fc = nn.Linear(hidden_dim * 2, 1)

        def encode_nodes(
            self,
            x: torch.Tensor,
            edge_src: torch.Tensor,
            edge_dst: torch.Tensor,
            edge_attr: torch.Tensor,
            deg_inv: torch.Tensor,
        ) -> torch.Tensor:
            h = self.conv1(x, edge_src, edge_dst, edge_attr, deg_inv)
            h = self.conv2(h, edge_src, edge_dst, edge_attr, deg_inv)
            return h

        def score_cells(
            self,
            h: torch.Tensor,
            cell_rows: torch.Tensor,
            cell_cols_offset: torch.Tensor,
        ) -> torch.Tensor:
            h_edge = torch.cat([h[cell_rows], h[cell_cols_offset]], dim=-1)
            return self.fc(h_edge).squeeze(-1)


@dataclass
class FittedGNNNode:
    """Pickle-safe trained GNN/MLP node model storing CPU weights."""

    node_id: str
    mode: str  # "torch_gnn" | "sklearn_mlp" | "constant"
    node_dim: int
    edge_dim: int
    hidden_dim: int
    n_cols: int
    state_dict_cpu: Optional[Dict[str, np.ndarray]] = None
    sklearn_clf: Optional[Any] = None
    constant_prob: float = 0.0

    def predict_table_probs(
        self,
        df: pd.DataFrame,
        cell_edge_feats: Optional[np.ndarray] = None,
        device: str = "cpu",
    ) -> np.ndarray:
        """Compute full `(N, M)` probability matrix in one forward pass (identical to `GNNWrapper.predict_cell`)."""
        n_rows, n_cols = df.shape
        if self.mode == "constant":
            return np.full((n_rows, n_cols), self.constant_prob, dtype=np.float32)

        if cell_edge_feats is None:
            cell_edge_feats = encode_table_edge_features(df, feat_dim=self.edge_dim)

        if self.mode == "sklearn_mlp" and self.sklearn_clf is not None:
            probs = self.sklearn_clf.predict_proba(cell_edge_feats)[:, 1]
            return probs.reshape(n_rows, n_cols).astype(np.float32)

        if self.mode == "torch_gnn" and TORCH_AVAILABLE and self.state_dict_cpu is not None:
            dev = torch.device(resolve_torch_device(device))
            num_nodes = n_rows + n_cols
            x_np = np.zeros((num_nodes, self.node_dim), dtype=np.float32)
            row_idx = np.repeat(np.arange(n_rows, dtype=np.int64), n_cols)
            col_idx = np.tile(np.arange(n_cols, dtype=np.int64), n_rows) + n_rows

            edge_src_np = np.concatenate([row_idx, col_idx])
            edge_dst_np = np.concatenate([col_idx, row_idx])
            edge_attr_np = np.vstack([cell_edge_feats, cell_edge_feats])
            deg = np.bincount(edge_dst_np, minlength=num_nodes).astype(np.float32).clip(min=1.0)

            model = PureTorchEdgeGNN(self.node_dim, self.edge_dim, self.hidden_dim).to(dev)
            torch_state = {k: torch.from_numpy(v).to(dev) for k, v in self.state_dict_cpu.items()}
            model.load_state_dict(torch_state)
            model.eval()

            with torch.no_grad():
                x_t = torch.from_numpy(x_np).to(dev)
                es_t = torch.from_numpy(edge_src_np).to(dev)
                ed_t = torch.from_numpy(edge_dst_np).to(dev)
                ea_t = torch.from_numpy(edge_attr_np).to(dev)
                deg_inv_t = torch.from_numpy(1.0 / deg[:, None]).to(dev)

                h = model.encode_nodes(x_t, es_t, ed_t, ea_t, deg_inv_t)
                total_cells = n_rows * n_cols
                probs_flat = np.zeros(total_cells, dtype=np.float32)
                bsize = 65536
                for start in range(0, total_cells, bsize):
                    end = min(total_cells, start + bsize)
                    r_b = torch.from_numpy(row_idx[start:end]).to(dev)
                    c_b = torch.from_numpy(col_idx[start:end]).to(dev)
                    logits = model.score_cells(h, r_b, c_b)
                    probs_flat[start:end] = torch.sigmoid(logits).cpu().numpy()

            return probs_flat.reshape(n_rows, n_cols)

        return np.zeros((n_rows, n_cols), dtype=np.float32)


def train_gnn_node_model(
    df: pd.DataFrame,
    cell_edge_feats: np.ndarray,
    supervision: Dict[Tuple[int, int], int],
    node_id: str,
    feat_dim: int = 64,
    hidden_dim: int = 32,
    epochs: int = 10,
    lr: float = 1e-2,
    device: str = "cpu",
    pred_model: str = "gnn",
    random_state: int = 42,
) -> FittedGNNNode:
    """Train `EdgeGNN` for a single GNN node matching `train_gnn_for_node` in `decision_forest.py`."""
    n_rows, n_cols = df.shape
    node_dim = feat_dim

    if pred_model == "rule_only" or not supervision:
        return FittedGNNNode(
            node_id=node_id,
            mode="constant",
            node_dim=node_dim,
            edge_dim=feat_dim,
            hidden_dim=hidden_dim,
            n_cols=n_cols,
            constant_prob=0.0,
        )

    sup_cells = list(supervision.keys())
    sup_labels = np.array([int(supervision[c]) for c in sup_cells], dtype=np.float32)
    flat_indices = np.array([r * n_cols + c for r, c in sup_cells], dtype=np.int64)

    if pred_model == "mlp" or not TORCH_AVAILABLE:
        uniq_y = np.unique(sup_labels)
        if len(uniq_y) == 1:
            return FittedGNNNode(
                node_id=node_id,
                mode="constant",
                node_dim=node_dim,
                edge_dim=feat_dim,
                hidden_dim=hidden_dim,
                n_cols=n_cols,
                constant_prob=float(uniq_y[0]),
            )
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=max(50, epochs * 10),
            random_state=random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(cell_edge_feats[flat_indices], sup_labels.astype(int))
        return FittedGNNNode(
            node_id=node_id,
            mode="sklearn_mlp",
            node_dim=node_dim,
            edge_dim=feat_dim,
            hidden_dim=hidden_dim,
            n_cols=n_cols,
            sklearn_clf=clf,
        )

    torch.manual_seed(random_state)
    dev = torch.device(resolve_torch_device(device))

    # Guard against GPU OOM only on massive tables (>30k rows); exact full graph otherwise
    max_graph_rows = 30000
    if n_rows > max_graph_rows:
        sup_row_set = sorted({r for r, _ in sup_cells})
        rng = np.random.default_rng(random_state)
        other_rows = [r for r in range(n_rows) if r not in set(sup_row_set)]
        extra = rng.choice(other_rows, size=min(len(other_rows), max_graph_rows - len(sup_row_set)), replace=False)
        kept_rows = np.array(sorted(sup_row_set + extra.tolist()), dtype=np.int64)
        row_remap = {int(old_r): new_i for new_i, old_r in enumerate(kept_rows)}
        sub_n_rows = len(kept_rows)
        sub_feats = cell_edge_feats.reshape(n_rows, n_cols, feat_dim)[kept_rows].reshape(-1, feat_dim)
        sup_r = np.array([row_remap[r] for r, _ in sup_cells], dtype=np.int64)
        sup_c = np.array([c for _, c in sup_cells], dtype=np.int64)
    else:
        sub_n_rows = n_rows
        sub_feats = cell_edge_feats
        sup_r = np.array([r for r, _ in sup_cells], dtype=np.int64)
        sup_c = np.array([c for _, c in sup_cells], dtype=np.int64)

    num_nodes = sub_n_rows + n_cols
    x_np = np.zeros((num_nodes, node_dim), dtype=np.float32)
    row_idx = np.repeat(np.arange(sub_n_rows, dtype=np.int64), n_cols)
    col_idx = np.tile(np.arange(n_cols, dtype=np.int64), sub_n_rows) + sub_n_rows

    edge_src_np = np.concatenate([row_idx, col_idx])
    edge_dst_np = np.concatenate([col_idx, row_idx])
    edge_attr_np = np.vstack([sub_feats, sub_feats])
    deg = np.bincount(edge_dst_np, minlength=num_nodes).astype(np.float32).clip(min=1.0)

    x_t = torch.from_numpy(x_np).to(dev)
    es_t = torch.from_numpy(edge_src_np).to(dev)
    ed_t = torch.from_numpy(edge_dst_np).to(dev)
    ea_t = torch.from_numpy(edge_attr_np).to(dev)
    deg_inv_t = torch.from_numpy(1.0 / deg[:, None]).to(dev)

    sup_r_t = torch.from_numpy(sup_r).to(dev)
    sup_c_t = torch.from_numpy(sup_c + sub_n_rows).to(dev)
    y_t = torch.from_numpy(sup_labels).to(dev)

    model = PureTorchEdgeGNN(node_dim=node_dim, edge_dim=feat_dim, hidden_dim=hidden_dim).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(max(1, int(epochs))):
        optimizer.zero_grad()
        h = model.encode_nodes(x_t, es_t, ed_t, ea_t, deg_inv_t)
        logits = model.score_cells(h, sup_r_t, sup_c_t)
        loss = F.binary_cross_entropy_with_logits(logits, y_t)
        loss.backward()
        optimizer.step()

    state_cpu = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    return FittedGNNNode(
        node_id=node_id,
        mode="torch_gnn",
        node_dim=node_dim,
        edge_dim=feat_dim,
        hidden_dim=hidden_dim,
        n_cols=n_cols,
        state_dict_cpu=state_cpu,
    )


# ==============================================================================
# Stage 3B: Original LLM Prompting, JSON Parsing & Path Supervision (`decision_forest.py`)
# ==============================================================================

def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly extract a JSON object from LLM output (stripping `<think>` blocks and code fences)."""
    if not raw_text:
        raise ValueError("Empty LLM response.")

    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()

    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        candidate = fence_match.group(1)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in LLM output: {cleaned[:200]!r}")

    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
        return json.loads(repaired)


def build_tree_induction_prompt(
    catalog: Dict[str, Any],
    sample_df: pd.DataFrame,
    partition_id: int = 0,
    min_depth: int = 4,
    max_depth: int = 8,
) -> str:
    """Construct the TreeED prompt matching `call_llm_generate` in `decision_forest.py`."""
    cat_desc = to_json_safe({c: (asdict(v) if hasattr(v, "__dataclass_fields__") else v) for c, v in catalog.items()})
    preview = sample_df.to_dict(orient="records")

    example_output = """
### Example Output Format
```json
{
  "nodes": [
    {
      "node_id": "root",
      "kind": "rule",
      "name": "check_gpa_range",
      "code": "def rule_fn(row, col):\\n    if col != 'GPA': return False\\n    try:\\n        gpa = float(row.get(col, -1))\\n    except:\\n        return True\\n    return gpa < 0.0 or gpa > 4.0",
      "true_child": "leaf_error",
      "false_child": "gnn_student_check"
    },
    {
      "node_id": "gnn_student_check",
      "kind": "gnn",
      "name": "gnn_student_check",
      "true_child": "check_major_validity",
      "false_child": "check_graduation_year"
    },
    {
      "node_id": "check_major_validity",
      "kind": "rule",
      "name": "check_major_validity",
      "code": "def rule_fn(row, col):\\n    if col != 'Major': return False\\n    valid = {'Computer Science','Mathematics','Biology','History'}\\n    return str(row.get(col,'')).strip() not in valid",
      "true_child": "leaf_error",
      "false_child": "leaf_ok"
    },
    {
      "node_id": "check_graduation_year",
      "kind": "rule",
      "name": "check_graduation_year",
      "code": "def rule_fn(row, col):\\n    if col != 'GraduationYear': return False\\n    try:\\n        year = int(row.get(col,0))\\n    except:\\n        return True\\n    return year < 2000 or year > 2030",
      "true_child": "leaf_error",
      "false_child": "leaf_ok"
    },
    {
      "node_id": "leaf_error",
      "kind": "leaf",
      "leaf_value": true
    },
    {
      "node_id": "leaf_ok",
      "kind": "leaf",
      "leaf_value": false
    }
  ],
  "sample_labels": [
    {
      "row_id": 0,
      "column": "GPA",
      "is_error": true,
      "path": ["root","leaf_error"]
    },
    {
      "row_id": 1,
      "column": "Major",
      "is_error": false,
      "path": ["root","gnn_student_check","check_major_validity","leaf_ok"]
    },
    {
      "row_id": 2,
      "column": "GraduationYear",
      "is_error": true,
      "path": ["root","gnn_student_check","check_graduation_year","leaf_error"]
    }
  ]
}
```"""

    label_requirements = """
### Labeling Requirements:
- For every sampled row and every column, you must output one entry in `sample_labels`.
- Each entry must include the **row_id, column name, is_error (bool), and the full path of node_ids from root to leaf**.
- Example: ABV="0.06%" is erroneous (mis-scaled), ounces=-12 is erroneous, brewery_id not in known domain is erroneous, ounces format is strictly 12.0 oz, not 12.0 ounces or 12.0 OZ.
- Sentences must have exactly one space between words and after periods; multiple or missing spaces are errors.
- Based on the category information provided in the data catalog, identify any invalid or unexpected categories for each field and generate corresponding validation rules.
- Typos or misspellings in any textual field must also be flagged as errors.
"""

    prompt = f"""
You are to design a **shallow decision tree** for detecting erroneous CELLS in a table.
Each node must have **clear responsibilities** and avoid combining all rules in one node.

### Design Constraints:
1. **Input**: (row, col)
2. **Node Types**:
   - "rule": must provide *executable Python code* for a function:
     ```python
     def rule_fn(row, col) -> bool:
         import ...
         # return True if the cell is erroneous, False otherwise
     ```
     Each rule node should handle **only one type of check** (e.g., numeric range, format, or cross-column consistency).
     Imports should be written inside the function, not globally.
   - "gnn": for **complex relational checks** (e.g., functional dependencies, conditional FDs, denial constraints).
     The node name must reflect the purpose (e.g., "gnn_fd_check", "gnn_cfd_check").
   - "leaf": must have a `leaf_value` of `true` or `false`.

3. The decision tree should be **shallow** ({min_depth}-{max_depth} levels).
   - Each node should be specialized, not overloaded with many unrelated checks.
   - There should be at least one gnn node whose children are not leaf nodes.

{label_requirements}

### Output Format:
Your response must be a single JSON object with two fields:
- `"nodes"`: list of NodeSpec objects.
- `"sample_labels"`: list of objects with `row_id`, `column`, `is_error`, and `path`.

#### Example Output
{example_output}

Task
Generate such a decision tree and labels for the following data (Partition {partition_id}):

Full data catalog:
{json.dumps(cat_desc, ensure_ascii=False)}

Sample rows:
{json.dumps(preview, ensure_ascii=False)}

Important:

Keep rules focused and modular.

Ensure at least one GNN node with a meaningful name and responsibility.

Return ONLY the JSON (no explanations).
"""
    return prompt


def parse_llm_sample_annotations(
    parsed_json: Dict[str, Any],
    partition_indices: Sequence[int],
    columns: Sequence[str],
) -> Tuple[Dict[Tuple[int, int], int], List[Dict[str, Any]]]:
    """Normalize `sample_labels` row IDs to global table indices (`normalize_labels_row_ids` in `decision_forest.py`).

    Also accepts compact `error_cells` if provided by custom mock/test callbacks.
    """
    col_to_idx = {str(c): j for j, c in enumerate(columns)}
    n_local = len(partition_indices)
    global_set = set(int(r) for r in partition_indices)

    cell_labels: Dict[Tuple[int, int], int] = {
        (int(g_row), j): 0 for g_row in partition_indices for j in range(len(columns))
    }
    explicit_paths: List[Dict[str, Any]] = []

    raw_sample_labels = parsed_json.get("sample_labels") or parsed_json.get("labels")
    if isinstance(raw_sample_labels, list) and raw_sample_labels:
        parsed_rids: List[int] = []
        for item in raw_sample_labels:
            if isinstance(item, dict) and "row_id" in item:
                try:
                    parsed_rids.append(int(str(item["row_id"]).strip()))
                except Exception:
                    pass

        is_all_local_0 = bool(parsed_rids) and all(0 <= r < n_local for r in parsed_rids)
        is_all_local_1 = (
            bool(parsed_rids)
            and not is_all_local_0
            and all(1 <= r <= n_local for r in parsed_rids)
            and not all(r in global_set for r in parsed_rids)
        )

        for item in raw_sample_labels:
            if not isinstance(item, dict):
                continue
            cname = str(item.get("column") or item.get("column_name") or "")
            if cname not in col_to_idx:
                continue
            try:
                r_int = int(str(item.get("row_id")).strip())
            except Exception:
                continue

            if is_all_local_0:
                g_row = int(partition_indices[r_int])
            elif is_all_local_1:
                g_row = int(partition_indices[r_int - 1])
            elif r_int in global_set:
                g_row = r_int
            elif 0 <= r_int < n_local:
                g_row = int(partition_indices[r_int])
            else:
                continue

            is_err = int(bool(item.get("is_error", False)))
            c_idx = col_to_idx[cname]
            cell_labels[(g_row, c_idx)] = is_err
            if isinstance(item.get("path"), list):
                explicit_paths.append(
                    {
                        "row_id": g_row,
                        "column": cname,
                        "col_idx": c_idx,
                        "is_error": is_err,
                        "path": [str(p) for p in item["path"]],
                    }
                )

    err_cells_obj = parsed_json.get("error_cells")
    if isinstance(err_cells_obj, dict):
        for raw_rid, err_cols in err_cells_obj.items():
            try:
                r_int = int(str(raw_rid).strip())
            except Exception:
                continue
            if 0 <= r_int < n_local:
                g_row = int(partition_indices[r_int])
            elif 1 <= r_int <= n_local and r_int not in global_set:
                g_row = int(partition_indices[r_int - 1])
            elif r_int in global_set:
                g_row = r_int
            else:
                continue
            if not isinstance(err_cols, (list, tuple)):
                continue
            for cname in err_cols:
                c_str = str(cname)
                if c_str in col_to_idx:
                    cell_labels[(g_row, col_to_idx[c_str])] = 1

    return cell_labels, explicit_paths


def derive_gnn_supervision_labels(
    specs: List[NodeSpec],
    compiled_rules: Dict[str, Optional[Callable[[Any, str], bool]]],
    df: pd.DataFrame,
    cell_labels: Dict[Tuple[int, int], int],
    explicit_paths: List[Dict[str, Any]],
) -> Dict[str, Dict[Tuple[int, int], int]]:
    """Extract GNN supervision directly from `sample_labels` next-hop paths (`decision_forest.py` lines 553-615).

    Falls back to rule-path tracing ONLY when `explicit_paths` is empty (e.g. if an LLM
    or mock callback omitted `path` arrays).
    """
    node_map = {s.node_id: s for s in specs}
    gnn_ids = [s.node_id for s in specs if s.kind == "gnn"]
    supervision: Dict[str, Dict[Tuple[int, int], int]] = {gid: {} for gid in gnn_ids}

    if not gnn_ids:
        return supervision

    # Primary (exact original repo logic): map `next_node == true_child -> 1`, `next_node == false_child -> 0`
    if explicit_paths:
        for entry in explicit_paths:
            path = entry["path"]
            r_idx, c_idx = entry["row_id"], entry["col_idx"]
            for idx, nid in enumerate(path[:-1]):
                if nid in supervision:
                    nxt = path[idx + 1]
                    spec = node_map[nid]
                    if nxt == spec.true_child:
                        supervision[nid][(r_idx, c_idx)] = 1
                    elif nxt == spec.false_child:
                        supervision[nid][(r_idx, c_idx)] = 0
        return supervision

    # Fallback only when `sample_labels` paths were not emitted
    root_id = specs[0].node_id
    columns = list(df.columns)
    sampled_rows = sorted({r for r, _ in cell_labels.keys()})
    row_dicts = {r: df.iloc[r].to_dict() for r in sampled_rows}

    def _can_reach_leaf_values(nid: Optional[str], row_dict: Dict[str, str], col_name: str, depth: int = 0) -> Set[int]:
        if nid is None or nid not in node_map or depth > 20:
            return {0}
        node = node_map[nid]
        if node.kind == "leaf":
            return {1 if node.leaf_value else 0}
        if node.kind == "rule":
            fn = compiled_rules.get(nid)
            branch = fn(row_dict, col_name) if fn is not None else False
            nxt = node.true_child if branch else node.false_child
            return _can_reach_leaf_values(nxt, row_dict, col_name, depth + 1)
        return _can_reach_leaf_values(node.true_child, row_dict, col_name, depth + 1) | _can_reach_leaf_values(
            node.false_child, row_dict, col_name, depth + 1
        )

    def _trace_and_assign(
        nid: Optional[str],
        r_idx: int,
        c_idx: int,
        row_dict: Dict[str, str],
        col_name: str,
        y_target: int,
        depth: int = 0,
    ) -> None:
        if nid is None or nid not in node_map or depth > 20:
            return
        node = node_map[nid]
        if node.kind == "leaf":
            return
        if node.kind == "rule":
            fn = compiled_rules.get(nid)
            branch = fn(row_dict, col_name) if fn is not None else False
            nxt = node.true_child if branch else node.false_child
            _trace_and_assign(nxt, r_idx, c_idx, row_dict, col_name, y_target, depth + 1)
            return

        t_outcomes = _can_reach_leaf_values(node.true_child, row_dict, col_name, depth + 1)
        f_outcomes = _can_reach_leaf_values(node.false_child, row_dict, col_name, depth + 1)
        in_t = y_target in t_outcomes
        in_f = y_target in f_outcomes
        if in_t and not in_f:
            supervision[nid].setdefault((r_idx, c_idx), 1)
            _trace_and_assign(node.true_child, r_idx, c_idx, row_dict, col_name, y_target, depth + 1)
        elif in_f and not in_t:
            supervision[nid].setdefault((r_idx, c_idx), 0)
            _trace_and_assign(node.false_child, r_idx, c_idx, row_dict, col_name, y_target, depth + 1)
        elif in_t and in_f:
            chosen = int(y_target == 1)
            supervision[nid].setdefault((r_idx, c_idx), chosen)
            nxt = node.true_child if chosen == 1 else node.false_child
            _trace_and_assign(nxt, r_idx, c_idx, row_dict, col_name, y_target, depth + 1)

    for (r_idx, c_idx), y_target in cell_labels.items():
        _trace_and_assign(root_id, r_idx, c_idx, row_dicts[r_idx], columns[c_idx], y_target, 0)

    return supervision


# ==============================================================================
# Stage 3C: Serializable Induced Decision Tree & Fast Whole-Table Traversal
# ==============================================================================

@dataclass
class InducedTree:
    """Pickle-safe executable hybrid decision tree (`CellDecisionTree` in `decision_forest.py`)."""

    tree_id: int
    specs: List[NodeSpec]
    gnn_models: Dict[str, FittedGNNNode]
    partition_indices: List[int] = field(default_factory=list)
    token_usage: Dict[str, int] = field(default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0})
    llm_time_sec: float = 0.0
    gnn_time_sec: float = 0.0

    def _compile_all_rules(self) -> Dict[str, Optional[Callable[[Any, str], bool]]]:
        return {
            s.node_id: compile_rule_function(s.code, s.node_id)
            for s in self.specs
            if s.kind == "rule"
        }

    def predict_table(
        self,
        df: pd.DataFrame,
        cell_edge_feats: Optional[np.ndarray] = None,
        device: str = "cpu",
        return_paths: bool = False,
    ) -> Tuple[np.ndarray, Optional[Dict[Tuple[int, int], List[str]]]]:
        """Evaluate every cell `(i, j)` in `df` along its root-to-leaf path (`traverse_rowcol`)."""
        n_rows, n_cols = df.shape
        columns = list(df.columns)
        node_map = {s.node_id: s for s in self.specs}
        root_id = self.specs[0].node_id
        compiled_rules = self._compile_all_rules()

        gnn_prob_matrices: Dict[str, np.ndarray] = {}
        for nid, gmodel in self.gnn_models.items():
            gnn_prob_matrices[nid] = gmodel.predict_table_probs(
                df, cell_edge_feats=cell_edge_feats, device=device
            )

        pred_matrix = np.zeros((n_rows, n_cols), dtype=np.int8)
        paths_dict: Optional[Dict[Tuple[int, int], List[str]]] = {} if return_paths else None

        records = df.to_dict(orient="records")
        for r_idx, row_dict in enumerate(records):
            for c_idx, col_name in enumerate(columns):
                nid: Optional[str] = root_id
                steps = 0
                path: List[str] = []
                pred_val = 0

                while nid is not None and nid in node_map and steps <= 24:
                    steps += 1
                    node = node_map[nid]
                    if return_paths:
                        path.append(nid)
                    if node.kind == "leaf":
                        pred_val = 1 if node.leaf_value else 0
                        break
                    if node.kind == "rule":
                        fn = compiled_rules.get(nid)
                        go_true = fn(row_dict, col_name) if fn is not None else False
                    else:
                        gmat = gnn_prob_matrices.get(nid)
                        go_true = bool(gmat[r_idx, c_idx] > 0.5) if gmat is not None else False
                    nid = node.true_child if go_true else node.false_child

                pred_matrix[r_idx, c_idx] = pred_val
                if paths_dict is not None:
                    paths_dict[(r_idx, c_idx)] = path

        return pred_matrix, paths_dict

    def explain_single_cell(
        self,
        df: pd.DataFrame,
        row_idx: int,
        col_name: str,
        cell_edge_feats: Optional[np.ndarray] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Trace and return the step-by-step decision path for a single cell."""
        columns = list(df.columns)
        col_idx = columns.index(col_name)
        node_map = {s.node_id: s for s in self.specs}
        compiled_rules = self._compile_all_rules()
        row_dict = df.iloc[row_idx].to_dict()

        gnn_probs: Dict[str, float] = {}
        for nid, gmodel in self.gnn_models.items():
            mat = gmodel.predict_table_probs(df, cell_edge_feats=cell_edge_feats, device=device)
            gnn_probs[nid] = float(mat[row_idx, col_idx])

        trace: List[Dict[str, Any]] = []
        nid: Optional[str] = self.specs[0].node_id
        pred_val = 0
        steps = 0

        while nid is not None and nid in node_map and steps <= 24:
            steps += 1
            node = node_map[nid]
            if node.kind == "leaf":
                pred_val = 1 if node.leaf_value else 0
                trace.append({"node_id": nid, "kind": "leaf", "prediction": bool(pred_val)})
                break
            if node.kind == "rule":
                fn = compiled_rules.get(nid)
                go_true = fn(row_dict, col_name) if fn is not None else False
                trace.append(
                    {
                        "node_id": nid,
                        "kind": "rule",
                        "name": node.name,
                        "description": node.description,
                        "outcome": bool(go_true),
                    }
                )
            else:
                prob = gnn_probs.get(nid, 0.0)
                go_true = prob > 0.5
                trace.append(
                    {
                        "node_id": nid,
                        "kind": "gnn",
                        "name": node.name,
                        "description": node.description,
                        "gnn_prob": round(prob, 4),
                        "outcome": bool(go_true),
                    }
                )
            nid = node.true_child if go_true else node.false_child

        return {"tree_id": self.tree_id, "prediction": pred_val, "trace": trace}


# ==============================================================================
# LLM Client Invocation & Single-Partition Tree Builder
# ==============================================================================

def resolve_api_credentials(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve OpenAI-compatible API key and base_url from args, environment, or user shell rc."""
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    resolved_url = base_url or os.environ.get("OPENAI_BASE_URL")

    if not resolved_key or not resolved_url:
        for rc_name in ("~/.bashrc", "~/.zshrc", "~/.bash_profile", "~/.profile"):
            rc_path = os.path.expanduser(rc_name)
            if not os.path.isfile(rc_path):
                continue
            try:
                with open(rc_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        stripped = line.strip()
                        if stripped.startswith("#"):
                            continue
                        if not resolved_key:
                            m_key = re.match(
                                r"^(?:export\s+)?OPENAI_API_KEY\s*=\s*['\"]?([^'\"#\s]+)['\"]?",
                                stripped,
                            )
                            if m_key:
                                resolved_key = m_key.group(1)
                        if not resolved_url:
                            m_url = re.match(
                                r"^(?:export\s+)?OPENAI_BASE_URL\s*=\s*['\"]?([^'\"#\s]+)['\"]?",
                                stripped,
                            )
                            if m_url:
                                resolved_url = m_url.group(1)
            except OSError:
                continue

    return (
        resolved_key or "EMPTY",
        resolved_url or "https://api.openai.com/v1",
    )


def query_llm_chat(
    prompt: str,
    model_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 1.0,
    timeout: float = 600.0,
    max_retries: int = 2,
    llm_callable: Optional[Callable[[str], Union[str, Tuple[str, Dict[str, int]]]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, int], float]:
    """Invoke OpenAI-compatible chat endpoint matching `call_llm_generate` in `decision_forest.py`."""
    t0 = time.perf_counter()

    if llm_callable is not None:
        raw_out = llm_callable(prompt)
        if isinstance(raw_out, tuple):
            text, tok = raw_out
        else:
            text, tok = str(raw_out), {"prompt": 0, "completion": 0, "total": 0}
        parsed = extract_json_object(text)
        return parsed, tok, time.perf_counter() - t0

    from openai import OpenAI

    resolved_key, resolved_url = resolve_api_credentials(api_key=api_key, base_url=base_url)
    client = OpenAI(api_key=resolved_key, base_url=resolved_url, timeout=timeout)
    last_err: Optional[Exception] = None
    total_tok = {"prompt": 0, "completion": 0, "total": 0}

    messages = [
        {"role": "system", "content": "You are a precise data quality expert."},
        {"role": "user", "content": prompt},
    ]

    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
            )
            if getattr(resp, "usage", None) is not None:
                total_tok["prompt"] += int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                total_tok["completion"] += int(getattr(resp.usage, "completion_tokens", 0) or 0)
                total_tok["total"] += int(getattr(resp.usage, "total_tokens", 0) or 0)

            content = resp.choices[0].message.content or ""
            parsed = extract_json_object(content)
            if "nodes" not in parsed or not isinstance(parsed["nodes"], list):
                raise ValueError("JSON object missing 'nodes' list.")
            return parsed, total_tok, time.perf_counter() - t0
        except Exception as err:
            last_err = err
            if attempt < max_retries:
                time.sleep(min(2.0 * (attempt + 1), 5.0))

    raise RuntimeError(f"LLM tree induction failed after {max_retries + 1} attempts: {last_err}")


def build_single_tree(
    partition_id: int,
    partition_indices: Sequence[int],
    df: pd.DataFrame,
    catalog: Dict[str, Any],
    cell_edge_feats: np.ndarray,
    model_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 1.0,
    timeout: float = 600.0,
    max_retries: int = 2,
    llm_callable: Optional[Callable] = None,
    gnn_feat_dim: int = 64,
    gnn_hidden_dim: int = 32,
    gnn_epochs: int = 10,
    gnn_lr: float = 1e-2,
    pred_model: str = "gnn",
    device: str = "cpu",
    min_tree_depth: int = 4,
    max_tree_depth: int = 8,
    random_state: int = 42,
    logger: Optional[Logger] = None,
) -> InducedTree:
    """Induce and train a single TreeED hybrid decision tree (`build_tree_for_partition`)."""
    sample_df = df.iloc[list(partition_indices)].reset_index(drop=True)
    prompt = build_tree_induction_prompt(
        catalog=catalog,
        sample_df=sample_df,
        partition_id=partition_id,
        min_depth=min_tree_depth,
        max_depth=max_tree_depth,
    )

    parsed_js, token_info, llm_sec = query_llm_chat(
        prompt=prompt,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max_retries,
        llm_callable=llm_callable,
    )

    specs = validate_and_repair_tree_specs(parsed_js["nodes"])
    compiled_rules = {
        s.node_id: compile_rule_function(s.code, s.node_id)
        for s in specs
        if s.kind == "rule"
    }

    cell_labels, explicit_paths = parse_llm_sample_annotations(
        parsed_js, partition_indices=partition_indices, columns=list(df.columns)
    )
    gnn_sup = derive_gnn_supervision_labels(
        specs=specs,
        compiled_rules=compiled_rules,
        df=df,
        cell_labels=cell_labels,
        explicit_paths=explicit_paths,
    )

    t_gnn0 = time.perf_counter()
    gnn_models: Dict[str, FittedGNNNode] = {}
    for s in specs:
        if s.kind == "gnn":
            gnn_models[s.node_id] = train_gnn_node_model(
                df=df,
                cell_edge_feats=cell_edge_feats,
                supervision=gnn_sup.get(s.node_id, {}),
                node_id=s.node_id,
                feat_dim=gnn_feat_dim,
                hidden_dim=gnn_hidden_dim,
                epochs=gnn_epochs,
                lr=gnn_lr,
                device=device,
                pred_model=pred_model,
                random_state=random_state + partition_id,
            )
    gnn_sec = time.perf_counter() - t_gnn0

    if logger:
        logger.info(
            f"Tree {partition_id} built: {len(specs)} nodes ({len(gnn_models)} GNN), "
            f"tokens={token_info['total']}, llm={llm_sec:.2f}s, gnn={gnn_sec:.2f}s"
        )

    return InducedTree(
        tree_id=partition_id,
        specs=specs,
        gnn_models=gnn_models,
        partition_indices=[int(i) for i in partition_indices],
        token_usage=token_info,
        llm_time_sec=llm_sec,
        gnn_time_sec=gnn_sec,
    )


# ==============================================================================
# Stage 4: Dawid-Skene EM Consensus (`consensus.py` & `decision_forest.py`)
# ==============================================================================

@dataclass
class ConsensusResult:
    consensus_mask: np.ndarray  # shape (N, M), bool
    error_probs: np.ndarray  # shape (N, M), float32 posterior P(Y_{i,j} = 1)
    priors: np.ndarray  # shape (2,), [eta_0, eta_1]
    confusion_matrices: np.ndarray  # shape (R, 2, 2), theta^{(r)}_{y, y_hat}
    tree_reliabilities: Dict[int, float]  # {r: sum_y eta_y * theta^{(r)}_{y, y}}
    iterations: int


def run_em_consensus(
    tree_predictions: List[np.ndarray],
    strategy: str = "dawid_skene",
    max_iter: int = 100,
    tol: float = 0.01,
    eps: float = 1e-12,
) -> ConsensusResult:
    """Aggregate R binary `(N, M)` prediction matrices matching `DawidSkeneModel` in `consensus.py`."""
    if not tree_predictions:
        raise ValueError("tree_predictions cannot be empty.")

    preds_3d = np.stack([p.astype(np.int8) for p in tree_predictions], axis=0)  # (R, N, M)
    r_num, n_rows, n_cols = preds_3d.shape
    t_num = n_rows * n_cols

    if r_num == 1 or strategy in ("majority", "unanimous"):
        vote_frac = preds_3d.mean(axis=0).astype(np.float32)
        mask = preds_3d.all(axis=0) if strategy == "unanimous" else (vote_frac > 0.5)
        priors = np.array([1.0 - float(mask.mean()), float(mask.mean())], dtype=np.float64)
        conf = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], r_num, axis=0)
        rels = {r: float((preds_3d[r] == mask).mean()) for r in range(r_num)}
        return ConsensusResult(
            consensus_mask=mask.astype(bool),
            error_probs=vote_frac,
            priors=priors,
            confusion_matrices=conf,
            tree_reliabilities=rels,
            iterations=1,
        )

    y_obs = preds_3d.reshape(r_num, t_num).T  # (T, R)
    obs_one = y_obs.astype(np.float64)
    obs_zero = 1.0 - obs_one

    p1_init = obs_one.mean(axis=1)
    predict_label = np.column_stack([1.0 - p1_init, p1_init])  # (T, 2)
    predict_label /= predict_label.sum(axis=1, keepdims=True).clip(min=eps)

    error_rates = np.zeros((r_num, 2, 2), dtype=np.float64)
    prev_error_rates: Optional[np.ndarray] = None
    prev_predict_label: Optional[np.ndarray] = None
    iter_num = 0

    while True:
        # M-step (`_m_step` in `consensus.py`)
        denom_y = predict_label.sum(axis=0).clip(min=eps)  # (2,)
        cnt_0 = (predict_label.T @ obs_zero) / denom_y[:, None]  # (2, R)
        cnt_1 = (predict_label.T @ obs_one) / denom_y[:, None]   # (2, R)
        error_rates = np.zeros((r_num, 2, 2), dtype=np.float64)
        error_rates[:, :, 0] = cnt_0.T
        error_rates[:, :, 1] = cnt_1.T
        error_rates = np.clip(error_rates, eps, None)

        # E-step (`_e_step_and_ll` in `consensus.py`: uses current `predict_label.mean(axis=0)` as prior)
        prior = np.clip(predict_label.mean(axis=0), eps, None)
        log_prior = np.log(prior)
        log_pi_0 = np.log(error_rates[:, :, 0])
        log_pi_1 = np.log(error_rates[:, :, 1])

        log_lik = obs_zero @ log_pi_0 + obs_one @ log_pi_1
        log_post_unnorm = log_lik + log_prior[None, :]
        max_lp = np.max(log_post_unnorm, axis=1, keepdims=True)
        exp_lp = np.exp(log_post_unnorm - max_lp)
        next_predict_label = exp_lp / exp_lp.sum(axis=1, keepdims=True)

        flag = True
        if iter_num > 0 and prev_predict_label is not None and prev_error_rates is not None:
            marginal_predict = predict_label.mean(axis=0)
            prev_marginal_predict = prev_predict_label.mean(axis=0)
            marginals_diff = float(np.sum(np.abs(marginal_predict - prev_marginal_predict)))
            error_rates_diff = float(np.sum(np.abs(error_rates - prev_error_rates)))
            if marginals_diff < tol and error_rates_diff < tol:
                flag = False

        prev_error_rates = error_rates
        prev_predict_label = predict_label
        predict_label = next_predict_label
        iter_num += 1

        if not flag or iter_num > max_iter:
            break

    marginal_predict = predict_label.mean(axis=0)
    rels = {
        r: float(marginal_predict[0] * prev_error_rates[r, 0, 0] + marginal_predict[1] * prev_error_rates[r, 1, 1])
        for r in range(r_num)
    }
    err_probs = predict_label[:, 1].reshape(n_rows, n_cols).astype(np.float32)
    mask = (predict_label[:, 1] > predict_label[:, 0]).reshape(n_rows, n_cols)

    return ConsensusResult(
        consensus_mask=mask.astype(bool),
        error_probs=err_probs,
        priors=marginal_predict,
        confusion_matrices=prev_error_rates,
        tree_reliabilities=rels,
        iterations=iter_num,
    )


def apply_fitted_em_consensus(
    tree_predictions: List[np.ndarray],
    priors: np.ndarray,
    confusion_matrices: np.ndarray,
    strategy: str = "dawid_skene",
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply learned tree confusion matrices & priors (single E-step) to out-of-sample predictions."""
    preds_3d = np.stack([p.astype(np.int8) for p in tree_predictions], axis=0)
    r_num, n_rows, n_cols = preds_3d.shape

    if r_num == 1 or strategy in ("majority", "unanimous"):
        vote_frac = preds_3d.mean(axis=0).astype(np.float32)
        mask = preds_3d.all(axis=0) if strategy == "unanimous" else (vote_frac > 0.5)
        return mask.astype(bool), vote_frac

    t_num = n_rows * n_cols
    obs_one = preds_3d.reshape(r_num, t_num).T.astype(np.float64)
    obs_zero = 1.0 - obs_one

    theta = np.clip(confusion_matrices, eps, 1.0)
    eta = np.clip(priors, eps, 1.0)
    log_lik = obs_zero @ np.log(theta[:, :, 0]) + obs_one @ np.log(theta[:, :, 1])
    log_post = log_lik + np.log(eta)[None, :]
    max_lp = np.max(log_post, axis=1, keepdims=True)
    exp_lp = np.exp(log_post - max_lp)
    gamma = exp_lp / exp_lp.sum(axis=1, keepdims=True)

    err_probs = gamma[:, 1].reshape(n_rows, n_cols).astype(np.float32)
    mask = (gamma[:, 1] > gamma[:, 0]).reshape(n_rows, n_cols)
    return mask.astype(bool), err_probs


# ==============================================================================
# Evaluation Helper
# ==============================================================================

def evaluate_detection_mask(
    dirty_df: pd.DataFrame,
    pred_mask_df: pd.DataFrame,
    clean_data: Optional[Union[pd.DataFrame, str]] = None,
    ground_truth_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
) -> Dict[str, float]:
    """Compute cell-wise and tuple-wise Precision, Recall, and F1."""
    pred_mask = pred_mask_df.to_numpy().astype(bool)

    if ground_truth_mask is not None:
        if isinstance(ground_truth_mask, pd.DataFrame):
            gt = ground_truth_mask.to_numpy().astype(bool)
        else:
            gt = np.asarray(ground_truth_mask).astype(bool)
    elif clean_data is not None:
        if isinstance(clean_data, str):
            clean_raw = pd.read_csv(clean_data, dtype=str, keep_default_na=False, low_memory=False)
        else:
            clean_raw = clean_data.copy()
        if list(clean_raw.columns) != list(dirty_df.columns):
            common = [c for c in dirty_df.columns if c in clean_raw.columns]
            if len(common) == dirty_df.shape[1]:
                clean_raw = clean_raw[common]
        d_norm = normalize_dataframe_for_eval(dirty_df.reset_index(drop=True))
        c_norm = normalize_dataframe_for_eval(clean_raw.reset_index(drop=True))
        gt = d_norm.to_numpy() != c_norm.to_numpy()
    else:
        raise ValueError("Either clean_data or ground_truth_mask must be supplied for evaluation.")

    if gt.shape != pred_mask.shape:
        raise ValueError(f"Ground-truth shape {gt.shape} does not match prediction shape {pred_mask.shape}.")

    tp = int((pred_mask & gt).sum())
    fp = int((pred_mask & ~gt).sum())
    fn = int((~pred_mask & gt).sum())
    tn = int((~pred_mask & ~gt).sum())

    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0

    pred_rows = pred_mask.any(axis=1)
    true_rows = gt.any(axis=1)
    r_tp = int((pred_rows & true_rows).sum())
    r_fp = int((pred_rows & ~true_rows).sum())
    r_fn = int((~pred_rows & true_rows).sum())

    tp_p = r_tp / (r_tp + r_fp) if (r_tp + r_fp) > 0 else 0.0
    tp_r = r_tp / (r_tp + r_fn) if (r_tp + r_fn) > 0 else 0.0
    tp_f1 = (2.0 * tp_p * tp_r) / (tp_p + tp_r) if (tp_p + tp_r) > 0 else 0.0

    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "tuple_precision": tp_p,
        "tuple_recall": tp_r,
        "tuple_f1": tp_f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "detected_cells": int(pred_mask.sum()),
        "true_errors": int(gt.sum()),
    }
