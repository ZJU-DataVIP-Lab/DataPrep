# -*- coding: utf-8 -*-
"""Core implementation modules for ZeroDC Error Correction & Coupled Cleaning.

Reference:
    Official Repository: https://github.com/YangChen32768/ZeroDC
    (`correction.py` and `correction_from_detection.py`)

Preserves strict algorithmic fidelity to `YangChen32768/ZeroDC` while fixing:
  1. Hardcoded plaintext API keys and hardcoded endpoints/paths;
  2. Infinite `while True:` retry loops in `get_auto_cot`, `code_generation`,
     and `FD_generation`, plus empty `dirty_tuples_list` `IndexError` crashes;
  3. Global namespace pollution (`exec(code, globals())`) and thread-unsafe
     global `logs` / `KeyError: 'index'` on tables without an `'index'` column;
  4. Case-sensitivity mismatch (`"Correction"` in `general_examples_EC.txt` vs
     `"correction"` in parser) and ASCII `->` vs Unicode `→` arrow parsing in FDs;
  5. LangChain 1.x import deprecations (`langchain_core.prompts` & `pydantic`),
     with pure-NumPy exact dot-product fallback when `faiss` is unavailable.
"""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import dataclass
import json
import os
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans

try:
    import dataprep.tabular.detection.ZeroDC_modules as det_modules
except ModuleNotFoundError:
    try:
        import tabular.detection.ZeroDC_modules as det_modules
    except ModuleNotFoundError:
        import sys

        _det_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../detection"))
        if _det_dir not in sys.path:
            sys.path.insert(0, _det_dir)
        import ZeroDC_modules as det_modules  # type: ignore


# Re-export shared utilities
resolve_api_credentials = det_modules.resolve_api_credentials
resolve_default_model_name = det_modules.resolve_default_model_name
resolve_torch_device = det_modules.resolve_torch_device
normalize_table_df = det_modules.normalize_table_df
calc_mi_2 = det_modules.calc_mi_2
load_prompts = det_modules.load_prompts
render_prompt_template = det_modules.render_prompt_template
invoke_chat_llm = det_modules.invoke_chat_llm
strip_thinking_tags = det_modules.strip_thinking_tags
CellEmbeddingEncoder = det_modules.CellEmbeddingEncoder
TokenUsageTracker = det_modules.TokenUsageTracker


DEFAULT_EC_FORMAT_INSTRUCTIONS = (
    'The output should be formatted as a JSON instance that conforms to the JSON schema below.\n\n'
    'As an example, for the schema {"properties": {"foo": {"title": "Foo", "description": "a list of strings", '
    '"type": "array", "items": {"type": "string"}}}, "required": ["foo"]}\n'
    'the object {"foo": ["bar", "baz"]} is a well-formatted instance of the schema.\n\n'
    'Here is the output schema:\n'
    '```\n'
    '{"properties": {"chain_of_thought_for_correction": {"title": "Chain Of Thought For Correction", '
    '"description": "The chain_of_thought that led to the proposed correction", "type": "string"}, '
    '"correction": {"title": "Correction", "description": "the most probable correction for the dirty value", '
    '"type": "object"}}, "required": ["chain_of_thought_for_correction", "correction"]}\n'
    '```'
)


def default_prompt_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "ZeroDC_prompts")
    if os.path.isdir(p):
        return p
    return det_modules.default_prompt_dir()


def get_ec_format_instructions() -> str:
    try:
        from langchain_core.output_parsers import JsonOutputParser
        from pydantic import BaseModel, Field

        class Output(BaseModel):
            chain_of_thought_for_correction: str = Field(
                ..., description="The chain_of_thought that led to the proposed correction"
            )
            correction: dict = Field(..., description="the most probable correction for the dirty value")

        return JsonOutputParser(pydantic_object=Output).get_format_instructions()
    except Exception:
        return DEFAULT_EC_FORMAT_INSTRUCTIONS


# =============================================================================
# 1. Formatting, Example Loading & Parsing Helpers (`correction.py`)
# =============================================================================

def format_row(row: Sequence[Any], header: Sequence[str]) -> str:
    return "{" + ", ".join(f'"{col}": "{val}"' for col, val in zip(header, row)) + "}"


def format_row_2(value: Sequence[Any], key: Sequence[str], detection_row: Sequence[int]) -> str:
    result = {key[i]: value[i] for i in range(len(value)) if int(detection_row[i]) == 0}
    return json.dumps(result, ensure_ascii=False)


def form_examples(examps: Sequence[Dict[str, Any]]) -> str:
    few_shot_examps_str = ""
    for examp in examps:
        examp_str = (
            "human: "
            + json.dumps(examp["input"], ensure_ascii=False)
            + "\n"
            + "ai: "
            + json.dumps(examp["output"], ensure_ascii=False)
            + "\n"
        )
        few_shot_examps_str += examp_str
    return few_shot_examps_str


def load_examples(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as file:
        raw = file.read()
    try:
        content = ast.literal_eval(raw)
    except Exception:
        content = json.loads(raw)
    return form_examples(content)


def sort_dicts(dict_list: List[Dict[str, Any]], key1: str, key2: str, key3: str) -> List[Dict[str, Any]]:
    return sorted(
        dict_list,
        key=lambda x: (
            x.get(key1, float("inf")),
            x.get(key2, float("inf")),
            x.get(key3, float("inf")),
        ),
    )


def _extract_structured_payload(raw_text: str) -> Any:
    """Parse JSON or Python literal object/list from LLM output (stripping `<think>` and fences)."""
    cleaned = strip_thinking_tags(raw_text)
    if not cleaned:
        raise ValueError("Empty LLM response")

    candidates: List[str] = []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    candidates.extend(fenced)
    candidates.append(cleaned)

    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start >= 0 and end > start:
            candidates.append(cleaned[start : end + 1])

    last_err: Optional[Exception] = None
    seen = set()
    for cand in candidates:
        c = cand.strip()
        if not c or c in seen:
            continue
        seen.add(c)
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(c)
            except Exception as exc:
                last_err = exc
        # Single-line collapsed retry (matching original `.replace('\n', '')`)
        c_flat = c.replace("\n", " ")
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(c_flat)
            except Exception as exc:
                last_err = exc

    raise ValueError(f"Failed to parse structured LLM response: {last_err}")


# =============================================================================
# 2. Dot-Product Vector Retriever (FAISS with Pure-NumPy Exact Fallback)
# =============================================================================

@dataclass
class _RetrievedDocument:
    page_content: str
    metadata: Dict[str, Any]


class _NumpyDotProductRetriever:
    """Exact inner-product retriever matching `FAISS(..., DistanceStrategy.DOT_PRODUCT)`."""

    def __init__(
        self,
        text_embeddings: Sequence[Tuple[str, Sequence[float]]],
        metadatas: Sequence[Dict[str, Any]],
        ids: Sequence[str],
    ):
        self._docs: Dict[str, Tuple[str, np.ndarray, Dict[str, Any]]] = {}
        self._order: List[str] = []
        self.add_embeddings(text_embeddings=text_embeddings, metadatas=metadatas, ids=ids)

    def delete(self, ids: Sequence[str]) -> None:
        drop = set(str(i) for i in ids)
        if not drop:
            return
        for doc_id in drop:
            self._docs.pop(doc_id, None)
        self._order = [i for i in self._order if i not in drop]

    def add_embeddings(
        self,
        text_embeddings: Sequence[Tuple[str, Sequence[float]]],
        metadatas: Sequence[Dict[str, Any]],
        ids: Sequence[str],
    ) -> None:
        for (text, vec), meta, doc_id in zip(text_embeddings, metadatas, ids):
            sid = str(doc_id)
            if sid not in self._docs:
                self._order.append(sid)
            self._docs[sid] = (str(text), np.asarray(vec, dtype=np.float32).reshape(-1), dict(meta))

    def similarity_search_with_score_by_vector(
        self,
        embedding: Sequence[float],
        k: int = 30,
    ) -> List[Tuple[_RetrievedDocument, float]]:
        if not self._order:
            return []
        q = np.asarray(embedding, dtype=np.float32).reshape(-1)
        mat = np.stack([self._docs[sid][1] for sid in self._order], axis=0)
        scores = mat @ q
        eff_k = min(max(1, int(k)), len(self._order))
        top_idx = np.argsort(-scores)[:eff_k]
        results: List[Tuple[_RetrievedDocument, float]] = []
        for pos in top_idx:
            sid = self._order[int(pos)]
            text, _, meta = self._docs[sid]
            results.append((_RetrievedDocument(page_content=text, metadata=meta), float(scores[int(pos)])))
        return results


def _create_dot_product_retriever(
    paired_data: List[Tuple[str, np.ndarray]],
    encoder: CellEmbeddingEncoder,
    meta_data: List[Dict[str, Any]],
    ids: List[str],
    use_faiss: bool = True,
) -> Any:
    if use_faiss:
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_community.vectorstores.utils import DistanceStrategy
            from langchain_core.embeddings import Embeddings

            class _LCEmbeddingsAdapter(Embeddings):
                def __init__(self, enc: CellEmbeddingEncoder):
                    self._enc = enc

                def embed_documents(self, texts: List[str]) -> List[List[float]]:
                    return self._enc.encode_texts(texts).tolist()

                def embed_query(self, text: str) -> List[float]:
                    return self._enc.encode_texts([text])[0].tolist()

            return FAISS.from_embeddings(
                text_embeddings=[(t, np.asarray(v, dtype=np.float32)) for t, v in paired_data],
                embedding=_LCEmbeddingsAdapter(encoder),
                metadatas=meta_data,
                ids=ids,
                distance_strategy=DistanceStrategy.DOT_PRODUCT,
            )
        except Exception:
            pass

    return _NumpyDotProductRetriever(text_embeddings=paired_data, metadatas=meta_data, ids=ids)


# =============================================================================
# 3. Statistical Features & Representative Tuple Selection (`correction.py`)
# =============================================================================

def calc_stasts(dirty_data: pd.DataFrame) -> np.ndarray:
    """Compute value frequency + vicinity frequency + L1/L2/L3 pattern frequency (`correction.py`)."""
    row_count, column_count = dirty_data.shape
    value_frequencies = np.zeros((row_count, column_count), dtype=float)

    for col_idx, column in enumerate(dirty_data.columns):
        value_counts = dirty_data[column].value_counts()
        value_frequencies[:, col_idx] = dirty_data[column].map(value_counts).to_numpy(dtype=float) / max(1, row_count)

    vicinity_frequencies = np.zeros((row_count, column_count, column_count), dtype=float)
    dirty_array = dirty_data.values
    column_value_counts = {}
    for col_idx in range(column_count):
        unique_values, counts = np.unique(dirty_array[:, col_idx], return_counts=True)
        column_value_counts[col_idx] = dict(zip(unique_values, counts))

    for attr_idx in range(column_count):
        for other_attr_idx in range(column_count):
            if attr_idx == other_attr_idx:
                continue
            pair_counter = Counter(zip(dirty_array[:, attr_idx], dirty_array[:, other_attr_idx]))
            for tuple_idx in range(row_count):
                cur_val = dirty_array[tuple_idx, attr_idx]
                oth_val = dirty_array[tuple_idx, other_attr_idx]
                oth_cnt = column_value_counts[other_attr_idx].get(oth_val, 0)
                if oth_cnt > 0:
                    vicinity_frequencies[tuple_idx, attr_idx, other_attr_idx] = pair_counter[(cur_val, oth_val)] / oth_cnt

    pattern_frequencies = np.zeros((row_count, column_count, 3), dtype=float)
    for col_idx in range(column_count):
        col_vals = dirty_data.iloc[:, col_idx].astype(str).values
        l1_all = [len(str(v)) for v in col_vals]
        l2_all = []
        l3_all = []
        for v in col_vals:
            s = str(v)
            letters = sum(c.isalpha() for c in s)
            digits = sum(c.isdigit() for c in s)
            uppers = sum(c.isupper() for c in s)
            lowers = sum(c.islower() for c in s)
            l2_all.append((letters, digits, len(s) - letters - digits))
            l3_all.append((uppers, lowers, digits, len(s) - uppers - lowers - digits))

        c1 = Counter(l1_all)
        c2 = Counter(l2_all)
        c3 = Counter(l3_all)
        denom = float(max(1, row_count))
        for r_idx in range(row_count):
            pattern_frequencies[r_idx, col_idx, 0] = c1[l1_all[r_idx]] / denom
            pattern_frequencies[r_idx, col_idx, 1] = c2[l2_all[r_idx]] / denom
            pattern_frequencies[r_idx, col_idx, 2] = c3[l3_all[r_idx]] / denom

    feature_dimension = 4 + column_count
    combined_features = np.zeros((row_count, column_count, feature_dimension), dtype=float)
    combined_features[:, :, 0] = value_frequencies
    combined_features[:, :, 1 : column_count + 1] = vicinity_frequencies
    combined_features[:, :, column_count + 1 :] = pattern_frequencies
    return combined_features


def select_representative_tuples(
    embeddings_matrix: np.ndarray,
    stats_features: np.ndarray,
    detection: pd.DataFrame,
    num_clusters: int,
) -> List[int]:
    if num_clusters <= 0 or len(embeddings_matrix) == 0:
        return []
    m, n, l_dim = embeddings_matrix.shape
    reshaped_embeddings = embeddings_matrix.reshape((m, n * l_dim))
    s1, s2, s3 = stats_features.shape
    reshaped_stats = stats_features.reshape((s1, s2 * s3))
    combined_features = np.concatenate((reshaped_embeddings, reshaped_stats), axis=1)

    eff_clusters = min(int(num_clusters), m)
    original_indices = np.arange(m)
    kmeans = KMeans(n_clusters=eff_clusters, random_state=99, n_init=10)
    clusters = kmeans.fit_predict(combined_features)

    selected_indices: List[int] = []
    covered_rows = set()
    covered_columns = set()

    for i in range(eff_clusters):
        cluster_mask = clusters == i
        if np.any(cluster_mask):
            cluster_detection = detection.iloc[cluster_mask]
            cluster_original_indices = original_indices[cluster_mask]
            best_index = None
            best_orig_index = None
            best_score = -1.0

            for idx, orig_idx in zip(cluster_detection.index, cluster_original_indices):
                row = cluster_detection.loc[idx]
                new_error_columns = set(row[row == 1].index) - covered_columns
                total_errors_in_row = float(row.sum())
                row_already_covered = idx in covered_rows
                score = (len(new_error_columns) * 2.0) + (total_errors_in_row * 1.0) - (row_already_covered * 0.5)
                if score > best_score:
                    best_score = score
                    best_index = idx
                    best_orig_index = int(orig_idx)

            if best_index is not None and best_orig_index is not None:
                selected_indices.append(best_orig_index)
                covered_rows.add(best_index)
                covered_columns.update(
                    set(cluster_detection.loc[best_index][cluster_detection.loc[best_index] == 1].index)
                )

    return selected_indices


def select_representative_tuples_old(
    embeddings_matrix: np.ndarray,
    detection: pd.DataFrame,
    num_clusters: int,
    random_state: int = 42,
) -> List[int]:
    if num_clusters <= 0:
        return []
    mask_rows = (detection.sum(axis=1) > 0).to_numpy()
    if not mask_rows.any():
        return []
    filtered_embeddings = embeddings_matrix[mask_rows]
    filtered_detection = detection.iloc[mask_rows]
    original_indices = np.where(mask_rows)[0]

    m, n, l_dim = filtered_embeddings.shape
    eff_clusters = min(int(num_clusters), m)
    mask = filtered_detection.astype(bool).to_numpy()
    masked_embeddings = filtered_embeddings * mask[..., np.newaxis]
    reshaped_embeddings = masked_embeddings.reshape((m, n * l_dim))

    kmeans = MiniBatchKMeans(n_clusters=eff_clusters, random_state=int(random_state), n_init=3)
    clusters = kmeans.fit_predict(reshaped_embeddings)

    selected_indices: List[int] = []
    covered_columns = set()
    for i in range(eff_clusters):
        cluster_mask = clusters == i
        if np.any(cluster_mask):
            cluster_detection = filtered_detection.iloc[cluster_mask]
            cluster_original_indices = original_indices[cluster_mask]
            best_index = None
            best_orig_index = None
            best_new_coverage = -1

            for idx, orig_idx in zip(cluster_detection.index, cluster_original_indices):
                row = cluster_detection.loc[idx]
                new_columns = set(row[row == 1].index) - covered_columns
                if len(new_columns) > best_new_coverage:
                    best_new_coverage = len(new_columns)
                    best_index = idx
                    best_orig_index = int(orig_idx)

            if best_index is not None and best_orig_index is not None:
                selected_indices.append(best_orig_index)
                covered_columns.update(
                    set(cluster_detection.loc[best_index][cluster_detection.loc[best_index] == 1].index)
                )

    return selected_indices


def load_detection_feedback(
    feedback_log: Union[str, Dict[str, Any]],
    dirty_data: pd.DataFrame,
    clean_data: Optional[pd.DataFrame],
    detection: pd.DataFrame,
) -> Tuple[Dict[str, List[int]], List[int], List[int], pd.DataFrame]:
    """Reuse `detection.py` feedback logs for zero-extra-labeling repair (`correction_from_detection.py`)."""
    if isinstance(feedback_log, str):
        with open(feedback_log, "r", encoding="utf-8") as f:
            feedback_dict = json.load(f)
    else:
        feedback_dict = dict(feedback_log or {})

    detection_out = detection.copy().astype(int)
    dirty_rows_by_column: Dict[str, List[int]] = {}
    clean_rows: List[int] = []
    seen_dirty = set()
    seen_clean = set()

    for column, iterations in feedback_dict.items():
        if column not in dirty_data.columns:
            continue
        dirty_rows_by_column[column] = []
        col_idx = dirty_data.columns.get_loc(column)
        for iteration in iterations:
            for sample in iteration.get("samples", []):
                row_idx = sample.get("row_idx")
                if not isinstance(row_idx, int) or row_idx < 0 or row_idx >= len(dirty_data):
                    continue

                sample_type = sample.get("type")
                dirty_cell = str(dirty_data.iat[row_idx, col_idx])
                if clean_data is not None and row_idx < len(clean_data):
                    clean_cell = str(clean_data.iat[row_idx, col_idx])
                else:
                    clean_cell = str(sample.get("corrected_value", dirty_cell))

                is_dirty_label = dirty_cell != clean_cell
                if is_dirty_label:
                    key = (column, row_idx)
                    if key in seen_dirty:
                        continue
                    if int(detection_out.at[row_idx, column]) != 1:
                        detection_out.at[row_idx, column] = 1
                    dirty_rows_by_column[column].append(row_idx)
                    seen_dirty.add(key)
                elif sample_type in {"dirty_sample", "clean_sample"}:
                    if row_idx not in seen_clean:
                        clean_rows.append(row_idx)
                        seen_clean.add(row_idx)

    dirty_rows_by_column = {col: rows for col, rows in dirty_rows_by_column.items() if rows}
    representative_rows = sorted({row for rows in dirty_rows_by_column.values() for row in rows})
    return dirty_rows_by_column, representative_rows, clean_rows, detection_out


def train_val_split(data: Dict[Any, Any]) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
    keys = list(data.keys())
    rng = random.Random(0)
    rng.shuffle(keys)
    split_index = int(len(data) * 0.5 + 0.5)
    train_keys = keys[:split_index]
    val_keys = keys[split_index:]
    return {k: data[k] for k in train_keys}, {k: data[k] for k in val_keys}


# =============================================================================
# 4. Core ZeroDC Repair Pipeline (`correction.py` + `correction_from_detection.py`)
# =============================================================================

def build_retriever_for_column(
    dirty_data: pd.DataFrame,
    detection: pd.DataFrame,
    vectors_matrix: np.ndarray,
    target_column: str,
    encoder: CellEmbeddingEncoder,
    mi_threshold: float = 0.5,
    use_faiss: bool = True,
) -> Tuple[Any, np.ndarray, np.ndarray]:
    texts = dirty_data.values.tolist()
    norm_mi = np.round(calc_mi_2(dirty_data, target_column), decimals=1)
    norm_mi = np.asarray(norm_mi, dtype=np.float32)

    col_pos = dirty_data.columns.get_loc(target_column)
    indices = np.where(norm_mi >= float(mi_threshold))[0]
    if len(indices) == 0 or col_pos not in indices:
        indices = np.unique(np.append(indices, col_pos))
        if norm_mi[col_pos] <= 0:
            norm_mi = norm_mi.copy()
            norm_mi[col_pos] = 1.0

    coe = norm_mi[indices]
    emb_col_filtered = vectors_matrix[:, indices, :]
    texts_col_filtered = [[row[col] for col in indices] for row in texts]
    detection_col_filtered = detection.iloc[:, indices]

    header_col_filtered = list(detection_col_filtered.columns)
    formatted_rows = [
        format_row_2(text_row, header_col_filtered, det_row)
        for text_row, det_row in zip(texts_col_filtered, detection_col_filtered.values.tolist())
    ]

    emb_reshaped = emb_col_filtered.reshape(emb_col_filtered.shape[0], -1)
    paired_data = list(zip(formatted_rows, emb_reshaped))
    ids = [str(i) for i in range(len(dirty_data))]
    meta_data = [{"index": i} for i in range(len(dirty_data))]

    retriever = _create_dot_product_retriever(paired_data, encoder, meta_data, ids, use_faiss=use_faiss)
    return retriever, indices, coe


def _retrieve_top_clean_context(
    row_idx: int,
    indices: np.ndarray,
    coe: np.ndarray,
    embeddings_matrix: np.ndarray,
    detection_filtered: pd.DataFrame,
    retriever: Any,
    column_detection: np.ndarray,
    column_sums: np.ndarray,
    top_k_search: int = 30,
    top_n_keep: int = 3,
) -> str:
    embeddings_row_filtered = embeddings_matrix[row_idx][indices].copy()
    det_row_vals = detection_filtered.iloc[row_idx].to_numpy()
    for i in range(len(embeddings_row_filtered)):
        if int(det_row_vals[i]) == 1:
            embeddings_row_filtered[i] = np.zeros(embeddings_row_filtered.shape[1], dtype=np.float32)

    weighted = np.multiply(embeddings_row_filtered, coe[:, np.newaxis]).flatten()
    eff_k = min(max(1, int(top_k_search)), len(column_detection))
    relevant_rows = retriever.similarity_search_with_score_by_vector(embedding=weighted, k=eff_k)

    dict_list = []
    for doc, score in relevant_rows:
        idx = int(doc.metadata["index"])
        dict_list.append(
            {
                "page_content": doc.page_content,
                "index": idx,
                "score": round(float(score), 2),
                "target_column": int(column_detection[idx]),
                "sum": int(column_sums[idx]),
            }
        )

    sorted_rows = sort_dicts(dict_list, "score", "target_column", "sum")
    return "".join(r["page_content"] + "\n" for r in sorted_rows[:top_n_keep])


def _generate_auto_cot_for_column(
    repair_rows: Sequence[int],
    column: str,
    dirty_data: pd.DataFrame,
    clean_Lookup: Optional[Callable[[int, str], str]],
    detection: pd.DataFrame,
    detection_human_repaired: pd.DataFrame,
    embeddings_matrix: np.ndarray,
    retriever: Any,
    coe: np.ndarray,
    indices: np.ndarray,
    prompts: Dict[str, str],
    llm_cfg: Dict[str, Any],
) -> Tuple[Dict[int, Dict[str, Any]], str]:
    """Generate dataset-specific Chain-of-Thought + error_type examples (`get_auto_cot`)."""
    col_error_info: Dict[int, Dict[str, Any]] = {}
    if clean_Lookup is None or not repair_rows:
        return col_error_info, ""

    header = list(dirty_data.columns)
    filtered_header = [header[i] for i in indices]
    detection_filtered = detection.iloc[:, indices]
    column_detection = detection_human_repaired[column].to_numpy()
    column_sums = detection_human_repaired.iloc[:, indices].to_numpy().sum(axis=1)

    human_chunks: List[str] = []
    relevant_rows_list: List[str] = []
    dirty_tuples_list: List[List[str]] = []
    dirty_series_list: List[pd.Series] = []
    dirty_values: List[str] = []
    clean_values: List[str] = []

    for row_idx in repair_rows:
        if 0 <= row_idx < len(dirty_data) and int(detection.at[row_idx, column]) == 1:
            dirty_val = str(dirty_data.at[row_idx, column])
            clean_val = str(clean_Lookup(row_idx, column))
            dirty_row = dirty_data.iloc[row_idx, indices].tolist()
            dirty_series = dirty_data.iloc[row_idx, indices]

            relevant_clean = _retrieve_top_clean_context(
                row_idx=row_idx,
                indices=indices,
                coe=coe,
                embeddings_matrix=embeddings_matrix,
                detection_filtered=detection_filtered,
                retriever=retriever,
                column_detection=column_detection,
                column_sums=column_sums,
            )

            small_chunk = render_prompt_template(
                prompts["human_CoT_small"],
                {
                    "Dirty_Tuple": format_row(dirty_row, filtered_header),
                    "Erroneous_value": "{" + f'"{column}": "{dirty_val}"' + "}",
                    "Relevant_clean_tuples": relevant_clean,
                    "Correction": clean_val,
                },
            )
            human_chunks.append("{" + small_chunk + "}")
            relevant_rows_list.append(relevant_clean)
            dirty_tuples_list.append(dirty_row)
            dirty_series_list.append(dirty_series)
            dirty_values.append(dirty_val)
            clean_values.append(clean_val)

    if not dirty_tuples_list:
        return col_error_info, ""

    human_input = "[" + ",".join(human_chunks) + "]"
    sys_msg = render_prompt_template(prompts["sys_CoT"], {"examples": prompts["general_examples_CoT_str"]})
    human_msg = render_prompt_template(prompts["human_CoT_large"], {"human_input": human_input})

    repair_result_list: Optional[List[Dict[str, Any]]] = None
    for attempt in range(1, max(1, int(llm_cfg["max_retries"])) + 1):
        try:
            raw = invoke_chat_llm(
                system_prompt=sys_msg,
                human_prompt=human_msg,
                model_name=llm_cfg["model_cot"],
                api_key=llm_cfg["api_key"],
                base_url=llm_cfg["base_url"],
                temperature=llm_cfg["temp_cot"],
                request_timeout=llm_cfg["request_timeout"],
                llm_callable=llm_cfg["llm_callable"],
                token_tracker=llm_cfg.get("token_tracker"),
            )
            parsed = _extract_structured_payload(raw)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list) and len(parsed) > 0:
                repair_result_list = parsed
                break
        except Exception as exc:
            if llm_cfg["verbose"]:
                print(f"[ZeroDC] Auto-CoT failed for '{column}' ({attempt}/{llm_cfg['max_retries']}): {exc}")

    if not repair_result_list:
        return col_error_info, ""

    specific_examples_llm = []
    n_items = min(len(repair_result_list), len(dirty_tuples_list))
    for idx in range(n_items):
        res_item = repair_result_list[idx]
        if not isinstance(res_item, dict):
            continue
        cot_text = str(
            res_item.get("chain_of_thought_for_correction")
            or res_item.get("Chain_of_thought_for_correction")
            or ""
        )
        err_type = str(res_item.get("error_type") or "Typo")
        row_name = int(dirty_series_list[idx].name)

        ex_obj = {
            "input": {
                "Dirty Data Tuple": format_row(dirty_tuples_list[idx], filtered_header),
                "Erroneous Value": "{" + f'"{column}": "{dirty_values[idx]}"' + "}",
                "Relevant Clean Tuples": (relevant_rows_list[idx],),
            },
            "output": {
                "chain_of_thought_for_correction": cot_text,
                "correction": json.dumps({column: clean_values[idx]}, ensure_ascii=False),
            },
        }
        col_error_info[row_name] = {
            "dirty_tuple": dirty_series_list[idx].to_dict(),
            "dirty_value": dirty_values[idx],
            "ground_truth": clean_values[idx],
            "error_analysis": cot_text,
            "error_type": err_type,
        }
        specific_examples_llm.append(ex_obj)

    return col_error_info, form_examples(specific_examples_llm)


def _generate_repair_code_for_column(
    train_data: Dict[Any, Dict[str, Any]],
    column: str,
    prompts: Dict[str, str],
    llm_cfg: Dict[str, Any],
) -> Optional[str]:
    if not train_data:
        return None
    examples = ""
    for error in train_data.values():
        examples += (
            f"[Erroneous_value: {error['dirty_value']}\n"
            f"Error_analysis: {error['error_analysis']}\n"
            f"Correct_value: {error['ground_truth']}]\n"
        )

    sys_msg = render_prompt_template(prompts["sys_code_generation"], {})
    human_msg = render_prompt_template(prompts["human_code_generation"], {"examples": examples})

    for attempt in range(1, max(1, int(llm_cfg["max_retries"])) + 1):
        try:
            raw_code = invoke_chat_llm(
                system_prompt=sys_msg,
                human_prompt=human_msg,
                model_name=llm_cfg["model_code"],
                api_key=llm_cfg["api_key"],
                base_url=llm_cfg["base_url"],
                temperature=llm_cfg["temp_code"],
                request_timeout=llm_cfg["request_timeout"],
                llm_callable=llm_cfg["llm_callable"],
                token_tracker=llm_cfg.get("token_tracker"),
            )
            extracted = re.findall(r"```(?:python)?\s*([\s\S]*?)\s*```", raw_code, flags=re.IGNORECASE)
            code_str = extracted[0].strip() if extracted else raw_code.strip()
            if "def correct" in code_str:
                return code_str
        except Exception as exc:
            if llm_cfg["verbose"]:
                print(f"[ZeroDC] Code generation failed for '{column}' ({attempt}/{llm_cfg['max_retries']}): {exc}")
    return None


def _generate_fd_for_column(
    train_data: Dict[Any, Dict[str, Any]],
    column: str,
    prompts: Dict[str, str],
    llm_cfg: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not train_data:
        return None
    examples = ""
    for error in train_data.values():
        dirty_tuple_str = json.dumps(error["dirty_tuple"], ensure_ascii=False)
        dirty_value_str = f"{column}: {error['dirty_value']}"
        correct_value = f"{column}: {error['ground_truth']}"
        examples += (
            f"Dirty_tuple: {dirty_tuple_str}\n"
            f"Erroneous_value: {dirty_value_str}, "
            f"Error_analysis: {error['error_analysis']}\n"
            f"Correct_value: {correct_value}]\n"
        )

    sys_msg = render_prompt_template(prompts["sys_fd_generation"], {"examples": examples})
    for attempt in range(1, max(1, int(llm_cfg["max_retries"])) + 1):
        try:
            fd_raw = invoke_chat_llm(
                system_prompt=sys_msg,
                human_prompt="",
                model_name=llm_cfg["model_fd"],
                api_key=llm_cfg["api_key"],
                base_url=llm_cfg["base_url"],
                temperature=llm_cfg["temp_fd"],
                request_timeout=llm_cfg["request_timeout"],
                llm_callable=llm_cfg["llm_callable"],
                token_tracker=llm_cfg.get("token_tracker"),
            )
            try:
                parsed = _extract_structured_payload(fd_raw)
                if isinstance(parsed, dict) and "functional_dependency" in parsed:
                    return parsed
            except Exception:
                pass
            m_arrow = re.search(r"([A-Za-z0-9_ ,\-]+?)\s*(?:→|->|=>)\s*([A-Za-z0-9_ \-]+)", fd_raw)
            if m_arrow:
                return {
                    "chain_of_thought": fd_raw.strip(),
                    "functional_dependency": f"{m_arrow.group(1).strip()} → {m_arrow.group(2).strip()}",
                }
        except Exception as exc:
            if llm_cfg["verbose"]:
                print(f"[ZeroDC] FD generation failed for '{column}' ({attempt}/{llm_cfg['max_retries']}): {exc}")
    return None


def evaluate_and_apply_repair_code(
    code: str,
    val_data: Dict[Any, Dict[str, Any]],
    column: str,
    detection_human_repaired: pd.DataFrame,
    corrections: pd.DataFrame,
    verbose: bool = False,
) -> bool:
    """Validate synthesized `correct(val)` function in isolated namespace and apply if valid."""
    if not code or not val_data:
        return False

    ns: Dict[str, Any] = {"re": re, "np": np, "pd": pd}
    try:
        exec(code, ns, ns)
    except Exception as exc:
        if verbose:
            print(f"[ZeroDC] '{column}' repair code compile error: {exc}")
        return False

    correct_fn = ns.get("correct")
    if not callable(correct_fn):
        return False

    for error in val_data.values():
        try:
            pred_val = str(correct_fn(str(error["dirty_value"])))
        except Exception:
            return False
        if pred_val != str(error["ground_truth"]):
            return False

    def _safe_correct(val: Any) -> str:
        try:
            return str(correct_fn(str(val)))
        except Exception:
            return str(val)

    mask = detection_human_repaired[column] == 1
    corrections.loc[mask, column] = corrections.loc[mask, column].apply(_safe_correct)
    corrections[column] = corrections[column].astype(str)
    if verbose:
        print(f"[ZeroDC] Column '{column}' repair code validated & applied.")
    return True


def evaluate_and_apply_fd(
    fd: Dict[str, Any],
    val_data: Dict[Any, Dict[str, Any]],
    column: str,
    dirty_data_human_repaired: pd.DataFrame,
    detection_human_repaired: pd.DataFrame,
    corrections: pd.DataFrame,
    verbose: bool = False,
) -> bool:
    """Validate synthesized Functional Dependency `A -> B` on `val_data` and apply if valid."""
    if not fd or "functional_dependency" not in fd or not val_data:
        return False

    fd_str = str(fd["functional_dependency"]).strip()
    match = re.search(r"^(.+?)\s*(?:→|->|=>)\s*(.+)$", fd_str)
    if not match:
        return False

    attr1, attr2 = match.groups()
    attr1 = attr1.strip().strip("[]")
    attr2 = attr2.strip().strip("[]")
    determinant_attrs = [a.strip() for a in attr1.split(",") if a.strip()]
    if not determinant_attrs or attr1 == "None":
        return False

    if attr2 not in detection_human_repaired.columns or any(
        a not in detection_human_repaired.columns for a in determinant_attrs
    ):
        return False

    base_filter = detection_human_repaired[attr2] == 0
    for attr in determinant_attrs:
        base_filter = base_filter & (detection_human_repaired[attr] == 0)

    for idx, error in val_data.items():
        filter_conditions = base_filter.copy()
        if error.get("error_type") == "clean":
            filter_conditions = filter_conditions & (dirty_data_human_repaired.index != idx)

        valid_rows = pd.Series(True, index=dirty_data_human_repaired.index)
        for attr in determinant_attrs:
            if attr in error["dirty_tuple"]:
                valid_rows = valid_rows & (dirty_data_human_repaired[attr] == error["dirty_tuple"][attr])
            else:
                valid_rows = valid_rows & False

        attr2_values = dirty_data_human_repaired.loc[valid_rows & filter_conditions, attr2]
        corrected_value = str(attr2_values.mode().iloc[0]) if not attr2_values.empty else str(error["dirty_value"])
        if corrected_value != str(error["ground_truth"]):
            return False

    for idx in detection_human_repaired.index[detection_human_repaired[column] == 1]:
        valid_rows = detection_human_repaired[attr2] == 0
        for attr in determinant_attrs:
            valid_rows = (
                valid_rows
                & (dirty_data_human_repaired[attr] == dirty_data_human_repaired.at[idx, attr])
                & (detection_human_repaired[attr] == 0)
            )
        attr2_values = dirty_data_human_repaired.loc[valid_rows, attr2]
        if not attr2_values.empty:
            corrections.at[idx, column] = str(attr2_values.mode().iloc[0])

    if verbose:
        print(f"[ZeroDC] Column '{column}' functional dependency ({fd_str}) validated & applied.")
    return True


def _repair_single_cell_with_llm(
    dirty_tuple: pd.Series,
    header: List[str],
    column: str,
    dirty_value: str,
    index_row: int,
    index_col: int,
    indices: np.ndarray,
    relevant_clean_tuples: str,
    sys_ec_rendered: str,
    human_ec_template: str,
    format_instructions: str,
    llm_cfg: Dict[str, Any],
) -> Tuple[int, int, str, Dict[str, Any]]:
    filtered_tuple = dirty_tuple.iloc[indices]
    filtered_header = [header[i] for i in indices]
    dirty_tuple_filtered_str = format_row(filtered_tuple, filtered_header)
    dirty_value_str = "{" + f'"{column}": "{dirty_value}"' + "}"

    human_msg = render_prompt_template(
        human_ec_template,
        {
            "Dirty_Tuple": dirty_tuple_filtered_str,
            "Erroneous_value": dirty_value_str,
            "Relevant_clean_tuples": relevant_clean_tuples,
            "format_instructions": format_instructions,
        },
    )

    correction = str(dirty_value)
    result_payload: Any = dirty_value_str

    for _ in range(max(1, int(llm_cfg["max_retries"]))):
        try:
            raw_out = invoke_chat_llm(
                system_prompt=sys_ec_rendered,
                human_prompt=human_msg,
                model_name=llm_cfg["model_ec"],
                api_key=llm_cfg["api_key"],
                base_url=llm_cfg["base_url"],
                temperature=llm_cfg["temp_ec"],
                request_timeout=llm_cfg["request_timeout"],
                llm_callable=llm_cfg["llm_callable"],
                token_tracker=llm_cfg.get("token_tracker"),
            )
            parsed = _extract_structured_payload(raw_out)
            if isinstance(parsed, dict):
                result_payload = parsed
                corr_dict = parsed.get("correction")
                if corr_dict is None:
                    corr_dict = parsed.get("Correction")
                if isinstance(corr_dict, str):
                    try:
                        corr_dict = _extract_structured_payload(corr_dict)
                    except Exception:
                        corr_dict = {column: corr_dict}
                if isinstance(corr_dict, dict):
                    val = corr_dict.get(column)
                    if val is None and len(corr_dict) == 1:
                        val = next(iter(corr_dict.values()))
                    correction = "null" if val is None else str(val)
                    break
        except Exception as exc:
            err_s = str(exc).lower()
            if "insufficient balance" in err_s or "insufficient_quota" in err_s or "billing_error" in err_s:
                raise RuntimeError(f"Fatal API billing error during ZeroDC cell repair: {exc}") from exc
            if llm_cfg["verbose"]:
                print(f"[ZeroDC] Cell repair request retry ({index_row}, '{column}'): {exc}")
            continue

    dirty_dict = dirty_tuple.to_dict()
    log_entry = {
        "row_idx": int(index_row),
        "Index": dirty_dict.get("index", int(index_row)),
        "column": column,
        "Dirty_tuple": format_row(dirty_tuple, header),
        "Dirty_value": dirty_value_str,
        "Relevant_clean_tuples": relevant_clean_tuples,
        "Correction": str(result_payload),
        "repaired_value": correction,
    }
    return index_row, index_col, correction, log_entry


def calculate_correction_metrics(
    clean_df: pd.DataFrame,
    dirty_df: pd.DataFrame,
    corrected_df: pd.DataFrame,
) -> Dict[str, Union[int, float]]:
    """Compute error correction Precision, Recall, and F1 matching `calc_p_r_f` in `correction.py`."""
    clean_norm = normalize_table_df(clean_df[dirty_df.columns])
    dirty_norm = normalize_table_df(dirty_df)
    corr_norm = normalize_table_df(corrected_df[dirty_df.columns])

    mask_repaired = corr_norm.ne(dirty_norm)
    mask_matches_gt = corr_norm.eq(clean_norm)
    mask_is_dirty = clean_norm.ne(dirty_norm)

    repaired_num = int(mask_repaired.to_numpy().sum())
    right_repaired_p = int((mask_matches_gt & mask_repaired).to_numpy().sum())
    dirty_num = int(mask_is_dirty.to_numpy().sum())
    right_repaired_r = int((mask_is_dirty & mask_matches_gt).to_numpy().sum())

    precision = float(right_repaired_p / repaired_num) if repaired_num > 0 else 0.0
    recall = float(right_repaired_r / dirty_num) if dirty_num > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "repaired_cells": repaired_num,
        "correctly_repaired_cells": right_repaired_r,
        "dirty_cells": dirty_num,
    }


def run_zerodc_correction_pipeline(
    dirty_df: pd.DataFrame,
    detection_mask: Optional[Any] = None,
    feedback_logs: Optional[Union[str, Dict[str, Any]]] = None,
    clean_df: Optional[pd.DataFrame] = None,
    oracle_fn: Optional[Callable[[int, str, str], str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run ZeroDC repair pipeline (coupled `correction_from_detection` or standalone `correction`)."""
    cfg = dict(params or {})
    verbose = bool(cfg.get("verbose", False))
    random_state = int(cfg.get("random_state", 42))
    tracker = TokenUsageTracker()
    t0 = time.time()

    dirty_table = normalize_table_df(dirty_df)
    clean_table = normalize_table_df(clean_df) if clean_df is not None else None
    if clean_table is not None and list(clean_table.columns) != list(dirty_table.columns):
        if set(dirty_table.columns).issubset(set(clean_table.columns)):
            clean_table = clean_table[dirty_table.columns].copy()

    header = list(dirty_table.columns)
    row_count, column_count = dirty_table.shape

    clean_lookup: Optional[Callable[[int, str], str]] = None
    if oracle_fn is not None:
        clean_lookup = lambda r_idx, col_name: str(oracle_fn(r_idx, col_name, str(dirty_table.at[r_idx, col_name])))
    elif clean_table is not None:
        clean_lookup = (
            lambda r_idx, col_name: str(clean_table.at[r_idx, col_name])
            if r_idx < len(clean_table)
            else str(dirty_table.at[r_idx, col_name])
        )

    # 1. Obtain detection mask & feedback logs (running ZeroDC detection automatically if omitted)
    embeddings_matrix: Optional[np.ndarray] = None
    emb_dim = 384
    detection_rules: Dict[str, Dict[str, str]] = {}

    if detection_mask is None:
        if verbose:
            print("[ZeroDC] No detection_mask supplied; running coupled ZeroDC detection stage first...")
        det_res = det_modules.run_zerodc_detection_training(
            dirty_df=dirty_df,
            clean_df=clean_df,
            oracle_fn=oracle_fn,
            params=cfg,
        )
        detection_int = det_res["detection_mask"].reset_index(drop=True).astype(int)
        if feedback_logs is None:
            feedback_logs = det_res["feedback_logs"]
        embeddings_matrix = det_res["embeddings_matrix"]
        emb_dim = int(det_res["embedding_dim"])
        detection_rules = det_res["final_rules"]
        tracker.merge_dict(det_res.get("token_usage"))
    else:
        if isinstance(detection_mask, pd.DataFrame):
            det_aligned = detection_mask[dirty_df.columns].reset_index(drop=True)
        else:
            det_arr = np.asarray(detection_mask)
            if det_arr.shape != dirty_table.shape:
                raise ValueError(
                    f"detection_mask shape {det_arr.shape} does not match dirty_df shape {dirty_table.shape}."
                )
            det_aligned = pd.DataFrame(det_arr, columns=header)
        detection_int = det_aligned.fillna(0).astype(bool).astype(int)

    encoder = CellEmbeddingEncoder(
        model_path=cfg.get("embedding_model_path"),
        device=cfg.get("device"),
        batch_size=int(cfg.get("embedding_batch_size", 64)),
        custom_embedder=cfg.get("embedding_model"),
    )
    if embeddings_matrix is None:
        if verbose:
            print(f"[ZeroDC] Computing cell embeddings on shape={dirty_table.shape} (device={encoder.device})...")
        embeddings_matrix, emb_dim = encoder.embed_table(dirty_table)

    # 2. Prepare human-repaired representative samples (coupled feedback reuse vs standalone clustering)
    feedback_dirty_by_col: Optional[Dict[str, List[int]]] = None
    detected_clean_sample_rows: Optional[List[int]] = None
    human_repair_num = int(cfg.get("human_repair_num", 10 if feedback_logs is None else 0))

    if feedback_logs is not None:
        feedback_dirty_by_col, representative_tuples_list, detected_clean_sample_rows, detection_int = (
            load_detection_feedback(feedback_logs, dirty_table, clean_table, detection_int)
        )
        if clean_lookup is None and isinstance(feedback_logs, dict):
            fb_value_map: Dict[Tuple[int, str], str] = {}
            for col_k, iters in feedback_logs.items():
                for it in iters:
                    for smp in it.get("samples", []):
                        r_i = smp.get("row_idx")
                        if isinstance(r_i, int) and "corrected_value" in smp:
                            fb_value_map[(r_i, col_k)] = str(smp["corrected_value"])
            if fb_value_map:
                clean_lookup = lambda r_idx, col_name: fb_value_map.get(
                    (r_idx, col_name), str(dirty_table.at[r_idx, col_name])
                )
    elif clean_lookup is not None and human_repair_num > 0:
        if bool(cfg.get("use_stats_selection", False)):
            stats_feat = calc_stasts(dirty_table)
            representative_tuples_list = select_representative_tuples(
                embeddings_matrix, stats_feat, detection_int, human_repair_num
            )
        else:
            representative_tuples_list = select_representative_tuples_old(
                embeddings_matrix, detection_int, human_repair_num, random_state=random_state
            )
    else:
        representative_tuples_list = []

    corrections = dirty_table.copy()
    dirty_data_human_repaired = dirty_table.copy()
    detection_human_repaired = detection_int.copy()

    if representative_tuples_list and clean_lookup is not None:
        for r_idx in representative_tuples_list:
            for c_name in header:
                gt_val = clean_lookup(r_idx, c_name)
                dirty_data_human_repaired.at[r_idx, c_name] = gt_val
                corrections.at[r_idx, c_name] = gt_val
            detection_human_repaired.iloc[r_idx] = 0

        dirty_data_only_repaired = dirty_data_human_repaired.iloc[representative_tuples_list].copy()
        emb_repaired_flat = encoder.encode_texts(dirty_data_only_repaired.values.flatten().tolist())
        embeddings_matrix_only_repaired = emb_repaired_flat.reshape(
            len(representative_tuples_list), column_count, emb_dim
        )
    else:
        dirty_data_only_repaired = dirty_table.iloc[[]].copy()
        embeddings_matrix_only_repaired = np.empty((0, column_count, emb_dim), dtype=np.float32)

    # Short-circuit cleanly if 0 error cells remain
    if int(detection_human_repaired.to_numpy().sum()) == 0:
        final_df = _restore_output_dataframe(dirty_df, dirty_table, corrections)
        return {
            "corrected_df": final_df,
            "detection_mask": detection_int.astype(bool),
            "feedback_logs": feedback_logs or {},
            "detection_rules": detection_rules,
            "codes": {},
            "fds": {},
            "logs": [],
            "representative_tuples": representative_tuples_list,
            "dirty_data_human_repaired": dirty_data_human_repaired,
            "elapsed_seconds": time.time() - t0,
            "token_usage": tracker.to_dict(),
        }

    # 3. Load prompt templates & configure LLMs
    prompt_dir = cfg.get("prompt_dir") or default_prompt_dir()
    sys_ec, human_ec = load_prompts(
        os.path.join(prompt_dir, "SystemMessage_EC.txt"),
        os.path.join(prompt_dir, "HumanMessage_EC.txt"),
    )
    sys_cot, human_cot_large, human_cot_small = load_prompts(
        os.path.join(prompt_dir, "SystemMessage_CoT_with_error_type.txt"),
        os.path.join(prompt_dir, "HumanMessage_CoT_large.txt"),
        os.path.join(prompt_dir, "HumanMessage_CoT_small.txt"),
    )
    sys_code_gen, human_code_gen = load_prompts(
        os.path.join(prompt_dir, "SystemMessage_code_generation.txt"),
        os.path.join(prompt_dir, "HumanMessage_code_generation.txt"),
    )
    sys_fd_gen, human_fd_gen = load_prompts(
        os.path.join(prompt_dir, "SystemMessage_fd_generation.txt"),
        os.path.join(prompt_dir, "HumanMessage_fd_generation.txt"),
    )
    general_examples_ec_str = load_examples(os.path.join(prompt_dir, "general_examples_EC.txt"))
    general_examples_cot_str = load_examples(os.path.join(prompt_dir, "examples_CoT_with_error_type.txt"))
    format_instructions = get_ec_format_instructions()

    prompts_bundle = {
        "sys_EC": sys_ec,
        "human_EC": human_ec,
        "sys_CoT": sys_cot,
        "human_CoT_large": human_cot_large,
        "human_CoT_small": human_cot_small,
        "sys_code_generation": sys_code_gen,
        "human_code_generation": human_code_gen,
        "sys_fd_generation": sys_fd_gen,
        "human_fd_generation": human_fd_gen,
        "general_examples_EC_str": general_examples_ec_str,
        "general_examples_CoT_str": general_examples_cot_str,
    }

    api_key, base_url = resolve_api_credentials(cfg.get("api_key"), cfg.get("base_url"))
    base_model = resolve_default_model_name(cfg.get("model_name"))
    llm_cfg = {
        "api_key": api_key,
        "base_url": base_url,
        "model_ec": cfg.get("model_name_ec") or base_model,
        "model_cot": cfg.get("model_name_cot") or base_model,
        "model_code": cfg.get("model_name_code") or base_model,
        "model_fd": cfg.get("model_name_fd") or base_model,
        "temp_ec": float(cfg.get("temperature_ec", 0.5)),
        "temp_cot": float(cfg.get("temperature_cot", 0.0)),
        "temp_code": float(cfg.get("temperature_code", 0.5)),
        "temp_fd": float(cfg.get("temperature_fd", 0.5)),
        "max_retries": int(cfg.get("max_retries", 3)),
        "request_timeout": float(cfg.get("request_timeout", 180.0)),
        "llm_callable": cfg.get("llm_callable"),
        "verbose": verbose,
        "token_tracker": tracker,
    }

    mi_threshold = float(cfg.get("mi_threshold", 0.5))
    use_faiss = bool(cfg.get("use_faiss", True))
    max_workers = max(1, int(cfg.get("max_workers", 8)))

    # 4. Build per-column retrievers & generate Auto-CoT examples
    retriever_dict: Dict[str, Any] = {}
    indices_dict: Dict[str, np.ndarray] = {}
    coe_dict: Dict[str, np.ndarray] = {}
    dataset_specific_examples: Dict[str, str] = {}
    representative_error_info: Dict[str, Dict[int, Dict[str, Any]]] = {}

    error_columns = [col for col in header if int(detection_int[col].sum()) > 0]
    for column in error_columns:
        retriever, indices, coe = build_retriever_for_column(
            dirty_data=dirty_table,
            detection=detection_int,
            vectors_matrix=embeddings_matrix,
            target_column=column,
            encoder=encoder,
            mi_threshold=mi_threshold,
            use_faiss=use_faiss,
        )
        retriever_dict[column] = retriever
        indices_dict[column] = indices
        coe_dict[column] = coe

    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(error_columns)))) as executor:
        fut_map = {}
        for column in error_columns:
            col_repair_rows = (
                feedback_dirty_by_col.get(column, [])
                if feedback_dirty_by_col is not None
                else representative_tuples_list
            )
            fut = executor.submit(
                _generate_auto_cot_for_column,
                col_repair_rows,
                column,
                dirty_table,
                clean_lookup,
                detection_int,
                detection_human_repaired,
                embeddings_matrix,
                retriever_dict[column],
                coe_dict[column],
                indices_dict[column],
                prompts_bundle,
                llm_cfg,
            )
            fut_map[fut] = column
        for fut in as_completed(fut_map):
            col = fut_map[fut]
            err_info_c, ex_str_c = fut.result()
            representative_error_info[col] = err_info_c
            dataset_specific_examples[col] = ex_str_c

    # 5. Integrate sampled clean rows & synthesize Python repair code / Functional Dependencies
    if detected_clean_sample_rows is not None:
        rep_clean_data = dirty_table.iloc[detected_clean_sample_rows]
    elif human_repair_num > 0:
        clean_row_mask = (detection_int.sum(axis=1) == 0).to_numpy()
        if clean_row_mask.any():
            filt_emb = embeddings_matrix[clean_row_mask]
            m_c = len(filt_emb)
            eff_c = min(human_repair_num, m_c)
            km = MiniBatchKMeans(n_clusters=eff_c, random_state=random_state, n_init=3)
            c_labels = km.fit_predict(filt_emb.reshape(m_c, -1))
            orig_c_idx = np.where(clean_row_mask)[0]
            rng = np.random.RandomState(random_state)
            sel_c = [
                int(orig_c_idx[rng.choice(np.where(c_labels == cid)[0])])
                for cid in range(eff_c)
                if np.any(c_labels == cid)
            ]
            rep_clean_data = dirty_table.iloc[sel_c]
        else:
            rep_clean_data = pd.DataFrame()
    else:
        rep_clean_data = pd.DataFrame()

    rep_data_info = copy.deepcopy(representative_error_info)
    if not rep_clean_data.empty:
        for column in error_columns:
            rep_data_info.setdefault(column, {})
            for r_pos in range(len(rep_clean_data)):
                row_s = rep_clean_data.iloc[r_pos]
                r_name = int(row_s.name)
                if int(detection_int.at[r_name, column]) != 0 or r_name in rep_data_info[column]:
                    continue
                rep_data_info[column][r_name] = {
                    "dirty_tuple": row_s.to_dict(),
                    "dirty_value": row_s[column],
                    "error_analysis": "This is a clean value that does not need correction.",
                    "ground_truth": row_s[column],
                    "error_type": "clean",
                }

    codes: Dict[str, str] = {}
    fds: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(error_columns)))) as executor:
        fut_to_kind: Dict[Any, Tuple[str, str]] = {}
        for column in error_columns:
            col_errors = representative_error_info.get(column, {})
            non_clean_errors = [e for e in col_errors.values() if e.get("error_type") != "clean"]
            if not non_clean_errors:
                continue
            formatting_issue = all(e.get("error_type") == "Formatting Issue" for e in non_clean_errors)
            tr_split, _ = train_val_split(rep_data_info[column])
            if not tr_split:
                tr_split = dict(rep_data_info[column])
            if formatting_issue:
                fut = executor.submit(_generate_repair_code_for_column, tr_split, column, prompts_bundle, llm_cfg)
                fut_to_kind[fut] = ("code", column)
            else:
                fut = executor.submit(_generate_fd_for_column, tr_split, column, prompts_bundle, llm_cfg)
                fut_to_kind[fut] = ("fd", column)

        for fut in as_completed(fut_to_kind):
            kind, col = fut_to_kind[fut]
            res_val = fut.result()
            if res_val is not None:
                if kind == "code":
                    codes[col] = res_val
                else:
                    fds[col] = res_val

    for col, code_str in codes.items():
        evaluate_and_apply_repair_code(
            code_str,
            rep_data_info.get(col, {}),
            col,
            detection_human_repaired,
            corrections,
            verbose=verbose,
        )
    for col, fd_obj in fds.items():
        evaluate_and_apply_fd(
            fd_obj,
            rep_data_info.get(col, {}),
            col,
            dirty_data_human_repaired,
            detection_human_repaired,
            corrections,
            verbose=verbose,
        )

    # 6. Mark cells already repaired by code / FD, update retrievers, and repair remaining errors via LLM4EC
    detection_remaining = detection_human_repaired.copy()
    already_fixed_mask = dirty_data_human_repaired.ne(corrections)
    detection_remaining[already_fixed_mask] = 0

    if representative_tuples_list and len(dirty_data_only_repaired) > 0:
        rep_ids = [str(i) for i in representative_tuples_list]
        rep_meta = [{"index": i} for i in representative_tuples_list]
        repaired_texts = dirty_data_only_repaired.values.tolist()
        for column in error_columns:
            if int(detection_remaining[column].sum()) <= 0:
                continue
            col_indices = indices_dict[column]
            emb_sub = embeddings_matrix_only_repaired[:, col_indices, :]
            txt_sub = [[row[c] for c in col_indices] for row in repaired_texts]
            hdr_sub = [header[c] for c in col_indices]
            fmt_rows = [format_row(r, hdr_sub) for r in txt_sub]
            paired = [(t, v.flatten().tolist()) for t, v in zip(fmt_rows, emb_sub)]
            retriever_dict[column].delete(rep_ids)
            retriever_dict[column].add_embeddings(text_embeddings=paired, metadatas=rep_meta, ids=rep_ids)

    retrieved_tuples: Dict[str, Dict[int, str]] = {}
    for column in error_columns:
        if int(detection_remaining[column].sum()) <= 0:
            continue
        retriever = retriever_dict[column]
        col_indices = indices_dict[column]
        coe = coe_dict[column]
        det_sub = detection_human_repaired.iloc[:, col_indices]
        col_det_arr = detection_human_repaired[column].to_numpy()
        col_sums_arr = det_sub.to_numpy().sum(axis=1)
        retrieved_tuples[column] = {}
        for r_idx in range(row_count):
            if int(detection_remaining.at[r_idx, column]) == 1:
                retrieved_tuples[column][r_idx] = _retrieve_top_clean_context(
                    row_idx=r_idx,
                    indices=col_indices,
                    coe=coe,
                    embeddings_matrix=embeddings_matrix,
                    detection_filtered=det_sub,
                    retriever=retriever,
                    column_detection=col_det_arr,
                    column_sums=col_sums_arr,
                )

    logs: List[Dict[str, Any]] = []
    log_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        cell_futures = []
        for col_idx, column in enumerate(header):
            if column not in error_columns or int(detection_remaining[column].sum()) <= 0:
                continue
            sys_ec_rendered = render_prompt_template(
                sys_ec,
                {
                    "general_examples": general_examples_ec_str,
                    "dataset_specific_examples": dataset_specific_examples.get(column, ""),
                },
            )
            for r_idx in range(row_count):
                if int(detection_remaining.at[r_idx, column]) == 1:
                    d_tuple = dirty_data_human_repaired.iloc[r_idx]
                    d_val = str(dirty_data_human_repaired.at[r_idx, column])
                    rel_ctx = retrieved_tuples.get(column, {}).get(r_idx, " ")
                    cell_futures.append(
                        executor.submit(
                            _repair_single_cell_with_llm,
                            d_tuple,
                            header,
                            column,
                            d_val,
                            r_idx,
                            col_idx,
                            indices_dict[column],
                            rel_ctx,
                            sys_ec_rendered,
                            human_ec,
                            format_instructions,
                            llm_cfg,
                        )
                    )

        total_cell_tasks = len(cell_futures)
        if verbose and total_cell_tasks > 0:
            print(f"[ZeroDC] Repairing {total_cell_tasks} remaining error cells via LLM (workers={max_workers})...", flush=True)
        done_cnt = 0
        for fut in as_completed(cell_futures):
            r_i, c_i, fixed_val, log_item = fut.result()
            corrections.iat[r_i, c_i] = str(fixed_val)
            with log_lock:
                logs.append(log_item)
            done_cnt += 1
            if verbose and (done_cnt % 250 == 0 or done_cnt == total_cell_tasks):
                print(
                    f"[ZeroDC] LLM cell repair progress: {done_cnt}/{total_cell_tasks} "
                    f"({time.time() - t0:.1f}s, tokens={tracker.to_dict()['total']})",
                    flush=True,
                )

    logs.sort(key=lambda item: (int(item.get("row_idx", 0)), str(item.get("column", ""))))
    final_df = _restore_output_dataframe(dirty_df, dirty_table, corrections)

    return {
        "corrected_df": final_df,
        "detection_mask": detection_int.astype(bool),
        "feedback_logs": feedback_logs or {},
        "detection_rules": detection_rules,
        "codes": codes,
        "fds": fds,
        "logs": logs,
        "representative_tuples": representative_tuples_list,
        "dirty_data_human_repaired": dirty_data_human_repaired,
        "elapsed_seconds": time.time() - t0,
        "token_usage": tracker.to_dict(),
    }


def _restore_output_dataframe(
    original_dirty_df: pd.DataFrame,
    normalized_dirty_df: pd.DataFrame,
    corrections_norm_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return repaired DataFrame aligned with `original_dirty_df` index/columns."""
    result = original_dirty_df.copy()
    had_na = original_dirty_df.isna().to_numpy()
    changed = corrections_norm_df.to_numpy() != normalized_dirty_df.to_numpy()

    for col_idx, col_name in enumerate(original_dirty_df.columns):
        col_changed = changed[:, col_idx]
        if not col_changed.any():
            continue
        # Convert column to object if string repairs are being written into a non-object column
        if not pd.api.types.is_object_dtype(result[col_name]) and not pd.api.types.is_string_dtype(result[col_name]):
            result[col_name] = result[col_name].astype(object)
        for row_idx in np.where(col_changed)[0]:
            new_val = corrections_norm_df.iat[int(row_idx), col_idx]
            if new_val == "null" and had_na[int(row_idx), col_idx]:
                result.iat[int(row_idx), col_idx] = np.nan
            else:
                result.iat[int(row_idx), col_idx] = new_val
    return result
