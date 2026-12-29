# -*- coding: utf-8 -*-
"""Core implementation modules for ZeroDC Error Detection.

Reference:
    Official Repository: https://github.com/YangChen32768/ZeroDC (`detection.py`)

Preserves strict algorithmic fidelity to `YangChen32768/ZeroDC/detection.py`
(cell-level SentenceTransformer embeddings, per-column K-Means center/outlier
sampling, normalized Mutual Information column filtering `normMI >= 0.5`,
conservative Python `fun1(df)` rule synthesis, and 5-round active diverse +
suspicious-clean human-feedback rule refinement), while fixing hardcoded
plaintext API keys, ONNX backend incompatibilities with SentenceTransformer 2.x,
thread-unsafe module globals, and missing-oracle graceful fallback.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import threading
import traceback
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score

try:
    import torch

    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    torch = None  # type: ignore
    TORCH_AVAILABLE = False


# =============================================================================
# 1. Device, Credentials & Prompt Helpers
# =============================================================================

def is_cuda_usable() -> bool:
    if not TORCH_AVAILABLE:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if not torch.cuda.is_available():
            return False
        try:
            probe = torch.zeros(1, device="cuda") + 1.0
            _ = float(probe.item())
            return True
        except Exception:
            return False


def resolve_torch_device(device: Optional[str] = None) -> str:
    if not TORCH_AVAILABLE:
        return "cpu"
    if device is None:
        return "cuda" if is_cuda_usable() else "cpu"
    if str(device).startswith("cuda") and not is_cuda_usable():
        return "cpu"
    return str(device)


def resolve_api_credentials(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve OpenAI-compatible API key and base_url from args, environment, or shell rc."""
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


def resolve_default_model_name(model_name: Optional[str] = None) -> str:
    if model_name:
        return str(model_name)
    for env_var in ("ZERODC_MODEL", "FORESTED_MODEL", "ZEROED_MODEL", "OPENAI_MODEL"):
        val = os.environ.get(env_var)
        if val:
            return val
    return "gpt-5.6-terra"


def default_prompt_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, "../correction/ZeroDC_prompts")),
        os.path.abspath(os.path.join(here, "ZeroDC_prompts")),
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p
    return candidates[0]


def default_embedding_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.abspath(os.path.join(here, "../correction/all-MiniLM-L6-v2")),
        os.path.abspath(os.path.join(here, "../../refer/ZeroEC/all-MiniLM-L6-v2")),
    ]
    for p in candidates:
        if os.path.isdir(p):
            return p
    return "sentence-transformers/all-MiniLM-L6-v2"


def load_prompts(*file_paths: str) -> Tuple[str, ...]:
    contents: List[str] = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            contents.append(f.read())
    return tuple(contents)


def render_prompt_template(template: str, variables: Dict[str, Any]) -> str:
    """Render LangChain-style prompt template (`{{` / `}}` literal braces, `{var}` substitution)."""
    l_tok = "\x00__LC_LBRACE__\x00"
    r_tok = "\x00__LC_RBRACE__\x00"
    text = template.replace("{{", l_tok).replace("}}", r_tok)

    def _repl(match: re.Match) -> str:
        key = match.group(1)
        if key in variables:
            return str(variables[key])
        return match.group(0)

    text = re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", _repl, text)
    return text.replace(l_tok, "{").replace(r_tok, "}")


def strip_thinking_tags(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()


class TokenUsageTracker:
    """Thread-safe accumulator for prompt (input), completion (output), and total LLM tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

    def add(self, prompt: int = 0, completion: int = 0, total: Optional[int] = None) -> None:
        p = int(prompt or 0)
        c = int(completion or 0)
        t = int(total) if total is not None and int(total) > 0 else (p + c)
        with self._lock:
            self.prompt_tokens += p
            self.completion_tokens += c
            self.total_tokens += t
            self.llm_calls += 1

    def merge_dict(self, usage: Optional[Dict[str, int]]) -> None:
        if not usage:
            return
        with self._lock:
            self.prompt_tokens += int(usage.get("prompt", 0) or 0)
            self.completion_tokens += int(usage.get("completion", 0) or 0)
            self.total_tokens += int(usage.get("total", 0) or 0)
            self.llm_calls += int(usage.get("llm_calls", 0) or 0)

    def to_dict(self) -> Dict[str, int]:
        with self._lock:
            return {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
                "total": self.total_tokens,
                "llm_calls": self.llm_calls,
            }


_CLIENT_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE: Dict[Tuple[str, str, float], Any] = {}


def _get_openai_client(api_key: str, base_url: str, request_timeout: float) -> Any:
    from openai import OpenAI

    key = (str(api_key), str(base_url), float(request_timeout))
    with _CLIENT_CACHE_LOCK:
        cached = _CLIENT_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            import httpx

            http_client = httpx.Client(
                timeout=float(request_timeout),
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            )
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=float(request_timeout),
                max_retries=3,
                http_client=http_client,
            )
        except Exception:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=float(request_timeout),
                max_retries=3,
            )
        _CLIENT_CACHE[key] = client
        return client


def invoke_chat_llm(
    system_prompt: str,
    human_prompt: str,
    model_name: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.0,
    request_timeout: float = 180.0,
    llm_callable: Optional[Callable[[str, str], str]] = None,
    token_tracker: Optional[TokenUsageTracker] = None,
) -> str:
    """Invoke OpenAI-compatible chat model (or injected `llm_callable` for offline tests)."""
    if llm_callable is not None:
        out = strip_thinking_tags(str(llm_callable(system_prompt, human_prompt)))
        if token_tracker is not None:
            token_tracker.add(0, 0, 0)
        return out

    try:
        client = _get_openai_client(api_key=api_key, base_url=base_url, request_timeout=float(request_timeout))
        messages = []
        if system_prompt and human_prompt:
            messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": human_prompt})
        elif human_prompt:
            messages.append({"role": "user", "content": human_prompt})
        elif system_prompt:
            messages.append({"role": "user", "content": system_prompt})
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=float(temperature),
        )
        if token_tracker is not None:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                t_tok = int(getattr(usage, "total_tokens", 0) or (p_tok + c_tok))
                token_tracker.add(p_tok, c_tok, t_tok)
            else:
                token_tracker.add(0, 0, 0)
        content = resp.choices[0].message.content or ""
        return strip_thinking_tags(content)
    except ImportError:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model_name=model_name,
            openai_api_base=base_url,
            openai_api_key=api_key,
            temperature=float(temperature),
            request_timeout=float(request_timeout),
            max_retries=2,
        )
        msgs = []
        if system_prompt:
            msgs.append(SystemMessage(content=system_prompt))
        if human_prompt:
            msgs.append(HumanMessage(content=human_prompt))
        ai_msg = llm.invoke(msgs)
        if token_tracker is not None:
            meta = getattr(ai_msg, "response_metadata", {}) or {}
            tu = meta.get("token_usage", {}) or {}
            token_tracker.add(
                int(tu.get("prompt_tokens", 0) or 0),
                int(tu.get("completion_tokens", 0) or 0),
                int(tu.get("total_tokens", 0) or 0),
            )
        return strip_thinking_tags(str(ai_msg.content))


# =============================================================================
# 2. Embedding & Preprocessing Helpers
# =============================================================================

def normalize_table_df(df: pd.DataFrame) -> pd.DataFrame:
    """Convert DataFrame to string representation with NaNs mapped to `'null'` (matching `detection.py`)."""
    out = df.copy()
    out = out.where(out.notna(), "null")
    return out.astype(str).reset_index(drop=True)


class CellEmbeddingEncoder:
    """Wrapper around SentenceTransformer('all-MiniLM-L6-v2') or custom embedder."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 64,
        custom_embedder: Optional[Any] = None,
    ):
        self.model_path = model_path or default_embedding_model_path()
        self.device = resolve_torch_device(device)
        self.batch_size = int(batch_size)
        self._custom = custom_embedder
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._custom is not None or self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_path, device=self.device)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        text_list = [str(t) for t in texts]
        if len(text_list) == 0:
            return np.zeros((0, 384), dtype=np.float32)

        if self._custom is not None:
            if callable(self._custom):
                arr = np.asarray(self._custom(text_list), dtype=np.float32)
            elif hasattr(self._custom, "embed_documents"):
                arr = np.asarray(self._custom.embed_documents(text_list), dtype=np.float32)
            elif hasattr(self._custom, "encode"):
                arr = np.asarray(self._custom.encode(text_list), dtype=np.float32)
            else:
                raise TypeError("Unsupported custom_embedder; provide callable or object with encode/embed_documents.")
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms < 1e-12, 1.0, norms)
            return (arr / norms).astype(np.float32)

        self._ensure_loaded()
        return np.asarray(
            self._model.encode(
                text_list,
                normalize_embeddings=True,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    def embed_table(self, table_df: pd.DataFrame) -> Tuple[np.ndarray, int]:
        n_rows, n_cols = table_df.shape
        flat_texts = table_df.values.flatten().tolist()
        embeddings = self.encode_texts(flat_texts)
        dim = int(embeddings.shape[1]) if embeddings.ndim == 2 and len(embeddings) > 0 else 384
        return embeddings.reshape(n_rows, n_cols, dim), dim


# =============================================================================
# 3. Sampling, Clustering, Mutual Information & Rule Validation (`detection.py`)
# =============================================================================

def random_sample(dirty_table: pd.DataFrame, tuple_num: int) -> List[int]:
    return dirty_table.sample(n=min(tuple_num, len(dirty_table))).index.tolist()


def cluster_by_tuple_sample(embeddings_matrix: np.ndarray, cluster_num: int) -> Tuple[List[int], List[int]]:
    embeddings_matrix_tuple = embeddings_matrix.reshape(len(embeddings_matrix), -1)
    if len(embeddings_matrix_tuple) == 0:
        return [], []
    distinct_count = len(np.unique(embeddings_matrix_tuple, axis=0))
    eff_k = max(1, min(int(cluster_num), len(embeddings_matrix_tuple), distinct_count))
    kmeans = KMeans(n_clusters=eff_k, random_state=0, n_init=10).fit(embeddings_matrix_tuple)
    centroids = kmeans.cluster_centers_
    labels = kmeans.labels_

    outlier_scores = []
    for i in range(len(embeddings_matrix)):
        cid = labels[i]
        dist = float(np.linalg.norm(embeddings_matrix_tuple[i] - centroids[cid]))
        outlier_scores.append((i, cid, dist))

    most_outlier_indices: List[int] = []
    center_indices: List[int] = []
    for cid in range(len(centroids)):
        cluster_samples = [(idx, dist) for idx, c_id, dist in outlier_scores if c_id == cid]
        if cluster_samples:
            most_outlier_indices.append(max(cluster_samples, key=lambda x: x[1])[0])
            center_indices.append(min(cluster_samples, key=lambda x: x[1])[0])

    return most_outlier_indices, center_indices


def cluster_by_cell_sample_kmeans(embeddings_matrix: np.ndarray, col_idx: int) -> Tuple[List[int], List[int]]:
    col_embeddings = embeddings_matrix[:, col_idx, :]
    embeddings_matrix_cell = col_embeddings.reshape(len(col_embeddings), -1)
    if len(embeddings_matrix_cell) == 0:
        return [], []

    distinct_embedding_count = len(np.unique(embeddings_matrix_cell, axis=0))
    optimal_k = max(1, min(10, len(embeddings_matrix_cell), distinct_embedding_count))
    kmeans = KMeans(n_clusters=optimal_k, random_state=0, n_init=10).fit(embeddings_matrix_cell)
    centroids = kmeans.cluster_centers_
    labels = kmeans.labels_

    most_outlier_indices: List[int] = []
    center_indices: List[int] = []
    outlier_scores = []

    for i in range(len(embeddings_matrix_cell)):
        cluster_id = labels[i]
        distance = float(np.linalg.norm(embeddings_matrix_cell[i] - centroids[cluster_id]))
        outlier_scores.append((i, cluster_id, distance))

    for cluster_id in range(len(centroids)):
        cluster_samples = [(idx, dist) for idx, cid, dist in outlier_scores if cid == cluster_id]
        if cluster_samples:
            most_outlier_indices.append(max(cluster_samples, key=lambda x: x[1])[0])
            center_indices.append(min(cluster_samples, key=lambda x: x[1])[0])

    return most_outlier_indices, center_indices


def calc_mi_2(df: pd.DataFrame, target_column: str) -> List[float]:
    def calculate_mi_optimized(column: str, target_col: str, table: pd.DataFrame) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            if column == target_col:
                return float(mutual_info_score(table[target_col], table[column]))
            count = table.groupby([target_col, column])[target_col].transform("size")
            filtered_df = table[count >= 2]
            if filtered_df.empty:
                return 0.0
            a_s = filtered_df[target_col].reset_index(drop=True)
            b_s = filtered_df[column].reset_index(drop=True)
            return float(mutual_info_score(a_s, b_s))

    mutual_info_list = [calculate_mi_optimized(col, target_column, df) for col in df.columns]
    max_mutual_info = max(mutual_info_list) if mutual_info_list else 0.0
    return [mi / max_mutual_info if max_mutual_info != 0 else 0.0 for mi in mutual_info_list]


def _normalize_generated_code(code_string: str) -> str:
    code_string = re.sub(r"^```python\s*", "", code_string.strip())
    code_string = re.sub(r"^```\s*", "", code_string)
    code_string = re.sub(r"\s*```$", "", code_string)
    return code_string.replace("\\r\\n", "\n").replace("\\n", "\n")


def _validate_rule_dict(result: dict) -> Dict[str, str]:
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object, got {type(result).__name__}")

    normalized_rules: Dict[str, str] = {}
    for rule_number, (key, code_string) in enumerate(result.items(), start=1):
        expected_key = f"fun{rule_number}"
        if key != expected_key:
            raise ValueError(f"Expected rule key '{expected_key}', got '{key}'")
        if not isinstance(code_string, str):
            raise ValueError(f"Rule '{key}' must contain Python source code")

        code_string = _normalize_generated_code(code_string)
        try:
            tree = ast.parse(code_string)
        except SyntaxError as exc:
            raise ValueError(f"Rule '{key}' has invalid Python syntax: {exc}") from exc

        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        if len(functions) != 1 or functions[0].name != key:
            raise ValueError(f"Rule '{key}' must define exactly one function named '{key}'")

        function_args = functions[0].args
        positional_args = function_args.posonlyargs + function_args.args
        if (
            len(positional_args) != 1
            or positional_args[0].arg != "df"
            or function_args.vararg is not None
            or function_args.kwarg is not None
        ):
            raise ValueError(f"Rule '{key}' must accept exactly one argument named 'df'")
        if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)):
            raise ValueError(f"Rule '{key}' must not contain imports")

        normalized_rules[key] = code_string

    return normalized_rules


def parse_rule_response(raw_result: str) -> Dict[str, str]:
    raw_result = strip_thinking_tags(raw_result)
    if not raw_result or not raw_result.strip():
        raise ValueError("Empty response from LLM")

    candidates = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_result, flags=re.IGNORECASE)
    stripped_result = raw_result.strip()
    candidates.append(stripped_result)

    first_brace = stripped_result.find("{")
    last_brace = stripped_result.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(stripped_result[first_brace : last_brace + 1])

    last_error: Optional[Exception] = None
    seen_candidates = set()
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or candidate in seen_candidates:
            continue
        seen_candidates.add(candidate)

        for parser in (json.loads, ast.literal_eval):
            try:
                return _validate_rule_dict(parser(candidate))
            except (ValueError, SyntaxError, TypeError) as exc:
                last_error = exc

    raise ValueError(f"Could not parse valid rules: {last_error}")


def find_defined_function_name(code_string: str) -> Optional[str]:
    try:
        tree = ast.parse(code_string)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                return node.name
        return None
    except SyntaxError:
        return None


def run_dynamic_checker(code_string: str, df: pd.DataFrame, rule_name: Optional[str] = None) -> pd.Series:
    default_result = pd.Series([False] * len(df), index=df.index)
    rule_label = f" '{rule_name}'" if rule_name else ""

    code_string = _normalize_generated_code(code_string)

    def fix_quotes(match: re.Match) -> str:
        content = match.group(1)
        if "'" in content and '"' not in content:
            return 'r"' + content + '"'
        return match.group(0)

    try:
        code_string = re.sub(r"r'([^']*)'", fix_quotes, code_string)
    except Exception:
        pass

    code_string = code_string.replace(r"r'[^a-zA-Z '\'']'", r"r\"[^a-zA-Z '']\"")
    code_string = code_string.replace(r"r'[^a-zA-Z \'\']'", r"r\"[^a-zA-Z '']\"")

    function_name = find_defined_function_name(code_string)
    if not function_name:
        return default_result

    execution_namespace: Dict[str, Any] = {"pd": pd, "np": np, "re": re}
    try:
        exec(code_string, execution_namespace, execution_namespace)
        checker_function = execution_namespace.get(function_name)
        if not callable(checker_function):
            return default_result
        results = checker_function(df)
        if not isinstance(results, pd.Series):
            results = pd.Series(results, index=df.index)
        if len(results) != len(df):
            return default_result
        return results.fillna(False).astype(bool)
    except Exception as exc:
        if rule_label:
            print(f"[ZeroDC] Skipping rule{rule_label}: {exc}")
        return default_result


def evaluate_rule_set(current_rules: Dict[str, str], dirty_table: pd.DataFrame, col_name: str) -> Dict[str, np.ndarray]:
    rule_keys = [f"fun{i + 1}" for i in range(len(current_rules))]
    single_rule_results: List[np.ndarray] = []
    total_rule_result = np.zeros(len(dirty_table), dtype=bool)

    for key in rule_keys:
        if key not in current_rules:
            continue
        result = run_dynamic_checker(current_rules[key], dirty_table, f"{col_name}.{key}").to_numpy(dtype=bool)
        single_rule_results.append(result)
        total_rule_result |= result

    if single_rule_results:
        single_rule_array = np.array(single_rule_results, dtype=bool)
    else:
        single_rule_array = np.empty((0, len(dirty_table)), dtype=bool)

    return {
        "single_rule": single_rule_array,
        "total_rule": total_rule_result,
    }


def calculate_detection_metrics(prediction: Any, ground_truth: Any) -> Dict[str, Union[int, float]]:
    prediction_bool = np.asarray(prediction, dtype=bool)
    ground_truth_bool = np.asarray(ground_truth, dtype=bool)
    if prediction_bool.shape != ground_truth_bool.shape:
        raise ValueError(
            f"Prediction shape {prediction_bool.shape} does not match "
            f"ground-truth shape {ground_truth_bool.shape}"
        )

    tp = int(np.count_nonzero(prediction_bool & ground_truth_bool))
    fp = int(np.count_nonzero(prediction_bool & ~ground_truth_bool))
    tn = int(np.count_nonzero(~prediction_bool & ~ground_truth_bool))
    fn = int(np.count_nonzero(~prediction_bool & ground_truth_bool))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1_score),
    }


# =============================================================================
# 4. Active Learning Sampling Strategies (`detection.py` Module 5)
# =============================================================================

def select_diverse_indices(
    candidate_indices: Sequence[int],
    checked_indices: Sequence[int],
    dirty_table: pd.DataFrame,
    embeddings_matrix: np.ndarray,
    col_idx: int,
    col_name: str,
    sample_num: int,
) -> List[int]:
    if len(candidate_indices) == 0 or sample_num <= 0:
        return []

    checked_set = set(int(i) for i in checked_indices)
    checked_values = {dirty_table.iloc[idx, col_idx] for idx in checked_set if 0 <= idx < len(dirty_table)}
    available_indices = [
        int(idx)
        for idx in candidate_indices
        if int(idx) not in checked_set and dirty_table.iloc[int(idx), col_idx] not in checked_values
    ]
    if not available_indices:
        available_indices = [int(idx) for idx in candidate_indices if int(idx) not in checked_set]
    if not available_indices:
        return []

    selected: List[int] = []
    candidate_embeddings = embeddings_matrix[available_indices, col_idx, :]
    selected_reference_indices = [idx for idx in checked_set if 0 <= idx < len(dirty_table)]

    for _ in range(min(sample_num, len(available_indices))):
        if selected_reference_indices or selected:
            reference_indices = selected_reference_indices + selected
            reference_embeddings = embeddings_matrix[reference_indices, col_idx, :]
            distances = np.linalg.norm(candidate_embeddings[:, None, :] - reference_embeddings[None, :, :], axis=2)
            scores = distances.min(axis=1)
        else:
            centroid = candidate_embeddings.mean(axis=0)
            scores = np.linalg.norm(candidate_embeddings - centroid, axis=1)

        best_pos = int(np.argmax(scores))
        selected.append(available_indices.pop(best_pos))
        candidate_embeddings = np.delete(candidate_embeddings, best_pos, axis=0)
        if len(available_indices) == 0:
            break

    return selected


def select_suspicious_clean_indices(
    candidate_indices: Sequence[int],
    checked_indices: Sequence[int],
    dirty_table: pd.DataFrame,
    embeddings_matrix: np.ndarray,
    col_idx: int,
    sample_num: int,
) -> List[int]:
    if len(candidate_indices) == 0 or sample_num <= 0:
        return []

    checked_set = set(int(i) for i in checked_indices)
    checked_values = {dirty_table.iloc[idx, col_idx] for idx in checked_set if 0 <= idx < len(dirty_table)}
    available_indices = [
        int(idx)
        for idx in candidate_indices
        if int(idx) not in checked_set and dirty_table.iloc[int(idx), col_idx] not in checked_values
    ]
    if not available_indices:
        available_indices = [int(idx) for idx in candidate_indices if int(idx) not in checked_set]
    if not available_indices:
        return []

    all_values = dirty_table.iloc[:, col_idx].astype(str).str.lower()
    char_counts: Dict[str, int] = {}
    for value in all_values:
        for char in set(value):
            if char.isalnum():
                char_counts[char] = char_counts.get(char, 0) + 1

    candidate_embeddings = embeddings_matrix[available_indices, col_idx, :]
    selected_reference_indices = [idx for idx in checked_set if 0 <= idx < len(dirty_table)]
    selected: List[int] = []

    for _ in range(min(sample_num, len(available_indices))):
        if selected_reference_indices or selected:
            reference_indices = selected_reference_indices + selected
            reference_embeddings = embeddings_matrix[reference_indices, col_idx, :]
            distances = np.linalg.norm(candidate_embeddings[:, None, :] - reference_embeddings[None, :, :], axis=2)
            diversity_scores = distances.min(axis=1)
        else:
            centroid = candidate_embeddings.mean(axis=0)
            diversity_scores = np.linalg.norm(candidate_embeddings - centroid, axis=1)

        artifact_scores_list = []
        for idx in available_indices:
            value = str(dirty_table.iloc[idx, col_idx]).lower()
            chars = [char for char in set(value) if char.isalnum()]
            rarity = max(1.0 / char_counts.get(char, 1) for char in chars) if chars else 0.0
            bonus = 0.0
            if "x" in value:
                bonus += 0.5
            if re.search(r"[a-z]x[a-z]", value):
                bonus += 0.5
            if re.search(r"\d+x|x\d", value):
                bonus += 0.5
            if "xx" in value:
                bonus += 0.5
            artifact_scores_list.append(rarity + bonus)

        artifact_scores = np.array(artifact_scores_list, dtype=np.float64)
        if artifact_scores.max() > 0:
            artifact_scores = artifact_scores / artifact_scores.max()
        if diversity_scores.max() > 0:
            diversity_scores = diversity_scores / diversity_scores.max()

        scores = diversity_scores + artifact_scores
        best_pos = int(np.argmax(scores))
        selected.append(available_indices.pop(best_pos))
        candidate_embeddings = np.delete(candidate_embeddings, best_pos, axis=0)
        if len(available_indices) == 0:
            break

    return selected


# =============================================================================
# 5. End-to-End Detection Pipeline (`get_initial_rules` + `update_rules`)
# =============================================================================

def _generate_initial_rules_for_column(
    dirty_table: pd.DataFrame,
    embeddings_matrix: np.ndarray,
    col_idx: int,
    col_name: str,
    sys_rule_generation: str,
    human_rule_generation: str,
    model_name: str,
    api_key: str,
    base_url: str,
    temperature: float,
    mi_threshold: float,
    max_retries: int,
    request_timeout: float,
    llm_callable: Optional[Callable[[str, str], str]] = None,
    verbose: bool = False,
    token_tracker: Optional[TokenUsageTracker] = None,
) -> Dict[str, str]:
    outlier_indices, center_indices = cluster_by_cell_sample_kmeans(embeddings_matrix, col_idx)
    mi_list = calc_mi_2(dirty_table, col_name)
    norm_mi = np.round(mi_list, decimals=1)
    relevant_column_indices = np.where(norm_mi >= float(mi_threshold))[0]
    if len(relevant_column_indices) == 0 or col_idx not in relevant_column_indices:
        relevant_column_indices = np.unique(np.append(relevant_column_indices, col_idx))

    sub_table_outlier = dirty_table.iloc[outlier_indices, relevant_column_indices]
    sub_table_center = dirty_table.iloc[center_indices, relevant_column_indices]
    json_str_outlier = sub_table_outlier.to_json(orient="records")
    json_str_center = sub_table_center.to_json(orient="records")

    sys_msg = render_prompt_template(sys_rule_generation, {})
    human_msg = render_prompt_template(
        human_rule_generation,
        {
            "target_column": col_name,
            "dirty_table": json_str_outlier,
            "clean_table": json_str_center,
        },
    )

    last_error: Optional[Exception] = None
    for attempt in range(1, max(1, int(max_retries)) + 1):
        try:
            raw_result = invoke_chat_llm(
                system_prompt=sys_msg,
                human_prompt=human_msg,
                model_name=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                request_timeout=request_timeout,
                llm_callable=llm_callable,
                token_tracker=token_tracker,
            )
            return parse_rule_response(raw_result)
        except Exception as exc:
            last_error = exc
            if verbose:
                print(f"[ZeroDC] Initial rule generation failed for '{col_name}' ({attempt}/{max_retries}): {exc}")

    if verbose:
        print(f"[ZeroDC] Defaulting to empty initial rule set for '{col_name}' after retries: {last_error}")
    return {}


def _update_rules_for_column(
    initial_rules: Dict[str, str],
    dirty_table: pd.DataFrame,
    embeddings_matrix: np.ndarray,
    col_idx: int,
    col_name: str,
    oracle_lookup: Optional[Callable[[int, int, str, str], str]],
    sys_rule_update: str,
    human_rule_update: str,
    model_name: str,
    api_key: str,
    base_url: str,
    temperature: float,
    feedback_rounds: int,
    user_check_num_dirty: int,
    user_check_num_clean: int,
    max_retries: int,
    request_timeout: float,
    llm_callable: Optional[Callable[[str, str], str]] = None,
    verbose: bool = False,
    token_tracker: Optional[TokenUsageTracker] = None,
) -> Tuple[Dict[str, str], List[Dict[str, np.ndarray]], List[Dict[str, Any]]]:
    current_rules = dict(initial_rules)
    col_history: List[Dict[str, np.ndarray]] = []
    col_feedback_logs: List[Dict[str, Any]] = []
    dirty_checked: List[int] = []
    clean_checked: List[int] = []

    if oracle_lookup is None or int(feedback_rounds) <= 0:
        col_history.append(evaluate_rule_set(current_rules, dirty_table, col_name))
        return current_rules, col_history, col_feedback_logs

    sys_msg = render_prompt_template(sys_rule_update, {})

    for iter_num in range(int(feedback_rounds)):
        try:
            rule_keys = [f"fun{i + 1}" for i in range(len(current_rules))]
            eval_iter = evaluate_rule_set(current_rules, dirty_table, col_name)
            single_rules_results = list(eval_iter["single_rule"])
            col_history.append(eval_iter)

            latest_total = eval_iter["total_rule"]
            dirty_candidates = np.where(latest_total)[0]
            if len(dirty_candidates) == 0:
                dirty_candidates = np.arange(len(dirty_table))
            dirty_check_idx = select_diverse_indices(
                dirty_candidates,
                dirty_checked,
                dirty_table,
                embeddings_matrix,
                col_idx,
                col_name,
                int(user_check_num_dirty),
            )
            dirty_checked.extend(dirty_check_idx)

            clean_candidates = np.where(~latest_total)[0]
            if len(clean_candidates) == 0:
                clean_candidates = np.arange(len(dirty_table))
            if len(clean_checked) % 5 == 4:
                clean_check_idx = select_suspicious_clean_indices(
                    clean_candidates,
                    clean_checked,
                    dirty_table,
                    embeddings_matrix,
                    col_idx,
                    1,
                )
            else:
                clean_check_idx = select_diverse_indices(
                    clean_candidates,
                    clean_checked,
                    dirty_table,
                    embeddings_matrix,
                    col_idx,
                    col_name,
                    int(user_check_num_clean),
                )
            clean_checked.extend(clean_check_idx)

            human_feedback = []
            current_iter_samples = []

            for row_idx in dirty_check_idx:
                is_marked_dirty = bool(latest_total[row_idx])
                initial_classification = "dirty" if is_marked_dirty else "clean"
                original_value = str(dirty_table.iloc[row_idx, col_idx])
                corrected_value = str(oracle_lookup(row_idx, col_idx, col_name, original_value))

                current_iter_samples.append(
                    {
                        "type": "dirty_sample",
                        "row_idx": int(row_idx),
                        "original_value": original_value,
                        "corrected_value": corrected_value,
                    }
                )

                flagging_function_key = []
                if original_value == corrected_value and len(single_rules_results) > 0:
                    for rule_idx, rule_result in enumerate(single_rules_results):
                        if rule_result[row_idx]:
                            flagging_function_key.append(rule_keys[rule_idx])

                actual_classification = "dirty" if original_value != corrected_value else "clean"
                human_feedback.append(
                    {
                        "original_value": original_value,
                        "corrected_value": corrected_value,
                        "initial_classification": initial_classification,
                        "actual_classification": actual_classification,
                        "flagging_function_key": flagging_function_key,
                        "row_context": {},
                    }
                )

            sample_kind = "suspicious_clean_sample" if len(clean_checked) % 5 == 0 else "clean_sample"
            for row_idx in clean_check_idx:
                is_marked_dirty = bool(latest_total[row_idx])
                initial_classification = "dirty" if is_marked_dirty else "clean"
                original_value = str(dirty_table.iloc[row_idx, col_idx])
                corrected_value = str(oracle_lookup(row_idx, col_idx, col_name, original_value))

                current_iter_samples.append(
                    {
                        "type": sample_kind,
                        "row_idx": int(row_idx),
                        "original_value": original_value,
                        "corrected_value": corrected_value,
                    }
                )

                actual_classification = "dirty" if original_value != corrected_value else "clean"
                human_feedback.append(
                    {
                        "original_value": original_value,
                        "corrected_value": corrected_value,
                        "initial_classification": initial_classification,
                        "actual_classification": actual_classification,
                        "flagging_function_key": [],
                        "row_context": {},
                    }
                )

            col_feedback_logs.append(
                {
                    "iteration": iter_num + 1,
                    "samples": current_iter_samples,
                }
            )

            human_msg = render_prompt_template(
                human_rule_update,
                {
                    "target_column": col_name,
                    "existing_functions": json.dumps(current_rules, ensure_ascii=False),
                    "human_feedback": json.dumps(human_feedback, ensure_ascii=False),
                },
            )

            parsed_new: Optional[Dict[str, str]] = None
            for attempt in range(1, max(1, int(max_retries)) + 1):
                try:
                    raw_result = invoke_chat_llm(
                        system_prompt=sys_msg,
                        human_prompt=human_msg,
                        model_name=model_name,
                        api_key=api_key,
                        base_url=base_url,
                        temperature=temperature,
                        request_timeout=request_timeout,
                        llm_callable=llm_callable,
                        token_tracker=token_tracker,
                    )
                    parsed_new = parse_rule_response(raw_result)
                    break
                except Exception as exc:
                    if verbose:
                        print(
                            f"[ZeroDC] Rule update failed for '{col_name}' iter {iter_num + 1} "
                            f"({attempt}/{max_retries}): {exc}"
                        )

            if parsed_new is not None:
                current_rules = parsed_new
        except Exception as exc:
            if verbose:
                print(f"[ZeroDC] Error in update_rules loop for '{col_name}' iter {iter_num + 1}: {exc}")
                print(traceback.format_exc())
            continue

    col_history.append(evaluate_rule_set(current_rules, dirty_table, col_name))
    return current_rules, col_history, col_feedback_logs


def run_zerodc_detection_training(
    dirty_df: pd.DataFrame,
    clean_df: Optional[pd.DataFrame] = None,
    oracle_fn: Optional[Callable[[int, str, str], str]] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run full ZeroDC detection rule synthesis + active feedback refinement."""
    cfg = dict(params or {})
    dirty_table = normalize_table_df(dirty_df)
    clean_table = normalize_table_df(clean_df) if clean_df is not None else None

    if clean_table is not None and list(clean_table.columns) != list(dirty_table.columns):
        if set(dirty_table.columns).issubset(set(clean_table.columns)):
            clean_table = clean_table[dirty_table.columns].copy()

    oracle_lookup: Optional[Callable[[int, int, str, str], str]] = None
    if oracle_fn is not None:
        oracle_lookup = lambda r_idx, c_idx, c_name, val: str(oracle_fn(r_idx, c_name, val))
    elif clean_table is not None:
        oracle_lookup = (
            lambda r_idx, c_idx, c_name, val: str(clean_table.iloc[r_idx, c_idx])
            if r_idx < len(clean_table)
            else val
        )

    prompt_dir = cfg.get("prompt_dir") or default_prompt_dir()
    sys_rule_gen, human_rule_gen = load_prompts(
        os.path.join(prompt_dir, "prompt_rule_generation_system.txt"),
        os.path.join(prompt_dir, "prompt_rule_generation_human.txt"),
    )
    sys_rule_upd, human_rule_upd = load_prompts(
        os.path.join(prompt_dir, "prompt_rule_update_system.txt"),
        os.path.join(prompt_dir, "prompt_rule_update_human.txt"),
    )

    api_key, base_url = resolve_api_credentials(cfg.get("api_key"), cfg.get("base_url"))
    base_model = resolve_default_model_name(cfg.get("model_name"))
    model_rule_gen = cfg.get("model_name_rule_generation") or base_model
    model_rule_upd = cfg.get("model_name_rule_update") or base_model
    temp_gen = float(cfg.get("temperature_rule_generation", 0.0))
    temp_upd = float(cfg.get("temperature_rule_update", 0.0))
    mi_threshold = float(cfg.get("mi_threshold", 0.5))
    feedback_rounds = int(cfg.get("feedback_rounds", 5))
    user_check_num_dirty = int(cfg.get("user_check_num_dirty", 1))
    user_check_num_clean = int(cfg.get("user_check_num_clean", 1))
    max_retries = int(cfg.get("max_retries", 3))
    request_timeout = float(cfg.get("request_timeout", 180.0))
    max_workers = max(1, min(int(cfg.get("max_workers", 8)), max(1, dirty_table.shape[1])))
    verbose = bool(cfg.get("verbose", False))
    llm_callable = cfg.get("llm_callable")
    tracker = TokenUsageTracker()

    encoder = CellEmbeddingEncoder(
        model_path=cfg.get("embedding_model_path"),
        device=cfg.get("device"),
        batch_size=int(cfg.get("embedding_batch_size", 64)),
        custom_embedder=cfg.get("embedding_model"),
    )
    if verbose:
        print(f"[ZeroDC] Computing cell embeddings on shape={dirty_table.shape} (device={encoder.device})...")
    embeddings_matrix, emb_dim = encoder.embed_table(dirty_table)

    initial_rules: Dict[str, Dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        fut_to_col = {
            executor.submit(
                _generate_initial_rules_for_column,
                dirty_table,
                embeddings_matrix,
                col_idx,
                col_name,
                sys_rule_gen,
                human_rule_gen,
                model_rule_gen,
                api_key,
                base_url,
                temp_gen,
                mi_threshold,
                max_retries,
                request_timeout,
                llm_callable,
                verbose,
                tracker,
            ): col_name
            for col_idx, col_name in enumerate(dirty_table.columns)
        }
        for fut in as_completed(fut_to_col):
            col_name = fut_to_col[fut]
            initial_rules[col_name] = fut.result()

    final_rules: Dict[str, Dict[str, str]] = {}
    detection_history: Dict[str, List[Dict[str, np.ndarray]]] = {}
    feedback_logs: Dict[str, List[Dict[str, Any]]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        fut_to_col = {
            executor.submit(
                _update_rules_for_column,
                initial_rules.get(col_name, {}),
                dirty_table,
                embeddings_matrix,
                col_idx,
                col_name,
                oracle_lookup,
                sys_rule_upd,
                human_rule_upd,
                model_rule_upd,
                api_key,
                base_url,
                temp_upd,
                feedback_rounds,
                user_check_num_dirty,
                user_check_num_clean,
                max_retries,
                request_timeout,
                llm_callable,
                verbose,
                tracker,
            ): col_name
            for col_idx, col_name in enumerate(dirty_table.columns)
        }
        for fut in as_completed(fut_to_col):
            col_name = fut_to_col[fut]
            rules_c, hist_c, logs_c = fut.result()
            final_rules[col_name] = rules_c
            detection_history[col_name] = hist_c
            feedback_logs[col_name] = logs_c

    mask_df = pd.DataFrame(False, index=dirty_df.index, columns=dirty_df.columns)
    for col_name in dirty_df.columns:
        hist = detection_history.get(col_name, [])
        if hist:
            mask_df[col_name] = hist[-1]["total_rule"].astype(bool)

    return {
        "initial_rules": initial_rules,
        "final_rules": final_rules,
        "feedback_logs": feedback_logs,
        "detection_mask": mask_df,
        "embeddings_matrix": embeddings_matrix,
        "embedding_dim": emb_dim,
        "token_usage": tracker.to_dict(),
    }


def apply_zerodc_rules(dirty_df: pd.DataFrame, rules_by_column: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """Apply learned ZeroDC Python rule functions to a DataFrame and return a boolean mask."""
    dirty_table = normalize_table_df(dirty_df)
    mask_df = pd.DataFrame(False, index=dirty_df.index, columns=dirty_df.columns)
    for col_name in dirty_df.columns:
        col_rules = rules_by_column.get(col_name, {})
        eval_res = evaluate_rule_set(col_rules, dirty_table, col_name)
        mask_df[col_name] = eval_res["total_rule"].astype(bool)
    return mask_df
