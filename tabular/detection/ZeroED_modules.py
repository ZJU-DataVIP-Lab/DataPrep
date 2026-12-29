"""
ZeroED building blocks, aligned with the official implementation
(https://github.com/ZJU-DataVIP-Lab/ZeroED, main.py / feature.py / get_rel_attrs.py /
prompt_gen.py / distri_analys.py).

Pipeline (per attribute, every value is the tuple ``[attr] + related_attrs``):
    1. related attributes by NMI (top ``rel_top``)
    2. preliminary ``is_clean_*`` functions from 20 sampled tuples      (pre_func_use)
    3. features = co-occurrence counts + pattern stats + fastText + pre-func outputs,
       clustering into ``n_rows * label_ratio`` clusters, centers are labeled by the LLM
    4. distribution analysis (LLM-written analysis functions)            (distri_analysis)
    5. per-attribute guideline                                           (guide_use)
    6. LLM labeling of centers (20 per query, guideline as RAG context)
    7. label propagation to cluster members
    8. ``is_clean_*`` function generation from labeled clean/dirty centers
    9. LLM error generation from labeled centers                         (err_gen_use)
   10. function filtering + clean-label refinement
   11. per-attribute MLP on [function outputs, fastText of tuple]

Deviations from the official code are limited to obvious bugs there (see comments
marked ``NOTE(official-bug)``).
"""
import ast
import collections
import json
import logging
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import mutual_info_score, pairwise_distances, pairwise_distances_argmin_min
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

# Official default: temperature=0 for both the local vLLM and the API path.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 4096
SYSTEM_PROMPT = "You are a world-class data engineer, proficient in cleaning dirty data."
CLUSTER_METHODS = ('random', 'kmeans', 'agglomerative', 'dbscan')


# =============================================================================
# Section 1: utilities
# =============================================================================

class Logger:
    def __init__(self, resp_path):
        os.makedirs(resp_path, exist_ok=True)
        self.logger = logging.getLogger(f'ZeroED_Logger_{time.time()}')
        if not self.logger.handlers:
            self.logger.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            fh = logging.FileHandler(os.path.join(resp_path, 'log.txt'), encoding='utf-8')
            fh.setFormatter(formatter)
            self.logger.addHandler(fh)
            ch = logging.StreamHandler()
            ch.setFormatter(formatter)
            self.logger.addHandler(ch)

    def info(self, msg): self.logger.info(msg)

    def warning(self, msg): self.logger.warning(msg)

    def error(self, msg): self.logger.error(msg)


def get_ans_from_llm(prompt: str, api_key: str, model_name: str,
                     base_url: str = 'https://api.siliconflow.cn/v1/', api_use: bool = True):
    """Single-turn chat completion. Signature kept stable: runner scripts monkeypatch it."""
    client = OpenAI(api_key=api_key or 'EMPTY', base_url=base_url, max_retries=0, timeout=600)
    last_err = None
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=DEFAULT_TEMPERATURE,
                max_tokens=DEFAULT_MAX_TOKENS,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": prompt}],
            )
            content = resp.choices[0].message.content or ''
            return re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    print(f"LLM API Error after retries: {last_err}")
    return ''


def call_llm(prompt: str, params: Dict) -> str:
    # Resolve through module globals at call time so monkeypatching keeps working.
    return globals()['get_ans_from_llm'](prompt, params['api_key'], params['model_name'],
                                         params['base_url'], params['api_use'])


def rag_query(prompt: str, guide: str, params: Dict) -> str:
    """Official ``rag_query``: the guideline is simply appended as context."""
    return call_llm(f"Question: {prompt}\n\n Guidelines:{guide}", params)


def dump_text(result_dir: str, sub: str, name: str, text: str):
    d = os.path.join(result_dir, sub)
    os.makedirs(d, exist_ok=True)
    safe = re.sub(r'[^\w.-]+', '_', name)
    with open(os.path.join(d, safe), 'w', encoding='utf-8') as f:
        f.write(text if isinstance(text, str) else str(text))


def split_list_to_sublists(original_list, sublist_size, rng=random):
    if sublist_size <= 0:
        return [list(original_list)]
    shuffled = list(original_list)
    rng.shuffle(shuffled)
    return [shuffled[i:i + sublist_size] for i in range(0, len(shuffled), sublist_size)]


def to_str_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Official reads with ``dtype=str`` and ``fillna('nan')``; empty strings are NaN in read_csv."""
    out = df.reset_index(drop=True).copy()
    out.columns = [str(c) for c in out.columns]
    out = out.astype(object).where(pd.notna(out), 'nan').astype(str)
    out = out.replace('', 'nan')
    return out


def tuple_dict(df: pd.DataFrame, idx: int, attr: str, related: List[str]) -> Dict[str, str]:
    return {a: df.at[idx, a] for a in [attr] + list(related)}


# =============================================================================
# Section 2: LLM-generated function handling
# =============================================================================

_FUNC_NAMESPACE_SETUP = (
    "import re\nimport math\nimport json\nimport string\nimport datetime\n"
    "from datetime import datetime as _dt\nimport numpy as np\nimport pandas as pd\n"
    "from collections import Counter\n"
)
_compiled_cache: Dict[str, Any] = {}
_compiled_lock = threading.Lock()


def extract_func(text_content: str):
    """Official ``extract_func``: split code blocks into individual functions."""
    try:
        code_blocks = re.findall(r'```(.*?)```', text_content or '', re.DOTALL)
    except re.error:
        return [], []
    clean_func_list, dirty_func_list = [], []
    for code_block in code_blocks:
        if not code_block.endswith('\n'):
            code_block += '\n'
        for function in re.findall(r'def \w+\(.*?\):\n(?:[ \t]*\n)*(?: .*\n)+', code_block):
            names = re.findall(r'def (\w+)', function)
            if not names:
                continue
            if 'is_clean' in names[0]:
                clean_func_list.append(function)
            elif 'is_dirty' in names[0]:
                dirty_func_list.append(function)
    return clean_func_list, dirty_func_list


def compile_func(code: str):
    """Compile one generated function once (official re-``exec``s it on every call)."""
    with _compiled_lock:
        if code in _compiled_cache:
            return _compiled_cache[code]
    fn = None
    try:
        ns: Dict[str, Any] = {}
        exec(_FUNC_NAMESPACE_SETUP, ns)
        before = set(ns)
        exec(code, ns)
        name = re.findall(r'def (\w+)', code)[0]
        fn = ns.get(name)
        if not callable(fn):
            new = [ns[k] for k in ns if k not in before and callable(ns[k])]
            fn = new[0] if new else None
    except Exception:  # noqa: BLE001
        fn = None
    with _compiled_lock:
        _compiled_cache[code] = fn
    return fn


def handle_func_exec(code: str, val: Dict[str, str], attr: str) -> int:
    """Official semantics: 1 -> clean, 0 -> dirty, -1 -> execution failure."""
    fn = compile_func(code)
    if fn is None:
        return -1
    try:
        return 1 if fn(dict(val), attr) else 0
    except Exception:  # noqa: BLE001
        return -1


def func_outputs(funcs: List[str], val: Dict[str, str], attr: str, cache: Optional[Dict] = None) -> List[int]:
    key = tuple(val.values())
    if cache is not None and key in cache:
        return cache[key]
    out = [handle_func_exec(f, val, attr) for f in funcs]
    if cache is not None:
        cache[key] = out
    return out


# =============================================================================
# Section 3: related attributes (official get_rel_attrs.py)
# =============================================================================

def _entropy(column: pd.Series) -> float:
    column = column[column != 'nan']
    if len(column) == 0:
        return 0.0
    _, counts = np.unique(column, return_counts=True)
    p = counts / len(column)
    return float(-np.sum(p * np.log2(p)))


def cal_nmi(c1: pd.Series, c2: pd.Series) -> float:
    # Same as official: MI is in nats (sklearn) while entropies are in bits, so identical
    # columns score ln(2) ~ 0.693 instead of 1. Only a constant factor -> top-k ranking unchanged.
    mask = (c1 != 'nan') & (c2 != 'nan')
    mi = mutual_info_score(c1[mask], c2[mask]) if mask.any() else 0.0
    e1, e2 = _entropy(c1), _entropy(c2)
    if e1 == 0 and e2 == 0:
        return 1.0
    if e1 == 0 or e2 == 0:
        return 0.0
    return 2 * mi / (e1 + e2)


def compute_related_attrs(df: pd.DataFrame, rel_top: int, enabled: bool = True) -> Dict[str, List[str]]:
    if not enabled:
        return {a: [] for a in df.columns}
    results = defaultdict(dict)
    for c1, c2 in combinations(df.columns, 2):
        nmi = cal_nmi(df[c1], df[c2])
        if nmi > 0:
            results[c1][c2] = nmi
            results[c2][c1] = nmi
    return {a: [c for c, _ in sorted(results[a].items(), key=lambda x: x[1], reverse=True)[:rel_top]]
            for a in df.columns}


# =============================================================================
# Section 4: fastText
# =============================================================================

_ft_cache: Dict[Any, Any] = {}
_ft_lock = threading.Lock()


def load_fasttext(path: str, dim: int):
    """Official: cc.en.300.bin reduced to ``len(all_attrs)`` dimensions."""
    key = (os.path.abspath(path), dim)
    with _ft_lock:
        if key not in _ft_cache:
            import fasttext
            import fasttext.util
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"fastText model not found at {path}. Pass fasttext_path=... or set ZEROED_FASTTEXT_PATH.")
            model = fasttext.load_model(path)
            if dim < model.get_dimension():
                fasttext.util.reduce_model(model, dim)
            _ft_cache[key] = model
        return _ft_cache[key]


class VecCache:
    def __init__(self, model):
        self.model = model
        self.cache: Dict[str, np.ndarray] = {}

    def __call__(self, s: str) -> np.ndarray:
        v = self.cache.get(s)
        if v is None:
            v = np.asarray(self.model.get_word_vector(str(s)), dtype=np.float32)
            self.cache[s] = v
        return v

    def tuple_vec(self, val: Dict[str, str]) -> np.ndarray:
        return np.concatenate([self(v) for v in val.values()])


# =============================================================================
# Section 5: clustering features (official feature.py)
# =============================================================================

def L1_str_agg(value):
    pattern = re.compile(r'(\w+)')

    def symbol_replacer(match):
        text = match.group(0)
        return r'\A-{}'.format(len(text)) if text.isalnum() else text
    return pattern.sub(symbol_replacer, value)


def L2_str_agg(s):
    result, current, count = [], None, 0
    for char in s:
        t = 'D' if char.isdigit() else ('L' if char.isalpha() else 'S')
        if t != current:
            if current is not None:
                result.append(f'\\{current}-{count}')
            current, count = t, 1
        else:
            count += 1
    if current is not None:
        result.append(f'\\{current}[{count}]')
    return ''.join(result)


def L3_str_agg(value):
    result, prev, count = [], "", 0
    for char in value:
        if char.isdigit():
            t = "\\D"
        elif char.islower():
            t = "\\Ll"
        elif char.isupper():
            t = "\\Lu"
        elif not char.isalnum():
            t = "\\S"
        else:
            continue
        if t != prev and prev != "":
            result.append(f"{prev}-{count}")
            count = 1
        else:
            count += 1
        prev = t
    if count > 0:
        result.append(f"{prev}-{count}")
    return ''.join(result)


def str_agg(s):
    return [s, L3_str_agg(s), L2_str_agg(s), L1_str_agg(s)]


def build_cluster_features(df: pd.DataFrame, attr: str, related: Dict[str, List[str]],
                           pre_funcs: Dict[str, List[str]], vec: VecCache) -> np.ndarray:
    cols = list(df.columns)
    n = len(df)
    a = df[attr]
    blocks = []

    # (1) co-occurrence counts of (attr, val) with each other attribute value in the row
    occ = np.zeros((n, len(cols) - 1), dtype=np.float64)
    j = 0
    for other in cols:
        if other == attr:
            continue
        counts = df.groupby([attr, other], sort=False)[attr].transform('size').to_numpy(dtype=np.float64)
        counts[((a == 'nan') | (df[other] == 'nan')).to_numpy()] = 0
        occ[:, j] = counts
        j += 1
    blocks.append(occ)

    # (2) pattern statistics at 4 granularity levels (single dict per attr, as official)
    pats = [str_agg(v) for v in a]
    stats = Counter(p for pl in pats for p in pl)
    blocks.append(np.array([[stats[p] for p in pl] for pl in pats], dtype=np.float64))

    # (3) fastText of attr and related attrs
    rel = related[attr]
    blocks.append(np.array([np.concatenate([vec(df.at[i, x]) for x in [attr] + rel]) for i in range(n)]))

    # (4) preliminary function outputs: attr's funcs on its tuple + each related attr's funcs on theirs
    pf_cols = []
    for x in [attr] + rel:
        fl = pre_funcs.get(x, [])
        if not fl:
            continue
        cache: Dict = {}
        pf_cols.append(np.array([func_outputs(fl, tuple_dict(df, i, x, related[x]), x, cache) for i in range(n)],
                                dtype=np.float64))
    if pf_cols:
        blocks.append(np.hstack(pf_cols))

    feat = np.hstack(blocks)
    return MinMaxScaler().fit_transform(feat)


def parse_label_ratio(n_method) -> float:
    if isinstance(n_method, str):
        s = n_method.strip()
        if s.endswith('%'):
            return float(s[:-1]) / 100
        return float(s)
    return float(n_method)


def run_clustering(feat: np.ndarray, df: pd.DataFrame, attr: str, related: List[str],
                   label_ratio: float, cluster_method: str, seed: int = 0):
    """Returns (center row indices, list of member lists aligned with centers)."""
    n = feat.shape[0]
    n_unique = len(df[[attr] + related].drop_duplicates())
    n_clusters = max(1, min(int(n * label_ratio), n_unique, n))
    method = cluster_method.lower()

    if method == 'kmeans':
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(feat)
        labels = km.labels_
        closest, _ = pairwise_distances_argmin_min(km.cluster_centers_, feat)
        clusters = [np.where(labels == i)[0].tolist() for i in range(n_clusters)]
        # NOTE(official-bug): an argmin point may sit in another cluster; keep center/cluster aligned
        centers = []
        for i, c in enumerate(closest):
            members = clusters[i]
            if c not in members and members:
                c = members[int(np.argmin(np.linalg.norm(feat[members] - km.cluster_centers_[i], axis=1)))]
            centers.append(int(c))
    elif method == 'dbscan':
        labels = DBSCAN().fit_predict(feat)
        centers, clusters = [], []
        for k in sorted(set(labels) - {-1}):
            idxs = np.where(labels == k)[0]
            mean = feat[idxs].mean(axis=0)
            centers.append(int(idxs[np.argmin(np.linalg.norm(feat[idxs] - mean, axis=1))]))
            clusters.append(idxs.tolist())
        for idx in np.where(labels == -1)[0]:  # official: each noise point is its own cluster
            centers.append(int(idx))
            clusters.append([int(idx)])
    elif method == 'agglomerative':
        labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(feat)
        centers, clusters = [], []
        for k in range(n_clusters):
            idxs = np.where(labels == k)[0]
            if len(idxs) == 0:
                continue
            centers.append(int(idxs[np.argmin(pairwise_distances(feat[idxs]).sum(axis=1))]))
            clusters.append(idxs.tolist())
    else:  # 'random' -- the method hard-coded in official main.py (cluster(..., 'RANDOM', ...))
        rng = np.random.RandomState(seed)
        closest = rng.choice(n, size=n_clusters, replace=False)
        labels = np.argmin(pairwise_distances(feat, feat[closest]), axis=1)
        # NOTE(official-bug): with duplicate feature rows a center can be assigned to another
        # center's cluster (argmin takes the first); pin every center to its own cluster.
        labels[closest] = np.arange(n_clusters)
        centers = [int(c) for c in closest]
        clusters = [np.where(labels == i)[0].tolist() for i in range(n_clusters)]
    return centers, clusters


# =============================================================================
# Section 6: LLM stages
# =============================================================================

def gen_pre_funcs(df, attr, related, params, rng):
    rows = random.Random(rng.random()).sample(range(len(df)), min(20, len(df)))
    sample_str = '\n'.join(str(tuple_dict(df, i, attr, related)) for i in rows)
    prompt = pre_func_prompt(attr, sample_str)
    resp = call_llm(prompt, params)
    flist, _ = extract_func(resp)
    flist = list(dict.fromkeys(flist))
    dump_text(params['result_dir'], 'funcs_pre', f'prompt_{attr}.txt', prompt)
    dump_text(params['result_dir'], 'funcs_pre', f'pre_funcs_{attr}.txt', resp)
    return flist


def run_distri_analysis(df, attr, params):
    analyzer = LLMDataDistrAnalyzer(df)
    prompt, _ = analyzer.generate_llm_prompt(attr)
    resp = call_llm(prompt, params)
    d = os.path.join(params['result_dir'], 'distri_analys')
    os.makedirs(d, exist_ok=True)
    safe = re.sub(r'[^\w.-]+', '_', attr)
    content = analyzer.analyze_data(attr, resp, os.path.join(d, f'ori_distri_analys_{safe}.txt'))
    dump_text(params['result_dir'], 'distri_analys', f'distri_analys_{attr}.txt', content)
    return content


def gen_guide(df, attr, centers, analy, params):
    prompt = kb_gen_prompt(attr, params.get('dataset_name', 'dataset'), list(centers), df, analy)
    resp = call_llm(prompt, params)
    dump_text(params['result_dir'], 'guide', f'prompt_{attr}.txt', prompt)
    dump_text(params['result_dir'], 'guide', f'guide_{attr}.txt', resp)
    return resp


def center_value_str(df, idx, attr, related):
    """Official format: {"attr":"val","rel":"val"}"""
    return "{" + ",".join(f'"{c}":"{df.at[idx, c]}"' for c in [attr] + related) + "}"


def _norm_row(s: str) -> str:
    s = re.sub(r'[\s"\'{}\\]', '', s)
    return s.strip(',').casefold()


def parse_error_check_response(content: str, attr: str):
    """Collect normalized value_rows flagged true / false for ``has_error_in_{attr}_value``.

    Same semantics as official ``extract_llm_label_res`` (true minus false), but parsed per
    entry instead of a single-line regex so it survives formatting variations.
    """
    content = (content or '').replace('\\+', '').replace('\\n', '\n')
    flag = re.compile(r'has_error_in_' + re.escape(attr) + r'_value["\']?\s*:\s*(true|false)', re.I)
    wrong, right = set(), set()
    for piece in re.split(r'["\']value_row["\']\s*:', content)[1:]:
        m = flag.search(piece)
        if not m:
            continue
        cut = re.search(r'["\']error_analysis["\']\s*:', piece)
        end = cut.start() if cut and cut.start() < m.start() else m.start()
        key = _norm_row(piece[:end])
        (wrong if m.group(1).lower() == 'true' else right).add(key)
    return wrong - right, right


def llm_label_centers(df, attr, related, centers, guide, params, rng):
    vals = [center_value_str(df, c, attr, related) for c in centers]
    batches = split_list_to_sublists(vals, params['err_check_val_num_per_query'], rng)
    responses, prompts = [], []
    for b in batches:
        prompt = error_check_prompt('\n'.join(b), attr)
        prompts.append(prompt)
        resp = rag_query(prompt, guide, params) if (params['guide_use'] and guide) else call_llm(prompt, params)
        responses.append(resp)
    content = '\n'.join(responses)
    dump_text(params['result_dir'], 'error_checking', f'prompt_error_checking_{attr}.txt', '\n\n'.join(prompts))
    dump_text(params['result_dir'], 'error_checking', f'error_checking_{attr}.txt', content)
    wrong, right = parse_error_check_response(content, attr)
    labels = {}
    matched = 0
    for c, v in zip(centers, vals):
        k = _norm_row(v)
        labels[c] = 1 if k in wrong else 0
        matched += (k in wrong) or (k in right)
    return labels, matched


def gen_err_funcs(df, attr, related, center_labels, params, rng):
    """Official ``gen_err_funcs`` + ``subtask_func_gen``."""
    wrong = [tuple_dict(df, c, attr, related) for c, l in center_labels.items() if l == 1]
    right = [tuple_dict(df, c, attr, related) for c, l in center_labels.items() if l == 0]
    filtered_error = [str(v) for v in wrong]
    if not filtered_error:
        return []
    max_err_num = min(20, int(len(filtered_error) / 2) + 1)
    sublists = split_list_to_sublists(filtered_error, max_err_num, rng)[:2]
    n_right = min(max_err_num, len(right))
    funcs = []
    for i, errs in enumerate(sublists):
        clean_info = '\n'.join(str(v) for v in rng.sample(right, n_right))
        prompt = err_clean_func_prompt(attr, clean_info, '\n' + '\n'.join(errs))
        resp = call_llm(prompt, params)
        flist, _ = extract_func(resp)
        funcs.extend(flist)
        dump_text(params['result_dir'], 'funcs', f'prompt_funcs_{attr}{i}.txt', prompt)
        dump_text(params['result_dir'], 'funcs', f'funcs_{attr}{i}.txt', resp)
    return list(dict.fromkeys(funcs))


def extract_err_info(text: str, attr: str, expected_keys: List[str]) -> List[Dict[str, str]]:
    """Parse lines like ``['attr', val, Reason: '...', {row}]`` and return the row dicts."""
    out = []
    for line in (text or '').split('\n'):
        s, e = line.find('['), line.rfind(']')
        if s < 0 or e <= s:
            continue
        data = line[s:e + 1].replace("Reason: '", "'Reason: ")
        try:
            parsed = ast.literal_eval(data)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(parsed, (list, tuple)) or len(parsed) < 4 or not isinstance(parsed[-1], dict):
            continue
        row = {str(k): str(v) for k, v in parsed[-1].items()}
        if attr not in row:
            row[attr] = str(parsed[1])
        if not all(k in row for k in expected_keys):
            continue
        out.append({k: row[k] for k in expected_keys})  # fixed key order for the fastText features
    return out


def gen_errors(df, attr, related, center_labels, params):
    """Official ``task_gen_err_data``: ask for as many errors as there are clean centers."""
    wrong = [tuple_dict(df, c, attr, related) for c, l in center_labels.items() if l == 1]
    right = [tuple_dict(df, c, attr, related) for c, l in center_labels.items() if l == 0]
    if not right:
        return []
    prompt = create_err_gen_inst_prompt(right[:20], wrong[:20], attr, num_errors=len(right))
    resp = call_llm(prompt, params)
    dump_text(params['result_dir'], 'err_gen', f'prompt_ans_error_gen_{attr}.txt',
              '*' * 20 + ' prompt ' + '*' * 20 + '\n' + prompt + '\n' + '*' * 20 + ' answer ' + '*' * 20 + '\n' + resp)
    return extract_err_info(resp, attr, [attr] + related)


def filter_funcs_and_labels(df, attr, related, funcs, clean_rows, center_labels, threshold):
    """Official post-processing (main.py, 'use init_det_right_dict to filter funcs_for_attr' ...)."""
    cache: Dict = {}
    clean_vals = [(i, tuple_dict(df, i, attr, related)) for i in clean_rows]

    # (1) drop functions that reject >= half of the propagated clean tuples
    # NOTE(official-bug): official removes from the list it iterates over (skips elements)
    if clean_vals and funcs:
        outs = np.array([func_outputs(funcs, v, attr, cache) for _, v in clean_vals])
        keep = (outs == 1).mean(axis=0) >= 0.5
        kept_funcs = [f for f, k in zip(funcs, keep) if k]
    else:
        kept_funcs = list(funcs)

    # (2) drop clean labels that fail >= half of the remaining functions
    # NOTE(official-bug): with zero functions official drops *all* clean labels; skip in that case
    refined_clean = list(clean_rows)
    if kept_funcs and clean_vals:
        idx_map = [funcs.index(f) for f in kept_funcs]
        refined_clean = [i for i, v in clean_vals
                         if (np.array(func_outputs(funcs, v, attr, cache))[idx_map] == 1).mean() >= 0.5]

    # (3) keep functions passing >= threshold of the LLM-labeled clean centers
    right_centers = [tuple_dict(df, c, attr, related) for c, l in center_labels.items() if l == 0]
    if right_centers and kept_funcs:
        final = []
        for f in kept_funcs:
            ok = sum(handle_func_exec(f, v, attr) == 1 for v in right_centers)
            if ok / len(right_centers) >= threshold:
                final.append(f)
        kept_funcs = final
    return kept_funcs, refined_clean


def tuple_features(funcs, val, attr, vec: VecCache, cache=None) -> np.ndarray:
    return np.concatenate([np.asarray(func_outputs(funcs, val, attr, cache), dtype=np.float32),
                           vec.tuple_vec(val)])


def train_attr_model(X: np.ndarray, y: np.ndarray, max_iter: int = 5000):
    """Official ``train_model``: MLP(2d, d). Returns a model or a constant label."""
    if len(y) == 0:
        return 0
    classes = set(y.tolist())
    if len(classes) == 1:
        return int(y[0])
    d = X.shape[1]
    model = MLPClassifier(hidden_layer_sizes=(2 * d, d), activation='relu', solver='adam',
                          max_iter=max_iter, random_state=42, n_iter_no_change=10, verbose=False)
    model.fit(X, y)
    return model


# =============================================================================
# Section 7: prompts (official prompt_gen.py)
# =============================================================================

def kb_gen_prompt(attr_name, dataset_name, idx_list, dirty_csv, attr_analy_content):
    prompt = f'You are a top data scientist, especially in data cleaning. Please generate a comprehensive and expert guide for identifying and analyzing common errors in the \'{attr_name}\' attribute of the \'{dataset_name}\' table:'
    if len(attr_analy_content) > 0:
        prompt += f"\n\nHere are the data distribution analysis results for the attribute \'{attr_name}\':"
        prompt += attr_analy_content
    prompt += f'\n\nHere are some examples for \'{attr_name}\' along with strong correlated attribute values:\n'

    max_example_num = 20
    # NOTE(official-bug): official shuffles the caller's center list in place, misaligning labels
    idx_list = list(idx_list[:max_example_num])
    random.shuffle(idx_list)
    prompt += '\n'.join(str(dirty_csv.loc[int(idx), :].to_dict()) for idx in idx_list)

    prompt += f'\n\nPlease first explain the meaning of attribute \'{attr_name}\'.\n'
    prompt += f'\n\nThen, for each error type below, considering the data distribution analysis results, provide specific causes, examples, and detection methods for \'{attr_name}\':\n'
    prompt += '1. Pattern Violations: Expected formats and non-conforming value identification.\n'
    prompt += '2. Missing Values: Explicit null indicators and implicit missing data patterns.\n'
    prompt += f'3. Constraint Violations: Relationships of \'{attr_name}\' with other attributes and how to verify them.\n'
    prompt += '4. Out-of-domain Values: Valid value range/set and possible outliers.\n'
    prompt += '5. Typos: Common misspellings or data entry errors and detection strategies.\n'
    prompt += '6. Common Knowledge Violations: Expected rules/facts and methods to identify contradictions.\n\n'
    prompt += f'Please also generate some possible errors for the \'{attr_name}\' attribute data based on the above error types. '
    prompt += '\n\nIMPORTANT NOTE: When analyzing potential errors, if you are not completely certain that a value is wrong, please respect the mainstream data distribution patterns. Some values that appear unusual may actually be valid according to local requirements or domain-specific conventions. Only flag values as errors when you have high confidence they violate clear patterns or rules.'
    return prompt


def error_check_prompt(col_values, col_name):
    lines = col_values.strip().split('\n')
    col_list = re.findall(r'"([^"]+)"\s*:', lines[0]) if lines else []

    template_dict_1 = {key: f'{key}_example_val_1' for key in col_list}
    template_dict_2 = {key: f'{key}_example_val_2' for key in col_list}

    prompt = ""
    prompt += f"As a data quality expert, please first analyze attribute relations and analyze the '{col_name}' attribute values for potential errors. Ignore case sensitivity\n"
    prompt += f"Provide your analysis on `{col_name}` values in JSON format as follows, **do not care problems in other attributes**:\n\n"
    prompt += '''
```json
{'''
    prompt += f'''"column_name": "{col_name}",'''
    prompt += '''
  "entries": [
    {'''
    prompt += f'''\n"value_row": "{template_dict_1}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    },
    {'''
    prompt += f'''\n"value_row": "{template_dict_2}",'''
    prompt += f'''\n"error_analysis": "[Brief explanation of the error analysis, if applicable]",'''
    prompt += f'''\n"has_error_in_{col_name}_value": true/false,'''
    prompt += '''
    }
  ]
}
```
\n\n'''
    prompt += "If unsure, do not indicate an error.\n"
    prompt += "- Please ignore the case sensitivity issues.\n\n"
    prompt += "-----------------------------------------------\n\n"
    prompt += "Here are the given inputs:\n"
    prompt += f"Values of column '{col_name}' along with related attribute values:\n"
    prompt += f"'{col_values}'\n"
    prompt += f"Provide your analysis on `{col_name}` values in the required JSON format, **do not care problems in other attributes**:\n"
    return prompt


def create_err_gen_inst_prompt(clean_vals, dirty_vals, target_attribute, num_errors=20):
    if len(clean_vals) > 0:
        temp_vals = clean_vals[0]
    elif len(dirty_vals) > 0:
        temp_vals = dirty_vals[0]
    else:
        temp_vals = f"{target_attribute}: none"
    attrs = re.findall(r"'(\w+)':", str(temp_vals))
    template_dict_1 = {key: f'{key}_val_1' for key in attrs}
    template_dict_1[target_attribute] = 'error_value_1'
    template_dict_2 = {key: f'{key}_val_2' for key in attrs}
    template_dict_2[target_attribute] = 'error_value_2'

    prompt = f"""
You are a data quality analyst with extensive experience in identifying and generating realistic data errors. Your task is to analyze a given dataset and generate plausible errors for a specific attribute, simulating real-world data quality issues.

I will provide you with a sample of **possible** clean and dirty values in a tabular format for various attributes. Your objectives are to:

1. Analyze the data to identify patterns, relationships, and constraints between attributes.
2. Focus on the attribute named `{target_attribute}` and generate realistic errors that could occur in real-world scenarios.
3. Ensure the errors you generate are diverse and cover multiple error types.

Your task is to analyze the data and identify inner relationships. Based on this analysis, generate errors specifically for the attribute `{target_attribute}` as they might occur in real-world scenarios.
The types of errors include the following ones
1. Pattern Violations: Values that don't match the expected format
2. Explicit/Implicit Missing Values: Null values or placeholders for missing data
3. Constraints Violations: Values that conflict with other columns or violate business rules
4. Out-of-domain values: Values outside the expected range or set
5. Typos: Spelling or data entry errors
6. Violate common knowledge: Values that contradict widely known facts
"""
    prompt += f"For the attribute `{target_attribute}`, here are the given **possible** clean tuples:\n"
    prompt += '\n'.join([str(i) for i in clean_vals]) + '\n'
    prompt += f"There are also some **possible** wrong tuples for reference:\n"
    prompt += '\n'.join([str(i) for i in dirty_vals]) + '\n\n'
    prompt += f"Please analyze the error pattern and generate {num_errors} realistic errors specifically for the attribute `{target_attribute}`:\n"
    prompt += f"""
The output should be in the following strict format:
['{target_attribute}', error_value_1, Reason: 'Error type1: Specific reason', {str(template_dict_1)}]
['{target_attribute}', error_value_2, Reason: 'Error type2: Specific reason', {str(template_dict_2)}]
...
Please ensure that the reasons for each error are clearly specified.
Do not be the same as the reference values.
--------------------------------------------------------------------------
"""
    return prompt


def pre_func_prompt(attr_name, data_example):
    return (
        f"You are a Data Cleaning Specialist tasked with distinguishing between clean and dirty cells in the `{attr_name}`.\n\n"
        f"Here are examples for the '{attr_name}' column:\n"
        f"{data_example}\n\n"
        "Your task:\n"
        f"1. Analyze the `{attr_name}` column values.\n"
        "2. Create precise judge functions in Python that:\n"
        f"- Receive the row content of the `{attr_name}` column\n"
        "- Return True for clean values, False for dirty values\n"
        "- Use the naming convention 'is_clean_[judgment]'\n"
        "- Cover different perspectives of cleanliness as possible\n"
        "- Do not contain blank lines inner functions\n\n"
        "Example function code snippet:\n"
        "```python "
        f"def is_clean_[judgment](row, attr):\n"
        f"    # Value of `{attr_name}` is row[attr]\n"
        "    # Your logic here\n"
        "    return True  # or False\n"
        "```\n"
        "Provide your functions below:\n"
    )


def err_clean_func_prompt(attr_name, clean_info, errs_info):
    return (
        f"You are a Data Cleaning Specialist tasked with identifying and distinguishing between clean and dirty cells in the `{attr_name}` column.\n\n"
        f"Clean examples for the '{attr_name}' column:\n"
        f"{clean_info}\n\n"
        f"Error examples for the '{attr_name}' column:\n"
        f"{errs_info}\n\n"
        "Your task:\n"
        f"1. Analyze the `{attr_name}` column values.\n"
        "2. Compare the differences between clean and dirty values.\n"
        "3. Create precise judge functions in Python that:\n"
        f"- Receive the row content of the `{attr_name}` column\n"
        "- Return True for clean values, False for dirty values\n"
        "- Use the naming convention 'is_clean_[judgment]'\n"
        "- Cover different perspectives of cleanliness as possible\n"
        "- Do not contain blank lines inner functions\n\n"
        "Example function code snippet:\n"
        "```python "
        f"def is_clean_[judgment](row, attr):\n"
        f"    # Value of `{attr_name}` is row[attr]\n"
        "    # Your logic here\n"
        "    return True  # or False\n"
        "```\n"
        "Provide your functions below:\n"
    )


# =============================================================================
# Section 8: distribution analyzer (official distri_analys.py)
# =============================================================================

class LLMDataDistrAnalyzer:
    def __init__(self, dirty_csv):
        self.dirty_csv = dirty_csv

    def get_column_examples(self, attr_name: str, n_samples: int = 10) -> str:
        if attr_name not in self.dirty_csv.columns:
            return f"Error: Column {attr_name} not found"
        samples = self.dirty_csv.sample(n=min(n_samples, len(self.dirty_csv)))
        result_str = '\n'.join(
            [', '.join([f"{attr}: {value}" for attr, value in row.items()]) for row in samples.to_dict('records')])
        return f"Examples of values in column '{attr_name}': \n{result_str}"

    def generate_llm_prompt(self, attr_name: str):
        examples = self.get_column_examples(attr_name)
        prompt = f"""
Based on the column '{attr_name}' with examples: {examples}

Please generate Python functions to analyze the data distribution from various perspectives, so that we can verify whether an error is reasonable or not.
Each function should:
1. Take parameters (dirty_csv: dataframe, attr_name: str), regard all values in dirty_csv are **strings**
2. Return a string containing the **detailed** analysis results
3. Do not enumerate/count all values, showing representative ones
4. **Also import necessary libraries**

Example function code snippet:\n
```python
def distr_analysis_[perspective](dirty_csv, attr_name):
    # Your logic here
    return 'Detailed description of the analysis results'
```\n
Provide your functions below:\n
        """
        return prompt, examples

    def validate_and_clean_function(self, function_code: str):
        try:
            ast.parse(function_code)
            return function_code
        except SyntaxError:
            return None

    def execute_function(self, function_code: str, attr_name: str):
        try:
            namespace = {'dirty_csv': self.dirty_csv, 'attr_name': attr_name, 'pd': pd, 'np': np,
                         'datetime': datetime, 'Counter': Counter, 're': re, 'collections': collections}
            setup_code = ("import pandas as pd\nimport numpy as np\nimport re\nfrom datetime import datetime\n"
                          "from typing import Dict, List\nfrom collections import Counter\n")
            exec(setup_code + "\n" + function_code, namespace)
            function_name = function_code.split("def ")[1].split("(")[0].strip()
            return namespace[function_name](self.dirty_csv, attr_name)
        except Exception as e:  # noqa: BLE001
            return f"Error executing function: {str(e)}"

    def analyze_data(self, attr_name: str, llm_response: str, output_file: str) -> str:
        functions = extract_analysis_funcs(llm_response)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Analysis Results for {attr_name}\n" + "=" * 50 + "\n")
        results = ""
        for i, func_code in enumerate(functions, 1):
            clean_code = self.validate_and_clean_function(func_code)
            if not clean_code:
                continue
            result = self.execute_function(clean_code, attr_name)
            if result is None:
                continue
            result = result if isinstance(result, str) else str(result)
            results += f"\n\n=== Data Distribution Analysis {i} ===\n"
            if len(result.split('\n')) > 30:
                result = '\n'.join(result.split('\n')[:30]) + "\n... Too long, only sample some examples."
            results = results + '\n' + result
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(f"\n\n=== Data Distribution Analysis Function {i} ===\n{clean_code}\n**Running Results:**\n{result}")
        return results


def extract_analysis_funcs(text_content):
    code_blocks = re.findall(r'```(.*?)```', text_content or '', re.DOTALL)
    func_list = []
    for code_block in code_blocks:
        if not code_block.endswith('\n'):
            code_block += '\n'
        func_list.extend(re.findall(r'def \w+\(.*?\):\n(?:[ \t]*\n)*(?: .*\n)+', code_block))
    return func_list
