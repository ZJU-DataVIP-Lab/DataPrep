import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd

from dataprep.base import BaseEstimator
import dataprep.tabular.detection.ZeroED_modules as mo


class ZeroED(BaseEstimator):
    """ZeroED zero-shot error detection, aligned with the official implementation.

    Parameters mirroring official ``run_config.yaml``:
        n_method        label ratio per attribute, e.g. '5%' (official default). For backward
                        compatibility a clustering method name ('kmeans', 'agglomerative',
                        'dbscan', 'random') is also accepted here and then the ratio is 5%.
        cluster_method  'random' (hard-coded in official main.py), 'kmeans', 'agglomerative', 'dbscan'
        rel_top         number of related attributes (official config: 2)
        pre_func_use / related_attrs / distri_analysis / guide_use / err_gen_use
    """

    def __init__(self,
                 model_name="Pro/Qwen/Qwen2.5-7B-Instruct",
                 api_use=True,
                 base_url='https://api.siliconflow.cn/v1/',
                 local_model_use=True,
                 n_method='5%',
                 cluster_method='random',
                 verbose=True,
                 result_dir='./result',
                 related_attrs=True,
                 distri_analysis=True,
                 guide_use=True,
                 err_gen_use=True,
                 pre_func_use=True,
                 rel_top=2,
                 func_val_threshold=0.6,
                 err_check_val_num_per_query=20,
                 api_key=None,
                 fasttext_path=None,
                 dataset_name='dataset',
                 max_workers=8,
                 mlp_max_iter=5000,
                 seed=0,
                 **kwargs):
        self.model_name = model_name
        self.api_use = api_use
        self.base_url = base_url
        self.local_model_use = local_model_use
        if isinstance(n_method, str) and n_method.lower() in mo.CLUSTER_METHODS:
            cluster_method, n_method = n_method.lower(), '5%'
        self.n_method = n_method
        self.cluster_method = cluster_method
        self.verbose = verbose
        self.result_dir = result_dir
        self.related_attrs = related_attrs
        self.distri_analysis = distri_analysis
        self.guide_use = guide_use
        self.err_gen_use = err_gen_use
        self.pre_func_use = pre_func_use
        self.rel_top = rel_top
        self.func_val_threshold = func_val_threshold
        self.err_check_val_num_per_query = err_check_val_num_per_query
        self.api_key = api_key
        self.fasttext_path = (fasttext_path or os.environ.get('ZEROED_FASTTEXT_PATH')
                              or './cc.en.300.bin')
        self.dataset_name = dataset_name
        self.max_workers = max_workers
        self.mlp_max_iter = mlp_max_iter
        self.seed = seed

        self.related_attrs_: Dict[str, List[str]] = {}
        self.generated_funcs: Dict[str, List[str]] = {}   # final is_clean_* code per attr
        self.local_models: Dict[str, object] = {}         # MLPClassifier or constant label per attr
        self.columns_: List[str] = []
        self.is_trained_ = False
        self.temp_dir = None

        os.makedirs(result_dir, exist_ok=True)
        self.logger = mo.Logger(result_dir)

    # ------------------------------------------------------------------ helpers
    def _params(self):
        return {
            'model_name': self.model_name, 'api_use': self.api_use, 'base_url': self.base_url,
            'api_key': self.api_key, 'result_dir': self.result_dir, 'guide_use': self.guide_use,
            'err_check_val_num_per_query': self.err_check_val_num_per_query,
            'dataset_name': self.dataset_name,
        }

    def _map_attrs(self, fn, attrs, stage):
        self.logger.info(f"{stage} ({len(attrs)} attributes)...")
        with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as ex:
            futures = {a: ex.submit(fn, a) for a in attrs}
            out = {}
            for a, fut in futures.items():
                try:
                    out[a] = fut.result()
                except Exception as e:  # noqa: BLE001
                    self.logger.error(f"  {stage} failed for '{a}': {e!r}")
                    out[a] = None
        return out

    def _rng(self, attr, stage):
        return random.Random(f"{self.seed}-{stage}-{attr}")

    def _vec(self, n_cols):
        return mo.VecCache(mo.load_fasttext(self.fasttext_path, n_cols))

    # ------------------------------------------------------------------ train
    def train(self, dirty_csv: pd.DataFrame, **kwargs):
        self._create_temp_dir(prefix="zeroed_train_")
        df = mo.to_str_frame(dirty_csv)
        attrs = list(df.columns)
        self.columns_ = attrs
        params = self._params()
        label_ratio = mo.parse_label_ratio(self.n_method)
        self.logger.info(f"Starting ZeroED on {df.shape}, label ratio={label_ratio}, "
                         f"cluster={self.cluster_method}, rel_top={self.rel_top}")

        # 1. related attributes
        rel = mo.compute_related_attrs(df, self.rel_top, self.related_attrs)
        self.related_attrs_ = rel
        with open(os.path.join(self.result_dir, 'related_attrs_dict.json'), 'w', encoding='utf-8') as f:
            json.dump(rel, f, ensure_ascii=False, indent=2)

        # 2. preliminary functions
        pre_funcs = {a: [] for a in attrs}
        if self.pre_func_use:
            res = self._map_attrs(lambda a: mo.gen_pre_funcs(df, a, rel[a], params, self._rng(a, 'pre')),
                                  attrs, "Preliminary function generation")
            pre_funcs = {a: (res[a] or []) for a in attrs}

        # 3. clustering
        self.logger.info(f"Loading fastText from {self.fasttext_path} (dim={len(attrs)})...")
        vec = self._vec(len(attrs))
        centers, clusters = {}, {}
        for a in attrs:
            feat = mo.build_cluster_features(df, a, rel, pre_funcs, vec)
            centers[a], clusters[a] = mo.run_clustering(feat, df, a, rel[a], label_ratio,
                                                        self.cluster_method, self.seed)
        self.logger.info("Clustering done: " + ", ".join(f"{a}={len(centers[a])}" for a in attrs))

        # 4. distribution analysis
        analy = {a: '' for a in attrs}
        if self.distri_analysis:
            res = self._map_attrs(lambda a: mo.run_distri_analysis(df, a, params), attrs, "Distribution analysis")
            analy = {a: (res[a] or '') for a in attrs}

        # 5. guidelines
        guides = {a: '' for a in attrs}
        if self.guide_use:
            res = self._map_attrs(lambda a: mo.gen_guide(df, a, centers[a], analy[a], params), attrs,
                                  "Guideline generation")
            guides = {a: (res[a] or '') for a in attrs}

        # 6. LLM labeling of centers
        res = self._map_attrs(lambda a: mo.llm_label_centers(df, a, rel[a], centers[a], guides[a], params,
                                                             self._rng(a, 'label')),
                              attrs, "LLM labeling")
        center_labels = {}
        for a in attrs:
            labels, matched = res[a] if res[a] else ({c: 0 for c in centers[a]}, 0)
            center_labels[a] = labels
            self.logger.info(f"  {a}: {sum(labels.values())}/{len(labels)} centers dirty, "
                             f"{matched}/{len(labels)} parsed from LLM output")

        # 7. label propagation
        clean_rows, dirty_rows = {}, {}
        for a in attrs:
            cl, dl = [], []
            for c, members in zip(centers[a], clusters[a]):
                (dl if center_labels[a][c] == 1 else cl).extend(members)
            clean_rows[a], dirty_rows[a] = cl, dl

        # 8. function generation
        res = self._map_attrs(lambda a: mo.gen_err_funcs(df, a, rel[a], center_labels[a], params,
                                                         self._rng(a, 'func')),
                              attrs, "Function generation")
        funcs = {a: (res[a] or []) for a in attrs}

        # 9. error generation
        gen_errs = {a: [] for a in attrs}
        if self.err_gen_use:
            res = self._map_attrs(lambda a: mo.gen_errors(df, a, rel[a], center_labels[a], params), attrs,
                                  "Error generation")
            gen_errs = {a: (res[a] or []) for a in attrs}

        # 10. function filtering + clean-label refinement
        for a in attrs:
            n_before, n_clean = len(funcs[a]), len(clean_rows[a])
            funcs[a], clean_rows[a] = mo.filter_funcs_and_labels(df, a, rel[a], funcs[a], clean_rows[a],
                                                                 center_labels[a], self.func_val_threshold)
            self.logger.info(f"  {a}: funcs {n_before}->{len(funcs[a])}, clean labels {n_clean}->"
                             f"{len(clean_rows[a])}, dirty labels {len(dirty_rows[a])}, "
                             f"generated errors {len(gen_errs[a])}")
        self.generated_funcs = funcs

        # 11. local models
        self.logger.info("Training local MLP models...")
        for a in attrs:
            cache: Dict = {}
            X, y = [], []
            for rows, lbl in ((clean_rows[a], 0), (dirty_rows[a], 1)):
                for i in rows:
                    X.append(mo.tuple_features(funcs[a], mo.tuple_dict(df, i, a, rel[a]), a, vec, cache))
                    y.append(lbl)
            for val in gen_errs[a]:
                X.append(mo.tuple_features(funcs[a], val, a, vec, cache))
                y.append(1)
            X = np.asarray(X, dtype=np.float32) if X else np.zeros((0, 1), dtype=np.float32)
            self.local_models[a] = mo.train_attr_model(X, np.asarray(y, dtype=int), self.mlp_max_iter)

        self.is_trained_ = True
        self.logger.info("ZeroED training complete.")
        try:
            self._save_checkpoint("zeroed_detector_complete.pkl")
        except Exception as e:  # noqa: BLE001
            self.logger.warning(f"Checkpoint save skipped: {e!r}")
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, dirty_csv: pd.DataFrame) -> pd.DataFrame:
        if not self.is_trained_:
            raise RuntimeError("Model is not trained. Run .train() first!")
        df = mo.to_str_frame(dirty_csv)
        mask = pd.DataFrame(False, index=range(len(df)), columns=df.columns)
        vec = self._vec(len(self.columns_)) if self.local_model_use else None

        for a in df.columns:
            if a not in self.related_attrs_:
                continue
            rel = self.related_attrs_[a]
            funcs = self.generated_funcs.get(a, [])
            cache: Dict = {}
            vals = [mo.tuple_dict(df, i, a, rel) for i in range(len(df))]
            if self.local_model_use:
                model = self.local_models.get(a, 0)
                if isinstance(model, (int, np.integer)):
                    mask[a] = bool(model)
                    continue
                X = np.asarray([mo.tuple_features(funcs, v, a, vec, cache) for v in vals], dtype=np.float32)
                mask[a] = model.predict(X).astype(int) == 1
            elif funcs:
                # Function-only mode (not in the official pipeline): dirty if any function says dirty.
                mask[a] = [any(o == 0 for o in mo.func_outputs(funcs, v, a, cache)) for v in vals]

        mask.index = dirty_csv.index
        mask.columns = dirty_csv.columns
        return mask

    def train_and_predict(self, dirty_csv: pd.DataFrame) -> pd.DataFrame:
        self.train(dirty_csv)
        return self.predict(dirty_csv)
