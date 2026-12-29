# -*- coding: utf-8 -*-
"""DataPrep wrapper for ForestED explainable & robust LLM-induced error detection (2025)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    from dataprep.base import BaseEstimator
except ModuleNotFoundError:
    from base import BaseEstimator

try:
    import dataprep.tabular.detection.ForestED_modules as modules
except ModuleNotFoundError:
    try:
        import tabular.detection.ForestED_modules as modules
    except ModuleNotFoundError:
        import ForestED_modules as modules


class ForestED(BaseEstimator):
    """Ensemble of LLM-induced hybrid decision trees for tabular error detection (Wang et al., 2025).

    ForestED adopts an *LLM-as-an-inducer* paradigm:
      1. Builds a bounded, frequency-annotated Data Catalog over the dirty table.
      2. Selects high-uncertainty representative tuples via Gaussian Process (GP)
         uncertainty sampling and splits them into ``R`` disjoint partitions.
      3. Prompts an LLM on each partition to induce an executable hybrid decision
         tree (TreeED) combining symbolic Python ``rule`` nodes and bipartite
         GraphSAGE ``gnn`` link-classification nodes.
      4. Aggregates cell-level predictions across all ``R`` trees via a vectorized
         Dawid-Skene Expectation-Maximization (EM) consensus algorithm that
         jointly estimates tree reliabilities and posterior cell error probabilities.

    Parameters
    ----------
    model_name : str, optional
        OpenAI-compatible chat model identifier. When None, resolves from
        ``FORESTED_MODEL`` / ``ZEROED_MODEL`` environment variables or defaults
        to ``"gpt-5.6-terra"``.
    api_key : str, optional
        API key for the OpenAI-compatible endpoint. When None, resolves from
        ``OPENAI_API_KEY`` in the environment (with non-interactive shell rc fallback).
    base_url : str, optional
        Base URL for the OpenAI-compatible endpoint. When None, resolves from
        ``OPENAI_BASE_URL`` in the environment or ``"https://api.openai.com/v1"``.
    sample_frac : float, default=0.05
        Fraction ``rho`` of rows selected via GP uncertainty sampling.
    max_samples : int, default=100
        Upper cap on total sampled rows across all partitions (Section 5.1).
    partition_size : int, default=10
        Number of sampled rows fed to each TreeED induction prompt.
    n_trees : int, optional
        Optional cap on the number of induced trees ``R``. When None, ``R`` is
        determined automatically by ``ceil(sampled_rows / partition_size)``.
    consensus_strategy : str, default="dawid_skene"
        Ensemble aggregation method: ``"dawid_skene"`` (EM reliability-weighted
        consensus, paper default), ``"majority"``, or ``"unanimous"``.
    pred_model : str, default="gnn"
        Relational node backend: ``"gnn"`` (bipartite EdgeGNN, paper default),
        ``"mlp"`` (cell-level MLP classifier), or ``"rule_only"`` (disables GNN
        training for ``ForestED (wo gnn)`` ablation).
    gnn_hidden_dim : int, default=32
        Hidden embedding dimension of the two-layer EdgeGNN encoder.
    gnn_feat_dim : int, default=64
        Dimension of 108-bucket hashed Gaussian cell edge embeddings.
    gnn_epochs : int, default=10
        Training epochs per GNN node (matching ``decision_forest.py``).
    gnn_lr : float, default=1e-2
        Adam learning rate for GNN node training.
    em_max_iter : int, default=100
        Maximum Dawid-Skene EM iterations.
    em_tol : float, default=0.01
        Convergence threshold on L1 parameter change in EM (matching ``consensus.py``).
    min_tree_depth : int, default=4
        Minimum target tree depth instructed in the TreeED prompt.
    max_tree_depth : int, default=8
        Maximum target tree depth instructed in the TreeED prompt.
    max_catalog_samples : int, default=200
        Upper cap on categorical domain values in the Data Catalog to prevent API context overflow on massive tables.
    temperature : float, default=1.0
        Sampling temperature for LLM tree induction (matching ``decision_forest.py``).
    timeout : float, default=600.0
        Per-request timeout (seconds) for LLM API calls.
    max_retries : int, default=2
        Number of automatic retries when an LLM call fails or emits malformed JSON.
    max_workers : int, default=2
        Maximum concurrent threads for parallel partition tree induction.
    device : str, optional
        PyTorch device (``"cuda"`` or ``"cpu"``). When None, automatically uses
        ``"cuda"`` if available, else ``"cpu"``.
    llm_callable : callable, optional
        Custom Python callback ``llm_callable(prompt) -> json_str`` for offline
        testing or custom local inference backends.
    dataset_name : str, default="dataset"
        Identifier used in logs and optional persisted artifacts.
    result_dir : str, default="./temp/forested_results"
        Directory for logs and optional persisted trees/reliability reports.
    save_results : bool, default=False
        Whether to save catalog, tree specs, reliability CSV, and predictions
        under ``result_dir``.
    random_state : int, default=42
        Random seed for reproducible GP sampling and GNN initialization.
    verbose : bool, default=False
        Whether to print progress messages during tree induction and consensus.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        sample_frac: float = 0.05,
        max_samples: int = 100,
        partition_size: int = 10,
        n_trees: Optional[int] = None,
        consensus_strategy: str = "dawid_skene",
        pred_model: str = "gnn",
        gnn_hidden_dim: int = 32,
        gnn_feat_dim: int = 64,
        gnn_epochs: int = 10,
        gnn_lr: float = 1e-2,
        em_max_iter: int = 100,
        em_tol: float = 0.01,
        min_tree_depth: int = 4,
        max_tree_depth: int = 8,
        max_catalog_samples: int = 200,
        temperature: float = 1.0,
        timeout: float = 600.0,
        max_retries: int = 2,
        max_workers: int = 2,
        device: Optional[str] = None,
        llm_callable: Optional[Callable] = None,
        dataset_name: str = "dataset",
        result_dir: str = "./temp/forested_results",
        save_results: bool = False,
        random_state: int = 42,
        verbose: bool = False,
    ):
        if consensus_strategy not in ("dawid_skene", "majority", "unanimous"):
            raise ValueError(
                f"Invalid consensus_strategy '{consensus_strategy}'. "
                "Choose from ('dawid_skene', 'majority', 'unanimous')."
            )
        if pred_model not in ("gnn", "mlp", "rule_only"):
            raise ValueError(
                f"Invalid pred_model '{pred_model}'. Choose from ('gnn', 'mlp', 'rule_only')."
            )

        self.model_name = (
            model_name
            or os.environ.get("FORESTED_MODEL")
            or os.environ.get("ZEROED_MODEL")
            or "gpt-5.6-terra"
        )
        self.api_key = api_key
        self.base_url = base_url
        self.sample_frac = float(sample_frac)
        self.max_samples = int(max_samples)
        self.partition_size = int(partition_size)
        self.n_trees = int(n_trees) if n_trees is not None else None
        self.consensus_strategy = consensus_strategy
        self.pred_model = pred_model
        self.gnn_hidden_dim = int(gnn_hidden_dim)
        self.gnn_feat_dim = int(gnn_feat_dim)
        self.gnn_epochs = int(gnn_epochs)
        self.gnn_lr = float(gnn_lr)
        self.em_max_iter = int(em_max_iter)
        self.em_tol = float(em_tol)
        self.min_tree_depth = int(min_tree_depth)
        self.max_tree_depth = int(max_tree_depth)
        self.max_catalog_samples = int(max_catalog_samples)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.max_workers = max(1, int(max_workers))
        self.llm_callable = llm_callable
        self.dataset_name = dataset_name
        self.result_dir = result_dir
        self.save_results = bool(save_results)
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.temp_dir: Optional[str] = None

        self.device = modules.resolve_torch_device(device)

        self.logger = modules.Logger(
            result_dir=self.result_dir if self.save_results else None,
            verbose=self.verbose,
        )

        # Fitted state
        self.is_trained_: bool = False
        self.train_df_: Optional[pd.DataFrame] = None
        self.original_index_: Optional[pd.Index] = None
        self.original_columns_: Optional[pd.Index] = None
        self.full_catalog_: Optional[Dict[str, modules.ColumnCatalogEntry]] = None
        self.catalog_: Optional[Dict[str, modules.CatalogColumn]] = None
        self.sampled_indices_: Optional[np.ndarray] = None
        self.partitions_: List[List[int]] = []
        self.trees_: List[modules.InducedTree] = []
        self.tree_predictions_: List[np.ndarray] = []
        self.consensus_: Optional[modules.ConsensusResult] = None
        self.detected_mask_: Optional[pd.DataFrame] = None
        self.error_proba_df_: Optional[pd.DataFrame] = None
        self.tree_reliabilities_: Dict[int, float] = {}
        self.token_usage_: Dict[str, int] = {"prompt": 0, "completion": 0, "total": 0}

    def __getstate__(self) -> Dict[str, Any]:
        """Strip non-picklable custom callbacks and never serialize plaintext API keys."""
        state = self.__dict__.copy()
        if state.get("llm_callable") is not None:
            state["llm_callable"] = None
        return state

    def train(
        self,
        dirty_csv: Union[pd.DataFrame, str],
        **kwargs: Any,
    ) -> "ForestED":
        """Induce decision forest on ``dirty_csv`` and compute EM consensus error mask."""
        llm_cb = kwargs.get("llm_callable", self.llm_callable)
        df_str, orig_index, orig_cols = modules.prepare_string_dataframe(dirty_csv)

        if df_str.empty or df_str.shape[1] == 0:
            raise ValueError("Input dirty_csv cannot be empty.")

        self.logger.info(
            f"Building Data Catalog for '{self.dataset_name}' (shape={df_str.shape})..."
        )
        full_catalog = modules.build_full_data_catalog(
            df_str, max_catalog_samples=self.max_catalog_samples
        )
        catalog = modules.to_prompt_catalog_columns(full_catalog)

        # GP uncertainty sampling & partitioning (`gp_sampling.py`)
        if self.n_trees is not None:
            min_needed = min(len(df_str), self.partition_size * self.n_trees)
            effective_max = max(min_needed, min(self.max_samples, self.partition_size * self.n_trees))
        else:
            min_needed = 1
            effective_max = self.max_samples

        sampled_indices = modules.sample_by_gp_uncertainty(
            df_str,
            sample_frac=self.sample_frac,
            max_samples=effective_max,
            min_samples=min_needed,
            random_state=self.random_state,
        )
        partitions = modules.partition_sample_indices(
            sampled_indices,
            partition_size=self.partition_size,
            max_trees=self.n_trees,
        )
        self.logger.info(
            f"Selected {len(sampled_indices)} uncertain tuples across {len(partitions)} partition(s)."
        )

        # Precompute whole-table edge embeddings once and share across all trees
        cell_edge_feats = modules.encode_table_edge_features(
            df_str, feat_dim=self.gnn_feat_dim
        )

        effective_pred_model = "gnn" if self.pred_model == "gnn" else self.pred_model
        effective_epochs = 0 if self.pred_model == "rule_only" else self.gnn_epochs

        def _build_one(p_id: int, p_idx: List[int]) -> Tuple[int, modules.InducedTree, np.ndarray]:
            tree = modules.build_single_tree(
                partition_id=p_id,
                partition_indices=p_idx,
                df=df_str,
                catalog=catalog,
                cell_edge_feats=cell_edge_feats,
                model_name=self.model_name,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=self.temperature,
                timeout=self.timeout,
                max_retries=self.max_retries,
                llm_callable=llm_cb,
                gnn_feat_dim=self.gnn_feat_dim,
                gnn_hidden_dim=self.gnn_hidden_dim,
                gnn_epochs=effective_epochs,
                gnn_lr=self.gnn_lr,
                pred_model="mlp" if effective_pred_model == "mlp" else "gnn",
                device=self.device,
                min_tree_depth=self.min_tree_depth,
                max_tree_depth=self.max_tree_depth,
                random_state=self.random_state,
                logger=self.logger,
            )
            if self.pred_model == "rule_only":
                # Force GNN nodes to constant 0 branch in rule_only ablation
                for g_node in tree.gnn_models.values():
                    g_node.mode = "constant"
                    g_node.constant_prob = 0.0
            pred_mat, _ = tree.predict_table(
                df_str, cell_edge_feats=cell_edge_feats, device=self.device
            )
            return p_id, tree, pred_mat

        results_by_id: Dict[int, Tuple[modules.InducedTree, np.ndarray]] = {}
        n_workers = min(self.max_workers, len(partitions))

        if n_workers <= 1:
            for pid, p_indices in enumerate(partitions):
                _, tree_obj, p_mat = _build_one(pid, p_indices)
                results_by_id[pid] = (tree_obj, p_mat)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = {
                    pool.submit(_build_one, pid, p_indices): pid
                    for pid, p_indices in enumerate(partitions)
                }
                for fut in as_completed(futs):
                    pid, tree_obj, p_mat = fut.result()
                    results_by_id[pid] = (tree_obj, p_mat)

        ordered_ids = sorted(results_by_id.keys())
        trees = [results_by_id[i][0] for i in ordered_ids]
        tree_preds = [results_by_id[i][1] for i in ordered_ids]

        # Aggregate via Dawid-Skene EM consensus
        consensus = modules.run_em_consensus(
            tree_predictions=tree_preds,
            strategy=self.consensus_strategy,
            max_iter=self.em_max_iter,
            tol=self.em_tol,
        )

        total_tok = {"prompt": 0, "completion": 0, "total": 0}
        for t in trees:
            total_tok["prompt"] += t.token_usage.get("prompt", 0)
            total_tok["completion"] += t.token_usage.get("completion", 0)
            total_tok["total"] += t.token_usage.get("total", 0)

        detected_mask_df = pd.DataFrame(
            consensus.consensus_mask,
            index=orig_index,
            columns=orig_cols,
        )
        error_proba_df = pd.DataFrame(
            consensus.error_probs,
            index=orig_index,
            columns=orig_cols,
        )

        self.train_df_ = df_str
        self.original_index_ = orig_index
        self.original_columns_ = orig_cols
        self.full_catalog_ = full_catalog
        self.catalog_ = catalog
        self.sampled_indices_ = sampled_indices
        self.partitions_ = partitions
        self.trees_ = trees
        self.tree_predictions_ = tree_preds
        self.consensus_ = consensus
        self.detected_mask_ = detected_mask_df
        self.error_proba_df_ = error_proba_df
        self.tree_reliabilities_ = dict(consensus.tree_reliabilities)
        self.token_usage_ = total_tok
        self.is_trained_ = True

        if self.save_results:
            self._persist_artifacts()

        self.logger.info(
            f"Consensus complete ({consensus.iterations} EM iters): "
            f"detected {int(consensus.consensus_mask.sum())} error cells, "
            f"total_tokens={total_tok['total']}."
        )
        return self

    def predict(self, dirty_csv: Optional[Union[pd.DataFrame, str]] = None) -> pd.DataFrame:
        """Return cell-level boolean error mask DataFrame (True = predicted error)."""
        if not self.is_trained_ or self.detected_mask_ is None or self.train_df_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if dirty_csv is None:
            return self.detected_mask_.copy()

        target_df, target_idx, target_cols = modules.prepare_string_dataframe(dirty_csv)
        if (
            target_df.shape == self.train_df_.shape
            and list(target_df.columns) == list(self.train_df_.columns)
            and np.array_equal(target_df.to_numpy(), self.train_df_.to_numpy())
        ):
            return pd.DataFrame(
                self.detected_mask_.to_numpy().copy(),
                index=target_idx,
                columns=target_cols,
            )

        if list(target_df.columns) != list(self.train_df_.columns):
            raise ValueError(
                "Input DataFrame columns do not match the columns used during ForestED.train()."
            )

        mask_arr, _ = self._predict_out_of_sample(target_df)
        return pd.DataFrame(mask_arr, index=target_idx, columns=target_cols)

    def predict_proba(self, dirty_csv: Optional[Union[pd.DataFrame, str]] = None) -> pd.DataFrame:
        """Return cell-level posterior error probability DataFrame in ``[0, 1]``."""
        if not self.is_trained_ or self.error_proba_df_ is None or self.train_df_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if dirty_csv is None:
            return self.error_proba_df_.copy()

        target_df, target_idx, target_cols = modules.prepare_string_dataframe(dirty_csv)
        if (
            target_df.shape == self.train_df_.shape
            and list(target_df.columns) == list(self.train_df_.columns)
            and np.array_equal(target_df.to_numpy(), self.train_df_.to_numpy())
        ):
            return pd.DataFrame(
                self.error_proba_df_.to_numpy().copy(),
                index=target_idx,
                columns=target_cols,
            )

        if list(target_df.columns) != list(self.train_df_.columns):
            raise ValueError(
                "Input DataFrame columns do not match the columns used during ForestED.train()."
            )

        _, probs_arr = self._predict_out_of_sample(target_df)
        return pd.DataFrame(probs_arr, index=target_idx, columns=target_cols)

    def _predict_out_of_sample(self, target_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Run induced trees and learned EM confusion matrices on a new table without LLM calls."""
        assert self.consensus_ is not None
        cell_feats = modules.encode_table_edge_features(target_df, feat_dim=self.gnn_feat_dim)
        preds = [
            tree.predict_table(target_df, cell_edge_feats=cell_feats, device=self.device)[0]
            for tree in self.trees_
        ]
        return modules.apply_fitted_em_consensus(
            tree_predictions=preds,
            priors=self.consensus_.priors,
            confusion_matrices=self.consensus_.confusion_matrices,
            strategy=self.consensus_strategy,
        )

    def train_and_predict(
        self, dirty_csv: Union[pd.DataFrame, str], **kwargs: Any
    ) -> pd.DataFrame:
        """Fit ForestED on ``dirty_csv`` and return the boolean error detection mask."""
        self.train(dirty_csv, **kwargs)
        return self.predict()

    def evaluate(
        self,
        clean_data: Optional[Union[pd.DataFrame, str]] = None,
        ground_truth_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute cell-wise and tuple-wise Precision, Recall, and F1 against ground truth."""
        if not self.is_trained_ or self.train_df_ is None or self.detected_mask_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        metrics = modules.evaluate_detection_mask(
            dirty_df=self.train_df_,
            pred_mask_df=self.detected_mask_,
            clean_data=clean_data,
            ground_truth_mask=ground_truth_mask,
        )
        metrics["n_trees"] = len(self.trees_)
        metrics["sampled_tuples"] = int(len(self.sampled_indices_)) if self.sampled_indices_ is not None else 0
        metrics["total_tokens"] = int(self.token_usage_.get("total", 0))
        return metrics

    def explain_cell(
        self,
        row_idx: int,
        col: Union[int, str],
        dirty_csv: Optional[Union[pd.DataFrame, str]] = None,
    ) -> Dict[str, Any]:
        """Return multi-tree root-to-leaf explanation and EM reliability breakdown for one cell."""
        if not self.is_trained_ or self.train_df_ is None or self.consensus_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if dirty_csv is None:
            df_target = self.train_df_
            mask_df = self.detected_mask_
            proba_df = self.error_proba_df_
        else:
            df_target, _, _ = modules.prepare_string_dataframe(dirty_csv)
            mask_arr, prob_arr = self._predict_out_of_sample(df_target)
            mask_df = pd.DataFrame(mask_arr, columns=df_target.columns)
            proba_df = pd.DataFrame(prob_arr, columns=df_target.columns)

        col_name = df_target.columns[int(col)] if isinstance(col, int) else str(col)
        if col_name not in df_target.columns:
            raise KeyError(f"Column '{col_name}' not found in DataFrame.")
        col_idx = list(df_target.columns).index(col_name)

        cell_feats = modules.encode_table_edge_features(df_target, feat_dim=self.gnn_feat_dim)
        tree_traces = []
        for tree in self.trees_:
            tr = tree.explain_single_cell(
                df_target, row_idx=row_idx, col_name=col_name, cell_edge_feats=cell_feats, device=self.device
            )
            tr["reliability"] = round(self.tree_reliabilities_.get(tree.tree_id, 0.0), 4)
            tree_traces.append(tr)

        assert mask_df is not None and proba_df is not None
        return {
            "row_idx": int(row_idx),
            "column": col_name,
            "value": df_target.iat[row_idx, col_idx],
            "is_error": bool(mask_df.iat[row_idx, col_idx]),
            "error_probability": round(float(proba_df.iat[row_idx, col_idx]), 4),
            "tree_explanations": tree_traces,
        }

    def _persist_artifacts(self) -> None:
        """Save human-readable catalog, tree specifications, reliabilities, and mask."""
        os.makedirs(self.result_dir, exist_ok=True)
        cat_to_save = self.full_catalog_ if self.full_catalog_ is not None else self.catalog_
        if cat_to_save is not None:
            cat_path = os.path.join(self.result_dir, "catalog.json")
            with open(cat_path, "w", encoding="utf-8") as f:
                json.dump(
                    modules.to_json_safe({k: asdict(v) for k, v in cat_to_save.items()}),
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

        for tree in self.trees_:
            pdir = os.path.join(self.result_dir, f"partition_{tree.tree_id}")
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "tree_spec.json"), "w", encoding="utf-8") as f:
                json.dump([asdict(s) for s in tree.specs], f, indent=2, ensure_ascii=False)

        if self.tree_reliabilities_:
            rel_df = pd.DataFrame(
                [
                    {"tree_id": tid, "reliability": rel}
                    for tid, rel in sorted(self.tree_reliabilities_.items())
                ]
            )
            rel_df.to_csv(os.path.join(self.result_dir, "worker_reliability.csv"), index=False)

        if self.detected_mask_ is not None:
            self.detected_mask_.to_csv(os.path.join(self.result_dir, "predictions.csv"), index=False)
