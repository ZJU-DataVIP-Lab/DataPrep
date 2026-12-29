# -*- coding: utf-8 -*-
"""DataPrep wrapper for Raha configuration-free error detection (SIGMOD 2019)."""

from __future__ import annotations

import os
import pickle
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    from dataprep.base import BaseEstimator
except ModuleNotFoundError:
    from base import BaseEstimator

try:
    import dataprep.tabular.detection.Raha_modules as modules
except ModuleNotFoundError:
    try:
        import tabular.detection.Raha_modules as modules
    except ModuleNotFoundError:
        import Raha_modules as modules


class Raha(BaseEstimator):
    """Configuration-free cell-level error detector (Mahdavi et al., SIGMOD 2019).

    Raha automatically generates configurations across four error-detection
    families (Outlier Detection ``OD``, Pattern Violation ``PVD``, Rule Violation
    ``RVD``, and Knowledge-Base Violation ``KBVD``), clusters per-column cell
    feature vectors, samples ``labeling_budget`` representative tuples for user
    or oracle feedback, propagates labels within clusters, and trains per-column
    classifiers to output a cell-level boolean error mask.

    Parameters
    ----------
    labeling_budget : int, default=20
        Maximum number of tuples to sample for labeling (``theta_labels``).
    error_detection_algorithms : sequence of str, default=("OD", "PVD", "RVD", "KBVD")
        Active feature families. Supported: ``"OD"``, ``"PVD"``, ``"RVD"``,
        ``"KBVD"``, ``"TFIDF"``.
    classification_model : str, default="GBC"
        Per-column classifier code: ``"GBC"``, ``"ABC"``, ``"DTC"``, ``"GNB"``,
        ``"KNC"``, ``"SGDC"``, or ``"SVC"``.
    label_propagation_method : str, default="homogeneity"
        Cluster label conflict resolution: ``"homogeneity"`` or ``"majority"``.
    clustering_based_sampling : bool, default=True
        If True, use hierarchical clustering + softmax coverage sampling; if
        False, sample unlabeled tuples uniformly without cluster propagation.
    user_labeling_accuracy : float, default=1.0
        Simulated user labeling accuracy in ``[0, 1]`` when labeling with ground
        truth.
    strategy_filtering : bool, default=False
        If True, filter and adapt strategies from ``historical_datasets``
        (Algorithm 2 in Section 5 of the paper).
    historical_datasets : sequence of dict, optional
        Historical cleaned datasets for strategy filtering. Each dict accepts
        ``{"name": str, "dirty_df"|"path": ..., "clean_df"|"clean_path": ...}``.
    od_backend : str, default="dboost"
        Outlier detection backend: ``"dboost"`` (original Raha dBoost tool) or
        ``"native"`` (in-memory NumPy histogram & Gaussian strategies).
    kb_dir : str, optional
        Directory of KATARA knowledge-base TSV relation files. Defaults to the
        bundled DBpedia relations under ``Raha_tools/KATARA/knowledge-base``.
    clean_df : pd.DataFrame, optional
        Clean ground-truth DataFrame used to simulate user tuple labeling.
    clean_path : str, optional
        Path to clean ground-truth CSV used to simulate user tuple labeling.
    ground_truth_mask : pd.DataFrame or np.ndarray, optional
        Boolean ground-truth error mask (True = dirty cell) as an alternative to
        ``clean_df`` / ``clean_path`` for oracle tuple labeling.
    labeled_cells : dict or pd.DataFrame, optional
        Pre-supplied cell labels ``{(row_idx, col_idx_or_name): 0_or_1}`` or a
        partial label DataFrame (``1``/``True``=dirty, ``0``/``False``=clean,
        ``NaN``/``-1``=unlabeled).
    label_func : callable, optional
        Custom callback ``label_func(row_idx, row_series)`` returning a sequence
        or dict of ``0``/``1`` cell labels for each sampled tuple.
    interactive : bool, default=False
        If True and no oracle/callback/pre-labels are supplied, prompt via CLI
        ``input()`` to annotate sampled tuples.
    n_jobs : int, default=4
        Number of worker processes for running detection strategies (``1`` for
        sequential execution, ``-1`` for all CPU cores).
    dataset_name : str, default="dataset"
        Identifier used in logs and optional saved artifacts.
    result_dir : str, default="./temp/raha_results"
        Directory for logs and optional cached strategy profiles.
    save_results : bool, default=False
        Whether to persist strategy profiles and detection dataset pickle under
        ``result_dir``.
    random_state : int, optional, default=42
        Random seed for reproducible tuple sampling and classification.
    verbose : bool, default=False
        Whether to print step-by-step progress logs.
    """

    def __init__(
        self,
        labeling_budget: int = 20,
        error_detection_algorithms: Sequence[str] = ("OD", "PVD", "RVD", "KBVD"),
        classification_model: str = "GBC",
        label_propagation_method: str = "homogeneity",
        clustering_based_sampling: bool = True,
        user_labeling_accuracy: float = 1.0,
        strategy_filtering: bool = False,
        historical_datasets: Optional[Sequence[Dict[str, Any]]] = None,
        od_backend: str = "dboost",
        kb_dir: Optional[str] = None,
        clean_df: Optional[pd.DataFrame] = None,
        clean_path: Optional[str] = None,
        ground_truth_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        labeled_cells: Optional[Union[Dict[Tuple[int, Union[int, str]], Any], pd.DataFrame]] = None,
        label_func: Optional[Callable] = None,
        interactive: bool = False,
        n_jobs: int = 4,
        dataset_name: str = "dataset",
        result_dir: str = "./temp/raha_results",
        save_results: bool = False,
        random_state: Optional[int] = 42,
        verbose: bool = False,
        **kwargs: Any,
    ):
        self.labeling_budget = int(labeling_budget)
        self.error_detection_algorithms = list(error_detection_algorithms)
        self.classification_model = classification_model
        self.label_propagation_method = label_propagation_method
        self.clustering_based_sampling = bool(clustering_based_sampling)
        self.user_labeling_accuracy = float(user_labeling_accuracy)
        self.strategy_filtering = bool(strategy_filtering)
        self.historical_datasets = list(historical_datasets) if historical_datasets else []
        self.od_backend = od_backend
        self.kb_dir = modules.DEFAULT_KB_DIR if kb_dir is None else kb_dir
        self.clean_df = clean_df
        self.clean_path = clean_path
        self.ground_truth_mask = ground_truth_mask
        self.labeled_cells = labeled_cells
        self.label_func = label_func
        self.interactive = bool(interactive)
        self.n_jobs = int(n_jobs)
        self.dataset_name = dataset_name
        self.result_dir = result_dir
        self.save_results = bool(save_results)
        self.random_state = random_state
        self.verbose = bool(verbose)
        self.kwargs = kwargs

        self.temp_dir: Optional[str] = None
        self.is_trained_ = False
        self.dataset_: Optional[modules.RahaDataset] = None
        self.selected_strategies_: List[Tuple[str, Any]] = []
        self.strategy_profiles_: List[Dict[str, Any]] = []
        self.labeled_tuples_: Dict[int, int] = {}
        self.labeled_cells_: Dict[Tuple[int, int], List[Any]] = {}
        self.extended_labeled_cells_: Dict[Tuple[int, int], int] = {}
        self.detected_cells_: Dict[Tuple[int, int], str] = {}
        self.detected_mask_: Optional[pd.DataFrame] = None
        self.classifiers_: Dict[int, Any] = {}

        self.logger = modules.Logger(
            result_dir=self.result_dir if self.save_results else None,
            verbose=self.verbose,
        )

    def _resolve_clean_source(self, kwargs: Dict[str, Any]) -> Optional[Union[pd.DataFrame, str]]:
        for key in ("clean_df", "clean_csv", "clean_data"):
            if kwargs.get(key) is not None:
                return kwargs[key]
        if kwargs.get("clean_path") is not None:
            return kwargs["clean_path"]
        if self.clean_df is not None:
            return self.clean_df
        return self.clean_path

    def train(self, dirty_csv: Union[pd.DataFrame, str], **kwargs: Any) -> "Raha":
        """Run Raha's strategy generation, clustering, sampling/labeling, and classifier fit."""
        clean_source = self._resolve_clean_source(kwargs)
        gt_mask = kwargs.get("ground_truth_mask", self.ground_truth_mask)
        user_labels = kwargs.get("labeled_cells", self.labeled_cells)
        callback = kwargs.get("label_func", self.label_func)
        interactive = bool(kwargs.get("interactive", self.interactive))

        if self.save_results:
            os.makedirs(self.result_dir, exist_ok=True)

        d = modules.RahaDataset(
            dirty_data=dirty_csv,
            clean_data=clean_source,
            ground_truth_mask=gt_mask,
            name=self.dataset_name,
            results_folder=self.result_dir if self.save_results else None,
        )

        if (
            not d.has_ground_truth
            and user_labels is None
            and callback is None
            and not interactive
            and self.labeling_budget > 0
        ):
            raise ValueError(
                "Raha is a semi-supervised detector requiring up to `labeling_budget` tuple labels. "
                "Please supply one of: `clean_df` / `clean_path` / `ground_truth_mask` (oracle simulation), "
                "`labeled_cells` (pre-annotated cells), `label_func` (callback), or `interactive=True`."
            )

        np_rng = np.random.default_rng(self.random_state)
        py_rng = random.Random(self.random_state)

        # 1. Select or enumerate strategies
        if self.strategy_filtering and self.historical_datasets:
            strategies = modules.select_strategies_via_historical_data(
                new_df=d.dataframe,
                historical_datasets=self.historical_datasets,
                algorithms=self.error_detection_algorithms,
                od_backend=self.od_backend,
                kb_dir=self.kb_dir,
                n_jobs=self.n_jobs,
                logger=self.logger,
            )
        else:
            strategies = modules.enumerate_strategies(
                df=d.dataframe,
                algorithms=self.error_detection_algorithms,
                od_backend=self.od_backend,
                kb_dir=self.kb_dir,
            )
        self.selected_strategies_ = strategies

        # 2. Run strategies
        d.strategy_profiles = modules.run_strategies_on_dataframe(
            df=d.dataframe,
            strategies=strategies,
            dataset_name=self.dataset_name,
            od_backend=self.od_backend,
            n_jobs=self.n_jobs,
            cache_dir=self.result_dir if self.save_results else None,
            save_results=self.save_results,
            logger=self.logger,
        )

        # 3. Feature generation
        modules.generate_features(d, self.error_detection_algorithms, logger=self.logger)

        # 4. Hierarchical clustering
        effective_budget = min(max(0, self.labeling_budget), len(d.dataframe))
        modules.build_clusters(d, effective_budget, logger=self.logger)

        # 5 & 6. Pre-supplied labels and/or iterative tuple sampling + labeling
        if user_labels is not None:
            modules.ingest_user_provided_labels(d, user_labels)

        while len(d.labeled_tuples) < effective_budget:
            if not (d.has_ground_truth or callback is not None or interactive):
                break
            modules.sample_tuple(
                d,
                clustering_based_sampling=self.clustering_based_sampling,
                rng=np_rng,
                logger=self.logger,
            )
            if callback is not None:
                modules.label_tuple_with_callback(d, callback, logger=self.logger)
            elif d.has_ground_truth:
                modules.label_tuple_with_ground_truth(
                    d,
                    user_labeling_accuracy=self.user_labeling_accuracy,
                    py_rng=py_rng,
                    logger=self.logger,
                )
            elif interactive:
                modules.label_tuple_interactively(d)

        # 7. Propagate labels through clusters
        modules.propagate_labels(
            d,
            clustering_based_sampling=self.clustering_based_sampling,
            label_propagation_method=self.label_propagation_method,
            logger=self.logger,
        )

        # 8 & 9. Train per-column classifiers and infer cell-level errors
        detected_cells, classifiers = modules.train_and_predict_columns(
            d,
            classification_model=self.classification_model,
            random_state=self.random_state,
            logger=self.logger,
        )

        if self.save_results:
            ed_dir = os.path.join(self.result_dir, "error-detection")
            os.makedirs(ed_dir, exist_ok=True)
            with open(os.path.join(ed_dir, "detection.dataset"), "wb") as f:
                pickle.dump(d, f)

        self.dataset_ = d
        self.strategy_profiles_ = d.strategy_profiles
        self.labeled_tuples_ = dict(d.labeled_tuples)
        self.labeled_cells_ = dict(d.labeled_cells)
        self.extended_labeled_cells_ = dict(d.extended_labeled_cells)
        self.detected_cells_ = dict(detected_cells)
        self.classifiers_ = classifiers
        self.detected_mask_ = modules.detected_cells_to_mask(
            detected_cells,
            index=d.original_index,
            columns=d.original_columns,
        )
        self.is_trained_ = True
        return self

    def predict(self, dirty_csv: Optional[Union[pd.DataFrame, str]] = None) -> pd.DataFrame:
        """Return the cell-level boolean error mask DataFrame (True = erroneous cell)."""
        if not self.is_trained_ or self.dataset_ is None or self.detected_mask_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if dirty_csv is None:
            return self.detected_mask_.copy()

        # Check if dirty_csv matches the training dataset
        target = modules.RahaDataset(dirty_data=dirty_csv, name=self.dataset_name)
        if (
            target.dataframe.shape == self.dataset_.dataframe.shape
            and list(target.dataframe.columns) == list(self.dataset_.dataframe.columns)
            and np.array_equal(target.dataframe.to_numpy(), self.dataset_.dataframe.to_numpy())
        ):
            return pd.DataFrame(
                self.detected_mask_.to_numpy().copy(),
                index=target.original_index,
                columns=target.original_columns,
            )

        # Out-of-sample DataFrame with identical columns: run same strategies & apply fitted classifiers
        if list(target.dataframe.columns) != list(self.dataset_.dataframe.columns):
            raise ValueError(
                "Input DataFrame columns do not match the columns used during Raha.train()."
            )

        target.strategy_profiles = modules.run_strategies_on_dataframe(
            df=target.dataframe,
            strategies=self.selected_strategies_,
            dataset_name=self.dataset_name,
            od_backend=self.od_backend,
            n_jobs=self.n_jobs,
            save_results=False,
        )
        # Build raw (unfiltered) strategy feature matrix aligned with training strategies
        n_rows, n_cols = target.dataframe.shape
        n_strats = len(self.selected_strategies_)
        detected_cells: Dict[Tuple[int, int], str] = {}

        for j in range(n_cols):
            kind, model_obj = self.classifiers_[j]
            if kind == "constant":
                if model_obj == 1:
                    for i in range(n_rows):
                        detected_cells[(i, j)] = "DETECTED_ERROR"
                continue

            fv = np.zeros((n_rows, n_strats), dtype=float)
            for s_idx, prof in enumerate(target.strategy_profiles):
                for r_idx, c_idx in prof["output"]:
                    if c_idx == j and 0 <= r_idx < n_rows:
                        fv[r_idx, s_idx] = 1.0

            vec_used = (
                self.dataset_.column_tfidf_vectorizers[j]
                if j < len(self.dataset_.column_tfidf_vectorizers)
                else None
            )
            if vec_used is not None:
                tfidf = vec_used.transform(target.dataframe.iloc[:, j].tolist()).toarray()
                fv = np.column_stack((fv, tfidf)) if fv.size else tfidf

            keep_mask = (
                self.dataset_.column_non_constant_masks[j]
                if j < len(self.dataset_.column_non_constant_masks)
                else None
            )
            if keep_mask is not None and len(keep_mask) == fv.shape[1]:
                fv = fv[:, keep_mask]

            preds = model_obj.predict(fv)
            for i, p_val in enumerate(preds):
                if p_val:
                    detected_cells[(i, j)] = "DETECTED_ERROR"

        return modules.detected_cells_to_mask(
            detected_cells,
            index=target.original_index,
            columns=target.original_columns,
        )

    def train_and_predict(
        self, dirty_csv: Union[pd.DataFrame, str], **kwargs: Any
    ) -> pd.DataFrame:
        """Fit Raha on ``dirty_csv`` and return the boolean error detection mask."""
        self.train(dirty_csv, **kwargs)
        return self.predict()

    def evaluate(
        self,
        clean_data: Optional[Union[pd.DataFrame, str]] = None,
        ground_truth_mask: Optional[Union[pd.DataFrame, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute cell-wise and tuple-wise Precision, Recall, and F1."""
        if not self.is_trained_ or self.dataset_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        eval_ds = self.dataset_
        if clean_data is not None or ground_truth_mask is not None:
            eval_ds = modules.RahaDataset(
                dirty_data=self.dataset_.dataframe,
                clean_data=clean_data,
                ground_truth_mask=ground_truth_mask,
                name=self.dataset_name,
            )

        p, r, f1 = eval_ds.get_error_detection_evaluation(self.detected_cells_)
        tp_p, tp_r, tp_f1 = eval_ds.get_tuple_wise_evaluation(self.detected_cells_)
        return {
            "precision": p,
            "recall": r,
            "f1": f1,
            "tuple_precision": tp_p,
            "tuple_recall": tp_r,
            "tuple_f1": tp_f1,
            "labeled_tuples": len(self.labeled_tuples_),
            "detected_cells": len(self.detected_cells_),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["label_func"] = None
        return state
