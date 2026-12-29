# -*- coding: utf-8 -*-
"""DataPrep wrapper for Baran configuration-free error correction (PVLDB 2020)."""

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
    import dataprep.tabular.correction.Baran_modules as modules
except ModuleNotFoundError:
    try:
        import tabular.correction.Baran_modules as modules
    except ModuleNotFoundError:
        import Baran_modules as modules


class Baran(BaseEstimator):
    """Configuration-free cell-level error corrector (Mahdavi & Abedjan, PVLDB 2020).

    Baran combines Value-based (``VaM``), Vicinity-based (``ViM``), and
    Domain-based (``DoM``) error corrector models into dense candidate-fitness
    feature vectors, iteratively samples up to ``labeling_budget`` informative
    tuples for user/oracle repair examples, optionally leverages transfer
    learning from pretrained Wikipedia revision models, and predicts final
    cell-level repairs via per-column binary classifiers.

    Parameters
    ----------
    labeling_budget : int, default=20
        Maximum number of tuples sampled for user/oracle corrections (``theta_Labels``).
    classification_model : str, default="ABC"
        Per-column binary classifier code: ``"ABC"`` (AdaBoost, paper default),
        ``"DTC"``, ``"GBC"``, ``"GNB"``, ``"KNC"``, ``"SGDC"``, or ``"SVC"``.
    error_corrector_models : sequence of str, default=("VaM", "ViM", "DoM")
        Active context corrector families: Value (``"VaM"``), Vicinity (``"ViM"``),
        and Domain (``"DoM"``).
    value_encodings : sequence of str, default=("identity", "unicode")
        Value encodings used by Value-based corrector models.
    use_pretrained_value_models : bool, default=False
        If True, initialize Value-based models with Wikipedia transfer-learning
        weights (``Baran (with TL)`` in Table 3 of the paper).
    pretrained_models_path : str, optional
        Custom path to a bz2/pickled pretrained value-based models file. When
        ``use_pretrained_value_models=True`` and this is None, uses the bundled
        ``Baran_tools/pretrained_value_based_models.dictionary``.
    tuple_sampling : str, default="baran"
        Tuple sampling method: ``"baran"`` (Eq. 2 informative scoring) or
        ``"uniform"`` (uniform sampling over erroneous tuples).
    use_prediction_confidence : bool, default=True
        If True, select the highest-confidence positive candidate per error cell.
    min_candidate_probability : float, default=0.0
        Minimum conditional probability threshold for candidate generation.
    user_labeling_accuracy : float, default=1.0
        Simulated user correction accuracy in ``[0, 1]`` in ground-truth oracle mode.
    detection_mask : pd.DataFrame, np.ndarray, or dict, optional
        Boolean error detection mask (True = detected error) or ``{(row, col): ...}``
        dictionary from an upstream detector (e.g., ``Raha``, ``ZeroED``, ``Horizon``).
    detection_path : str, optional
        Path to a CSV boolean error detection mask file.
    raha_detector : Raha, optional
        A fitted ``Raha`` detector instance. When supplied, Baran automatically
        uses ``raha_detector.detected_cells_``. If ``integrated_raha=True``,
        Baran also reuses Raha's already-labeled tuples (``Raha + Baran (In)``
        in Section 6.6 / Table 7 of the paper) without extra user labels.
    integrated_raha : bool, default=False
        When ``raha_detector`` is supplied, if True, reuse Raha's sampled tuple
        annotations directly without sampling additional tuples.
    use_perfect_detection : bool, default=False
        If True and no ``detection_mask``/``detection_path``/``raha_detector``
        is provided, derive the oracle detection mask ``dirty != clean`` for
        upper-bound ``Perfect ED + Baran`` benchmarking.
    apply_only_detected : bool, default=False
        If True, strictly restrict output modifications to cells marked in the
        initial ``detection_mask`` (even on user-sampled tuples where the user
        spotted an undetected error).
    clean_df : pd.DataFrame, optional
        Clean ground-truth DataFrame used to simulate user tuple corrections.
    clean_path : str, optional
        Path to clean ground-truth CSV used to simulate user tuple corrections.
    labeled_cells : dict, optional
        Pre-supplied cell corrections ``{(row_idx, col_idx_or_name): corrected_str}``
        or ``{(row_idx, col_idx_or_name): [is_error_int, corrected_str]}``.
    correction_func : callable, optional
        Callback ``correction_func(row_idx, row_series, detected_col_names)``
        returning corrected cell strings (dict or sequence) for each sampled tuple.
    interactive : bool, default=False
        If True and no oracle/callback/pre-labels are supplied, prompt via CLI
        ``input()`` to repair sampled tuples.
    dataset_name : str, default="dataset"
        Dataset identifier for logs and saved results.
    result_dir : str, default="./temp/baran_results"
        Output directory for logs and optional persisted artifacts.
    save_results : bool, default=False
        Whether to persist ``correction.dataset`` under ``result_dir``.
    random_state : int, optional, default=42
        Random seed for reproducible tuple tie-breaking and classifier training.
    verbose : bool, default=False
        Whether to print step-by-step progress logs.
    """

    def __init__(
        self,
        labeling_budget: int = 20,
        classification_model: str = "ABC",
        error_corrector_models: Sequence[str] = ("VaM", "ViM", "DoM"),
        value_encodings: Sequence[str] = ("identity", "unicode"),
        use_pretrained_value_models: bool = False,
        pretrained_models_path: Optional[str] = None,
        tuple_sampling: str = "baran",
        use_prediction_confidence: bool = True,
        min_candidate_probability: float = 0.0,
        user_labeling_accuracy: float = 1.0,
        detection_mask: Optional[Union[pd.DataFrame, np.ndarray, Dict[Tuple[int, Any], Any]]] = None,
        detection_path: Optional[str] = None,
        raha_detector: Optional[Any] = None,
        integrated_raha: bool = False,
        use_perfect_detection: bool = False,
        apply_only_detected: bool = False,
        clean_df: Optional[pd.DataFrame] = None,
        clean_path: Optional[str] = None,
        labeled_cells: Optional[Dict[Tuple[int, Union[int, str]], Any]] = None,
        correction_func: Optional[Callable] = None,
        interactive: bool = False,
        dataset_name: str = "dataset",
        result_dir: str = "./temp/baran_results",
        save_results: bool = False,
        random_state: Optional[int] = 42,
        verbose: bool = False,
        **kwargs: Any,
    ):
        self.labeling_budget = int(labeling_budget)
        self.classification_model = classification_model
        self.error_corrector_models = list(error_corrector_models)
        self.value_encodings = list(value_encodings)
        self.use_pretrained_value_models = bool(use_pretrained_value_models)
        self.pretrained_models_path = pretrained_models_path
        self.tuple_sampling = tuple_sampling
        self.use_prediction_confidence = bool(use_prediction_confidence)
        self.min_candidate_probability = float(min_candidate_probability)
        self.user_labeling_accuracy = float(user_labeling_accuracy)
        self.detection_mask = detection_mask
        self.detection_path = detection_path
        self.raha_detector = raha_detector
        self.integrated_raha = bool(integrated_raha)
        self.use_perfect_detection = bool(use_perfect_detection)
        self.apply_only_detected = bool(apply_only_detected)
        self.clean_df = clean_df
        self.clean_path = clean_path
        self.labeled_cells = labeled_cells
        self.correction_func = correction_func
        self.interactive = bool(interactive)
        self.dataset_name = dataset_name
        self.result_dir = result_dir
        self.save_results = bool(save_results)
        self.random_state = random_state
        self.verbose = bool(verbose)
        self.kwargs = kwargs

        self.temp_dir: Optional[str] = None
        self.is_trained_ = False
        self.dataset_: Optional[modules.BaranDataset] = None
        self.detected_cells_: Dict[Tuple[int, int], Any] = {}
        self.labeled_tuples_: Dict[int, int] = {}
        self.labeled_cells_: Dict[Tuple[int, int], List[Any]] = {}
        self.corrected_cells_: Dict[Tuple[int, int], str] = {}
        self.repaired_df_: Optional[pd.DataFrame] = None
        self.repair_mask_: Optional[pd.DataFrame] = None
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

    def _resolve_pretrained_path(self) -> Optional[str]:
        if self.pretrained_models_path:
            return self.pretrained_models_path
        if self.use_pretrained_value_models:
            return modules.DEFAULT_PRETRAINED_MODELS_PATH
        return None

    def _ingest_prelabeled_cells(
        self,
        d: modules.BaranDataset,
        raw_labels: Dict[Tuple[int, Union[int, str]], Any],
    ) -> List[int]:
        """Load pre-supplied cell corrections into d and return newly added tuple indices."""
        n_rows, n_cols = d.dataframe.shape
        col_to_idx = {str(col): idx for idx, col in enumerate(d.dataframe.columns)}
        touched_tuples: Dict[int, None] = {}

        for (r_key, c_key), val in raw_labels.items():
            r_idx = int(r_key)
            c_idx = (
                col_to_idx[str(c_key)]
                if not isinstance(c_key, (int, np.integer)) and str(c_key) in col_to_idx
                else int(c_key)
            )
            if not (0 <= r_idx < n_rows and 0 <= c_idx < n_cols):
                continue
            dirty_val = d.dataframe.iat[r_idx, c_idx]
            if isinstance(val, (list, tuple)) and len(val) >= 2:
                corr_val = modules.value_normalizer(val[1])
                err_flag = int(bool(val[0]))
            else:
                corr_val = modules.value_normalizer(val)
                err_flag = int(corr_val != dirty_val)
            d.labeled_cells[(r_idx, c_idx)] = [err_flag, corr_val]
            touched_tuples[r_idx] = None

        # Fill clean cells on touched tuples that were omitted from sparse dict
        for r_idx in touched_tuples:
            d.labeled_tuples[r_idx] = 1
            for j in range(n_cols):
                if (r_idx, j) not in d.labeled_cells:
                    d.labeled_cells[(r_idx, j)] = [0, d.dataframe.iat[r_idx, j]]

        return list(touched_tuples.keys())

    def train(self, dirty_csv: Union[pd.DataFrame, str], **kwargs: Any) -> "Baran":
        """Initialize context models, sample/label tuples, and infer cell-level repairs."""
        clean_source = self._resolve_clean_source(kwargs)
        det_mask = kwargs.get("detection_mask", self.detection_mask)
        det_path = kwargs.get("detection_path", self.detection_path)
        raha_det = kwargs.get("raha_detector", self.raha_detector)
        integrated_raha = bool(kwargs.get("integrated_raha", self.integrated_raha))
        use_perfect = bool(kwargs.get("use_perfect_detection", self.use_perfect_detection))
        user_labels = kwargs.get("labeled_cells", self.labeled_cells)
        callback = kwargs.get("correction_func", self.correction_func)
        interactive = bool(kwargs.get("interactive", self.interactive))

        d = modules.BaranDataset(
            dirty_data=dirty_csv,
            clean_data=clean_source,
            name=self.dataset_name,
        )

        # 1. Resolve detected error cells E
        if det_mask is not None:
            detected_cells = modules.parse_detection_mask_to_cells(det_mask, d.dataframe)
        elif det_path is not None:
            detected_cells = modules.parse_detection_mask_to_cells(det_path, d.dataframe)
        elif raha_det is not None:
            if not getattr(raha_det, "is_trained_", False):
                raise ValueError("Supplied `raha_detector` is not trained yet. Call raha_detector.train() first.")
            detected_cells = modules.parse_detection_mask_to_cells(raha_det.detected_cells_, d.dataframe)
        elif use_perfect:
            if not d.has_ground_truth:
                raise ValueError("`use_perfect_detection=True` requires `clean_df` or `clean_path`.")
            detected_cells = d.get_actual_errors_dictionary()
        else:
            raise ValueError(
                "Baran requires detected error positions. Please provide `detection_mask`, "
                "`detection_path`, `raha_detector`, or set `use_perfect_detection=True` "
                "(with `clean_df` / `clean_path`) for upper-bound evaluation."
            )

        d.detected_cells = dict(detected_cells)
        d.column_errors = {}
        for cell in d.detected_cells:
            modules.to_model_adder(d.column_errors, cell[1], cell)

        initial_detected_set = set(d.detected_cells.keys())

        # Check supervision availability when detected errors exist and budget > 0
        has_raha_integrated_labels = (
            raha_det is not None
            and integrated_raha
            and bool(getattr(raha_det, "labeled_cells_", None))
        )
        if (
            len(d.detected_cells) > 0
            and self.labeling_budget > 0
            and not d.has_ground_truth
            and user_labels is None
            and not has_raha_integrated_labels
            and callback is None
            and not interactive
        ):
            raise ValueError(
                "Baran is a semi-supervised corrector requiring up to `labeling_budget` tuple repairs. "
                "Please supply `clean_df` / `clean_path` (oracle simulation), `labeled_cells`, "
                "`correction_func`, `integrated_raha=True` (with a ground-truth-labeled `raha_detector`), "
                "or `interactive=True`."
            )

        # 2. Initialize Value, Vicinity, and Domain error corrector models
        pretrained_path = self._resolve_pretrained_path()
        modules.initialize_models(
            d,
            pretrained_path=pretrained_path,
            error_corrector_models=self.error_corrector_models,
            logger=self.logger,
        )

        np_rng = np.random.default_rng(self.random_state)
        py_rng = random.Random(self.random_state)

        # 3a. Integrated Raha + Baran (In) or pre-supplied labeled_cells
        if has_raha_integrated_labels:
            # Verify Raha's labeled_cells carry actual clean values (or fill from d.clean_dataframe if available)
            raha_labels: Dict[Tuple[int, int], List[Any]] = {}
            for (r_idx, c_idx), lbl_pair in raha_det.labeled_cells_.items():
                err_flag = int(bool(lbl_pair[0]))
                corr_str = modules.value_normalizer(lbl_pair[1]) if len(lbl_pair) > 1 else ""
                if err_flag == 1 and corr_str == "" and d.clean_dataframe is not None:
                    corr_str = d.clean_dataframe.iat[r_idx, c_idx]
                elif err_flag == 0 and corr_str == "":
                    corr_str = d.dataframe.iat[r_idx, c_idx]
                raha_labels[(r_idx, c_idx)] = [err_flag, corr_str]
            ingested = self._ingest_prelabeled_cells(d, raha_labels)
            for t_idx in ingested:
                modules.update_models_with_tuple(
                    d,
                    tuple_idx=t_idx,
                    error_corrector_models=self.error_corrector_models,
                    value_encodings=self.value_encodings,
                    logger=self.logger,
                )

        if user_labels is not None:
            ingested = self._ingest_prelabeled_cells(d, user_labels)
            for t_idx in ingested:
                modules.update_models_with_tuple(
                    d,
                    tuple_idx=t_idx,
                    error_corrector_models=self.error_corrector_models,
                    value_encodings=self.value_encodings,
                    logger=self.logger,
                )

        # 3b. Online active tuple sampling loop (skipped in Integrated Raha mode)
        effective_budget = min(max(0, self.labeling_budget), len(d.dataframe))
        if not has_raha_integrated_labels and len(d.detected_cells) > 0:
            # If some pre-labeled tuples were ingested and more budget remains, sync predictions once first
            if d.labeled_tuples and len(d.labeled_tuples) < effective_budget:
                self.classifiers_ = modules.predict_corrections(
                    d,
                    classification_model=self.classification_model,
                    use_prediction_confidence=self.use_prediction_confidence,
                    error_corrector_models=self.error_corrector_models,
                    value_encodings=self.value_encodings,
                    min_prob=self.min_candidate_probability,
                    random_state=self.random_state,
                    logger=self.logger,
                )

            while len(d.labeled_tuples) < effective_budget:
                if not (d.has_ground_truth or callback is not None or interactive):
                    break
                sampled = modules.sample_tuple(
                    d,
                    tuple_sampling=self.tuple_sampling,
                    rng=np_rng,
                    logger=self.logger,
                )
                if sampled is None:
                    break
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

                modules.update_models_with_tuple(
                    d,
                    tuple_idx=sampled,
                    error_corrector_models=self.error_corrector_models,
                    value_encodings=self.value_encodings,
                    logger=self.logger,
                )
                self.classifiers_ = modules.predict_corrections(
                    d,
                    classification_model=self.classification_model,
                    use_prediction_confidence=self.use_prediction_confidence,
                    error_corrector_models=self.error_corrector_models,
                    value_encodings=self.value_encodings,
                    min_prob=self.min_candidate_probability,
                    random_state=self.random_state,
                    logger=self.logger,
                )
        elif d.labeled_tuples and len(d.detected_cells) > 0:
            # Batch prediction after ingesting Raha integrated labels or full pre-labeled set
            self.classifiers_ = modules.predict_corrections(
                d,
                classification_model=self.classification_model,
                use_prediction_confidence=self.use_prediction_confidence,
                error_corrector_models=self.error_corrector_models,
                value_encodings=self.value_encodings,
                min_prob=self.min_candidate_probability,
                random_state=self.random_state,
                logger=self.logger,
            )

        if self.apply_only_detected and initial_detected_set:
            # Restrict repairs strictly to originally detected cells if requested
            d.corrected_cells = {
                cell: val for cell, val in d.corrected_cells.items() if cell in initial_detected_set
            }

        repaired_df = d.create_repaired_dataframe()
        dirty_aligned = d.dataframe.copy()
        dirty_aligned.index = d.original_index
        dirty_aligned.columns = d.original_columns
        repair_mask = repaired_df.ne(dirty_aligned)

        if self.save_results:
            ec_dir = os.path.join(self.result_dir, "error-correction")
            os.makedirs(ec_dir, exist_ok=True)
            with open(os.path.join(ec_dir, "correction.dataset"), "wb") as f:
                pickle.dump(d, f)

        self.dataset_ = d
        self.detected_cells_ = dict(d.detected_cells)
        self.labeled_tuples_ = dict(d.labeled_tuples)
        self.labeled_cells_ = dict(d.labeled_cells)
        self.corrected_cells_ = dict(d.corrected_cells)
        self.repaired_df_ = repaired_df
        self.repair_mask_ = repair_mask
        self.is_trained_ = True
        return self

    def predict(self, dirty_csv: Optional[Union[pd.DataFrame, str]] = None) -> pd.DataFrame:
        """Return the repaired DataFrame with identical shape, index, and columns."""
        if not self.is_trained_ or self.dataset_ is None or self.repaired_df_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if dirty_csv is None:
            return self.repaired_df_.copy()

        target = modules.BaranDataset(dirty_data=dirty_csv, name=self.dataset_name)
        if (
            target.dataframe.shape == self.dataset_.dataframe.shape
            and list(target.dataframe.columns) == list(self.dataset_.dataframe.columns)
            and np.array_equal(target.dataframe.to_numpy(), self.dataset_.dataframe.to_numpy())
        ):
            out = self.repaired_df_.copy()
            out.index = target.original_index
            out.columns = target.original_columns
            return out

        raise ValueError(
            "Baran repairs the specific dataset and detected error cells passed to .train(). "
            "Call .train_and_predict(new_dirty_df, ...) for a new table."
        )

    def train_and_predict(
        self, dirty_csv: Union[pd.DataFrame, str], **kwargs: Any
    ) -> pd.DataFrame:
        """Fit Baran on ``dirty_csv`` and return the repaired DataFrame."""
        self.train(dirty_csv, **kwargs)
        return self.predict()

    def evaluate(
        self, clean_data: Optional[Union[pd.DataFrame, str]] = None
    ) -> Dict[str, float]:
        """Compute Baran correction Precision, Recall, F1, and Error Drop Rate (EDR)."""
        if not self.is_trained_ or self.dataset_ is None:
            raise RuntimeError("Model is not trained. Run .train() first!")

        if clean_data is not None:
            eval_ds = modules.BaranDataset(
                dirty_data=self.dataset_.dataframe,
                clean_data=clean_data,
                detected_cells=self.detected_cells_,
                name=self.dataset_name,
            )
            eval_ds.labeled_tuples = dict(self.labeled_tuples_)
            return eval_ds.get_error_correction_evaluation(self.corrected_cells_)

        return self.dataset_.get_error_correction_evaluation(self.corrected_cells_)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["correction_func"] = None
        return state
