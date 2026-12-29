# -*- coding: utf-8 -*-
"""DataPrep wrapper for ZeroDC Error Correction & Coupled Detection+Correction."""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

try:
    from dataprep.base import BaseEstimator
except ModuleNotFoundError:
    from base import BaseEstimator

try:
    import dataprep.tabular.correction.ZeroDC_modules as modules
except ModuleNotFoundError:
    try:
        import tabular.correction.ZeroDC_modules as modules
    except ModuleNotFoundError:
        import ZeroDC_modules as modules


class ZeroDC(BaseEstimator):
    """ZeroDC error correction and end-to-end coupled detection + correction wrapper.

    Usage modes:
      1. Coupled end-to-end mode (`detection_mask=None`, matching
         `detection.py` -> `correction_from_detection.py`):
         Automatically runs ZeroDC detection, reuses its active-feedback samples
         with zero extra labeling (`human_repair_num=0`), and repairs the table.
      2. Pre-detected coupled mode (`detection_mask=mask, feedback_logs=logs`
         or `detector=trained_zerodc_detector`):
         Reuses an already-computed ZeroDC detection mask and feedback log.
      3. Standalone repair mode (`detection_mask=mask`, matching `correction.py`):
         Repairs errors indicated by an external `detection_mask` using
         `human_repair_num` representative tuples, Auto-CoT, Python repair code /
         Functional Dependency synthesis, and FAISS RAG + LLM repair.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        model_name_ec: Optional[str] = None,
        model_name_cot: Optional[str] = None,
        model_name_code: Optional[str] = None,
        model_name_fd: Optional[str] = None,
        model_name_rule_generation: Optional[str] = None,
        model_name_rule_update: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        embedding_model_path: Optional[str] = None,
        embedding_model: Optional[Any] = None,
        embedding_batch_size: int = 64,
        prompt_dir: Optional[str] = None,
        human_repair_num: int = 10,
        feedback_rounds: int = 5,
        mi_threshold: float = 0.5,
        use_stats_selection: bool = False,
        use_faiss: bool = True,
        temperature_ec: float = 0.5,
        temperature_cot: float = 0.0,
        temperature_code: float = 0.5,
        temperature_fd: float = 0.5,
        max_retries: int = 3,
        request_timeout: float = 180.0,
        max_workers: int = 8,
        clean_df: Optional[pd.DataFrame] = None,
        detection_mask: Optional[Any] = None,
        feedback_logs: Optional[Union[str, Dict[str, Any]]] = None,
        detector: Optional[Any] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        llm_callable: Optional[Callable[[str, str], str]] = None,
        device: Optional[str] = None,
        result_dir: Optional[str] = None,
        random_state: int = 42,
        verbose: bool = False,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_name_ec = model_name_ec
        self.model_name_cot = model_name_cot
        self.model_name_code = model_name_code
        self.model_name_fd = model_name_fd
        self.model_name_rule_generation = model_name_rule_generation
        self.model_name_rule_update = model_name_rule_update
        self.api_key = api_key
        self.base_url = base_url
        self.embedding_model_path = embedding_model_path
        self.embedding_model = embedding_model
        self.embedding_batch_size = int(embedding_batch_size)
        self.prompt_dir = prompt_dir
        self.human_repair_num = int(human_repair_num)
        self.feedback_rounds = int(feedback_rounds)
        self.mi_threshold = float(mi_threshold)
        self.use_stats_selection = bool(use_stats_selection)
        self.use_faiss = bool(use_faiss)
        self.temperature_ec = float(temperature_ec)
        self.temperature_cot = float(temperature_cot)
        self.temperature_code = float(temperature_code)
        self.temperature_fd = float(temperature_fd)
        self.max_retries = int(max_retries)
        self.request_timeout = float(request_timeout)
        self.max_workers = int(max_workers)
        self.clean_df = clean_df
        self.detection_mask = detection_mask
        self.feedback_logs = feedback_logs
        self.detector = detector
        self.oracle_fn = oracle_fn
        self.llm_callable = llm_callable
        self.device = device
        self.result_dir = result_dir
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.kwargs = kwargs

        self.is_trained_ = False
        self.corrected_df_: Optional[pd.DataFrame] = None
        self.detection_mask_: Optional[pd.DataFrame] = None
        self.feedback_logs_: Dict[str, Any] = {}
        self.codes_: Dict[str, str] = {}
        self.fds_: Dict[str, Dict[str, Any]] = {}
        self.repair_logs_: List[Dict[str, Any]] = []
        self.token_usage_: Dict[str, int] = {"prompt": 0, "completion": 0, "total": 0, "llm_calls": 0}
        self._last_dirty_df: Optional[pd.DataFrame] = None
        self._last_human_repaired_df: Optional[pd.DataFrame] = None
        self.temp_dir = None

    def _build_params(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        params = {
            "model_name": self.model_name,
            "model_name_ec": self.model_name_ec,
            "model_name_cot": self.model_name_cot,
            "model_name_code": self.model_name_code,
            "model_name_fd": self.model_name_fd,
            "model_name_rule_generation": self.model_name_rule_generation,
            "model_name_rule_update": self.model_name_rule_update,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "embedding_model_path": self.embedding_model_path,
            "embedding_model": self.embedding_model,
            "embedding_batch_size": self.embedding_batch_size,
            "prompt_dir": self.prompt_dir,
            "human_repair_num": self.human_repair_num,
            "feedback_rounds": self.feedback_rounds,
            "mi_threshold": self.mi_threshold,
            "use_stats_selection": self.use_stats_selection,
            "use_faiss": self.use_faiss,
            "temperature_ec": self.temperature_ec,
            "temperature_cot": self.temperature_cot,
            "temperature_code": self.temperature_code,
            "temperature_fd": self.temperature_fd,
            "max_retries": self.max_retries,
            "request_timeout": self.request_timeout,
            "max_workers": self.max_workers,
            "llm_callable": self.llm_callable,
            "device": self.device,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }
        params.update(self.kwargs)
        params.update(overrides)
        return params

    def train(
        self,
        dirty_csv: Optional[pd.DataFrame] = None,
        detection_mask: Optional[Any] = None,
        clean_df: Optional[pd.DataFrame] = None,
        feedback_logs: Optional[Union[str, Dict[str, Any]]] = None,
        detector: Optional[Any] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        **kwargs: Any,
    ) -> "ZeroDC":
        if detection_mask is not None:
            self.detection_mask = detection_mask
        if clean_df is not None:
            self.clean_df = clean_df
        if feedback_logs is not None:
            self.feedback_logs = feedback_logs
        if detector is not None:
            self.detector = detector
        if oracle_fn is not None:
            self.oracle_fn = oracle_fn
        if dirty_csv is not None:
            self._last_dirty_df = dirty_csv.copy() if isinstance(dirty_csv, pd.DataFrame) else pd.DataFrame(dirty_csv)
        self._train_overrides = dict(kwargs)
        self.is_trained_ = True
        return self

    def predict(
        self,
        dirty_csv: Optional[pd.DataFrame] = None,
        detection_mask: Optional[Any] = None,
        clean_df: Optional[pd.DataFrame] = None,
        feedback_logs: Optional[Union[str, Dict[str, Any]]] = None,
        detector: Optional[Any] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if not self.is_trained_:
            self.train(
                dirty_csv=dirty_csv,
                detection_mask=detection_mask,
                clean_df=clean_df,
                feedback_logs=feedback_logs,
                detector=detector,
                oracle_fn=oracle_fn,
                **kwargs,
            )

        target_dirty = dirty_csv if dirty_csv is not None else self._last_dirty_df
        if target_dirty is None:
            raise ValueError("Provide dirty_csv to predict() or train().")
        if not isinstance(target_dirty, pd.DataFrame):
            target_dirty = pd.DataFrame(target_dirty)

        eff_detector = detector if detector is not None else self.detector
        eff_mask = detection_mask if detection_mask is not None else self.detection_mask
        eff_feedback = feedback_logs if feedback_logs is not None else self.feedback_logs
        eff_clean = clean_df if clean_df is not None else self.clean_df
        eff_oracle = oracle_fn if oracle_fn is not None else self.oracle_fn

        if eff_detector is not None:
            if eff_mask is None and getattr(eff_detector, "detection_mask_", None) is not None:
                eff_mask = eff_detector.detection_mask_
            if eff_feedback is None and getattr(eff_detector, "feedback_logs_", None):
                eff_feedback = eff_detector.feedback_logs_
            if eff_clean is None and getattr(eff_detector, "clean_df", None) is not None:
                eff_clean = eff_detector.clean_df
            if eff_oracle is None and getattr(eff_detector, "oracle_fn", None) is not None:
                eff_oracle = eff_detector.oracle_fn

        merged_overrides = dict(getattr(self, "_train_overrides", {}))
        merged_overrides.update(kwargs)

        res = modules.run_zerodc_correction_pipeline(
            dirty_df=target_dirty,
            detection_mask=eff_mask,
            feedback_logs=eff_feedback,
            clean_df=eff_clean,
            oracle_fn=eff_oracle,
            params=self._build_params(merged_overrides),
        )

        self.corrected_df_ = res["corrected_df"]
        self.detection_mask_ = res["detection_mask"]
        self.feedback_logs_ = res["feedback_logs"]
        self.codes_ = res["codes"]
        self.fds_ = res["fds"]
        self.repair_logs_ = res["logs"]
        self.token_usage_ = dict(
            res.get("token_usage", {"prompt": 0, "completion": 0, "total": 0, "llm_calls": 0})
        )
        self._last_dirty_df = target_dirty.copy()
        self._last_human_repaired_df = res["dirty_data_human_repaired"]

        if self.result_dir:
            os.makedirs(self.result_dir, exist_ok=True)
            self.corrected_df_.to_csv(os.path.join(self.result_dir, "corrections.csv"), index=False)
            with open(os.path.join(self.result_dir, "codes.json"), "w", encoding="utf-8") as f:
                json.dump(self.codes_, f, indent=2, ensure_ascii=False)
            with open(os.path.join(self.result_dir, "fds.json"), "w", encoding="utf-8") as f:
                json.dump(self.fds_, f, indent=2, ensure_ascii=False)

        return self.corrected_df_.copy()

    def train_and_predict(
        self,
        dirty_csv: pd.DataFrame,
        detection_mask: Optional[Any] = None,
        clean_df: Optional[pd.DataFrame] = None,
        feedback_logs: Optional[Union[str, Dict[str, Any]]] = None,
        detector: Optional[Any] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self.train(
            dirty_csv=dirty_csv,
            detection_mask=detection_mask,
            clean_df=clean_df,
            feedback_logs=feedback_logs,
            detector=detector,
            oracle_fn=oracle_fn,
            **kwargs,
        )
        return self.predict(
            dirty_csv=dirty_csv,
            detection_mask=detection_mask,
            clean_df=clean_df,
            feedback_logs=feedback_logs,
            detector=detector,
            oracle_fn=oracle_fn,
        )

    def evaluate(
        self,
        clean_data: Optional[pd.DataFrame] = None,
        dirty_data: Optional[pd.DataFrame] = None,
        exclude_human_repaired: bool = False,
    ) -> Dict[str, Any]:
        if self.corrected_df_ is None:
            raise RuntimeError("No correction output available. Run predict() or train_and_predict() first.")
        ref_clean = clean_data if clean_data is not None else self.clean_df
        if ref_clean is None:
            raise ValueError("Provide clean_data for evaluation.")

        if exclude_human_repaired and self._last_human_repaired_df is not None:
            ref_dirty = self._last_human_repaired_df
        else:
            ref_dirty = dirty_data if dirty_data is not None else self._last_dirty_df
        if ref_dirty is None:
            raise ValueError("Provide dirty_data for evaluation.")

        return modules.calculate_correction_metrics(ref_clean, ref_dirty, self.corrected_df_)
