# -*- coding: utf-8 -*-
"""DataPrep wrapper for ZeroDC Error Detection (`YangChen32768/ZeroDC`)."""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from dataprep.base import BaseEstimator
except ModuleNotFoundError:
    from base import BaseEstimator

try:
    import dataprep.tabular.detection.ZeroDC_modules as modules
except ModuleNotFoundError:
    try:
        import tabular.detection.ZeroDC_modules as modules
    except ModuleNotFoundError:
        import ZeroDC_modules as modules


class ZeroDC(BaseEstimator):
    """ZeroDC error detection module (LLM rule synthesis + active feedback refinement).

    Supports both:
      1. Active-feedback mode (official `detection.py` default, 5 feedback rounds
         with 1 diverse dirty + 1 diverse/suspicious clean sample per round when
         `clean_df` or `oracle_fn` is provided);
      2. Pure zero-shot mode (when neither `clean_df` nor `oracle_fn` is passed,
         evaluating the zero-shot K-Means + Mutual Information synthesized rules).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        model_name_rule_generation: Optional[str] = None,
        model_name_rule_update: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        embedding_model_path: Optional[str] = None,
        embedding_model: Optional[Any] = None,
        embedding_batch_size: int = 64,
        prompt_dir: Optional[str] = None,
        feedback_rounds: int = 5,
        user_check_num_dirty: int = 1,
        user_check_num_clean: int = 1,
        mi_threshold: float = 0.5,
        temperature_rule_generation: float = 0.0,
        temperature_rule_update: float = 0.0,
        max_retries: int = 3,
        request_timeout: float = 180.0,
        max_workers: int = 8,
        clean_df: Optional[pd.DataFrame] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        llm_callable: Optional[Callable[[str, str], str]] = None,
        device: Optional[str] = None,
        result_dir: Optional[str] = None,
        verbose: bool = False,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.model_name_rule_generation = model_name_rule_generation
        self.model_name_rule_update = model_name_rule_update
        self.api_key = api_key
        self.base_url = base_url
        self.embedding_model_path = embedding_model_path
        self.embedding_model = embedding_model
        self.embedding_batch_size = int(embedding_batch_size)
        self.prompt_dir = prompt_dir
        self.feedback_rounds = int(feedback_rounds)
        self.user_check_num_dirty = int(user_check_num_dirty)
        self.user_check_num_clean = int(user_check_num_clean)
        self.mi_threshold = float(mi_threshold)
        self.temperature_rule_generation = float(temperature_rule_generation)
        self.temperature_rule_update = float(temperature_rule_update)
        self.max_retries = int(max_retries)
        self.request_timeout = float(request_timeout)
        self.max_workers = int(max_workers)
        self.clean_df = clean_df
        self.oracle_fn = oracle_fn
        self.llm_callable = llm_callable
        self.device = device
        self.result_dir = result_dir
        self.verbose = bool(verbose)
        self.kwargs = kwargs

        self.is_trained_ = False
        self.initial_rules_: Dict[str, Dict[str, str]] = {}
        self.rules_: Dict[str, Dict[str, str]] = {}
        self.feedback_logs_: Dict[str, List[Dict[str, Any]]] = {}
        self.detection_mask_: Optional[pd.DataFrame] = None
        self.token_usage_: Dict[str, int] = {"prompt": 0, "completion": 0, "total": 0, "llm_calls": 0}
        self._last_dirty_df: Optional[pd.DataFrame] = None
        self.temp_dir = None

    def _build_params(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        params = {
            "model_name": self.model_name,
            "model_name_rule_generation": self.model_name_rule_generation,
            "model_name_rule_update": self.model_name_rule_update,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "embedding_model_path": self.embedding_model_path,
            "embedding_model": self.embedding_model,
            "embedding_batch_size": self.embedding_batch_size,
            "prompt_dir": self.prompt_dir,
            "feedback_rounds": self.feedback_rounds,
            "user_check_num_dirty": self.user_check_num_dirty,
            "user_check_num_clean": self.user_check_num_clean,
            "mi_threshold": self.mi_threshold,
            "temperature_rule_generation": self.temperature_rule_generation,
            "temperature_rule_update": self.temperature_rule_update,
            "max_retries": self.max_retries,
            "request_timeout": self.request_timeout,
            "max_workers": self.max_workers,
            "llm_callable": self.llm_callable,
            "device": self.device,
            "verbose": self.verbose,
        }
        params.update(self.kwargs)
        params.update(overrides)
        return params

    def train(
        self,
        dirty_csv: pd.DataFrame,
        clean_df: Optional[pd.DataFrame] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        **kwargs: Any,
    ) -> "ZeroDC":
        if not isinstance(dirty_csv, pd.DataFrame):
            dirty_csv = pd.DataFrame(dirty_csv)

        eff_clean = clean_df if clean_df is not None else self.clean_df
        eff_oracle = oracle_fn if oracle_fn is not None else self.oracle_fn

        result = modules.run_zerodc_detection_training(
            dirty_df=dirty_csv,
            clean_df=eff_clean,
            oracle_fn=eff_oracle,
            params=self._build_params(kwargs),
        )
        self.initial_rules_ = result["initial_rules"]
        self.rules_ = result["final_rules"]
        self.feedback_logs_ = result["feedback_logs"]
        self.detection_mask_ = result["detection_mask"]
        self.token_usage_ = dict(
            result.get("token_usage", {"prompt": 0, "completion": 0, "total": 0, "llm_calls": 0})
        )
        self._last_dirty_df = dirty_csv.copy()
        self.is_trained_ = True

        if self.result_dir:
            os.makedirs(self.result_dir, exist_ok=True)
            with open(os.path.join(self.result_dir, "initial_rules.json"), "w", encoding="utf-8") as f:
                json.dump(self.initial_rules_, f, indent=2, ensure_ascii=False)
            with open(os.path.join(self.result_dir, "final_rules.json"), "w", encoding="utf-8") as f:
                json.dump(self.rules_, f, indent=2, ensure_ascii=False)
            with open(os.path.join(self.result_dir, "feedback_log.json"), "w", encoding="utf-8") as f:
                json.dump(self.feedback_logs_, f, indent=2, ensure_ascii=False)

        return self

    def predict(self, dirty_csv: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if not self.is_trained_:
            raise RuntimeError("Model is not trained. Call train() or train_and_predict() first.")

        if dirty_csv is None:
            if self.detection_mask_ is None:
                raise ValueError("Provide dirty_csv to predict().")
            return self.detection_mask_.copy()

        if not isinstance(dirty_csv, pd.DataFrame):
            dirty_csv = pd.DataFrame(dirty_csv)

        if (
            self._last_dirty_df is not None
            and self.detection_mask_ is not None
            and dirty_csv.shape == self._last_dirty_df.shape
            and list(dirty_csv.columns) == list(self._last_dirty_df.columns)
            and dirty_csv.equals(self._last_dirty_df)
        ):
            return self.detection_mask_.copy()

        mask = modules.apply_zerodc_rules(dirty_csv, self.rules_)
        self.detection_mask_ = mask
        self._last_dirty_df = dirty_csv.copy()
        return mask.copy()

    def train_and_predict(
        self,
        dirty_csv: pd.DataFrame,
        clean_df: Optional[pd.DataFrame] = None,
        oracle_fn: Optional[Callable[[int, str, str], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        self.train(dirty_csv, clean_df=clean_df, oracle_fn=oracle_fn, **kwargs)
        assert self.detection_mask_ is not None
        return self.detection_mask_.copy()

    def evaluate(
        self,
        clean_data: Optional[pd.DataFrame] = None,
        ground_truth_mask: Optional[Any] = None,
        prediction_mask: Optional[Any] = None,
    ) -> Dict[str, Any]:
        pred = prediction_mask if prediction_mask is not None else self.detection_mask_
        if pred is None:
            raise RuntimeError("No detection predictions available. Run predict() or train_and_predict() first.")

        if ground_truth_mask is None:
            ref_clean = clean_data if clean_data is not None else self.clean_df
            if ref_clean is None or self._last_dirty_df is None:
                raise ValueError("Provide clean_data or ground_truth_mask for evaluation.")
            d_norm = modules.normalize_table_df(self._last_dirty_df)
            c_norm = modules.normalize_table_df(ref_clean[self._last_dirty_df.columns])
            ground_truth_mask = d_norm.ne(c_norm)

        return modules.calculate_detection_metrics(pred, ground_truth_mask)
