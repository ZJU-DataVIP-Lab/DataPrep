# coding=utf-8
"""DataPrep wrapper for DARN (PVLDB 2025).

Reference:
    Yan Zhang, Shuwei Liang, Xiaoye Miao, Yangyang Wu, and Jianwei Yin.
    "Federated Incomplete Tabular Data Prediction with Missing Complementarity."
    PVLDB, 18(10): 3531-3544, 2025.
    Official Repository: https://github.com/LS5221/DARN
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

try:
    from dataprep.tabular.imputation.base import BaseImputer
    import dataprep.tabular.imputation.DARN_modules as dm
except ImportError:
    from tabular.imputation.base import BaseImputer
    import tabular.imputation.DARN_modules as dm


class DARN(BaseImputer):
    """DARN: Federated Incomplete Tabular Data Prediction with Missing Complementarity.

    Integrates the PVLDB 2025 DARN framework into DataPrep's `BaseImputer`
    interface. Supports both:
      1. Tabular missing-value imputation via `train()`, `predict()`,
         `train_and_predict()`, and `estimate()` (compatible with `BaseImputer`,
         without requiring `full_data`);
      2. Direct federated incomplete tabular prediction (classification &
         regression without relying on imputed inputs) via `predict_target()`,
         `predict_proba()`, and `evaluate_prediction()`.
    """

    def __init__(
        self,
        n_clients: int = 10,
        max_communication_rounds: int = 20,
        local_epochs: int = 10,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        embedding_size: int = 32,
        transformer_depth: int = 6,
        attention_heads: int = 8,
        attention_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        cont_embeddings: str = "MLP",
        attentiontype: str = "col",
        final_mlp_style: str = "sep",
        use_missing_attention: bool = True,
        train_mask_prob: float = 0.0,
        alpha: float = 0.5,
        beta: float = 0.8,
        gamma: float = 0.5,
        cat_rec_weight: float = 0.1,
        cont_rec_weight: float = 1.0,
        dp_noise_scale: float = 0.0,
        aggregation_mode: str = "darn",
        use_size_score: bool = True,
        optimizer: str = "AdamW",
        scheduler: str = "cosine",
        warmup_steps: int = 10,
        grad_clip: bool = True,
        max_grad_norm: float = 1.0,
        patience: Optional[int] = 7,
        task: Optional[str] = None,
        partition_mode: str = "iid",
        dirichlet_alpha: float = 0.1,
        datasplit: Optional[List[float]] = None,
        cat_idxs: Optional[List[int]] = None,
        cat_threshold: int = 100,
        label_column: Optional[Any] = None,
        device: Optional[str] = None,
        random_state: int = 42,
        return_dataframe: bool = False,
        verbose: bool = False,
        epoch: Optional[int] = None,
    ):
        self.n_clients = int(n_clients)
        self.max_communication_rounds = int(epoch) if epoch is not None else int(max_communication_rounds)
        self.epoch = self.max_communication_rounds
        self.local_epochs = int(local_epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.embedding_size = int(embedding_size)
        self.transformer_depth = int(transformer_depth)
        self.attention_heads = int(attention_heads)
        self.attention_dropout = float(attention_dropout)
        self.ff_dropout = float(ff_dropout)
        self.cont_embeddings = cont_embeddings
        self.attentiontype = attentiontype
        self.final_mlp_style = final_mlp_style
        self.use_missing_attention = bool(use_missing_attention)
        self.train_mask_prob = float(train_mask_prob)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.cat_rec_weight = float(cat_rec_weight)
        self.cont_rec_weight = float(cont_rec_weight)
        self.dp_noise_scale = float(dp_noise_scale)
        self.aggregation_mode = aggregation_mode
        self.use_size_score = bool(use_size_score)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_steps = int(warmup_steps)
        self.grad_clip = bool(grad_clip)
        self.max_grad_norm = float(max_grad_norm)
        self.patience = patience
        self.task = task
        self.partition_mode = partition_mode
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.datasplit = datasplit if datasplit is not None else [0.8, 0.1, 0.1]
        self.cat_idxs = cat_idxs
        self.cat_threshold = int(cat_threshold)
        self.label_column = label_column
        self.random_state = int(random_state)
        self.return_dataframe = bool(return_dataframe)
        self.verbose = bool(verbose)
        self.device = str(dm.resolve_torch_device(device))

        self.model = None
        self.client_models = None
        self.train_state: Optional[Dict[str, Any]] = None
        self.columns = None
        self.index = None
        self.temp_dir = None

    def _remember_structure(self, data: Any) -> None:
        if isinstance(data, pd.DataFrame):
            self.columns = data.columns
            self.index = data.index

    def _params(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        if "epoch" in overrides and "max_communication_rounds" not in overrides:
            overrides = dict(overrides)
            overrides["max_communication_rounds"] = int(overrides["epoch"])
        if "E_epoch" in overrides and "local_epochs" not in overrides:
            overrides = dict(overrides)
            overrides["local_epochs"] = int(overrides["E_epoch"])

        params = {
            "n_clients": self.n_clients,
            "max_communication_rounds": self.max_communication_rounds,
            "local_epochs": self.local_epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "embedding_size": self.embedding_size,
            "transformer_depth": self.transformer_depth,
            "attention_heads": self.attention_heads,
            "attention_dropout": self.attention_dropout,
            "ff_dropout": self.ff_dropout,
            "cont_embeddings": self.cont_embeddings,
            "attentiontype": self.attentiontype,
            "final_mlp_style": self.final_mlp_style,
            "use_missing_attention": self.use_missing_attention,
            "train_mask_prob": self.train_mask_prob,
            "alpha": self.alpha,
            "beta": self.beta,
            "gamma": self.gamma,
            "cat_rec_weight": self.cat_rec_weight,
            "cont_rec_weight": self.cont_rec_weight,
            "dp_noise_scale": self.dp_noise_scale,
            "aggregation_mode": self.aggregation_mode,
            "use_size_score": self.use_size_score,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "warmup_steps": self.warmup_steps,
            "grad_clip": self.grad_clip,
            "max_grad_norm": self.max_grad_norm,
            "patience": self.patience,
            "task": self.task,
            "partition_mode": self.partition_mode,
            "dirichlet_alpha": self.dirichlet_alpha,
            "datasplit": self.datasplit,
            "cat_idxs": self.cat_idxs,
            "cat_threshold": self.cat_threshold,
            "device": self.device,
            "random_state": self.random_state,
            "verbose": self.verbose,
        }
        params.update(overrides)
        return params

    def train(
        self,
        data: Any,
        missing_mask: Optional[np.ndarray] = None,
        labels: Optional[Any] = None,
        label_column: Optional[Any] = None,
        client_data: Optional[Sequence[Any]] = None,
        client_splits: Optional[Sequence[Sequence[int]]] = None,
        **kwargs,
    ) -> "DARN":
        """Train personalized DARN client models across incomplete tabular data.

        Args:
            data: Incomplete tabular data (DataFrame, 2D ndarray, or sequence of
                per-client DataFrames/ndarrays).
            missing_mask: Optional binary mask (1 = observed, 0 = missing). If
                omitted, inferred from `NaN` positions in `data`.
            labels: Optional target vector `y` when `data` contains only features.
            label_column: Target column name when `labels` is inside `data`
                (defaults to the last column, matching official `train_DARN.py`).
            client_data: Optional explicit list of client tables `[df_0, ..., df_{K-1}]`.
            client_splits: Optional explicit row index splits `[idx_0, ..., idx_{K-1}]`.
        """
        self._remember_structure(data)
        result = dm.train_darn_algorithm(
            data=data,
            missing_mask=missing_mask,
            params=self._params(kwargs),
            device=self.device,
            labels=labels,
            label_column=label_column if label_column is not None else self.label_column,
            client_data=client_data,
            client_splits=client_splits,
        )
        self.model = result.get("model")
        self.client_models = result.get("client_models")
        self.train_state = result
        if self.model is None or not self.client_models:
            raise RuntimeError("DARN_modules did not return trained client models.")
        return self

    def predict(
        self,
        data: Any,
        missing_mask: Optional[np.ndarray] = None,
        client_id: Optional[int] = None,
    ) -> Union[pd.DataFrame, np.ndarray]:
        """Impute missing values in `data` while preserving all observed entries."""
        if self.model is None or self.train_state is None:
            raise RuntimeError("Model needs to be trained first. Call train() or train_and_predict().")

        if isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (pd.DataFrame, np.ndarray)):
            outputs = [
                self.predict(
                    cdf,
                    missing_mask=None,
                    client_id=cid if cid in (self.client_models or {}) else client_id,
                )
                for cid, cdf in enumerate(data)
            ]
            if isinstance(outputs[0], pd.DataFrame):
                return pd.concat(outputs, axis=0, ignore_index=True)
            return np.concatenate(outputs, axis=0)

        was_dataframe = isinstance(data, pd.DataFrame)
        imputed_df = dm.predict_darn_algorithm(
            model=self.model,
            data=data,
            missing_mask=missing_mask,
            train_state=self.train_state,
            device=self.device,
            client_id=client_id,
        )
        if self.return_dataframe or was_dataframe:
            return imputed_df
        return imputed_df.to_numpy()

    def train_and_predict(
        self,
        data: Any,
        missing_mask: Optional[np.ndarray] = None,
        labels: Optional[Any] = None,
        label_column: Optional[Any] = None,
        client_data: Optional[Sequence[Any]] = None,
        client_splits: Optional[Sequence[Sequence[int]]] = None,
        client_id: Optional[int] = None,
        **kwargs,
    ) -> Union[pd.DataFrame, np.ndarray]:
        self.train(
            data,
            missing_mask=missing_mask,
            labels=labels,
            label_column=label_column,
            client_data=client_data,
            client_splits=client_splits,
            **kwargs,
        )
        target_data = client_data if client_data is not None else data
        return self.predict(target_data, missing_mask=missing_mask, client_id=client_id)

    def predict_target(
        self,
        data: Any,
        missing_mask: Optional[np.ndarray] = None,
        client_id: Optional[int] = None,
    ) -> np.ndarray:
        """Directly predict downstream labels Y_hat without relying on imputed inputs."""
        if self.model is None or self.train_state is None:
            raise RuntimeError("Model needs to be trained first. Call train() first.")
        return dm.predict_darn_target_algorithm(
            model=self.model,
            data=data,
            train_state=self.train_state,
            missing_mask=missing_mask,
            device=self.device,
            client_id=client_id,
            return_proba=False,
        )

    def predict_proba(
        self,
        data: Any,
        missing_mask: Optional[np.ndarray] = None,
        client_id: Optional[int] = None,
    ) -> np.ndarray:
        """Predict downstream class probabilities directly from incomplete features."""
        if self.model is None or self.train_state is None:
            raise RuntimeError("Model needs to be trained first. Call train() first.")
        return dm.predict_darn_target_algorithm(
            model=self.model,
            data=data,
            train_state=self.train_state,
            missing_mask=missing_mask,
            device=self.device,
            client_id=client_id,
            return_proba=True,
        )

    def evaluate_prediction(
        self,
        data: Optional[Any] = None,
        labels: Optional[Any] = None,
        missing_mask: Optional[np.ndarray] = None,
        label_column: Optional[Any] = None,
        client_id: Optional[int] = None,
    ) -> Dict[str, float]:
        """Evaluate downstream incomplete tabular prediction (Accuracy & AUROC, or RMSE & R2)."""
        if self.model is None or self.train_state is None:
            raise RuntimeError("Model needs to be trained first. Call train() first.")
        return dm.evaluate_darn_prediction_algorithm(
            model=self.model,
            train_state=self.train_state,
            data=data,
            labels=labels,
            missing_mask=missing_mask,
            label_column=label_column,
            device=self.device,
            client_id=client_id,
        )
