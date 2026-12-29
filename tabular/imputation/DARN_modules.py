# coding=utf-8
"""Core implementation modules for DARN (PVLDB 2025).

Reference:
    Yan Zhang, Shuwei Liang, Xiaoye Miao, Yangyang Wu, and Jianwei Yin.
    "Federated Incomplete Tabular Data Prediction with Missing Complementarity."
    PVLDB, 18(10): 3531-3544, 2025.
    Official Repository: https://github.com/LS5221/DARN

This module preserves strict algorithmic and architectural fidelity to LS5221/DARN
and the PVLDB 2025 paper (SAINT-based Missing-Aware Transformer backbone,
joint supervised + reconstruction training, Logistic Regression missingness
distribution model, observed sample size + cosine complementarity personalized
weight averaging, and optional Laplace differential privacy), while fixing
hardcoded paths/GPUs, single-class LogisticRegression crashes, pandas/sklearn
version incompatibilities, in-place parameter overwrite bugs, and CUDA kernel
compatibility checks.
"""
from __future__ import annotations

import math
import random
import warnings
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
try:
    from einops import rearrange
except ImportError:
    def rearrange(tensor: torch.Tensor, pattern: str, **axes_lengths) -> torch.Tensor:
        p = " ".join(pattern.strip().split())
        if p == "b n (h d) -> b h n d":
            h = int(axes_lengths["h"])
            b, n, hd = tensor.shape
            return tensor.reshape(b, n, h, hd // h).permute(0, 2, 1, 3)
        if p == "b h n d -> b n (h d)":
            b, h, n, d = tensor.shape
            return tensor.permute(0, 2, 1, 3).reshape(b, n, h * d)
        if p == "b n d -> 1 b (n d)":
            b, n, d = tensor.shape
            return tensor.reshape(1, b, n * d)
        if p == "1 b (n d) -> b n d":
            n = int(axes_lengths["n"])
            _, b, nd = tensor.shape
            return tensor.reshape(b, n, nd // n)
        raise NotImplementedError(f"Fallback rearrange pattern not supported: {pattern}")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from torch import einsum, nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset


# ===========================================================================
# 1. Device & Random Seed Utilities
# ===========================================================================

def is_cuda_usable(device_spec: Optional[Union[str, torch.device]] = None) -> bool:
    """Verify CUDA availability and actual kernel execution compatibility."""
    if not torch.cuda.is_available():
        return False
    target = torch.device(device_spec) if device_spec is not None else torch.device("cuda")
    try:
        probe = torch.zeros(1, device=target) + 1.0
        _ = float(probe.item())
        return True
    except Exception:
        return False


def resolve_torch_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve a usable torch.device, falling back to CPU if CUDA kernels are incompatible."""
    if device is None:
        return torch.device("cuda" if is_cuda_usable() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not is_cuda_usable(dev):
        return torch.device("cpu")
    return dev


def set_seed(seed: Optional[int] = 42) -> None:
    if seed is None:
        return
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if is_cuda_usable():
        try:
            torch.cuda.manual_seed_all(int(seed))
        except Exception:
            pass


# ===========================================================================
# 2. Learning Rate Schedulers (from LS5221/DARN/utils/scheduler.py)
# ===========================================================================

class ConstantLRSchedule(LambdaLR):
    def __init__(self, optimizer, last_epoch: int = -1):
        super().__init__(optimizer, lambda _: 1.0, last_epoch=last_epoch)


class WarmupLinearSchedule(LambdaLR):
    def __init__(self, optimizer, warmup_steps: int, t_total: float, last_epoch: int = -1):
        self.warmup_steps = max(0, int(warmup_steps))
        self.t_total = max(1.0, float(t_total))
        super().__init__(optimizer, self.lr_lambda, last_epoch=last_epoch)

    def lr_lambda(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(max(1, self.warmup_steps))
        denom = max(1.0, self.t_total - self.warmup_steps)
        return max(0.0, float(self.t_total - step) / denom)


class WarmupCosineSchedule(LambdaLR):
    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        t_total: float,
        cycles: float = 0.5,
        last_epoch: int = -1,
    ):
        self.warmup_steps = max(0, int(warmup_steps))
        self.t_total = max(1.0, float(t_total))
        self.cycles = float(cycles)
        super().__init__(optimizer, self.lr_lambda, last_epoch=last_epoch)

    def lr_lambda(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(max(1.0, self.warmup_steps))
        denom = max(1.0, self.t_total - self.warmup_steps)
        progress = min(1.0, max(0.0, float(step - self.warmup_steps) / denom))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * self.cycles * 2.0 * progress)))


def build_client_optimizer(model: nn.Module, optimizer_name: str, lr: float, weight_decay: float):
    opt_lower = str(optimizer_name).lower()
    if opt_lower == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(lr),
            momentum=0.9,
            weight_decay=float(weight_decay),
        )
    if opt_lower == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(lr),
            weight_decay=float(weight_decay),
        )
    return torch.optim.AdamW(
        model.parameters(),
        eps=1e-8,
        betas=(0.9, 0.999),
        lr=float(lr),
        weight_decay=float(weight_decay),
    )


def build_client_scheduler(
    optimizer,
    scheduler_name: Optional[str],
    warmup_steps: int,
    t_total: float,
    step_size: int = 30,
):
    if not scheduler_name or str(scheduler_name).lower() in ("none", "constant"):
        return ConstantLRSchedule(optimizer)
    sched_lower = str(scheduler_name).lower()
    eff_warmup = min(max(0, int(warmup_steps)), max(0, int(t_total // 4)))
    if sched_lower == "cosine":
        return WarmupCosineSchedule(optimizer, warmup_steps=eff_warmup, t_total=max(1.0, t_total))
    if sched_lower == "linear":
        return WarmupLinearSchedule(optimizer, warmup_steps=eff_warmup, t_total=max(1.0, t_total))
    if sched_lower == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, int(step_size)), gamma=0.5)
    return WarmupCosineSchedule(optimizer, warmup_steps=eff_warmup, t_total=max(1.0, t_total))


# ===========================================================================
# 3. Missing-Aware Transformer & SAINT Architecture
#    (from LS5221/DARN/models/model.py & models/pretrainmodel.py)
# ===========================================================================

class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(x, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.fn(self.norm(x), **kwargs)


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_val, gates = x.chunk(2, dim=-1)
        return x_val * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    """Missing-Aware Multi-Head Self-Attention (Paper Section 4.2.1 & models/model.py)."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        ips: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.heads
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), (q, k, v))

        sim = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        old_sim = sim

        if key_padding_mask is not None:
            # key_padding_mask: 1 / True = observed, 0 / False = missing
            obs_mask = key_padding_mask.bool()
            missing_mask = ~obs_mask
            all_missing = missing_mask.all(dim=1)

            if ips is not None:
                sim = sim * ips.unsqueeze(1).unsqueeze(2)

            sim = sim.masked_fill(missing_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
            if all_missing.any():
                sim = sim.clone()
                sim[all_missing] = old_sim[all_missing]

        attn = sim.softmax(dim=-1)
        attn = self.dropout(attn)
        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        out = rearrange(out, "b h n d -> b n (h d)", h=h)
        return self.to_out(out)


class RowColTransformer(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        dim: int,
        nfeats: int,
        depth: int,
        heads: int,
        dim_head: int,
        attn_dropout: float,
        ff_dropout: float,
        style: str = "colrow",
    ):
        super().__init__()
        self.embeds = nn.Embedding(num_tokens, dim)
        self.layers = nn.ModuleList([])
        self.mask_embed = nn.Embedding(nfeats, dim)
        self.style = style
        for _ in range(depth):
            if self.style == "colrow":
                self.layers.append(
                    nn.ModuleList(
                        [
                            PreNorm(dim, Residual(Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout))),
                            PreNorm(dim, Residual(FeedForward(dim, dropout=ff_dropout))),
                            PreNorm(
                                dim * nfeats,
                                Residual(Attention(dim * nfeats, heads=heads, dim_head=64, dropout=attn_dropout)),
                            ),
                            PreNorm(dim * nfeats, Residual(FeedForward(dim * nfeats, dropout=ff_dropout))),
                        ]
                    )
                )
            else:
                self.layers.append(
                    nn.ModuleList(
                        [
                            PreNorm(
                                dim * nfeats,
                                Residual(Attention(dim * nfeats, heads=heads, dim_head=64, dropout=attn_dropout)),
                            ),
                            PreNorm(dim * nfeats, Residual(FeedForward(dim * nfeats, dropout=ff_dropout))),
                        ]
                    )
                )

    def forward(
        self,
        x: torch.Tensor,
        x_cont: Optional[torch.Tensor] = None,
        cont_mask: Optional[torch.Tensor] = None,
        cat_mask: Optional[torch.Tensor] = None,
        cat_ips: Optional[torch.Tensor] = None,
        con_ips: Optional[torch.Tensor] = None,
        row_ips: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        full_mask = None
        ips = None
        if cat_mask is not None and cont_mask is not None:
            full_mask = torch.cat((cat_mask, cont_mask), dim=1).bool()
        elif cat_mask is not None:
            full_mask = cat_mask.bool()
        elif cont_mask is not None:
            full_mask = cont_mask.bool()

        if cat_ips is not None and con_ips is not None:
            ips = torch.cat((cat_ips, con_ips), dim=1)

        if x_cont is not None and x_cont.shape[1] > 0:
            x = torch.cat((x, x_cont), dim=1)
        _, n, _ = x.shape

        if self.style == "colrow":
            for attn1, ff1, attn2, ff2 in self.layers:
                if full_mask is None:
                    x = attn1(x)
                else:
                    x = attn1(x, key_padding_mask=full_mask, ips=ips)
                x = ff1(x)
                x = rearrange(x, "b n d -> 1 b (n d)")
                x = attn2(x, ips=row_ips)
                x = ff2(x)
                x = rearrange(x, "1 b (n d) -> b n d", n=n)
        else:
            for attn1, ff1 in self.layers:
                x = rearrange(x, "b n d -> 1 b (n d)")
                x = attn1(x)
                x = ff1(x)
                x = rearrange(x, "1 b (n d) -> b n d", n=n)
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        attn_dropout: float,
        ff_dropout: float,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(dim, Residual(Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout))),
                        PreNorm(dim, Residual(FeedForward(dim, dropout=ff_dropout))),
                    ]
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        x_cont: Optional[torch.Tensor] = None,
        cont_mask: Optional[torch.Tensor] = None,
        cat_mask: Optional[torch.Tensor] = None,
        cat_ips: Optional[torch.Tensor] = None,
        con_ips: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        full_mask = None
        ips = None
        if cat_mask is not None and cont_mask is not None:
            full_mask = torch.cat((cat_mask, cont_mask), dim=1).bool()
        elif cat_mask is not None:
            full_mask = cat_mask.bool()
        elif cont_mask is not None:
            full_mask = cont_mask.bool()

        if cat_ips is not None and con_ips is not None:
            ips = torch.cat((cat_ips, con_ips), dim=1)

        if x_cont is not None and x_cont.shape[1] > 0:
            x = torch.cat((x, x_cont), dim=1)

        for attn1, ff1 in self.layers:
            if full_mask is None:
                x = attn1(x)
            else:
                x = attn1(x, key_padding_mask=full_mask, ips=ips)
            x = ff1(x)
        return x


class MLP(nn.Module):
    def __init__(self, dims: Sequence[int], act: Optional[nn.Module] = None):
        super().__init__()
        dims_pairs = list(zip(dims[:-1], dims[1:]))
        layers: List[nn.Module] = []
        for ind, (dim_in, dim_out) in enumerate(dims_pairs):
            is_last = ind >= (len(dims_pairs) - 1)
            layers.append(nn.Linear(dim_in, dim_out))
            if not is_last and act is not None:
                layers.append(act)
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class simple_MLP(nn.Module):
    def __init__(self, dims: Sequence[int]):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dims[0], dims[1]),
            nn.ReLU(),
            nn.Linear(dims[1], dims[2]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) == 1:
            x = x.view(x.size(0), -1)
        return self.layers(x)


class sep_MLP(nn.Module):
    def __init__(self, dim: int, len_feats: int, categories: Sequence[int]):
        super().__init__()
        self.len_feats = int(len_feats)
        self.layers = nn.ModuleList([simple_MLP([dim, 5 * dim, int(categories[i])]) for i in range(self.len_feats)])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        y_pred: List[torch.Tensor] = []
        for i in range(self.len_feats):
            y_pred.append(self.layers[i](x[:, i, :]))
        return y_pred


class SAINT(nn.Module):
    """DARN local client network (shared Missing-Aware Transformer + Imputation & Prediction MLPs)."""

    def __init__(
        self,
        *,
        categories: Sequence[int],
        num_continuous: int,
        dim: int = 32,
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 16,
        dim_out: int = 1,
        mlp_hidden_mults: Tuple[int, int] = (4, 2),
        mlp_act: Optional[nn.Module] = None,
        num_special_tokens: int = 0,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        cont_embeddings: str = "MLP",
        scalingfactor: int = 10,
        attentiontype: str = "col",
        final_mlp_style: str = "sep",
        y_dim: int = 2,
    ):
        super().__init__()
        assert all(int(n) > 0 for n in categories), "number of each category must be positive"

        self.num_categories = len(categories)
        self.num_unique_categories = int(sum(categories))
        self.num_special_tokens = int(num_special_tokens)
        self.total_tokens = self.num_unique_categories + self.num_special_tokens

        categories_offset = F.pad(torch.tensor(list(categories), dtype=torch.long), (1, 0), value=num_special_tokens)
        categories_offset = categories_offset.cumsum(dim=-1)[:-1]
        self.register_buffer("categories_offset", categories_offset)

        self.num_continuous = int(num_continuous)
        self.norm = nn.LayerNorm(self.num_continuous) if self.num_continuous > 0 else nn.Identity()
        self.dim = int(dim)
        self.cont_embeddings = cont_embeddings
        self.attentiontype = attentiontype
        self.final_mlp_style = final_mlp_style
        self.y_dim = int(y_dim)

        if self.cont_embeddings == "MLP":
            self.simple_MLP = nn.ModuleList([simple_MLP([1, 100, self.dim]) for _ in range(self.num_continuous)])
            input_size = (self.dim * self.num_categories) + (self.dim * self.num_continuous)
            nfeats = self.num_categories + self.num_continuous
        elif self.cont_embeddings == "pos_singleMLP":
            self.simple_MLP = nn.ModuleList([simple_MLP([1, 100, self.dim]) for _ in range(1)])
            input_size = (self.dim * self.num_categories) + (self.dim * self.num_continuous)
            nfeats = self.num_categories + self.num_continuous
        else:
            self.simple_MLP = nn.ModuleList([])
            input_size = (self.dim * self.num_categories) + self.num_continuous
            nfeats = self.num_categories

        if attentiontype == "col":
            self.transformer = Transformer(
                num_tokens=self.total_tokens,
                dim=self.dim,
                depth=depth,
                heads=heads,
                dim_head=dim_head,
                attn_dropout=attn_dropout,
                ff_dropout=ff_dropout,
            )
        elif attentiontype in ("row", "colrow"):
            self.transformer = RowColTransformer(
                num_tokens=self.total_tokens,
                dim=self.dim,
                nfeats=nfeats,
                depth=depth,
                heads=heads,
                dim_head=dim_head,
                attn_dropout=attn_dropout,
                ff_dropout=ff_dropout,
                style=attentiontype,
            )
        else:
            raise ValueError(f"Unsupported attentiontype: {attentiontype}")

        l_size = max(1, input_size // 8)
        hidden_dimensions = [l_size * t for t in mlp_hidden_mults]
        all_dimensions = [input_size, *hidden_dimensions, dim_out]
        self.mlp = MLP(all_dimensions, act=mlp_act)
        self.embeds = nn.Embedding(self.total_tokens, self.dim)

        cat_mask_offset = F.pad(torch.full((self.num_categories,), 2, dtype=torch.long), (1, 0), value=0)
        cat_mask_offset = cat_mask_offset.cumsum(dim=-1)[:-1]
        self.register_buffer("cat_mask_offset", cat_mask_offset)

        if self.num_continuous > 0:
            con_mask_offset = F.pad(torch.full((self.num_continuous,), 2, dtype=torch.long), (1, 0), value=0)
            con_mask_offset = con_mask_offset.cumsum(dim=-1)[:-1]
        else:
            con_mask_offset = torch.zeros((0,), dtype=torch.long)
        self.register_buffer("con_mask_offset", con_mask_offset)

        self.mask_embeds_cat = nn.Embedding(max(2, self.num_categories * 2), self.dim)
        self.mask_embeds_cont = nn.Embedding(max(2, self.num_continuous * 2), self.dim)
        self.single_mask = nn.Embedding(2, self.dim)
        self.pos_encodings = nn.Embedding(max(1, self.num_categories + self.num_continuous), self.dim)

        if self.final_mlp_style == "common":
            self.mlp1 = simple_MLP([self.dim, self.total_tokens * 2, self.total_tokens])
            self.mlp2 = simple_MLP([self.dim, max(1, self.num_continuous), 1])
        else:
            self.mlp1 = sep_MLP(self.dim, self.num_categories, categories)
            self.mlp2 = sep_MLP(self.dim, self.num_continuous, np.ones(self.num_continuous, dtype=int))

        self.mlpfory = simple_MLP([self.dim, 1000, self.y_dim])

    def forward(
        self,
        x_categ: torch.Tensor,
        x_cont: torch.Tensor,
        cont_mask: Optional[torch.Tensor] = None,
        cat_mask: Optional[torch.Tensor] = None,
    ):
        if cont_mask is None and cat_mask is None:
            reps = self.transformer(x_categ, x_cont)
        else:
            reps = self.transformer(x_categ, x_cont, cont_mask=cont_mask, cat_mask=cat_mask)
        cat_outs = self.mlp1(reps[:, : self.num_categories, :])
        con_outs = self.mlp2(reps[:, self.num_categories :, :])
        return cat_outs, con_outs


def embed_data_mask(
    x_categ: torch.Tensor,
    x_cont: torch.Tensor,
    cat_mask: torch.Tensor,
    con_mask: torch.Tensor,
    model: SAINT,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Embed categorical & continuous tokens and replace missing entries with mask embeddings."""
    device = x_categ.device
    x_categ_offset = x_categ + model.categories_offset.type_as(x_categ)
    x_categ_enc = model.embeds(x_categ_offset)

    n1, n2 = x_cont.shape
    if n2 > 0:
        if model.cont_embeddings == "MLP":
            x_cont_enc = torch.empty(n1, n2, model.dim, device=device, dtype=x_categ_enc.dtype)
            for i in range(model.num_continuous):
                x_cont_enc[:, i, :] = model.simple_MLP[i](x_cont[:, i])
        elif model.cont_embeddings == "pos_singleMLP":
            x_cont_enc = torch.empty(n1, n2, model.dim, device=device, dtype=x_categ_enc.dtype)
            for i in range(model.num_continuous):
                x_cont_enc[:, i, :] = model.simple_MLP[0](x_cont[:, i])
        else:
            raise ValueError(f"Unsupported cont_embeddings: {model.cont_embeddings}")

        con_mask_temp = con_mask + model.con_mask_offset.type_as(con_mask)
        con_mask_embed = model.mask_embeds_cont(con_mask_temp)
        x_cont_enc = torch.where(con_mask.unsqueeze(-1) == 0, con_mask_embed, x_cont_enc)
    else:
        x_cont_enc = torch.empty(n1, 0, model.dim, device=device, dtype=x_categ_enc.dtype)

    cat_mask_temp = cat_mask + model.cat_mask_offset.type_as(cat_mask)
    cat_mask_embed = model.mask_embeds_cat(cat_mask_temp)
    x_categ_enc = torch.where(cat_mask.unsqueeze(-1) == 0, cat_mask_embed, x_categ_enc)

    return x_categ_offset, x_categ_enc, x_cont_enc


# ===========================================================================
# 4. Missing Distribution Learning & Personalized Weight Averaging
#    (from LS5221/DARN/models/IPS.py & utils/util.py & Paper Eq. 6-10)
# ===========================================================================

def compute_ips_trans(
    data: Union[torch.Tensor, np.ndarray],
    mask: Union[torch.Tensor, np.ndarray],
    method: str = "lr",
) -> np.ndarray:
    """Fit per-feature missingness distribution model M(X_hat | theta^M) via Logistic Regression.

    Matches LS5221/DARN/models/IPS.py `compute_ips_trans`, while safely handling
    columns that are 100% observed or 100% missing on a local client (such as
    under DARN's BC/CC complementary missingness scenarios).
    """
    if isinstance(data, torch.Tensor):
        X_arr = data.detach().cpu().numpy()
    else:
        X_arr = np.asarray(data)
    if isinstance(mask, torch.Tensor):
        M_arr = mask.detach().cpu().numpy()
    else:
        M_arr = np.asarray(mask)

    X_arr = np.nan_to_num(X_arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n, p = X_arr.shape
    lr_params: List[np.ndarray] = []

    for i in range(p):
        y_col = M_arr[:, i].astype(int)
        unique_classes = np.unique(y_col)
        if len(unique_classes) < 2:
            # Degenerate single-class column on this client:
            # +10 log-odds for completely observed (1), -10 for completely missing (0)
            sign_val = 10.0 if int(unique_classes[0]) == 1 else -10.0
            result = np.concatenate(([sign_val], np.zeros(p, dtype=np.float64)))
            lr_params.append(result)
            continue

        if method == "lr":
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    lr_model = LogisticRegression(class_weight="balanced")
                    lr_model.fit(X_arr, y_col)
                result = np.concatenate((lr_model.intercept_.reshape(-1), lr_model.coef_.flatten()))
            except Exception:
                pos_rate = float(np.clip(y_col.mean(), 1e-4, 1.0 - 1e-4))
                log_odds = math.log(pos_rate / (1.0 - pos_rate))
                result = np.concatenate(([log_odds], np.zeros(p, dtype=np.float64)))
            lr_params.append(result)
        else:
            raise ValueError(f"Unsupported missingness model method: {method}")

    if not lr_params:
        return np.zeros((1,), dtype=np.float64)
    return np.vstack(lr_params).flatten().astype(np.float64)


def compute_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray, eps: float = 1e-12) -> float:
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    denom = norm_a * norm_b
    if denom <= eps:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


def compute_darn_weights(
    observed_counts: Dict[Any, float],
    lr_weights: Dict[Any, np.ndarray],
    client_ids: Sequence[Any],
    beta: float = 0.8,
    use_size_score: bool = True,
) -> Tuple[Dict[Any, float], np.ndarray, np.ndarray]:
    """Compute C_k (Eq. 6), S_ij (Eq. 7), and personalized weights w_ij (Eq. 8).

    Returns:
        size_scores: dict mapping client_id -> C_k in [0, 1]
        comp_matrix: (K, K) ndarray of S_ij in [0, 1] (0 on diagonal)
        weight_matrix: (K, K) ndarray of w_ij (0 on diagonal)
    """
    k_num = len(client_ids)
    max_obs = max([float(observed_counts[cid]) for cid in client_ids] + [1.0])
    if max_obs <= 0.0:
        max_obs = 1.0
    size_scores = {cid: float(observed_counts[cid]) / max_obs for cid in client_ids}

    comp_matrix = np.zeros((k_num, k_num), dtype=np.float64)
    for i in range(k_num):
        for j in range(i + 1, k_num):
            cos_ij = compute_cosine_similarity(lr_weights[client_ids[i]], lr_weights[client_ids[j]])
            s_ij = 0.5 * (1.0 - cos_ij)
            comp_matrix[i, j] = s_ij
            comp_matrix[j, i] = s_ij

    weight_matrix = np.zeros((k_num, k_num), dtype=np.float64)
    eff_beta = float(beta) if use_size_score else 0.0
    for i in range(k_num):
        for j in range(k_num):
            if i == j:
                continue
            c_j = size_scores[client_ids[j]]
            weight_matrix[i, j] = eff_beta * c_j + (1.0 - eff_beta) * comp_matrix[i, j]

    return size_scores, comp_matrix, weight_matrix


def apply_laplace_dp_noise_to_vector(
    vec: np.ndarray,
    dp_noise_scale: float,
    rng: np.random.RandomState,
) -> np.ndarray:
    if dp_noise_scale <= 0.0:
        return vec
    noise = rng.laplace(loc=0.0, scale=float(dp_noise_scale), size=vec.shape)
    return vec + noise


def apply_laplace_dp_noise_to_state_dict(
    state_dict: Dict[str, torch.Tensor],
    dp_noise_scale: float,
    param_names: set,
    rng: np.random.RandomState,
) -> Dict[str, torch.Tensor]:
    if dp_noise_scale <= 0.0:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}
    noisy_state: Dict[str, torch.Tensor] = {}
    for name, tensor in state_dict.items():
        t_cpu = tensor.detach().cpu().clone()
        if name in param_names and torch.is_floating_point(t_cpu):
            noise = rng.laplace(loc=0.0, scale=float(dp_noise_scale), size=tuple(t_cpu.shape))
            t_cpu = t_cpu + torch.from_numpy(noise).to(dtype=t_cpu.dtype)
        noisy_state[name] = t_cpu
    return noisy_state


def personalized_weight_averaging(
    model_avg: SAINT,
    model_all: Dict[Any, SAINT],
    observed_counts: Dict[Any, float],
    lr_weights: Dict[Any, np.ndarray],
    client_ids: Sequence[Any],
    client_sample_weights: Dict[Any, float],
    beta: float = 0.8,
    gamma: float = 0.5,
    dp_noise_scale: float = 0.0,
    aggregation_mode: str = "darn",
    use_size_score: bool = True,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[Dict[Any, float], np.ndarray, np.ndarray]:
    """Server-side Personalized Weight Averaging (Paper Section 4.3 Eq. 6-9 & Section 4.5 Eq. 10)."""
    if rng is None:
        rng = np.random.RandomState(42)

    k_num = len(client_ids)
    param_names = {name for name, _ in model_avg.named_parameters()}

    # Perturb shared client states & missingness vectors if Laplace DP (lambda > 0) is enabled
    shared_lr: Dict[Any, np.ndarray] = {}
    shared_states: Dict[Any, Dict[str, torch.Tensor]] = {}
    for cid in client_ids:
        shared_lr[cid] = apply_laplace_dp_noise_to_vector(lr_weights[cid], dp_noise_scale, rng)
        shared_states[cid] = apply_laplace_dp_noise_to_state_dict(
            model_all[cid].state_dict(),
            dp_noise_scale,
            param_names,
            rng,
        )

    size_scores, comp_matrix, weight_matrix = compute_darn_weights(
        observed_counts=observed_counts,
        lr_weights=shared_lr,
        client_ids=client_ids,
        beta=beta,
        use_size_score=use_size_score,
    )

    # Always maintain a sample-weighted global average model in model_avg
    avg_state = deepcopy(model_avg.state_dict())
    for name in avg_state:
        if name in param_names and torch.is_floating_point(avg_state[name]):
            acc = torch.zeros_like(avg_state[name], dtype=torch.float32)
            for cid in client_ids:
                w_c = float(client_sample_weights[cid])
                acc = acc + shared_states[cid][name].float() * w_c
            avg_state[name] = acc.to(dtype=avg_state[name].dtype)
        else:
            avg_state[name] = shared_states[client_ids[0]][name].clone()
    model_avg.load_state_dict(avg_state)

    mode = str(aggregation_mode).lower()
    if mode == "local" or k_num <= 1:
        return size_scores, comp_matrix, weight_matrix

    if mode == "fedavg":
        for cid in client_ids:
            model_all[cid].load_state_dict(deepcopy(avg_state))
        return size_scores, comp_matrix, weight_matrix

    # Default DARN personalized update (Paper Eq. 9):
    # theta_i <- gamma * theta_i + (1 - gamma) * (1 / (K - 1)) * sum_{j != i} w_ij * theta_j
    local_states = {cid: deepcopy(model_all[cid].state_dict()) for cid in client_ids}
    eff_gamma = float(gamma)
    inv_peers = 1.0 / float(max(1, k_num - 1))

    for i, cid_i in enumerate(client_ids):
        new_state = deepcopy(local_states[cid_i])
        for name in new_state:
            if name in param_names and torch.is_floating_point(new_state[name]):
                peer_sum = torch.zeros_like(new_state[name], dtype=torch.float32)
                for j, cid_j in enumerate(client_ids):
                    if i == j:
                        continue
                    w_ij = float(weight_matrix[i, j])
                    peer_sum = peer_sum + shared_states[cid_j][name].float() * w_ij
                updated = eff_gamma * local_states[cid_i][name].float() + (1.0 - eff_gamma) * inv_peers * peer_sum
                new_state[name] = updated.to(dtype=new_state[name].dtype)
        model_all[cid_i].load_state_dict(new_state)

    return size_scores, comp_matrix, weight_matrix


# ===========================================================================
# 5. Dataset Partitioning & Preprocessing
#    (from LS5221/DARN/utils/data_utils.py & train_DARN.py)
# ===========================================================================

class DataSetCatCon(Dataset):
    """Tabular dataset returning ([CLS] + cat_tokens, cont_values, y, [CLS_mask] + cat_mask, cont_mask)."""

    def __init__(
        self,
        X_dict: Dict[str, np.ndarray],
        Y_dict: Dict[str, np.ndarray],
        cat_cols: Sequence[int],
        task: str = "clf",
        continuous_mean_std: Optional[np.ndarray] = None,
    ):
        cat_cols_list = list(cat_cols)
        X_mask = X_dict["mask"].copy()
        X_data = X_dict["data"].copy()

        all_cols = list(range(X_data.shape[1]))
        cat_set = set(cat_cols_list)
        con_cols_list = [c for c in all_cols if c not in cat_set]

        if cat_cols_list:
            self.X1 = X_data[:, cat_cols_list].copy().astype(np.int64)
            self.X1_mask = X_mask[:, cat_cols_list].copy().astype(np.int64)
        else:
            self.X1 = np.zeros((X_data.shape[0], 0), dtype=np.int64)
            self.X1_mask = np.zeros((X_data.shape[0], 0), dtype=np.int64)

        if con_cols_list:
            self.X2 = X_data[:, con_cols_list].copy().astype(np.float32)
            self.X2_mask = X_mask[:, con_cols_list].copy().astype(np.int64)
        else:
            self.X2 = np.zeros((X_data.shape[0], 0), dtype=np.float32)
            self.X2_mask = np.zeros((X_data.shape[0], 0), dtype=np.int64)

        if task == "clf":
            self.y = Y_dict["data"].copy().astype(np.int64)
        else:
            self.y = Y_dict["data"].copy().astype(np.float32)

        y_mask = Y_dict.get("mask")
        if y_mask is None:
            self.y_mask = np.ones((len(self.y), 1), dtype=np.int64)
        else:
            self.y_mask = np.asarray(y_mask, dtype=np.int64).reshape(-1, 1)

        self.cls = np.zeros((len(self.y), 1), dtype=np.int64)
        self.cls_mask = np.ones((len(self.y), 1), dtype=np.int64)

        if continuous_mean_std is not None and len(con_cols_list) > 0:
            mean, std = continuous_mean_std
            self.X2 = (self.X2 - mean) / std

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return (
            np.concatenate((self.cls[idx], self.X1[idx])),
            self.X2[idx],
            self.y[idx],
            np.concatenate((self.cls_mask[idx], self.X1_mask[idx])),
            self.X2_mask[idx],
            self.y_mask[idx],
        )


def random_split_indices(n: int, num_groups: int, seed: int = 42) -> List[np.ndarray]:
    """IID horizontal client partitioning (from utils/data_utils.py `random_split`)."""
    rng = np.random.RandomState(int(seed))
    numbers = rng.permutation(n)
    avg_size = n // num_groups
    remainder = n % num_groups
    groups: List[np.ndarray] = []
    for i in range(num_groups):
        start = i * avg_size + min(i, remainder)
        end = (i + 1) * avg_size + min(i + 1, remainder)
        groups.append(numbers[start:end])
    return groups


def dirichlet_split_indices(
    labels: np.ndarray,
    num_groups: int,
    alpha: float = 0.1,
    min_client_size: int = 3,
    seed: int = 42,
) -> List[np.ndarray]:
    """Non-IID Dirichlet(phi) horizontal client partitioning (Paper Section 5.1)."""
    n = len(labels)
    if num_groups <= 1:
        return [np.arange(n)]
    rng = np.random.RandomState(int(seed))
    classes = np.unique(labels)
    if len(classes) <= 1 or len(classes) > max(50, n // 2):
        # For continuous regression targets, bin into quantiles for Dirichlet skew
        quantiles = np.linspace(0.0, 1.0, min(6, max(3, n // max(1, num_groups))) + 1)
        bins = np.unique(np.quantile(labels.astype(float), quantiles))
        pseudo_y = np.digitize(labels.astype(float), bins[1:-1], right=True)
        classes = np.unique(pseudo_y)
        y_use = pseudo_y
    else:
        y_use = labels

    for _ in range(20):
        client_bins: List[List[int]] = [[] for _ in range(num_groups)]
        for c in classes:
            idx_c = np.where(y_use == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(float(alpha), num_groups))
            proportions = proportions / proportions.sum()
            splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for cid, chunk in enumerate(np.split(idx_c, splits)):
                client_bins[cid].extend(chunk.tolist())
        if min(len(b) for b in client_bins) >= min_client_size:
            return [np.array(b, dtype=int) for b in client_bins]

    # Fallback rebalance if extreme alpha left an empty client
    return random_split_indices(n, num_groups, seed=seed)


def _as_dataframe(data: Any, columns: Optional[Sequence[Any]] = None) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D tabular data, got shape {arr.shape}.")
    if columns is None:
        columns = [f"col_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=list(columns))


def _infer_task(y_series: pd.Series) -> str:
    valid = y_series.dropna()
    if len(valid) == 0:
        return "regression"
    if pd.api.types.is_object_dtype(valid) or isinstance(valid.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(valid):
        return "binary" if valid.nunique() <= 2 else "multiclass"
    if pd.api.types.is_float_dtype(valid):
        # Check if float values are actually integer-valued class labels with small cardinality
        vals = pd.to_numeric(valid, errors="coerce").dropna().to_numpy()
        if len(vals) > 0 and np.all(np.isclose(vals, np.round(vals))) and len(np.unique(vals)) <= 20:
            return "binary" if len(np.unique(vals)) <= 2 else "multiclass"
        if valid.nunique() > 20:
            return "regression"
    nunique = valid.nunique()
    if nunique <= 2:
        return "binary"
    if nunique <= 20:
        return "multiclass"
    return "regression"


def _split_train_valid_test_indices(
    n_rows: int,
    datasplit: Sequence[float],
    rng: np.random.RandomState,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n_rows <= 0:
        raise ValueError("Client received 0 samples.")
    if n_rows == 1:
        idx = np.array([0], dtype=int)
        return idx, idx, idx
    if n_rows == 2:
        return np.array([0], dtype=int), np.array([1], dtype=int), np.array([1], dtype=int)

    probs = np.asarray(datasplit, dtype=np.float64)
    if len(probs) != 3 or probs.sum() <= 0:
        probs = np.array([0.8, 0.1, 0.1], dtype=np.float64)
    probs = probs / probs.sum()

    choices = rng.choice(["train", "valid", "test"], p=probs, size=n_rows)
    train_idx = np.where(choices == "train")[0]
    valid_idx = np.where(choices == "valid")[0]
    test_idx = np.where(choices == "test")[0]

    perm = rng.permutation(n_rows)
    if len(train_idx) == 0:
        train_idx = perm[: max(1, n_rows - 2)]
    if len(valid_idx) == 0:
        rem = np.setdiff1d(perm, train_idx, assume_unique=True)
        valid_idx = rem[:1] if len(rem) > 0 else train_idx[:1]
    if len(test_idx) == 0:
        rem = np.setdiff1d(perm, np.union1d(train_idx, valid_idx), assume_unique=True)
        test_idx = rem[:1] if len(rem) > 0 else valid_idx[:1]

    return train_idx, valid_idx, test_idx


def _extract_feature_and_target_masks(
    df: pd.DataFrame,
    label_column: Any,
    missing_mask: Optional[np.ndarray],
) -> Tuple[pd.DataFrame, np.ndarray]:
    feature_cols = [c for c in df.columns if c != label_column]
    feat_obs_from_na = ~df[feature_cols].isna()
    y_obs_from_na = (~df[label_column].isna()).to_numpy()

    if missing_mask is None:
        return feat_obs_from_na.astype(int), y_obs_from_na.astype(int)

    mask_arr = np.asarray(missing_mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"missing_mask must be 2D, got shape {mask_arr.shape}.")

    if mask_arr.shape == df.shape:
        label_pos = df.columns.get_loc(label_column)
        feat_positions = [i for i in range(df.shape[1]) if i != label_pos]
        feat_mask = (mask_arr[:, feat_positions] != 0) & feat_obs_from_na.to_numpy()
        y_mask = (mask_arr[:, label_pos] != 0) & y_obs_from_na
    elif mask_arr.shape == (len(df), len(feature_cols)):
        feat_mask = (mask_arr != 0) & feat_obs_from_na.to_numpy()
        y_mask = y_obs_from_na
    else:
        raise ValueError(
            f"missing_mask shape {mask_arr.shape} must match table shape {df.shape} "
            f"or feature shape {(len(df), len(feature_cols))}."
        )

    return pd.DataFrame(feat_mask.astype(int), index=df.index, columns=feature_cols), y_mask.astype(int)


# ===========================================================================
# 6. Evaluation Helpers (Accuracy, AUROC, RMSE, R2)
# ===========================================================================

def predict_logits_or_values(
    model: SAINT,
    dloader: DataLoader,
    device: torch.device,
    use_missing_attention: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run prediction head `model.mlpfory(reps[:, 0, :])` on a DataLoader."""
    model.eval()
    outs_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    ymask_list: List[np.ndarray] = []

    with torch.no_grad():
        for batch in dloader:
            x_categ = batch[0].to(device)
            x_cont = batch[1].to(device)
            y_gts = batch[2]
            cat_mask = batch[3].to(device)
            con_mask = batch[4].to(device)
            y_mask = batch[5]

            _, x_categ_enc, x_cont_enc = embed_data_mask(x_categ, x_cont, cat_mask, con_mask, model)
            if use_missing_attention:
                reps = model.transformer(x_categ_enc, x_cont_enc, cont_mask=con_mask, cat_mask=cat_mask)
            else:
                reps = model.transformer(x_categ_enc, x_cont_enc)
            y_reps = reps[:, 0, :]
            y_outs = model.mlpfory(y_reps)

            outs_list.append(y_outs.detach().cpu().numpy())
            y_list.append(y_gts.numpy().reshape(-1))
            ymask_list.append(y_mask.numpy().reshape(-1))

    all_outs = np.concatenate(outs_list, axis=0)
    all_y = np.concatenate(y_list, axis=0)
    all_ymask = np.concatenate(ymask_list, axis=0).astype(bool)
    return all_outs, all_y, all_ymask


def compute_prediction_metrics(
    raw_outputs: np.ndarray,
    y_true: np.ndarray,
    y_mask: np.ndarray,
    task: str,
    y_mean: float = 0.0,
    y_std: float = 1.0,
) -> Dict[str, float]:
    valid = y_mask.astype(bool)
    if valid.any():
        outs = raw_outputs[valid]
        targets = y_true[valid]
    else:
        outs = raw_outputs
        targets = y_true

    if task == "regression":
        preds = outs.reshape(-1) * float(y_std) + float(y_mean)
        trues = targets.reshape(-1) * float(y_std) + float(y_mean)
        mse = float(mean_squared_error(trues, preds))
        rmse = float(np.sqrt(max(0.0, mse)))
        r2 = float(r2_score(trues, preds)) if len(trues) >= 2 and np.std(trues) > 1e-12 else 0.0
        return {"rmse": rmse, "r2": r2}

    # Classification (Accuracy in [0, 1] & AUROC in [0, 1], matching Paper Tables 3-11)
    targets_int = targets.astype(int)
    logits = outs - np.max(outs, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / np.clip(np.sum(exp_logits, axis=1, keepdims=True), 1e-12, None)
    preds_cls = np.argmax(probs, axis=1)
    acc = float(np.mean(preds_cls == targets_int))

    auroc = 0.5
    unique_y = np.unique(targets_int)
    if len(unique_y) >= 2:
        try:
            if probs.shape[1] == 2:
                auroc = float(roc_auc_score(targets_int, probs[:, 1]))
            else:
                present = unique_y
                if len(present) == probs.shape[1]:
                    auroc = float(roc_auc_score(targets_int, probs, multi_class="ovo"))
                else:
                    sub_probs = probs[:, present]
                    sub_probs = sub_probs / np.clip(sub_probs.sum(axis=1, keepdims=True), 1e-12, None)
                    remapped = np.searchsorted(present, targets_int)
                    if len(present) == 2:
                        auroc = float(roc_auc_score(remapped, sub_probs[:, 1]))
                    else:
                        auroc = float(roc_auc_score(remapped, sub_probs, multi_class="ovo"))
        except Exception:
            auroc = 0.5

    return {"accuracy": acc, "auroc": auroc}


# ===========================================================================
# 7. End-to-End DARN Federated Training Pipeline
# ===========================================================================

def train_darn_algorithm(
    data: Any,
    missing_mask: Optional[np.ndarray],
    params: Dict[str, Any],
    device: Optional[Union[str, torch.device]] = None,
    labels: Optional[Any] = None,
    label_column: Optional[Any] = None,
    client_data: Optional[Sequence[Any]] = None,
    client_splits: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Train DARN across K federated clients with Missing Complementarity."""
    seed = int(params.get("random_state", 42))
    set_seed(seed)
    rng = np.random.RandomState(seed)
    resolved_device = resolve_torch_device(device or params.get("device"))

    # 1. Assemble unified schema & client partitions
    external_labels = False
    if client_data is not None or (isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (pd.DataFrame, np.ndarray))):
        raw_clients = list(client_data if client_data is not None else data)
        first_df = _as_dataframe(raw_clients[0])
        client_dfs = [_as_dataframe(cdf, columns=first_df.columns) for cdf in raw_clients]
        offsets: List[np.ndarray] = []
        cursor = 0
        for cdf in client_dfs:
            offsets.append(np.arange(cursor, cursor + len(cdf), dtype=int))
            cursor += len(cdf)
        full_df = pd.concat(client_dfs, axis=0, ignore_index=True)
        client_indices_list = offsets
    else:
        full_df = _as_dataframe(data)
        client_indices_list = None

    input_columns = list(full_df.columns)
    if labels is not None:
        if label_column is None or label_column not in full_df.columns:
            label_column = label_column or "__darn_target__"
            external_labels = True
        full_df = full_df.copy()
        full_df[label_column] = np.asarray(labels).reshape(-1)
    elif label_column is None:
        label_column = full_df.columns[-1]

    if label_column not in full_df.columns:
        raise ValueError(f"label_column '{label_column}' not found in data columns {list(full_df.columns)}.")

    feature_columns = [c for c in full_df.columns if c != label_column]
    if len(feature_columns) == 0:
        raise ValueError("DARN requires at least 1 feature column in addition to the target column.")

    feat_obs_mask_df, y_obs_mask_all = _extract_feature_and_target_masks(full_df, label_column, missing_mask)
    X_raw = full_df[feature_columns].mask(feat_obs_mask_df == 0)
    y_raw_series = full_df[label_column].where(y_obs_mask_all.astype(bool), np.nan)

    # 2. Infer task & encode target y consistently across clients
    task = params.get("task")
    if task is None:
        task = _infer_task(y_raw_series)
    task = str(task).lower()
    if task == "classification":
        task = "binary" if y_raw_series.dropna().nunique() <= 2 else "multiclass"
    if task not in ("binary", "multiclass", "regression"):
        raise ValueError(f"Unsupported task '{task}'. Choose from 'binary', 'multiclass', 'regression'.")

    dtask = "reg" if task == "regression" else "clf"
    y_encoder: Optional[LabelEncoder] = None
    y_mean = 0.0
    y_std = 1.0

    if task == "regression":
        y_num = pd.to_numeric(y_raw_series, errors="coerce")
        valid_y = y_num.dropna().to_numpy(dtype=np.float64)
        y_mean = float(valid_y.mean()) if len(valid_y) > 0 else 0.0
        y_std = float(valid_y.std()) if len(valid_y) > 0 else 1.0
        if y_std < 1e-6:
            y_std = 1.0
        y_filled = y_num.fillna(y_mean).to_numpy(dtype=np.float32)
        y_encoded = ((y_filled - y_mean) / y_std).astype(np.float32)
        y_dim = 1
    else:
        y_encoder = LabelEncoder()
        valid_mask = y_raw_series.notna().to_numpy()
        if not valid_mask.any():
            raise ValueError("Target column contains no observed labels for classification.")
        valid_str = y_raw_series[valid_mask].astype(str).to_numpy()
        y_encoder.fit(valid_str)
        mode_label = pd.Series(valid_str).mode().iloc[0]
        all_str = y_raw_series.where(y_raw_series.notna(), mode_label).astype(str).to_numpy()
        y_encoded = y_encoder.transform(all_str).astype(np.int64)
        y_dim = max(2, len(y_encoder.classes_))
        if y_dim == 2:
            task = "binary"
        else:
            task = "multiclass"

    # 3. Identify categorical & continuous feature columns (matching train_DARN.py line 389)
    cat_threshold = int(params.get("cat_threshold", 100))
    explicit_cat_idxs = params.get("cat_idxs")
    if explicit_cat_idxs is not None:
        cat_idxs = sorted(int(i) for i in explicit_cat_idxs if 0 <= int(i) < len(feature_columns))
    else:
        cat_idxs = []
        for idx, col in enumerate(feature_columns):
            s = X_raw[col]
            is_obj = (
                pd.api.types.is_object_dtype(s)
                or pd.api.types.is_string_dtype(s)
                or isinstance(s.dtype, pd.CategoricalDtype)
                or pd.api.types.is_bool_dtype(s)
            )
            if is_obj:
                cat_idxs.append(idx)
                continue
            non_null = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(non_null) == 0:
                continue
            is_int_like = bool(np.all(np.isclose(non_null, np.round(non_null))))
            n_uniq = len(np.unique(non_null))
            if is_int_like and n_uniq < cat_threshold and (len(non_null) >= cat_threshold or n_uniq <= max(2, len(non_null) // 2)):
                cat_idxs.append(idx)

    cat_set = set(cat_idxs)
    con_idxs = [i for i in range(len(feature_columns)) if i not in cat_set]
    categorical_columns = [feature_columns[i] for i in cat_idxs]
    continuous_columns = [feature_columns[i] for i in con_idxs]

    # Encode categorical columns globally so embedding tables align across federated silos
    encoders: Dict[Any, LabelEncoder] = {}
    categorical_modes: Dict[Any, Any] = {}
    cat_dims_list: List[int] = []
    X_encoded_df = X_raw.copy()

    for col in categorical_columns:
        non_null = X_raw[col].dropna()
        categorical_modes[col] = non_null.mode().iloc[0] if len(non_null) > 0 else "0"
        filled_str = X_raw[col].where(X_raw[col].notna(), "MissingValue").astype(str)
        # Ensure "MissingValue" is always in vocabulary so unseen/missing values at test time map cleanly
        vocab_values = np.unique(np.concatenate([filled_str.to_numpy(), np.array(["MissingValue"], dtype=str)]))
        le = LabelEncoder()
        le.fit(vocab_values)
        X_encoded_df[col] = le.transform(filled_str.to_numpy())
        encoders[col] = le
        cat_dims_list.append(len(le.classes_))

    global_fill_values: Dict[Any, float] = {}
    for col in continuous_columns:
        num_s = pd.to_numeric(X_raw[col], errors="coerce")
        X_encoded_df[col] = num_s
        mean_val = float(num_s.mean()) if num_s.notna().any() else 0.0
        global_fill_values[col] = 0.0 if np.isnan(mean_val) else mean_val

    cat_dims = np.append(np.array([1], dtype=int), np.array(cat_dims_list, dtype=int)).astype(int)

    # 4. Partition rows across K clients if not pre-partitioned
    n_total = len(full_df)
    requested_clients = max(1, int(params.get("n_clients", 10)))
    if client_splits is not None:
        client_indices_list = [np.asarray(idx, dtype=int) for idx in client_splits if len(idx) > 0]
    elif client_indices_list is None:
        eff_clients = min(requested_clients, max(1, n_total // 3))
        partition_mode = str(params.get("partition_mode", "iid")).lower()
        if partition_mode == "dirichlet" and eff_clients > 1:
            dir_alpha = float(params.get("dirichlet_alpha", 0.1))
            client_indices_list = dirichlet_split_indices(
                y_encoded,
                num_groups=eff_clients,
                alpha=dir_alpha,
                min_client_size=3,
                seed=seed,
            )
        else:
            client_indices_list = random_split_indices(n_total, num_groups=eff_clients, seed=seed)

    client_ids = list(range(len(client_indices_list)))
    n_clients = len(client_ids)

    # 5. Build per-client local train/valid/test splits & local normalization stats
    datasplit = params.get("datasplit") or [0.8, 0.1, 0.1]
    batch_size = max(1, int(params.get("batch_size", 256)))

    client_train_loaders: Dict[int, DataLoader] = {}
    client_eval_train_loaders: Dict[int, DataLoader] = {}
    client_valid_loaders: Dict[int, DataLoader] = {}
    client_mean_std: Dict[int, Optional[np.ndarray]] = {}
    client_fill_values: Dict[int, Dict[Any, float]] = {}
    client_obs_counts: Dict[int, float] = {}
    client_sample_lens: Dict[int, int] = {}

    x_test_data_chunks: List[np.ndarray] = []
    x_test_mask_chunks: List[np.ndarray] = []
    y_test_data_chunks: List[np.ndarray] = []
    y_test_mask_chunks: List[np.ndarray] = []

    for cid in client_ids:
        rows = client_indices_list[cid]
        client_X = X_encoded_df.iloc[rows].reset_index(drop=True).copy()
        client_mask = feat_obs_mask_df.iloc[rows].reset_index(drop=True).copy()
        client_y = y_encoded[rows].copy()
        client_ymask = y_obs_mask_all[rows].copy()

        tr_idx, va_idx, te_idx = _split_train_valid_test_indices(len(rows), datasplit, rng)
        client_sample_lens[cid] = len(tr_idx)
        client_obs_counts[cid] = float(client_mask.to_numpy().sum())

        local_fills: Dict[Any, float] = {}
        for col in continuous_columns:
            tr_vals = pd.to_numeric(client_X.loc[tr_idx, col], errors="coerce")
            c_mean = float(tr_vals.mean()) if tr_vals.notna().any() else global_fill_values[col]
            if np.isnan(c_mean):
                c_mean = global_fill_values[col]
            local_fills[col] = c_mean
            client_X[col] = pd.to_numeric(client_X[col], errors="coerce").fillna(c_mean)
        client_fill_values[cid] = local_fills

        X_np = client_X.to_numpy(dtype=np.float32)
        M_np = client_mask.to_numpy(dtype=np.int64)

        if con_idxs:
            tr_con = X_np[tr_idx][:, con_idxs].astype(np.float32)
            c_mean_arr = tr_con.mean(axis=0)
            c_std_arr = tr_con.std(axis=0)
            c_std_arr = np.where(c_std_arr < 1e-6, 1.0, c_std_arr)
            cont_ms = np.array([c_mean_arr, c_std_arr], dtype=np.float32)
        else:
            cont_ms = None
        client_mean_std[cid] = cont_ms

        train_ds = DataSetCatCon(
            {"data": X_np[tr_idx], "mask": M_np[tr_idx]},
            {"data": client_y[tr_idx].reshape(-1, 1), "mask": client_ymask[tr_idx].reshape(-1, 1)},
            cat_idxs,
            task=dtask,
            continuous_mean_std=cont_ms,
        )
        valid_ds = DataSetCatCon(
            {"data": X_np[va_idx], "mask": M_np[va_idx]},
            {"data": client_y[va_idx].reshape(-1, 1), "mask": client_ymask[va_idx].reshape(-1, 1)},
            cat_idxs,
            task=dtask,
            continuous_mean_std=cont_ms,
        )

        client_train_loaders[cid] = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        client_eval_train_loaders[cid] = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        client_valid_loaders[cid] = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        x_test_data_chunks.append(X_np[te_idx])
        x_test_mask_chunks.append(M_np[te_idx])
        y_test_data_chunks.append(client_y[te_idx].reshape(-1, 1))
        y_test_mask_chunks.append(client_ymask[te_idx].reshape(-1, 1))

    tot_train_len = max(1, sum(client_sample_lens.values()))
    client_sample_weights = {cid: float(client_sample_lens[cid]) / float(tot_train_len) for cid in client_ids}

    # Global continuous mean/std for union test loader & default inference
    X_global_filled = X_encoded_df.copy()
    for col in continuous_columns:
        X_global_filled[col] = pd.to_numeric(X_global_filled[col], errors="coerce").fillna(global_fill_values[col])
    if con_idxs:
        g_con = X_global_filled.to_numpy(dtype=np.float32)[:, con_idxs]
        g_mean = g_con.mean(axis=0)
        g_std = g_con.std(axis=0)
        g_std = np.where(g_std < 1e-6, 1.0, g_std)
        global_mean_std = np.array([g_mean, g_std], dtype=np.float32)
    else:
        global_mean_std = None

    union_test_X = {"data": np.concatenate(x_test_data_chunks, axis=0), "mask": np.concatenate(x_test_mask_chunks, axis=0)}
    union_test_Y = {"data": np.concatenate(y_test_data_chunks, axis=0), "mask": np.concatenate(y_test_mask_chunks, axis=0)}

    # 6. Initialize SAINT model & per-client models, optimizers, schedulers
    base_model = SAINT(
        categories=tuple(int(x) for x in cat_dims),
        num_continuous=len(con_idxs),
        dim=int(params.get("embedding_size", 32)),
        dim_out=1,
        depth=int(params.get("transformer_depth", 6)),
        heads=int(params.get("attention_heads", 8)),
        attn_dropout=float(params.get("attention_dropout", 0.1)),
        ff_dropout=float(params.get("ff_dropout", 0.1)),
        mlp_hidden_mults=(4, 2),
        cont_embeddings=str(params.get("cont_embeddings", "MLP")),
        attentiontype=str(params.get("attentiontype", "col")),
        final_mlp_style=str(params.get("final_mlp_style", "sep")),
        y_dim=y_dim,
    )

    max_rounds = max(1, int(params.get("max_communication_rounds", 20)))
    local_epochs = max(1, int(params.get("local_epochs", 10)))
    lr = float(params.get("lr", 1e-3))
    weight_decay = float(params.get("weight_decay", 0.0))
    optimizer_name = str(params.get("optimizer", "AdamW"))
    scheduler_name = str(params.get("scheduler", "cosine"))
    warmup_steps = int(params.get("warmup_steps", 10))
    grad_clip = bool(params.get("grad_clip", True))
    max_grad_norm = float(params.get("max_grad_norm", 1.0))
    use_missing_attention = bool(params.get("use_missing_attention", True))
    train_mask_prob = float(np.clip(params.get("train_mask_prob", 0.0), 0.0, 0.95))
    alpha = float(params.get("alpha", 0.5))
    cat_rec_weight = float(params.get("cat_rec_weight", 0.1))
    cont_rec_weight = float(params.get("cont_rec_weight", 1.0))
    beta = float(params.get("beta", 0.8))
    gamma = float(params.get("gamma", 0.5))
    dp_noise_scale = float(params.get("dp_noise_scale", 0.0))
    aggregation_mode = str(params.get("aggregation_mode", "darn"))
    use_size_score = bool(params.get("use_size_score", True))
    patience = params.get("patience", 7)
    patience_int = int(patience) if patience is not None and int(patience) > 0 else None
    verbose = bool(params.get("verbose", False))

    model_avg = deepcopy(base_model).cpu()
    model_all: Dict[int, SAINT] = {}
    optimizer_all: Dict[int, torch.optim.Optimizer] = {}
    scheduler_all: Dict[int, Any] = {}

    for cid in client_ids:
        model_all[cid] = deepcopy(base_model).cpu()
        optimizer_all[cid] = build_client_optimizer(model_all[cid], optimizer_name, lr, weight_decay)
        steps_per_epoch = max(1, len(client_train_loaders[cid]))
        t_total = float(steps_per_epoch * local_epochs * max_rounds)
        scheduler_all[cid] = build_client_scheduler(
            optimizer_all[cid],
            scheduler_name=scheduler_name,
            warmup_steps=warmup_steps,
            t_total=t_total,
        )

    criterion_cls = nn.CrossEntropyLoss(reduction="none")
    criterion_reg = nn.MSELoss(reduction="none")
    criterion_cont_rec = nn.MSELoss(reduction="none")
    criterion_cat_logsoftmax = nn.LogSoftmax(dim=1)

    best_client_states: Dict[int, Dict[str, torch.Tensor]] = {
        cid: deepcopy(model_all[cid].state_dict()) for cid in client_ids
    }
    best_client_val_score: Dict[int, float] = {
        cid: (-float("inf") if task != "regression" else float("inf")) for cid in client_ids
    }
    best_avg_val_score = -float("inf") if task != "regression" else float("inf")
    rounds_without_improve = 0

    round_history: List[Dict[str, Any]] = []
    lr_weights: Dict[int, np.ndarray] = {}
    last_size_scores: Dict[int, float] = {cid: 1.0 for cid in client_ids}
    last_comp_matrix = np.zeros((n_clients, n_clients), dtype=np.float64)
    last_weight_matrix = np.zeros((n_clients, n_clients), dtype=np.float64)

    # 7. Collaborative Federated Communication Rounds (Algorithm 1)
    for comm_round in range(max_rounds):
        round_losses: List[float] = []

        for cid in client_ids:
            client_model = model_all[cid].to(resolved_device)
            client_model.train()
            optimizer = optimizer_all[cid]
            scheduler = scheduler_all[cid]
            train_loader = client_train_loaders[cid]

            if scheduler_name.lower() == "step":
                scheduler.step()

            for _ in range(local_epochs):
                for batch in train_loader:
                    optimizer.zero_grad()
                    x_categ = batch[0].to(resolved_device)
                    x_cont = batch[1].to(resolved_device)
                    y_gts = batch[2].to(resolved_device)
                    cat_mask = batch[3].to(resolved_device)
                    con_mask = batch[4].to(resolved_device)
                    y_mask = batch[5].to(resolved_device).reshape(-1) > 0

                    # Prediction forward pass on (X, M) without relying on imputed inputs
                    _, x_categ_enc, x_cont_enc = embed_data_mask(x_categ, x_cont, cat_mask, con_mask, client_model)
                    if use_missing_attention:
                        reps = client_model.transformer(x_categ_enc, x_cont_enc, cont_mask=con_mask, cat_mask=cat_mask)
                    else:
                        reps = client_model.transformer(x_categ_enc, x_cont_enc)

                    y_reps = reps[:, 0, :]
                    y_outs = client_model.mlpfory(y_reps)

                    if task == "regression":
                        per_row_sup = criterion_reg(y_outs.reshape(-1), y_gts.reshape(-1).float())
                    else:
                        per_row_sup = criterion_cls(y_outs, y_gts.reshape(-1).long())

                    if y_mask.any():
                        loss_sup = per_row_sup[y_mask].mean()
                    else:
                        loss_sup = per_row_sup.sum() * 0.0

                    # Imputation / Reconstruction pass (with optional random mask R at rate rho)
                    if train_mask_prob > 0.0:
                        r_cat = (torch.rand_like(cat_mask.float()) < train_mask_prob).long()
                        r_cat[:, 0] = 0  # never mask [CLS]
                        r_con = (torch.rand_like(con_mask.float()) < train_mask_prob).long()
                        masked_cat_mask = cat_mask * (1 - r_cat)
                        masked_con_mask = con_mask * (1 - r_con)
                        _, x_cat_enc_m, x_con_enc_m = embed_data_mask(
                            x_categ, x_cont, masked_cat_mask, masked_con_mask, client_model
                        )
                        if use_missing_attention:
                            reps_rec = client_model.transformer(
                                x_cat_enc_m, x_con_enc_m, cont_mask=masked_con_mask, cat_mask=masked_cat_mask
                            )
                        else:
                            reps_rec = client_model.transformer(x_cat_enc_m, x_con_enc_m)
                        eval_cat_mask = (cat_mask == 1) & (r_cat == 1)
                        eval_con_mask = (con_mask == 1) & (r_con == 1)
                        # Fallback to observed mask if random draw masked 0 observed cells in tiny batch
                        if not eval_cat_mask[:, 1:].any():
                            eval_cat_mask = cat_mask == 1
                        if con_mask.shape[1] > 0 and not eval_con_mask.any():
                            eval_con_mask = con_mask == 1
                    else:
                        reps_rec = reps
                        eval_cat_mask = cat_mask == 1
                        eval_con_mask = con_mask == 1

                    cat_outs = client_model.mlp1(reps_rec[:, : client_model.num_categories, :])
                    con_outs = client_model.mlp2(reps_rec[:, client_model.num_categories :, :])

                    if len(con_outs) > 0:
                        con_recon = torch.cat(con_outs, dim=1)
                        l2_mat = criterion_cont_rec(con_recon, x_cont)
                        l2_mat = torch.where(eval_con_mask, l2_mat, torch.zeros_like(l2_mat))
                        l2 = l2_mat.mean()
                    else:
                        l2 = torch.tensor(0.0, device=resolved_device)

                    l1 = torch.tensor(0.0, device=resolved_device)
                    n_cat_tokens = x_categ.shape[-1]
                    for j in range(1, n_cat_tokens):
                        log_x = criterion_cat_logsoftmax(cat_outs[j])
                        picked = log_x[torch.arange(cat_outs[j].shape[0], device=resolved_device), x_categ[:, j]]
                        picked = torch.where(eval_cat_mask[:, j], picked, torch.zeros_like(picked))
                        l1 = l1 + torch.abs(picked.sum() / float(max(1, cat_outs[j].shape[0])))

                    loss_rec = cat_rec_weight * l1 + cont_rec_weight * l2
                    total_loss = loss_sup + alpha * loss_rec
                    total_loss.backward()

                    if grad_clip:
                        torch.nn.utils.clip_grad_norm_(client_model.parameters(), max_grad_norm)

                    optimizer.step()
                    if scheduler_name.lower() != "step":
                        scheduler.step()

                    round_losses.append(float(total_loss.detach().item()))

            # Reconstruct local data X_hat_k and fit local Missing Distribution Learning Model theta_k^M
            client_model.eval()
            recon_features_list: List[np.ndarray] = []
            true_masks_list: List[np.ndarray] = []
            with torch.no_grad():
                for batch in client_eval_train_loaders[cid]:
                    x_categ = batch[0].to(resolved_device)
                    x_cont = batch[1].to(resolved_device)
                    cat_mask = batch[3].to(resolved_device)
                    con_mask = batch[4].to(resolved_device)

                    _, x_categ_enc, x_cont_enc = embed_data_mask(x_categ, x_cont, cat_mask, con_mask, client_model)
                    if use_missing_attention:
                        reps = client_model.transformer(x_categ_enc, x_cont_enc, cont_mask=con_mask, cat_mask=cat_mask)
                    else:
                        reps = client_model.transformer(x_categ_enc, x_cont_enc)
                    cat_outs = client_model.mlp1(reps[:, : client_model.num_categories, :])
                    con_outs = client_model.mlp2(reps[:, client_model.num_categories :, :])

                    # Keep observed values, fill missing positions with reconstructed X_hat
                    x_cat_hat = x_categ[:, 1:].clone()
                    for j in range(1, x_categ.shape[-1]):
                        pred_cat_j = torch.argmax(cat_outs[j], dim=1)
                        miss_j = cat_mask[:, j] == 0
                        x_cat_hat[miss_j, j - 1] = pred_cat_j[miss_j]

                    if len(con_outs) > 0:
                        con_pred = torch.cat(con_outs, dim=1)
                        x_con_hat = torch.where(con_mask == 0, con_pred, x_cont)
                    else:
                        x_con_hat = x_cont

                    feat_hat = torch.cat((x_cat_hat.float(), x_con_hat.float()), dim=1).cpu().numpy()
                    feat_mask = torch.cat((cat_mask[:, 1:], con_mask), dim=1).cpu().numpy()
                    recon_features_list.append(feat_hat)
                    true_masks_list.append(feat_mask)

            client_model.cpu()
            X_hat_client = np.concatenate(recon_features_list, axis=0)
            M_client = np.concatenate(true_masks_list, axis=0)
            lr_weights[cid] = compute_ips_trans(X_hat_client, M_client, method="lr")

        # Server Personalized Weight Averaging
        last_size_scores, last_comp_matrix, last_weight_matrix = personalized_weight_averaging(
            model_avg=model_avg,
            model_all=model_all,
            observed_counts=client_obs_counts,
            lr_weights=lr_weights,
            client_ids=client_ids,
            client_sample_weights=client_sample_weights,
            beta=beta,
            gamma=gamma,
            dp_noise_scale=dp_noise_scale,
            aggregation_mode=aggregation_mode,
            use_size_score=use_size_score,
            rng=rng,
        )

        # Validation per client & early stopping check
        client_val_metrics: Dict[int, Dict[str, float]] = {}
        val_primary_scores: List[float] = []
        for cid in client_ids:
            m_c = model_all[cid].to(resolved_device)
            raw_val, y_val, ymask_val = predict_logits_or_values(
                m_c,
                client_valid_loaders[cid],
                resolved_device,
                use_missing_attention=use_missing_attention,
            )
            m_c.cpu()
            v_metrics = compute_prediction_metrics(
                raw_val, y_val, ymask_val, task=task, y_mean=y_mean, y_std=y_std
            )
            client_val_metrics[cid] = v_metrics

            if task == "regression":
                score = v_metrics["rmse"]
                if score < best_client_val_score[cid]:
                    best_client_val_score[cid] = score
                    best_client_states[cid] = deepcopy(model_all[cid].state_dict())
            else:
                score = v_metrics["accuracy"]
                if score >= best_client_val_score[cid]:
                    best_client_val_score[cid] = score
                    best_client_states[cid] = deepcopy(model_all[cid].state_dict())
            val_primary_scores.append(score)

        mean_val_score = float(np.mean(val_primary_scores))
        mean_round_loss = float(np.mean(round_losses)) if round_losses else 0.0
        round_history.append(
            {
                "round": comm_round,
                "train_loss": mean_round_loss,
                "mean_valid_score": mean_val_score,
            }
        )

        if verbose:
            metric_label = "valid_rmse" if task == "regression" else "valid_acc"
            print(
                f"[DARN] round {comm_round + 1}/{max_rounds} | "
                f"loss={mean_round_loss:.4f} | {metric_label}={mean_val_score:.4f}"
            )

        improved = (
            (mean_val_score < best_avg_val_score - 1e-7)
            if task == "regression"
            else (mean_val_score > best_avg_val_score + 1e-7)
        )
        if improved:
            best_avg_val_score = mean_val_score
            rounds_without_improve = 0
        else:
            rounds_without_improve += 1
            if patience_int is not None and rounds_without_improve >= patience_int:
                if verbose:
                    print(f"[DARN] Early stopping triggered at round {comm_round + 1}.")
                break

    # 8. Restore best personalized checkpoints & compute union test metrics
    for cid in client_ids:
        model_all[cid].load_state_dict(best_client_states[cid])

    # Update model_avg from the best personalized models
    best_avg_state = deepcopy(model_avg.state_dict())
    param_names = {name for name, _ in model_avg.named_parameters()}
    for name in best_avg_state:
        if name in param_names and torch.is_floating_point(best_avg_state[name]):
            acc = torch.zeros_like(best_avg_state[name], dtype=torch.float32)
            for cid in client_ids:
                acc = acc + best_client_states[cid][name].float() * float(client_sample_weights[cid])
            best_avg_state[name] = acc.to(dtype=best_avg_state[name].dtype)
        else:
            best_avg_state[name] = best_client_states[client_ids[0]][name].clone()
    model_avg.load_state_dict(best_avg_state)

    # Evaluate each personalized client model on the union test set (matching train_DARN.py lines 235-242)
    client_test_metrics: Dict[int, Dict[str, float]] = {}
    ensemble_outs_accum: Optional[np.ndarray] = None
    y_union_true: Optional[np.ndarray] = None
    y_union_mask: Optional[np.ndarray] = None

    for cid in client_ids:
        union_ds = DataSetCatCon(
            union_test_X,
            union_test_Y,
            cat_idxs,
            task=dtask,
            continuous_mean_std=client_mean_std[cid] if client_mean_std[cid] is not None else global_mean_std,
        )
        union_loader = DataLoader(union_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        m_c = model_all[cid].to(resolved_device)
        outs_c, y_t, ym_t = predict_logits_or_values(
            m_c, union_loader, resolved_device, use_missing_attention=use_missing_attention
        )
        m_c.cpu()
        client_test_metrics[cid] = compute_prediction_metrics(
            outs_c, y_t, ym_t, task=task, y_mean=y_mean, y_std=y_std
        )
        w_c = float(client_sample_weights[cid])
        if ensemble_outs_accum is None:
            ensemble_outs_accum = outs_c * w_c
            y_union_true = y_t
            y_union_mask = ym_t
        else:
            ensemble_outs_accum = ensemble_outs_accum + outs_c * w_c

    assert ensemble_outs_accum is not None and y_union_true is not None and y_union_mask is not None
    ensemble_metrics = compute_prediction_metrics(
        ensemble_outs_accum, y_union_true, y_union_mask, task=task, y_mean=y_mean, y_std=y_std
    )

    summary_metrics: Dict[str, Any] = {
        "rounds_completed": len(round_history),
        "history": round_history,
        "per_client_test": client_test_metrics,
        "ensemble_test": ensemble_metrics,
    }
    if task == "regression":
        summary_metrics["rmse"] = float(np.mean([m["rmse"] for m in client_test_metrics.values()]))
        summary_metrics["r2"] = float(np.mean([m["r2"] for m in client_test_metrics.values()]))
    else:
        summary_metrics["accuracy"] = float(np.mean([m["accuracy"] for m in client_test_metrics.values()]))
        summary_metrics["auroc"] = float(np.mean([m["auroc"] for m in client_test_metrics.values()]))

    return {
        "model": model_avg,
        "client_models": model_all,
        "client_ids": client_ids,
        "client_sample_weights": client_sample_weights,
        "client_mean_std": client_mean_std,
        "client_fill_values": client_fill_values,
        "global_mean_std": global_mean_std,
        "global_fill_values": global_fill_values,
        "encoders": encoders,
        "categorical_modes": categorical_modes,
        "y_encoder": y_encoder,
        "y_mean": y_mean,
        "y_std": y_std,
        "y_dim": y_dim,
        "task": task,
        "dtask": dtask,
        "cat_idxs": cat_idxs,
        "con_idxs": con_idxs,
        "categorical_columns": categorical_columns,
        "continuous_columns": continuous_columns,
        "feature_columns": feature_columns,
        "label_column": label_column,
        "input_columns": input_columns,
        "external_labels": external_labels,
        "reference_dtypes": {col: full_df[col].dtype for col in full_df.columns},
        "size_scores": last_size_scores,
        "complementarity_matrix": last_comp_matrix,
        "personalized_weight_matrix": last_weight_matrix,
        "lr_weights": lr_weights,
        "use_missing_attention": use_missing_attention,
        "params": dict(params),
        "device": str(resolved_device),
        "metrics": summary_metrics,
    }


# ===========================================================================
# 8. Inference Helpers: Missing Value Imputation & Direct Target Prediction
# ===========================================================================

def _prepare_inference_inputs(
    data: Any,
    train_state: Dict[str, Any],
    missing_mask: Optional[np.ndarray] = None,
    client_id: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame, np.ndarray, bool, Optional[np.ndarray]]:
    feature_columns = train_state["feature_columns"]
    label_column = train_state["label_column"]
    input_columns = train_state["input_columns"]

    if isinstance(data, pd.DataFrame):
        df = data.copy()
        has_label_col = label_column in df.columns
    else:
        arr = np.asarray(data)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}.")
        if arr.shape[1] == len(feature_columns):
            df = pd.DataFrame(arr, columns=feature_columns)
            has_label_col = False
        elif arr.shape[1] == len(input_columns) and not train_state["external_labels"]:
            df = pd.DataFrame(arr, columns=input_columns)
            has_label_col = label_column in df.columns
        elif arr.shape[1] == len(feature_columns) + 1:
            df = pd.DataFrame(arr, columns=[*feature_columns, label_column])
            has_label_col = True
        else:
            raise ValueError(
                f"Input column count {arr.shape[1]} does not match trained feature count "
                f"{len(feature_columns)} or table column count {len(input_columns)}."
            )

    if not has_label_col:
        df_with_label = df.copy()
        df_with_label[label_column] = np.nan
    else:
        df_with_label = df[[*feature_columns, label_column]].copy()

    feat_obs_mask_df, y_obs_mask = _extract_feature_and_target_masks(df_with_label, label_column, missing_mask)
    original_feat_missing = feat_obs_mask_df == 0
    original_y_missing = y_obs_mask == 0

    X_work = df_with_label[feature_columns].mask(original_feat_missing).copy()

    for col, encoder in train_state["encoders"].items():
        known = set(encoder.classes_)
        fallback = "MissingValue" if "MissingValue" in known else encoder.classes_[0]
        vals = X_work[col].where(X_work[col].notna(), fallback).astype(str)
        vals = vals.where(vals.isin(known), fallback)
        X_work[col] = encoder.transform(vals.to_numpy())

    fill_map = (
        train_state["client_fill_values"].get(client_id, train_state["global_fill_values"])
        if client_id is not None
        else train_state["global_fill_values"]
    )
    for col in train_state["continuous_columns"]:
        X_work[col] = pd.to_numeric(X_work[col], errors="coerce").fillna(fill_map[col])

    mean_std = (
        train_state["client_mean_std"].get(client_id, train_state["global_mean_std"])
        if client_id is not None
        else train_state["global_mean_std"]
    )

    x_dict = {
        "data": X_work.to_numpy(dtype=np.float32),
        "mask": feat_obs_mask_df.to_numpy(dtype=np.int64),
    }
    return df, x_dict, original_feat_missing, original_y_missing, has_label_col, mean_std


def _select_models_for_inference(
    primary_model: Optional[SAINT],
    train_state: Dict[str, Any],
    client_id: Optional[int] = None,
) -> List[Tuple[SAINT, float, Optional[np.ndarray]]]:
    client_models: Dict[int, SAINT] = train_state.get("client_models") or {}
    if client_id is not None:
        if client_id not in client_models:
            raise ValueError(f"Unknown client_id={client_id}. Available clients: {list(client_models.keys())}")
        return [(client_models[client_id], 1.0, train_state["client_mean_std"].get(client_id))]

    if client_models:
        weights = train_state["client_sample_weights"]
        return [
            (client_models[cid], float(weights[cid]), train_state["client_mean_std"].get(cid))
            for cid in train_state["client_ids"]
        ]

    if primary_model is None:
        raise RuntimeError("No trained DARN model found.")
    return [(primary_model, 1.0, train_state.get("global_mean_std"))]


def _safe_cast_series(values: Sequence[Any], reference_dtype: Any, index: pd.Index) -> pd.Series:
    s = pd.Series(values, index=index)
    if pd.api.types.is_integer_dtype(reference_dtype):
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().all():
            return np.round(num).astype(reference_dtype)
    if pd.api.types.is_float_dtype(reference_dtype):
        num = pd.to_numeric(s, errors="coerce")
        return num.astype(reference_dtype)
    if pd.api.types.is_bool_dtype(reference_dtype):
        return s.astype(str).map({"True": True, "False": False, "1": True, "0": False}).fillna(False).astype(bool)
    return s


def predict_darn_algorithm(
    model: Optional[SAINT],
    data: Any,
    missing_mask: Optional[np.ndarray] = None,
    train_state: Optional[Dict[str, Any]] = None,
    device: Optional[Union[str, torch.device]] = None,
    client_id: Optional[int] = None,
) -> pd.DataFrame:
    """Impute missing values in `data` using DARN's trained imputation & prediction heads."""
    if train_state is None:
        raise ValueError("train_state is required for DARN prediction.")

    resolved_device = resolve_torch_device(device or train_state.get("device"))
    df_in, x_dict, orig_feat_missing, orig_y_missing, has_label_col, default_ms = _prepare_inference_inputs(
        data, train_state, missing_mask=missing_mask, client_id=client_id
    )

    n_rows = len(df_in)
    cat_idxs = train_state["cat_idxs"]
    con_idxs = train_state["con_idxs"]
    feature_columns = train_state["feature_columns"]
    label_column = train_state["label_column"]
    batch_size = max(1, int(train_state["params"].get("batch_size", 256)))
    use_missing_attention = bool(train_state.get("use_missing_attention", True))

    selected_models = _select_models_for_inference(model, train_state, client_id=client_id)

    con_pred_accum = np.zeros((n_rows, len(con_idxs)), dtype=np.float64) if con_idxs else None
    cat_prob_accum: Dict[int, np.ndarray] = {}
    y_out_accum: Optional[np.ndarray] = None

    dummy_y = {"data": np.zeros((n_rows, 1), dtype=np.float32), "mask": np.ones((n_rows, 1), dtype=np.int64)}

    for m_obj, weight, c_ms in selected_models:
        eff_ms = c_ms if c_ms is not None else default_ms
        ds = DataSetCatCon(x_dict, dummy_y, cat_idxs, task=train_state["dtask"], continuous_mean_std=eff_ms)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

        m_dev = m_obj.to(resolved_device)
        m_dev.eval()

        con_chunks: List[np.ndarray] = []
        cat_chunks: Dict[int, List[np.ndarray]] = {f_idx: [] for f_idx in cat_idxs}
        y_chunks: List[np.ndarray] = []

        with torch.no_grad():
            for batch in loader:
                x_categ = batch[0].to(resolved_device)
                x_cont = batch[1].to(resolved_device)
                cat_mask = batch[3].to(resolved_device)
                con_mask = batch[4].to(resolved_device)

                _, x_categ_enc, x_cont_enc = embed_data_mask(x_categ, x_cont, cat_mask, con_mask, m_dev)
                if use_missing_attention:
                    reps = m_dev.transformer(x_categ_enc, x_cont_enc, cont_mask=con_mask, cat_mask=cat_mask)
                else:
                    reps = m_dev.transformer(x_categ_enc, x_cont_enc)

                cat_outs = m_dev.mlp1(reps[:, : m_dev.num_categories, :])
                con_outs = m_dev.mlp2(reps[:, m_dev.num_categories :, :])
                y_outs = m_dev.mlpfory(reps[:, 0, :])
                y_chunks.append(y_outs.cpu().numpy())

                if len(con_outs) > 0:
                    con_batch = torch.cat(con_outs, dim=1).cpu().numpy()
                    if eff_ms is not None:
                        mean, std = eff_ms
                        con_batch = con_batch * std + mean
                    con_chunks.append(con_batch)

                for local_j, f_idx in enumerate(cat_idxs, start=1):
                    probs_j = F.softmax(cat_outs[local_j], dim=1).cpu().numpy()
                    cat_chunks[f_idx].append(probs_j)

        m_dev.cpu()

        if con_pred_accum is not None and con_chunks:
            con_pred_accum += weight * np.vstack(con_chunks)

        for f_idx, chunks in cat_chunks.items():
            if chunks:
                mat = np.vstack(chunks)
                if f_idx not in cat_prob_accum:
                    cat_prob_accum[f_idx] = weight * mat
                else:
                    cat_prob_accum[f_idx] += weight * mat

        y_mat = np.vstack(y_chunks)
        if y_out_accum is None:
            y_out_accum = weight * y_mat
        else:
            y_out_accum += weight * y_mat

    # Reconstruct feature columns at missing positions only
    feature_out = df_in[feature_columns].copy()
    ref_dtypes = train_state.get("reference_dtypes", {})

    if con_pred_accum is not None:
        for local_i, f_idx in enumerate(con_idxs):
            col = feature_columns[f_idx]
            miss_rows = orig_feat_missing[col].to_numpy()
            if miss_rows.any():
                vals = con_pred_accum[miss_rows, local_i]
                if col in ref_dtypes and pd.api.types.is_integer_dtype(ref_dtypes[col]):
                    vals = np.round(vals)
                feature_out.loc[feature_out.index[miss_rows], col] = vals

    missing_tokens = {"MissingValue", "nan", "None", "<NA>"}
    for f_idx, prob_mat in cat_prob_accum.items():
        col = feature_columns[f_idx]
        miss_rows = orig_feat_missing[col].to_numpy()
        if not miss_rows.any():
            continue
        encoder = train_state["encoders"][col]
        # Avoid predicting the synthetic "MissingValue" class when imputing
        probs_clean = prob_mat.copy()
        for cls_i, cls_name in enumerate(encoder.classes_):
            if str(cls_name) in missing_tokens and probs_clean.shape[1] > 1:
                probs_clean[:, cls_i] = -1.0
        pred_ids = np.argmax(probs_clean, axis=1)
        decoded = encoder.inverse_transform(pred_ids)
        fallback_mode = train_state["categorical_modes"].get(col)
        decoded_s = pd.Series(decoded[miss_rows], index=feature_out.index[miss_rows])
        if fallback_mode is not None:
            decoded_s = decoded_s.where(~decoded_s.astype(str).isin(missing_tokens), fallback_mode)
        if col in ref_dtypes:
            decoded_s = _safe_cast_series(decoded_s, ref_dtypes[col], feature_out.index[miss_rows])
        feature_out.loc[feature_out.index[miss_rows], col] = decoded_s

    result_df = df_in.copy()
    for col in feature_columns:
        result_df[col] = feature_out[col]

    # If the input table included label_column and label_column itself had missing entries, impute those too
    if has_label_col and orig_y_missing.any() and y_out_accum is not None:
        if train_state["task"] == "regression":
            y_preds = y_out_accum.reshape(-1) * float(train_state["y_std"]) + float(train_state["y_mean"])
            result_df.loc[result_df.index[orig_y_missing], label_column] = y_preds[orig_y_missing]
        else:
            y_cls = np.argmax(y_out_accum, axis=1)
            y_dec = train_state["y_encoder"].inverse_transform(y_cls)
            cast_y = _safe_cast_series(
                y_dec[orig_y_missing],
                ref_dtypes.get(label_column, result_df[label_column].dtype),
                result_df.index[orig_y_missing],
            )
            result_df.loc[result_df.index[orig_y_missing], label_column] = cast_y

    return result_df


def predict_darn_target_algorithm(
    model: Optional[SAINT],
    data: Any,
    train_state: Dict[str, Any],
    missing_mask: Optional[np.ndarray] = None,
    device: Optional[Union[str, torch.device]] = None,
    client_id: Optional[int] = None,
    return_proba: bool = False,
) -> np.ndarray:
    """Predict target labels Y_hat (or class probabilities) directly from incomplete features."""
    resolved_device = resolve_torch_device(device or train_state.get("device"))
    df_in, x_dict, _, _, _, default_ms = _prepare_inference_inputs(
        data, train_state, missing_mask=missing_mask, client_id=client_id
    )
    n_rows = len(df_in)
    batch_size = max(1, int(train_state["params"].get("batch_size", 256)))
    use_missing_attention = bool(train_state.get("use_missing_attention", True))
    dummy_y = {"data": np.zeros((n_rows, 1), dtype=np.float32), "mask": np.ones((n_rows, 1), dtype=np.int64)}

    selected_models = _select_models_for_inference(model, train_state, client_id=client_id)
    raw_accum: Optional[np.ndarray] = None

    for m_obj, weight, c_ms in selected_models:
        eff_ms = c_ms if c_ms is not None else default_ms
        ds = DataSetCatCon(x_dict, dummy_y, train_state["cat_idxs"], task=train_state["dtask"], continuous_mean_std=eff_ms)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        m_dev = m_obj.to(resolved_device)
        outs, _, _ = predict_logits_or_values(m_dev, loader, resolved_device, use_missing_attention=use_missing_attention)
        m_dev.cpu()

        if train_state["task"] != "regression":
            logits = outs - np.max(outs, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            outs = exp_l / np.clip(np.sum(exp_l, axis=1, keepdims=True), 1e-12, None)

        if raw_accum is None:
            raw_accum = weight * outs
        else:
            raw_accum += weight * outs

    assert raw_accum is not None
    if train_state["task"] == "regression":
        if return_proba:
            raise ValueError("predict_proba is only available for classification tasks.")
        return (raw_accum.reshape(-1) * float(train_state["y_std"]) + float(train_state["y_mean"])).astype(np.float64)

    probs = raw_accum / np.clip(np.sum(raw_accum, axis=1, keepdims=True), 1e-12, None)
    if return_proba:
        return probs

    pred_ids = np.argmax(probs, axis=1)
    decoded = train_state["y_encoder"].inverse_transform(pred_ids)
    ref_dtype = train_state.get("reference_dtypes", {}).get(train_state["label_column"])
    if ref_dtype is not None:
        return _safe_cast_series(decoded, ref_dtype, pd.RangeIndex(len(decoded))).to_numpy()
    return decoded


def evaluate_darn_prediction_algorithm(
    model: Optional[SAINT],
    train_state: Dict[str, Any],
    data: Optional[Any] = None,
    labels: Optional[Any] = None,
    missing_mask: Optional[np.ndarray] = None,
    label_column: Optional[Any] = None,
    device: Optional[Union[str, torch.device]] = None,
    client_id: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate downstream prediction metrics (Accuracy & AUROC, or RMSE & R2)."""
    if data is None:
        if client_id is not None and client_id in train_state["metrics"].get("per_client_test", {}):
            return dict(train_state["metrics"]["per_client_test"][client_id])
        if train_state["task"] == "regression":
            return {
                "rmse": float(train_state["metrics"]["rmse"]),
                "r2": float(train_state["metrics"]["r2"]),
            }
        return {
            "accuracy": float(train_state["metrics"]["accuracy"]),
            "auroc": float(train_state["metrics"]["auroc"]),
        }

    target_col = label_column or train_state["label_column"]
    if labels is not None:
        y_true_raw = pd.Series(np.asarray(labels).reshape(-1))
    elif isinstance(data, pd.DataFrame) and target_col in data.columns:
        y_true_raw = data[target_col].reset_index(drop=True)
    else:
        arr = np.asarray(data)
        if arr.ndim == 2 and arr.shape[1] == len(train_state["feature_columns"]) + 1:
            y_true_raw = pd.Series(arr[:, -1])
        else:
            raise ValueError("Provide `labels` or include the target label column in `data` for evaluation.")

    valid_mask = y_true_raw.notna().to_numpy()
    if not valid_mask.any():
        raise ValueError("No non-null ground-truth labels found for evaluation.")

    if train_state["task"] == "regression":
        preds = predict_darn_target_algorithm(
            model, data, train_state, missing_mask=missing_mask, device=device, client_id=client_id, return_proba=False
        )
        trues = pd.to_numeric(y_true_raw, errors="coerce").to_numpy(dtype=np.float64)
        valid = valid_mask & ~np.isnan(trues)
        mse = float(mean_squared_error(trues[valid], preds[valid]))
        rmse = float(np.sqrt(max(0.0, mse)))
        r2 = float(r2_score(trues[valid], preds[valid])) if valid.sum() >= 2 and np.std(trues[valid]) > 1e-12 else 0.0
        return {"rmse": rmse, "r2": r2}

    probs = predict_darn_target_algorithm(
        model, data, train_state, missing_mask=missing_mask, device=device, client_id=client_id, return_proba=True
    )
    encoder: LabelEncoder = train_state["y_encoder"]
    known = set(encoder.classes_)
    str_labels = y_true_raw.astype(str).to_numpy()
    valid = valid_mask & np.isin(str_labels, list(known))
    if not valid.any():
        raise ValueError("Ground-truth labels do not match any classes seen during training.")

    y_enc = encoder.transform(str_labels[valid])
    p_sub = probs[valid]
    log_p = np.log(np.clip(p_sub, 1e-12, 1.0))
    return compute_prediction_metrics(log_p, y_enc, np.ones(len(y_enc), dtype=bool), task=train_state["task"])
