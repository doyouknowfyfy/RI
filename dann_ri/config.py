"""Configuration for DANN regression training."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

VALID_LOSSES = ("mse", "tweedie")
VALID_NORMS = ("layer", "batch", "none")
VALID_MONITORS = ("val_rmse", "val_mae", "val_task_loss", "val_rmse_iw", "val_mae_iw")
VALID_SCHEDULES = ("dann", "constant")


@dataclass
class DANNConfig:
    """All hyper-parameters of one DANN training run.

    Notation follows Ganin et al. (2016), "Domain-Adversarial Training of
    Neural Networks": G_f = feature extractor, G_y = label predictor
    (here a regressor), G_d = domain classifier, lambda = gradient-reversal
    coefficient.
    """

    # ---------------- architecture ----------------
    feature_hidden_dims: Tuple[int, ...] = (128, 64)   # G_f; last entry = representation size
    regressor_hidden_dims: Tuple[int, ...] = (32,)      # G_y hidden layers
    domain_hidden_dims: Tuple[int, ...] = (64,)         # G_d hidden layers
    dropout: float = 0.1
    norm: str = "layer"            # "layer" | "batch" | "none"
    activation: str = "relu"       # "relu" | "gelu" | "elu" | "silu"

    # ---------------- regression loss ----------------
    loss: str = "mse"              # "mse" | "tweedie"
    tweedie_power: float = 1.5     # only used when loss == "tweedie"; must be in (1, 2)

    # ---------------- adversarial part ----------------
    lambda_max: float = 1.0        # final GRL coefficient; 0 => plain source-only model
    lambda_schedule: str = "dann"  # "dann": lambda_p = lambda_max * (2/(1+exp(-gamma p)) - 1)
    lambda_gamma: float = 10.0     # gamma of the schedule above (paper: 10)
    domain_lr_mult: float = 10.0   # lr multiplier for G_d. With 1.0 the discriminator lags behind G_f:
                                   # it is fooled, yet a freshly trained classifier still separates the
                                   # domains (no real alignment). A faster G_d fixes this (see README).

    # ---------------- optimisation ----------------
    optimizer: str = "adam"        # "adam" | "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9          # SGD only (paper: 0.9)
    lr_schedule: str = "dann"      # "dann": lr_p = lr / (1 + alpha p)^beta ; "constant"
    lr_alpha: float = 10.0
    lr_beta: float = 0.75
    batch_size: int = 256          # rows *per domain* per step (batch = 50% approved + 50% rejected)
    max_epochs: int = 100          # also defines the progress p used by both schedules
    grad_clip_norm: Optional[float] = 5.0
    train_with_importance_weights: bool = False  # weight the task loss by train.w_source

    # ---------------- early stopping / model selection ----------------
    monitor: str = "val_rmse"      # metric used for best-model selection and early stopping
                                   # ("val_rmse_iw" = importance-weighted RMSE, needs val.w_source)
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0   # only resets patience; the best model is always the lowest score
    min_epochs: int = 0            # no early stop (and no best-model selection) before this epoch

    # ---------------- runtime ----------------
    device: str = "auto"           # "auto" -> cuda if available
    seed: int = 42
    data_on_device: bool = True    # keep the whole (tabular) dataset on the GPU: fastest
    eval_batch_size: int = 8192
    train_eval_max_rows: Optional[int] = 50_000  # rows of train used for per-epoch train RMSE/MAE
    save_every_epoch: bool = True
    clip_predictions_at_zero: bool = True        # balances are >= 0
    verbose: bool = True

    def __post_init__(self) -> None:
        # numpy scalars (e.g. values read from a pandas row) break json and torch.load(weights_only=True)
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.generic):
                setattr(self, f.name, v.item())
        self.feature_hidden_dims = tuple(int(d) for d in self.feature_hidden_dims)
        self.regressor_hidden_dims = tuple(int(d) for d in self.regressor_hidden_dims)
        self.domain_hidden_dims = tuple(int(d) for d in self.domain_hidden_dims)
        self.validate()

    def validate(self) -> None:
        if self.loss not in VALID_LOSSES:
            raise ValueError(f"loss must be one of {VALID_LOSSES}, got {self.loss!r}")
        if self.loss == "tweedie" and not (1.0 < self.tweedie_power < 2.0):
            raise ValueError("tweedie_power must be in the open interval (1, 2) "
                             f"(compound Poisson-Gamma), got {self.tweedie_power}")
        if self.norm not in VALID_NORMS:
            raise ValueError(f"norm must be one of {VALID_NORMS}, got {self.norm!r}")
        if self.monitor not in VALID_MONITORS:
            raise ValueError(f"monitor must be one of {VALID_MONITORS}, got {self.monitor!r}")
        if self.lambda_schedule not in VALID_SCHEDULES or self.lr_schedule not in VALID_SCHEDULES:
            raise ValueError(f"schedules must be one of {VALID_SCHEDULES}")
        if self.lambda_max < 0:
            raise ValueError("lambda_max must be >= 0")
        if self.domain_lr_mult <= 0:
            raise ValueError("domain_lr_mult must be > 0")
        if len(self.feature_hidden_dims) == 0:
            raise ValueError("feature_hidden_dims needs at least one layer")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size < 2 or self.max_epochs < 1:
            raise ValueError("batch_size must be >= 2 and max_epochs >= 1")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1")
        if self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be >= 0")
        if not 0 <= self.min_epochs <= self.max_epochs:
            raise ValueError("min_epochs must be in [0, max_epochs]")

    # ---------------- (de)serialisation ----------------
    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DANNConfig":
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def replace(self, **changes: Any) -> "DANNConfig":
        return dataclasses.replace(self, **changes)

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "DANNConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
