"""Hyper-parameter search for DANN regression with Optuna.

Every trial trains a full DANN model (with early stopping) and returns the
best validation RMSE on the *approved* holdout -- the only population whose
balance is observed.

IMPORTANT (see README "Concerns"): approved-holdout RMSE cannot see the
rejected population, and the adversarial term usually costs a little source
accuracy, so an RMSE-only search tends to drive ``lambda_max`` towards 0,
i.e. back to the source-only model you already have. Two guards are provided:

1. ``SearchSpace.lambda_max`` has a strictly positive lower bound.
2. ``objective="val_rmse_domain_penalized"`` minimises
   ``val_rmse * (1 + w * (2*AUC_dom - 1))`` where ``AUC_dom`` is the AUC of a
   fresh classifier that tries to separate approved from rejected *validation*
   rows in the learned feature space. This mirrors the DANN bound
   (target error <= source error + domain divergence + const).
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import optuna
import pandas as pd
import torch

from .config import DANNConfig
from .data import DomainData
from .diagnostics import domain_classifier_auc
from .trainer import DANNTrainer, TrainingDivergedError

PathLike = Union[str, Path]
OBJECTIVES = ("val_rmse", "val_rmse_domain_penalized")


@dataclass
class SearchSpace:
    """Ranges searched by Optuna. Edit freely; a range with low == high fixes the value."""

    lr: Tuple[float, float] = (1e-4, 3e-3)                 # log scale
    weight_decay: Tuple[float, float] = (1e-7, 1e-3)       # log scale
    dropout: Tuple[float, float] = (0.0, 0.4)
    n_feature_layers: Tuple[int, int] = (1, 3)             # depth of G_f
    feature_width: Sequence[int] = (64, 128, 256)          # width of G_f hidden layers
    representation_dim: Sequence[int] = (16, 32, 64)       # size of the invariant representation
    regressor_width: Sequence[int] = (16, 32, 64)
    domain_width: Sequence[int] = (32, 64, 128)
    lambda_max: Tuple[float, float] = (0.05, 1.0)          # log scale; keep the lower bound > 0
    lambda_gamma: Tuple[float, float] = (10.0, 10.0)       # paper value, fixed by default
    domain_lr_mult: Tuple[float, float] = (3.0, 30.0)      # log scale; discriminator lr multiplier
    batch_size: Sequence[int] = (128, 256, 512)
    losses: Sequence[str] = ("mse", "tweedie")
    tweedie_power: Tuple[float, float] = (1.1, 1.9)        # only sampled when loss == "tweedie"

    def suggest(self, trial: optuna.Trial, base: DANNConfig) -> DANNConfig:
        n_layers = trial.suggest_int("n_feature_layers", *self.n_feature_layers)
        width = trial.suggest_categorical("feature_width", list(self.feature_width))
        rep_dim = trial.suggest_categorical("representation_dim", list(self.representation_dim))
        loss = trial.suggest_categorical("loss", list(self.losses))
        params: Dict[str, Any] = dict(
            lr=trial.suggest_float("lr", *self.lr, log=True),
            weight_decay=trial.suggest_float("weight_decay", *self.weight_decay, log=True),
            dropout=trial.suggest_float("dropout", *self.dropout),
            feature_hidden_dims=tuple([width] * (n_layers - 1) + [rep_dim]),
            regressor_hidden_dims=(trial.suggest_categorical("regressor_width", list(self.regressor_width)),),
            domain_hidden_dims=(trial.suggest_categorical("domain_width", list(self.domain_width)),),
            lambda_max=trial.suggest_float("lambda_max", *self.lambda_max, log=True),
            lambda_gamma=trial.suggest_float("lambda_gamma", *self.lambda_gamma),
            domain_lr_mult=trial.suggest_float("domain_lr_mult", *self.domain_lr_mult, log=True),
            batch_size=trial.suggest_categorical("batch_size", list(self.batch_size)),
            loss=loss,
        )
        if loss == "tweedie":  # conditional hyper-parameter
            params["tweedie_power"] = trial.suggest_float("tweedie_power", *self.tweedie_power)
        return base.replace(**params)


def _domain_penalty_auc(trainer: DANNTrainer, val: DomainData, seed: int) -> float:
    """Probe AUC of the learned representation on validation rows (NaN if it cannot be computed)."""
    if len(val.X_target) == 0:
        return float("nan")
    try:
        zs = trainer.extract_features(val.X_source)
        zt = trainer.extract_features(val.X_target)
        return float(domain_classifier_auc(zs, zt, model="hgb", seed=seed)["auc"])
    except ValueError:
        return float("nan")


def run_hyperparameter_search(
    train: DomainData,
    val: DomainData,
    base_config: DANNConfig,
    search_space: Optional[SearchSpace] = None,
    n_trials: int = 30,
    output_dir: PathLike = "outputs/tuning",
    objective: str = "val_rmse",
    domain_penalty_weight: float = 1.0,
    timeout: Optional[float] = None,
    study_name: str = "dann_balance",
    storage: Optional[str] = None,
    sampler_seed: int = 0,
    use_pruning: bool = True,
    save_trial_checkpoints: bool = False,
    compute_domain_auc: bool = True,
) -> optuna.Study:
    """Run an Optuna study; returns the study (best config: :func:`best_config_from_study`).

    * Trials run sequentially on the configured device (one GPU).
    * Each trial writes ``output_dir/trial_XXX/`` (config, metrics.csv, train.log,
      best_model.pt and -- if ``save_trial_checkpoints`` -- one checkpoint per epoch).
    * ``storage`` (e.g. ``"sqlite:///outputs/tuning/study.db"``) makes the study resumable.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if base_config.monitor == "val_task_loss":
        raise ValueError("monitor='val_task_loss' is not comparable across trials (MSE vs Tweedie deviances "
                         "at different powers); use 'val_rmse' (default) or 'val_mae'")
    search_space = search_space or SearchSpace()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pruning compares intermediate val RMSE; it does not know the final domain
    # penalty, so it is only used for the plain RMSE objective.
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=max(base_config.min_epochs, 5))
              if use_pruning and objective == "val_rmse" else optuna.pruners.NopPruner())
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=storage is not None,
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=sampler_seed), pruner=pruner,
    )

    def _objective(trial: optuna.Trial) -> float:
        cfg = search_space.suggest(trial, base_config)
        # store the config *before* the trial-only checkpoint setting, so that the retrained
        # best model keeps the base config's save_every_epoch (per-epoch checkpoints)
        trial.set_user_attr("config", cfg.to_dict())
        trainer = DANNTrainer(cfg.replace(save_every_epoch=save_trial_checkpoints), train.n_features,
                              output_dir / f"trial_{trial.number:03d}")
        try:
            try:
                trainer.fit(train, val, trial=trial)
            except TrainingDivergedError as e:
                raise optuna.TrialPruned(str(e))
            if trainer.best_epoch is None:
                raise optuna.TrialPruned("no usable epoch")
            trial.set_user_attr("diverged", bool(trainer.diverged))
            best = trainer.history.loc[trainer.history.epoch == trainer.best_epoch].iloc[0]
            for k in ("val_rmse", "val_mae", "val_rmse_iw", "val_mae_iw", "train_rmse", "train_mae",
                      "val_domain_auc", "val_pred_mean_approved", "val_pred_mean_rejected"):
                if k in best.index:
                    trial.set_user_attr(k, float(best[k]))
            trial.set_user_attr("best_epoch", int(trainer.best_epoch))
            trial.set_user_attr("epochs_run", int(len(trainer.history)))

            score = float(trainer.best_score)
            if compute_domain_auc or objective == "val_rmse_domain_penalized":
                auc = _domain_penalty_auc(trainer, val, seed=cfg.seed)
                trial.set_user_attr("probe_domain_auc", auc)
                if objective == "val_rmse_domain_penalized" and np.isfinite(auc):
                    score = score * (1.0 + domain_penalty_weight * max(0.0, 2.0 * auc - 1.0))
            return score
        finally:
            del trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    study.optimize(_objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)

    trials_df = trials_dataframe(study)
    trials_df.to_csv(output_dir / "trials.csv", index=False)
    if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        (output_dir / "best_trial.json").write_text(json.dumps({
            "number": study.best_trial.number, "value": study.best_value,
            "params": study.best_params, "user_attrs": study.best_trial.user_attrs}, indent=2, default=str))
    return study


def trials_dataframe(study: optuna.Study) -> pd.DataFrame:
    """Flat table of trials (params + recorded metrics), best first."""
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    df = df.drop(columns=[c for c in df.columns if c == "user_attrs_config"])
    df.columns = [c.replace("params_", "").replace("user_attrs_", "") for c in df.columns]
    return df.sort_values("value", na_position="last").reset_index(drop=True)


def best_config_from_study(study: optuna.Study, **overrides: Any) -> DANNConfig:
    """DANNConfig of the best trial (e.g. ``overrides: save_every_epoch=True, max_epochs=200``)."""
    cfg = DANNConfig.from_dict(study.best_trial.user_attrs["config"])
    return cfg.replace(**overrides) if overrides else cfg
