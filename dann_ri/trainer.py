"""DANN training loop with per-epoch validation, logging, checkpoints and early stopping.

One epoch = one pass over the approved (source) training rows. Each step
draws ``batch_size`` approved rows and ``batch_size`` rejected rows (the
rejected loader is cycled), as in Ganin et al. (2016), so the domain
classifier always sees balanced batches.

Schedules (paper, section 5.2.2), with p = training progress in [0, 1]
computed against ``max_epochs``:

    lambda_p = lambda_max * (2 / (1 + exp(-gamma * p)) - 1)      (GRL coefficient)
    lr_p     = lr / (1 + alpha * p) ** beta                      (learning rate)

The GRL coefficient only scales the gradient that flows into the feature
extractor; the domain classifier itself is always trained at full strength.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import DANNConfig
from .data import DomainData, TensorBatcher, infinite
from .losses import RegressionLoss
from .metrics import mae, rmse, safe_auc
from .model import DANNRegressor
from .utils import describe_device, detach_file_handlers, get_logger, resolve_device, set_seed

PathLike = Union[str, Path]


class TrainingDivergedError(RuntimeError):
    """Raised when training produced non-finite losses/weights before any usable epoch."""


def balanced_domain_bce(logits: torch.Tensor, n_source: int) -> torch.Tensor:
    """0.5 * (BCE on source rows [label 0] + BCE on target rows [label 1]).

    Equal to the plain mean when the batch is 50/50 (the paper's set-up) and
    stays balanced when the rejected set is smaller than ``batch_size``.
    """
    ls, lt = logits[:n_source].float(), logits[n_source:].float()
    return 0.5 * (F.binary_cross_entropy_with_logits(ls, torch.zeros_like(ls))
                  + F.binary_cross_entropy_with_logits(lt, torch.ones_like(lt)))


def dann_lambda(p: float, lambda_max: float, gamma: float, schedule: str = "dann") -> float:
    if schedule == "constant":
        return float(lambda_max)
    return float(lambda_max * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0))


def dann_lr(p: float, lr0: float, alpha: float, beta: float, schedule: str = "dann") -> float:
    if schedule == "constant":
        return float(lr0)
    return float(lr0 / (1.0 + alpha * p) ** beta)


class DANNTrainer:
    """Train / evaluate / checkpoint a :class:`DANNRegressor`.

    Files written to ``output_dir`` (if given):

    * ``config.json``                      -- the run configuration
    * ``metrics.csv``                      -- one row per epoch (train + validation metrics)
    * ``train.log``                        -- the printed log
    * ``checkpoints/epoch_XXX.pt``         -- model (+ optimizer) after every epoch
    * ``best_model.pt``                    -- the epoch with the lowest ``config.monitor``
    """

    def __init__(self, config: DANNConfig, input_dim: int, output_dir: Optional[PathLike] = None,
                 target_scale: Optional[float] = None, logger_name: str = "dann_ri") -> None:
        self.config = config
        self.input_dim = int(input_dim)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.target_scale = target_scale
        self.device = resolve_device(config.device)
        self.loss_fn = RegressionLoss(config.loss, config.tweedie_power)
        set_seed(config.seed)            # seeds the weight initialisation (reproducible runs / trials)
        self.model = self._build_model().to(self.device)
        self.history: pd.DataFrame = pd.DataFrame()
        self.best_epoch: Optional[int] = None
        self.best_score: float = float("inf")
        self.stopped_early = False
        self.diverged = False
        self._logger_name = logger_name

    # ------------------------------------------------------------------ setup
    def _build_model(self) -> DANNRegressor:
        c = self.config
        return DANNRegressor(
            input_dim=self.input_dim,
            feature_hidden_dims=c.feature_hidden_dims,
            regressor_hidden_dims=c.regressor_hidden_dims,
            domain_hidden_dims=c.domain_hidden_dims,
            dropout=c.dropout,
            norm=c.norm,
            activation=c.activation,
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Two parameter groups: (G_f + G_y) and G_d, the latter with lr * domain_lr_mult."""
        c = self.config
        dom_params = list(self.model.domain_classifier.parameters())
        dom_ids = {id(p) for p in dom_params}
        main_params = [p for p in self.model.parameters() if id(p) not in dom_ids]
        params = [{"params": main_params, "lr_mult": 1.0},
                  {"params": dom_params, "lr_mult": float(c.domain_lr_mult)}]
        if c.optimizer == "adam":
            return torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
        if c.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay)
        if c.optimizer == "sgd":
            return torch.optim.SGD(params, lr=c.lr, momentum=c.momentum, weight_decay=c.weight_decay)
        raise ValueError(f"unknown optimizer {c.optimizer!r}")

    def _to_tensor(self, a: np.ndarray, on_device: bool) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(a, dtype=np.float32))
        return t.to(self.device) if on_device else t

    # ------------------------------------------------------------------- fit
    def fit(self, train: DomainData, val: DomainData, trial: Any = None) -> pd.DataFrame:
        """Train with early stopping. Returns the per-epoch history.

        ``trial`` (optional) is an ``optuna.Trial``: the monitored metric is
        reported every epoch and the run is pruned if Optuna says so.
        """
        c = self.config
        set_seed(c.seed)
        if len(train.y_source) == 0 or len(train.X_target) == 0:
            raise ValueError("training data needs both approved (source) and rejected (target) rows")
        if train.n_features != self.input_dim or val.n_features != self.input_dim:
            raise ValueError("feature dimension does not match input_dim")
        if len(val.y_source) == 0:
            raise ValueError("validation data has no approved rows: RMSE/MAE cannot be computed")
        if c.monitor.endswith("_iw") and val.w_source is None:
            raise ValueError(f"monitor={c.monitor!r} needs importance weights on the validation data "
                             "(val.with_weights(...))")
        use_w = c.train_with_importance_weights
        if use_w and train.w_source is None:
            raise ValueError("train_with_importance_weights=True but train.w_source is None")

        log_file = self.output_dir / "train.log" if self.output_dir else None
        logger = get_logger(self._logger_name, log_file)
        if self.output_dir:
            (self.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            c.save_json(self.output_dir / "config.json")

        # ---- target scaling: y / mean(y_train). Positive scale keeps y >= 0 (Tweedie-safe).
        if self.target_scale is None:
            m = float(np.mean(train.y_source))
            self.target_scale = m if m > 0 else 1.0
        y_scaled = train.y_source / self.target_scale
        init_mean = float(np.average(y_scaled, weights=train.w_source if use_w else None))
        self.model.set_output_bias(self.loss_fn.initial_bias(init_mean))

        on_dev = c.data_on_device
        src_tensors = [self._to_tensor(train.X_source, on_dev), self._to_tensor(y_scaled, on_dev)]
        if use_w:
            src_tensors.append(self._to_tensor(train.w_source, on_dev))
        src_batcher = TensorBatcher(*src_tensors, batch_size=c.batch_size, shuffle=True, drop_last=True,
                                    device=self.device, seed=c.seed)
        tgt_batcher = TensorBatcher(self._to_tensor(train.X_target, on_dev),
                                    batch_size=src_batcher.batch_size, shuffle=True, drop_last=True,
                                    device=self.device, seed=c.seed + 1)
        tgt_iter = infinite(tgt_batcher)

        # fixed subsample of the training rows used for the per-epoch *train* RMSE/MAE
        rng = np.random.default_rng(c.seed)
        n_tr = len(train.y_source)
        tr_idx = (np.sort(rng.choice(n_tr, c.train_eval_max_rows, replace=False))
                  if c.train_eval_max_rows and n_tr > c.train_eval_max_rows else np.arange(n_tr))

        optimizer = self._build_optimizer()
        steps_per_epoch = len(src_batcher)
        total_steps = c.max_epochs * steps_per_epoch
        global_step = 0
        rows: List[Dict[str, float]] = []
        self.best_score, self.best_epoch, best_state = float("inf"), None, None
        bad_epochs, patience_ref = 0, float("inf")
        self.stopped_early = self.diverged = False

        logger.info(f"device={describe_device(self.device)} | loss={c.loss}"
                    + (f"(p={c.tweedie_power:.2f})" if c.loss == "tweedie" else "")
                    + f" | lambda_max={c.lambda_max}" + (" | importance-weighted task loss" if use_w else "")
                    + f" | n_source={n_tr} n_target={len(train.X_target)} "
                    f"| steps/epoch={steps_per_epoch} | target_scale={self.target_scale:.4f}")

        for epoch in range(1, c.max_epochs + 1):
            t0 = time.time()
            self.model.train()
            sums = {"task": 0.0, "domain": 0.0, "dom_bal_acc": 0.0, "n_s": 0, "n_steps": 0}
            lam = lr = float("nan")
            for batch in src_batcher:
                xs, ys = batch[0], batch[1]
                ws = batch[2] if use_w else None
                (xt,) = next(tgt_iter)
                p = global_step / total_steps
                lam = dann_lambda(p, c.lambda_max, c.lambda_gamma, c.lambda_schedule)
                lr = dann_lr(p, c.lr, c.lr_alpha, c.lr_beta, c.lr_schedule)
                for g in optimizer.param_groups:
                    g["lr"] = lr * g["lr_mult"]

                n_s = xs.shape[0]
                raw, d_logits = self.model(xs, xt, lam)
                task_loss = self.loss_fn(raw, ys, ws)
                domain_loss = balanced_domain_bce(d_logits, n_s)
                loss = task_loss + domain_loss   # GRL turns the domain term adversarial for G_f

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if c.grad_clip_norm:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip_norm)
                optimizer.step()
                global_step += 1

                with torch.no_grad():   # accumulated on the device: one host sync per epoch
                    d = d_logits.detach()
                    sums["task"] += task_loss.detach() * n_s
                    sums["domain"] += domain_loss.detach()
                    sums["dom_bal_acc"] += 0.5 * ((d[:n_s] <= 0).float().mean() + (d[n_s:] > 0).float().mean())
                    sums["n_s"] += n_s
                    sums["n_steps"] += 1

            row: Dict[str, float] = {
                "epoch": epoch,
                "lambda": lam,
                "lr": lr,
                "train_task_loss": float(sums["task"]) / sums["n_s"],
                "train_domain_loss": float(sums["domain"]) / sums["n_steps"],
                "train_domain_acc": float(sums["dom_bal_acc"]) / sums["n_steps"],   # class-balanced
            }
            weights_ok = all(bool(torch.isfinite(p).all()) for p in self.model.parameters())
            if not (weights_ok and math.isfinite(row["train_task_loss"]) and math.isfinite(row["train_domain_loss"])):
                self.diverged = True
                logger.warning(f"epoch {epoch}: non-finite training loss or weights -> stopping (diverged). "
                               "Try a lower lr / lambda_max or a tweedie power closer to 2.")
                rows.append(row)
                break

            # ---- evaluation (eval mode, original balance scale)
            tr = self._regression_eval(train.X_source[tr_idx], train.y_source[tr_idx])
            va = self._regression_eval(val.X_source, val.y_source, val.w_source)
            row.update({"train_rmse": tr["rmse"], "train_mae": tr["mae"],
                        "val_rmse": va["rmse"], "val_mae": va["mae"], "val_task_loss": va["task_loss"],
                        "val_pred_mean_approved": va["pred_mean"]})
            if val.w_source is not None:
                row.update({"val_rmse_iw": va["rmse_iw"], "val_mae_iw": va["mae_iw"]})
            row.update(self._domain_eval(val))
            row["epoch_time_s"] = time.time() - t0

            # ---- model selection / early stopping on the monitored validation metric
            # best model = lowest score ever seen (strict <); min_delta only decides whether the
            # improvement is large enough to reset the patience counter.
            score = row[c.monitor]
            eligible = epoch >= c.min_epochs
            finite = math.isfinite(score)
            improved = eligible and finite and score < self.best_score
            significant = improved and score < patience_ref - c.early_stopping_min_delta
            if improved:
                self.best_score, self.best_epoch = score, epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
            if significant:
                patience_ref, bad_epochs = score, 0
            elif eligible:
                bad_epochs += 1
            row["is_best"] = bool(improved)
            rows.append(row)
            self.history = pd.DataFrame(rows)

            if self.output_dir:
                self.history.to_csv(self.output_dir / "metrics.csv", index=False)
                if c.save_every_epoch:
                    self._save(self.output_dir / "checkpoints" / f"epoch_{epoch:03d}.pt", epoch, row, optimizer)
                if improved:
                    self._save(self.output_dir / "best_model.pt", epoch, row, None)

            if c.verbose:
                logger.info(
                    f"ep {epoch:3d} | lam {lam:.3f} lr {lr:.1e} | train rmse {row['train_rmse']:.2f} "
                    f"mae {row['train_mae']:.2f} | val rmse {row['val_rmse']:.2f} mae {row['val_mae']:.2f} "
                    f"| dom acc(train) {row['train_domain_acc']:.3f} auc(val) {row['val_domain_auc']:.3f} "
                    f"| {row['epoch_time_s']:.1f}s" + ("  *best*" if improved else ""))

            if trial is not None:
                import optuna
                trial.report(score, epoch)
                if trial.should_prune():
                    logger.info(f"trial pruned at epoch {epoch}")
                    detach_file_handlers(logger)
                    raise optuna.TrialPruned()

            if eligible and bad_epochs >= c.early_stopping_patience:
                self.stopped_early = True
                logger.info(f"early stopping at epoch {epoch}: no {c.monitor} improvement for "
                            f"{bad_epochs} epochs (best epoch {self.best_epoch}, {c.monitor}={self.best_score:.4f})")
                break

        self.history = pd.DataFrame(rows)
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"restored best model from epoch {self.best_epoch} ({c.monitor}={self.best_score:.4f})")
        elif self.diverged:
            detach_file_handlers(logger)
            raise TrainingDivergedError("training diverged before any eligible epoch; no usable model "
                                        "(lower lr / lambda_max, or reduce min_epochs)")
        else:
            logger.warning("no eligible epoch had a finite monitored metric; keeping the last weights")
        detach_file_handlers(logger)
        return self.history

    # ------------------------------------------------------------- evaluation
    @torch.no_grad()
    def _raw_and_domain(self, X: np.ndarray):
        """Regressor raw output and domain logits for X, batched, eval mode."""
        self.model.eval()
        raws, doms = [], []
        bs = self.config.eval_batch_size
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=self.device)
            z = self.model.features(xb)
            raws.append(self.model.regressor(z).squeeze(-1).float())
            doms.append(self.model.domain_classifier(z).squeeze(-1).float())
        if not raws:
            empty = torch.empty(0, device=self.device)
            return empty, empty
        return torch.cat(raws), torch.cat(doms)

    def _to_balance(self, raw: torch.Tensor) -> np.ndarray:
        pred = self.loss_fn.to_mean(raw) * self.target_scale
        if self.config.clip_predictions_at_zero:
            pred = pred.clamp_min(0.0)
        return pred.cpu().numpy().astype(np.float64)

    def _regression_eval(self, X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> Dict[str, float]:
        raw, _ = self._raw_and_domain(X)
        pred = self._to_balance(raw)
        y_scaled = torch.as_tensor(y / self.target_scale, dtype=torch.float32, device=self.device)
        task_loss = float(self.loss_fn(raw, y_scaled)) if len(y) else float("nan")
        out = {"rmse": rmse(y, pred), "mae": mae(y, pred), "task_loss": task_loss,
               "pred_mean": float(pred.mean()) if len(pred) else float("nan")}
        if w is not None:  # importance-weighted (estimate of the error on the rejected population)
            out["rmse_iw"] = rmse(y, pred, w)
            out["mae_iw"] = mae(y, pred, w)
        return out

    def _domain_eval(self, data: DomainData) -> Dict[str, float]:
        """Domain-classifier diagnostics on a held-out split (approved vs rejected)."""
        out = {"val_domain_loss": float("nan"), "val_domain_auc": float("nan"),
               "val_pred_mean_rejected": float("nan")}
        if len(data.X_target) == 0:
            return out
        raw_s, d_s = self._raw_and_domain(data.X_source)
        raw_t, d_t = self._raw_and_domain(data.X_target)
        # class-balanced BCE so the number does not depend on the approved/rejected ratio
        out["val_domain_loss"] = float(balanced_domain_bce(torch.cat([d_s, d_t]), len(d_s)))
        labels = np.r_[np.zeros(len(d_s)), np.ones(len(d_t))]
        out["val_domain_auc"] = safe_auc(labels, torch.cat([d_s, d_t]).cpu().numpy())
        out["val_pred_mean_rejected"] = float(self._to_balance(raw_t).mean())
        return out

    # ------------------------------------------------------------- inference
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted average balance (original units) for preprocessed features X."""
        raw, _ = self._raw_and_domain(np.asarray(X, dtype=np.float32))
        return self._to_balance(raw)

    def predict_domain_proba(self, X: np.ndarray) -> np.ndarray:
        """P(rejected | x) from the domain classifier."""
        _, d = self._raw_and_domain(np.asarray(X, dtype=np.float32))
        return torch.sigmoid(d).cpu().numpy()

    @torch.no_grad()
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """Learned (domain-invariant) representation G_f(x)."""
        self.model.eval()
        out = []
        bs = self.config.eval_batch_size
        for i in range(0, len(X), bs):
            xb = torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=self.device)
            out.append(self.model.features(xb).float().cpu())
        return torch.cat(out).numpy() if out else np.empty((0, self.model.feature_dim), np.float32)

    # ----------------------------------------------------------- checkpoints
    def _save(self, path: Path, epoch: int, metrics: Dict[str, Any],
              optimizer: Optional[torch.optim.Optimizer]) -> None:
        ckpt = {
            "epoch": int(epoch),
            "model_state": self.model.state_dict(),
            "config": self.config.to_dict(),
            "input_dim": self.input_dim,
            "target_scale": float(self.target_scale),
            "metrics": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in metrics.items()},
        }
        if optimizer is not None:
            ckpt["optimizer_state"] = optimizer.state_dict()
        torch.save(ckpt, path)

    @classmethod
    def from_checkpoint(cls, path: PathLike, device: str = "auto") -> "DANNTrainer":
        """Rebuild a trainer (model weights, config, target scale) from a saved checkpoint."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = DANNConfig.from_dict({**ckpt["config"], "device": device})
        trainer = cls(cfg, ckpt["input_dim"], output_dir=None, target_scale=ckpt["target_scale"])
        trainer.model.load_state_dict(ckpt["model_state"])
        trainer.model.to(trainer.device)
        trainer.best_epoch = ckpt["epoch"]
        trainer.best_score = ckpt["metrics"].get(cfg.monitor, float("nan"))
        return trainer
