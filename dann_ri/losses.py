"""Regression losses for the label predictor G_y.

* ``mse``     : identity link, the network output *is* the (scaled) prediction.
* ``tweedie`` : log link, the network output is ``log(mu)``; the loss is the
  Tweedie unit deviance with power ``p`` in (1, 2) (compound Poisson-Gamma),
  which puts a point mass at 0 and has a long right tail -- a good match for
  balances (many zeros, right-skewed positives).

For both losses the model estimates the conditional *mean* E[y | x], so their
predictions are directly comparable with RMSE / MAE.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

# exp() of the log-link output is clamped to this range to avoid overflow.
LOG_MU_CLAMP = 20.0


def tweedie_deviance_from_log_mu(log_mu: torch.Tensor, y: torch.Tensor, power: float) -> torch.Tensor:
    """Element-wise Tweedie unit deviance d(y, mu) with mu = exp(log_mu), 1 < power < 2.

    d(y, mu) = 2 * ( y^(2-p) / ((1-p)(2-p)) - y mu^(1-p) / (1-p) + mu^(2-p) / (2-p) )

    d >= 0, d == 0 iff mu == y. Its gradient w.r.t. log_mu equals the gradient of
    the Tweedie negative log-likelihood (the y-only term is a constant).
    Requires y >= 0.
    """
    if not 1.0 < power < 2.0:
        raise ValueError(f"tweedie power must be in (1, 2), got {power}")
    p = float(power)
    log_mu = log_mu.float().clamp(-LOG_MU_CLAMP, LOG_MU_CLAMP)
    y = y.float()
    term_y = torch.pow(y.clamp_min(0.0), 2.0 - p) / ((1.0 - p) * (2.0 - p))   # constant in mu
    term_1 = y * torch.exp((1.0 - p) * log_mu) / (1.0 - p)
    term_2 = torch.exp((2.0 - p) * log_mu) / (2.0 - p)
    return 2.0 * (term_y - term_1 + term_2)


class RegressionLoss(nn.Module):
    """Wraps MSE / Tweedie and the matching inverse link."""

    def __init__(self, kind: str = "mse", tweedie_power: float = 1.5) -> None:
        super().__init__()
        kind = kind.lower()
        if kind not in ("mse", "tweedie"):
            raise ValueError(f"unknown loss {kind!r}")
        if kind == "tweedie" and not 1.0 < tweedie_power < 2.0:
            raise ValueError(f"tweedie power must be in (1, 2), got {tweedie_power}")
        self.kind = kind
        self.power = float(tweedie_power)

    def forward(self, raw: torch.Tensor, y: torch.Tensor, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(Weighted) mean loss; ``raw`` is the network output (shape [N]) on the scaled target."""
        if self.kind == "mse":
            per_row = (raw.float() - y.float()) ** 2
        else:
            per_row = tweedie_deviance_from_log_mu(raw, y, self.power)
        if weight is None:
            return per_row.mean()
        weight = weight.float()
        return (per_row * weight).sum() / weight.sum().clamp_min(1e-12)

    def to_mean(self, raw: torch.Tensor) -> torch.Tensor:
        """Inverse link: network output -> predicted conditional mean (scaled units)."""
        if self.kind == "mse":
            return raw.float()
        return torch.exp(raw.float().clamp(-LOG_MU_CLAMP, LOG_MU_CLAMP))

    def initial_bias(self, mean_target: float) -> float:
        """Output-layer bias that makes the initial prediction equal the target mean."""
        if self.kind == "mse":
            return float(mean_target)
        return float(torch.log(torch.tensor(max(mean_target, 1e-8))).item())
