"""DANN architecture for tabular regression (Ganin et al., 2016).

                    +--> G_y (regressor)  --> predicted balance   [source rows only]
x --> G_f (features)|
                    +--> GRL(lambda) --> G_d (domain classifier) --> P(rejected)
                                                                   [source + target rows]

The gradient reversal layer (GRL) is the identity in the forward pass and
multiplies the gradient by ``-lambda`` in the backward pass. Minimising
``L_y + L_d`` with the GRL in place therefore trains G_d to *separate*
approved/rejected while G_f is pushed to make them *indistinguishable*.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from torch import nn

_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "elu": nn.ELU, "silu": nn.SiLU}


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradientReversalFn.apply(x, float(lambd))


class GradientReversal(nn.Module):
    def forward(self, x: torch.Tensor, lambd: float) -> torch.Tensor:  # noqa: D401
        return grad_reverse(x, lambd)


def _mlp(in_dim: int, hidden: Sequence[int], dropout: float, norm: str, activation: str) -> Tuple[nn.Module, int]:
    """Linear -> Norm -> Activation -> Dropout, repeated. Returns (module, out_dim)."""
    act = _ACTIVATIONS[activation]
    layers = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if norm == "batch":
            layers.append(nn.BatchNorm1d(h))
        elif norm == "layer":
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    return (nn.Sequential(*layers) if layers else nn.Identity()), d


class DANNRegressor(nn.Module):
    def __init__(
        self,
        input_dim: int,
        feature_hidden_dims: Sequence[int] = (128, 64),
        regressor_hidden_dims: Sequence[int] = (32,),
        domain_hidden_dims: Sequence[int] = (64,),
        dropout: float = 0.1,
        norm: str = "layer",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(_ACTIVATIONS)}")
        self.feature_extractor, feat_dim = _mlp(input_dim, feature_hidden_dims, dropout, norm, activation)
        reg_body, reg_dim = _mlp(feat_dim, regressor_hidden_dims, dropout, norm, activation)
        self.regressor = nn.Sequential(reg_body, nn.Linear(reg_dim, 1))
        dom_body, dom_dim = _mlp(feat_dim, domain_hidden_dims, dropout, norm, activation)
        self.domain_classifier = nn.Sequential(dom_body, nn.Linear(dom_dim, 1))
        self.grl = GradientReversal()
        self.feature_dim = feat_dim
        self._init_weights(activation)

    def _init_weights(self, activation: str) -> None:
        nonlin = "relu" if activation == "relu" else "leaky_relu"
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5) if nonlin == "leaky_relu" else 0,
                                         nonlinearity=nonlin)
                nn.init.zeros_(m.bias)
        # Small output layers so the initial prediction ~= the bias (set by the trainer).
        for head in (self.regressor[-1], self.domain_classifier[-1]):
            nn.init.normal_(head.weight, std=1e-3)
            nn.init.zeros_(head.bias)

    def set_output_bias(self, value: float) -> None:
        with torch.no_grad():
            self.regressor[-1].bias.fill_(value)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)

    def predict_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Regressor output (before the inverse link), shape [N]."""
        return self.regressor(self.feature_extractor(x)).squeeze(-1)

    def domain_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Domain classifier logit of P(target domain | x), shape [N] (no GRL)."""
        return self.domain_classifier(self.feature_extractor(x)).squeeze(-1)

    def forward(self, x_source: torch.Tensor, x_target: torch.Tensor, grl_lambda: float):
        """One DANN training forward pass.

        Source and target rows go through G_f in a single batch (so that a
        BatchNorm layer, if used, sees both domains). Returns
        ``(raw_source_prediction [n_s], domain_logits [n_s + n_t])``.
        """
        n_s = x_source.shape[0]
        z = self.feature_extractor(torch.cat([x_source, x_target], dim=0))
        raw = self.regressor(z[:n_s]).squeeze(-1)
        d_logits = self.domain_classifier(self.grl(z, grl_lambda)).squeeze(-1)
        return raw, d_logits
