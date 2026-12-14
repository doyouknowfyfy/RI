"""Diagnostics for the approved-vs-rejected domain shift.

* :func:`domain_leakage_report` -- per-feature check for columns that (almost)
  perfectly reveal the domain, e.g. post-decision fields that only exist for
  approved accounts (credit limit, months on book, ...). Such columns must be
  removed: the rejected population cannot have them.
* :func:`domain_classifier_auc` -- how separable the two populations are in a
  given feature space (raw features, or the learned DANN representation),
  measured with a *fresh* classifier and cross-validation. AUC 0.5 = the
  populations look identical, AUC 1.0 = no overlap.
* :func:`proxy_a_distance` -- Ben-David et al.'s PAD = 2 (1 - 2 err).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import safe_auc


def domain_leakage_report(df: pd.DataFrame, feature_cols: Sequence[str], domain_col: str,
                          target_value, auc_threshold: float = 0.9,
                          missing_gap_threshold: float = 0.5) -> pd.DataFrame:
    """Univariate domain separability of each raw feature.

    ``univariate_auc`` is folded to [0.5, 1] (direction-free). Missing values
    are encoded as their own (lowest) value so that "only missing for one
    domain" is detected.
    """
    is_t = (df[domain_col] == target_value).to_numpy().astype(int)
    rows = []
    for c in feature_cols:
        s = df[c]
        miss_s = float(s[is_t == 0].isna().mean())
        miss_t = float(s[is_t == 1].isna().mean())
        if pd.api.types.is_numeric_dtype(s):
            v = s.astype(float)
            fill = (v.min() - 1.0) if v.notna().any() else 0.0
            score = v.fillna(fill).to_numpy()
        else:  # categorical: in-sample rate of "rejected" per level (slightly optimistic)
            key = s.astype("object").where(s.notna(), "__MISSING__").astype(str)
            score = key.map(pd.Series(is_t, index=df.index).groupby(key).mean()).to_numpy(float)
        auc = safe_auc(is_t, score)
        auc = max(auc, 1 - auc) if np.isfinite(auc) else auc
        rows.append({"feature": c, "missing_rate_approved": miss_s, "missing_rate_rejected": miss_t,
                     "univariate_auc": auc})
    rep = pd.DataFrame(rows)
    rep["missing_gap"] = (rep.missing_rate_approved - rep.missing_rate_rejected).abs()
    rep["flag_leakage"] = (rep.univariate_auc >= auc_threshold) | (rep.missing_gap >= missing_gap_threshold)
    return rep.sort_values("univariate_auc", ascending=False).reset_index(drop=True)


def domain_classifier_auc(X_source: np.ndarray, X_target: np.ndarray, model: str = "hgb",
                          max_rows_per_domain: Optional[int] = 10_000, n_splits: int = 3,
                          seed: int = 0) -> Dict[str, object]:
    """Cross-validated AUC of a fresh classifier separating source from target rows.

    Each domain is subsampled to ``max_rows_per_domain`` (and to equal size),
    so the AUC/accuracy are not driven by the approved/rejected ratio.
    """
    rng = np.random.default_rng(seed)
    n = min(len(X_source), len(X_target))
    if max_rows_per_domain:
        n = min(n, max_rows_per_domain)
    if n < max(10, 2 * n_splits):   # too few rows per domain for a cross-validated estimate
        return {"auc": float("nan"), "accuracy": float("nan"), "pad": float("nan"),
                "scores": np.array([]), "labels": np.array([])}
    xs = X_source[rng.choice(len(X_source), n, replace=False)]
    xt = X_target[rng.choice(len(X_target), n, replace=False)]
    X = np.vstack([xs, xt])
    y = np.r_[np.zeros(n), np.ones(n)].astype(int)
    if model == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                             early_stopping="auto", random_state=seed)
    elif model == "logistic":
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    else:
        raise ValueError("model must be 'hgb' or 'logistic'")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    acc = float(np.mean((proba > 0.5) == y))
    return {"auc": safe_auc(y, proba), "accuracy": acc, "pad": proxy_a_distance(1 - acc),
            "scores": proba, "labels": y}


def proxy_a_distance(error: float) -> float:
    """Proxy A-distance 2(1 - 2*err), in [0, 2] (0 = indistinguishable)."""
    return float(2.0 * (1.0 - 2.0 * min(error, 0.5)))


class DensityRatioModel:
    """Importance weights w(x) = p_rejected(x) / p_approved(x) via a domain classifier.

    w(x) = P(rejected | x) / P(approved | x) * n_approved / n_rejected, clipped at
    the ``clip_quantile`` of the training-source weights (extreme weights mean
    poor overlap and make weighted estimates very noisy).

    Under the *covariate-shift* assumption (P(balance | x) is the same for
    approved and rejected, i.e. rejection depends only on observed x), the
    weighted error on the approved holdout estimates the error on the rejected
    population: ``sqrt(sum w e^2 / sum w)``. If rejection also depends on
    information not in x (MNAR), no method can recover the rejected error.
    """

    def __init__(self, model: str = "hgb", clip_quantile: float = 0.99, seed: int = 0) -> None:
        self.model = model
        self.clip_quantile = clip_quantile
        self.seed = seed

    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> "DensityRatioModel":
        if min(len(X_source), len(X_target)) < 20:
            raise ValueError("need at least 20 approved and 20 rejected rows to estimate importance weights")
        X = np.vstack([X_source, X_target])
        y = np.r_[np.zeros(len(X_source)), np.ones(len(X_target))].astype(int)
        if self.model == "hgb":
            self.clf_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                       early_stopping="auto", random_state=self.seed)
        elif self.model == "logistic":
            self.clf_ = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        else:
            raise ValueError("model must be 'hgb' or 'logistic'")
        self.clf_.fit(X, y)
        self.prior_ratio_ = len(X_source) / len(X_target)
        self.clip_value_ = None
        w = self._raw_weights(X_source)
        self.clip_value_ = float(np.quantile(w, self.clip_quantile)) if self.clip_quantile else None
        return self

    def _raw_weights(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf_.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return p / (1 - p) * self.prior_ratio_

    def weights(self, X_source: np.ndarray) -> np.ndarray:
        """Weights for rows the classifier was NOT fit on (e.g. the validation split)."""
        w = self._raw_weights(X_source)
        if self.clip_value_ is not None:
            w = np.minimum(w, self.clip_value_)
        return (w / w.mean()).astype(np.float32)

    def cross_fit_weights(self, X_source: np.ndarray, X_target: np.ndarray, n_splits: int = 5) -> np.ndarray:
        """Out-of-fold weights for the rows used to fit (e.g. the training split).

        In-sample weights from a flexible classifier are over-confident (too
        extreme); here each approved row is weighted by a model that did not see it.
        """
        rng = np.random.default_rng(self.seed)
        fold_s = rng.integers(0, n_splits, len(X_source))
        fold_t = rng.integers(0, n_splits, len(X_target))
        w = np.empty(len(X_source))
        for k in range(n_splits):
            m = DensityRatioModel(self.model, clip_quantile=None, seed=self.seed)
            m.fit(X_source[fold_s != k], X_target[fold_t != k])
            w[fold_s == k] = m._raw_weights(X_source[fold_s == k])
        if self.clip_quantile:
            w = np.minimum(w, np.quantile(w, self.clip_quantile))
        return (w / w.mean()).astype(np.float32)


def effective_sample_size(w: np.ndarray) -> float:
    """Kish ESS = (sum w)^2 / sum w^2 -- how many 'unweighted' rows the weights are worth."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2))
