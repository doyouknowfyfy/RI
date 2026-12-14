"""Data preparation for approved (source) / rejected (target) populations.

Key treatments
--------------
* The rejected population has **no observed target**: its rows are only used
  for (a) fitting the unsupervised feature preprocessing and (b) the domain
  classifier. Any value in the target column of a rejected row is ignored.
* The feature preprocessor is fit on the **union** of approved + rejected
  *training* rows (it never sees labels, so this is legitimate and it is what
  makes both domains share the same scaling).
* Numeric features: winsorise (quantile clip) -> optional log1p for skewed
  non-negative columns -> median imputation + missing-indicator -> standardise.
* Categorical features: missing -> "__MISSING__", rare levels -> "__OTHER__",
  unseen levels at transform time -> "__OTHER__", then one-hot.
* Target: negative balances are clipped to 0 (required by the Tweedie loss);
  the trainer additionally divides the target by its training mean for
  numerically stable optimisation (predictions are converted back).
"""
from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

MISSING = "__MISSING__"
OTHER = "__OTHER__"


class TabularPreprocessor:
    """Leakage-safe, serialisable tabular preprocessing producing a float32 matrix."""

    def __init__(
        self,
        numeric_cols: Sequence[str],
        categorical_cols: Sequence[str] = (),
        log1p_cols: Sequence[str] = (),
        clip_quantiles: Optional[Tuple[float, float]] = (0.005, 0.995),
        add_missing_indicators: bool = True,
        min_category_frequency: float = 0.005,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.log1p_cols = list(log1p_cols)
        unknown = set(self.log1p_cols) - set(self.numeric_cols)
        if unknown:
            raise ValueError(f"log1p_cols must be numeric columns: {sorted(unknown)}")
        self.clip_quantiles = clip_quantiles
        self.add_missing_indicators = add_missing_indicators
        self.min_category_frequency = min_category_frequency
        self.fitted_ = False

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self._check_columns(df)
        self.clip_lo_, self.clip_hi_ = {}, {}
        self.median_, self.mean_, self.std_ = {}, {}, {}
        self.missing_indicator_cols_: List[str] = []
        for c in self.numeric_cols:
            x = pd.to_numeric(df[c], errors="coerce").astype(float)
            if x.notna().sum() == 0:
                raise ValueError(f"numeric column {c!r} is entirely missing")
            if self.clip_quantiles is not None:
                lo, hi = x.quantile(list(self.clip_quantiles)).to_numpy()
            else:
                lo, hi = -np.inf, np.inf
            self.clip_lo_[c], self.clip_hi_[c] = float(lo), float(hi)
            x = self._numeric_transform(c, x, impute=False)
            self.median_[c] = float(x.median())
            x = x.fillna(self.median_[c])
            self.mean_[c] = float(x.mean())
            std = float(x.std(ddof=0))
            self.std_[c] = std if std > 1e-12 else 1.0
            if self.add_missing_indicators and pd.to_numeric(df[c], errors="coerce").isna().any():
                self.missing_indicator_cols_.append(c)

        self.categories_: Dict[str, List[str]] = {}
        n = len(df)
        for c in self.categorical_cols:
            s = self._cat_series(df[c])
            freq = s.value_counts() / n
            keep = sorted(freq[freq >= self.min_category_frequency].index.tolist())
            # always keep an OTHER bucket for rare / unseen levels
            self.categories_[c] = [k for k in keep if k != OTHER] + [OTHER]

        self.feature_names_ = (
            list(self.numeric_cols)
            + [f"{c}__missing" for c in self.missing_indicator_cols_]
            + [f"{c}={lvl}" for c in self.categorical_cols for lvl in self.categories_[c]]
        )
        self.fitted_ = True
        return self

    # ------------------------------------------------------------ transform
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("call fit() first")
        self._check_columns(df)
        blocks = []
        if self.numeric_cols:
            num = np.empty((len(df), len(self.numeric_cols)), dtype=np.float32)
            for j, c in enumerate(self.numeric_cols):
                x = pd.to_numeric(df[c], errors="coerce").astype(float)
                x = self._numeric_transform(c, x, impute=True)
                num[:, j] = ((x - self.mean_[c]) / self.std_[c]).to_numpy(np.float32)
            blocks.append(num)
        if self.missing_indicator_cols_:
            # same coercion as the numeric block, so placeholders like "n/a" count as missing
            blocks.append(np.column_stack([pd.to_numeric(df[c], errors="coerce").isna().to_numpy(np.float32)
                                           for c in self.missing_indicator_cols_]))
        for c in self.categorical_cols:
            levels = self.categories_[c]
            s = self._cat_series(df[c])
            s = s.where(s.isin(levels), OTHER)
            codes = pd.Categorical(s, categories=levels).codes
            onehot = np.zeros((len(df), len(levels)), dtype=np.float32)
            onehot[np.arange(len(df)), codes] = 1.0
            blocks.append(onehot)
        out = np.concatenate(blocks, axis=1) if blocks else np.empty((len(df), 0), np.float32)
        if not np.isfinite(out).all():
            raise ValueError("non-finite values after preprocessing")
        return out

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def n_features(self) -> int:
        return len(self.feature_names_)

    # -------------------------------------------------------------- helpers
    def _numeric_transform(self, c: str, x: pd.Series, impute: bool) -> pd.Series:
        x = x.clip(self.clip_lo_[c], self.clip_hi_[c])
        if c in self.log1p_cols:
            # signed log1p keeps the transform defined for (rare) negative values
            x = np.sign(x) * np.log1p(np.abs(x))
        if impute:
            x = x.fillna(self.median_[c])
        return x

    @staticmethod
    def _cat_series(s: pd.Series) -> pd.Series:
        """String labels that do not depend on dtype: 2, 2.0 and "2" all become "2"."""
        def norm(v):
            if pd.isna(v):
                return MISSING
            if isinstance(v, (bool, np.bool_)):
                return str(bool(v))
            if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
                return str(int(v))
            return str(v)
        return s.astype("object").map(norm).astype(str)

    def _check_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.numeric_cols + self.categorical_cols if c not in df.columns]
        if missing:
            raise KeyError(f"columns missing from dataframe: {missing}")

    def save(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Union[str, Path]) -> "TabularPreprocessor":
        with open(path, "rb") as f:
            return pickle.load(f)


@dataclass
class DomainData:
    """Model-ready arrays for one split (train or validation)."""

    X_source: np.ndarray                 # approved features      [n_s, d]
    y_source: np.ndarray                 # approved target (>= 0) [n_s]
    X_target: np.ndarray                 # rejected features      [n_t, d]
    source_index: pd.Index = field(default_factory=lambda: pd.RangeIndex(0))
    target_index: pd.Index = field(default_factory=lambda: pd.RangeIndex(0))
    # Optional importance weights w(x) ~ p_rejected(x) / p_approved(x) for the approved rows
    # (see diagnostics.DensityRatioModel). Used for importance-weighted validation metrics
    # (val_rmse_iw) and, if config.train_with_importance_weights, for a weighted task loss.
    w_source: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.X_source = np.ascontiguousarray(self.X_source, dtype=np.float32)
        self.X_target = np.ascontiguousarray(self.X_target, dtype=np.float32)
        self.y_source = np.ascontiguousarray(self.y_source, dtype=np.float32).reshape(-1)
        if self.X_source.shape[0] != self.y_source.shape[0]:
            raise ValueError("X_source and y_source have different lengths")
        if self.w_source is not None:
            self.w_source = np.ascontiguousarray(self.w_source, dtype=np.float32).reshape(-1)
            if self.w_source.shape[0] != self.y_source.shape[0]:
                raise ValueError("w_source and y_source have different lengths")
            if not np.isfinite(self.w_source).all() or (self.w_source < 0).any():
                raise ValueError("w_source must be finite and non-negative")
        if self.X_target.shape[0] and self.X_target.shape[1] != self.X_source.shape[1]:
            raise ValueError("source and target feature dimensions differ")
        if not np.isfinite(self.y_source).all():
            raise ValueError("y_source contains NaN/inf")
        if (self.y_source < 0).any():
            raise ValueError("y_source must be non-negative (clip negative balances first)")

    @property
    def n_features(self) -> int:
        return self.X_source.shape[1]

    def with_weights(self, w_source: Optional[np.ndarray]) -> "DomainData":
        """Copy of this split with importance weights attached to the approved rows."""
        return DomainData(self.X_source, self.y_source, self.X_target,
                          self.source_index, self.target_index, w_source)

    def __repr__(self) -> str:
        w = "" if self.w_source is None else ", weighted"
        return (f"DomainData(n_source={len(self.y_source)}, n_target={len(self.X_target)}, "
                f"n_features={self.n_features}, mean_y_source={self.y_source.mean():.2f}{w})")


def make_domain_data(
    df: pd.DataFrame,
    preprocessor: TabularPreprocessor,
    target_col: str,
    domain_col: str,
    source_value,
    target_value,
    clip_target_min: float = 0.0,
    verbose: bool = True,
) -> DomainData:
    """Split ``df`` into approved (source, labelled) / rejected (target, unlabelled) arrays."""
    dom = df[domain_col]
    unknown = set(dom.dropna().unique()) - {source_value, target_value}
    if unknown or dom.isna().any():
        raise ValueError(f"{domain_col!r} has values other than {source_value!r}/{target_value!r}: "
                         f"{sorted(map(str, unknown))} (or NaN)")
    src = df[dom == source_value]
    tgt = df[dom == target_value]

    y = pd.to_numeric(src[target_col], errors="coerce")
    n_missing = int(y.isna().sum())
    if n_missing:
        warnings.warn(f"dropping {n_missing} approved rows with a missing target", stacklevel=2)
        src, y = src[y.notna()], y[y.notna()]
    n_neg = int((y < clip_target_min).sum())
    if n_neg:
        if verbose:
            print(f"[make_domain_data] clipping {n_neg} target values below {clip_target_min} "
                  f"({n_neg / len(y):.2%} of approved rows)")
        y = y.clip(lower=clip_target_min)

    if tgt[target_col].notna().any() and verbose:
        print(f"[make_domain_data] NOTE: {int(tgt[target_col].notna().sum())} rejected rows have a value in "
              f"{target_col!r}; it is ignored (the rejected target is treated as unobserved).")

    return DomainData(
        X_source=preprocessor.transform(src),
        y_source=y.to_numpy(np.float32),
        X_target=preprocessor.transform(tgt),
        source_index=src.index,
        target_index=tgt.index,
    )


class TensorBatcher:
    """Mini-batch iterator over in-memory tensors.

    For tabular data this is much faster than ``torch.utils.data.DataLoader``
    (no per-row ``__getitem__``). If the tensors already live on the GPU
    (``data_on_device=True``, recommended) each batch is a GPU gather with no
    host-device copy; otherwise each gathered CPU batch is copied to ``device``.
    """

    def __init__(self, *tensors: torch.Tensor, batch_size: int, shuffle: bool,
                 drop_last: bool = False, device: Optional[torch.device] = None,
                 seed: int = 0) -> None:
        n = tensors[0].shape[0]
        if any(t.shape[0] != n for t in tensors):
            raise ValueError("all tensors need the same first dimension")
        if n == 0:
            raise ValueError("cannot batch an empty tensor")
        self.device = device if device is not None else tensors[0].device
        self.tensors = tensors
        self.n = n
        self.batch_size = min(batch_size, n)
        self.shuffle = shuffle
        self.drop_last = drop_last and n >= self.batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.n // self.batch_size if self.drop_last else -(-self.n // self.batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        if self.shuffle:
            idx = torch.randperm(self.n, generator=self.generator).to(self.tensors[0].device)
        else:
            idx = None
        for b in range(len(self)):
            sl = slice(b * self.batch_size, min((b + 1) * self.batch_size, self.n))
            if idx is None:
                batch = tuple(t[sl] for t in self.tensors)
            else:
                batch = tuple(t[idx[sl]] for t in self.tensors)
            if batch[0].device != self.device:
                batch = tuple(t.to(self.device) for t in batch)
            yield batch


def infinite(batcher: TensorBatcher) -> Iterator[Tuple[torch.Tensor, ...]]:
    """Cycle forever over a batcher (re-shuffling at every pass)."""
    while True:
        yield from batcher
