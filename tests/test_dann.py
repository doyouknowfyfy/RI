"""Unit / smoke tests: run with ``pytest -q`` from the repository root."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from dann_ri import (DANNConfig, DANNTrainer, DensityRatioModel, DomainData, TabularPreprocessor, dann_lambda, dann_lr,
                     domain_leakage_report, grad_reverse, make_domain_data, mean_tweedie_deviance,
                     tweedie_deviance_from_log_mu)
from dann_ri.losses import RegressionLoss
from dann_ri.synthetic import CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_synthetic_applications

warnings.filterwarnings("ignore", category=RuntimeWarning, message="No GPU found")


# ----------------------------------------------------------------- losses
@pytest.mark.parametrize("p", [1.1, 1.5, 1.9])
def test_tweedie_deviance_matches_sklearn_and_is_minimised_at_y(p):
    from sklearn.metrics import mean_tweedie_deviance as sk_dev
    rng = np.random.default_rng(0)
    y = np.where(rng.random(200) < 0.3, 0.0, rng.gamma(2.0, 1.5, 200))
    mu = rng.gamma(2.0, 1.5, 200) + 0.1
    ours = tweedie_deviance_from_log_mu(torch.tensor(np.log(mu)), torch.tensor(y), p).mean().item()
    assert ours == pytest.approx(sk_dev(y, mu, power=p), rel=1e-4)
    assert mean_tweedie_deviance(y, mu, p) == pytest.approx(sk_dev(y, mu, power=p), rel=1e-6)
    # deviance is 0 at mu == y (for y > 0) and its gradient vanishes there
    yp = torch.tensor([0.5, 2.0, 7.0])
    log_mu = torch.log(yp).clone().requires_grad_(True)
    d = tweedie_deviance_from_log_mu(log_mu, yp, p)
    d.sum().backward()
    assert torch.allclose(d, torch.zeros(3), atol=1e-5)
    assert torch.allclose(log_mu.grad, torch.zeros(3), atol=1e-4)


def test_tweedie_power_validation():
    with pytest.raises(ValueError):
        RegressionLoss("tweedie", 2.0)
    with pytest.raises(ValueError):
        DANNConfig(loss="tweedie", tweedie_power=1.0)


def test_weighted_loss():
    loss = RegressionLoss("mse")
    raw, y = torch.tensor([0.0, 0.0]), torch.tensor([1.0, 3.0])
    assert loss(raw, y).item() == pytest.approx(5.0)
    assert loss(raw, y, torch.tensor([1.0, 0.0])).item() == pytest.approx(1.0)


# ------------------------------------------------------------- GRL / schedules
def test_gradient_reversal():
    x = torch.randn(4, requires_grad=True)
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out = grad_reverse(x, 0.3)
    assert torch.equal(out, x)                       # identity forward
    (out * w).sum().backward()
    assert torch.allclose(x.grad, -0.3 * w)          # -lambda * grad backward


def test_schedules():
    assert dann_lambda(0.0, 1.0, 10.0) == pytest.approx(0.0)
    assert dann_lambda(1.0, 0.5, 10.0) == pytest.approx(0.5 * (2 / (1 + math.exp(-10)) - 1))
    assert dann_lambda(0.3, 0.7, 10.0, "constant") == 0.7
    assert dann_lr(0.0, 1e-3, 10, 0.75) == pytest.approx(1e-3)
    assert dann_lr(1.0, 1e-3, 10, 0.75) == pytest.approx(1e-3 / 11 ** 0.75)


# ----------------------------------------------------------------- data
@pytest.fixture(scope="module")
def frames():
    df = make_synthetic_applications(3000, seed=1)
    is_val = np.random.default_rng(0).random(len(df)) < 0.3
    return df[~is_val], df[is_val]


@pytest.fixture(scope="module")
def domain_data(frames):
    tr, va = frames
    pre = TabularPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES, log1p_cols=["annual_income"]).fit(tr)
    kw = dict(target_col="avg_balance", domain_col="decision", source_value="approved",
              target_value="rejected", verbose=False)
    return make_domain_data(tr, pre, **kw), make_domain_data(va, pre, **kw), pre


def test_preprocessor_handles_missing_and_unseen_levels(frames):
    tr, _ = frames
    pre = TabularPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(tr)
    new = tr.head(5).copy()
    new.loc[new.index[0], "region"] = "MARS"            # unseen level -> __OTHER__
    new.loc[new.index[1], "employment_years"] = np.nan  # missing at fit time -> median + indicator
    new.loc[new.index[2], "credit_score"] = np.nan      # never missing at fit time -> median, no indicator
    X = pre.transform(new)
    assert X.shape == (5, pre.n_features) and np.isfinite(X).all()
    assert X[0, pre.feature_names_.index("region=__OTHER__")] == 1.0
    assert X[1, pre.feature_names_.index("employment_years__missing")] == 1.0
    assert "credit_score__missing" not in pre.feature_names_


def test_make_domain_data_ignores_rejected_target_and_clips_negatives(frames):
    tr, _ = frames
    pre = TabularPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(tr)
    tr = tr.copy()
    tr.loc[tr.decision == "approved", "avg_balance"] = tr.loc[tr.decision == "approved", "avg_balance"].clip(lower=1)
    tr.loc[tr.index[tr.decision.eq("approved")][0], "avg_balance"] = -50.0
    tr.loc[tr.decision == "rejected", "avg_balance"] = 1e9  # must be ignored
    d = make_domain_data(tr, pre, "avg_balance", "decision", "approved", "rejected", verbose=False)
    assert d.y_source.min() == 0.0
    assert d.y_source.max() < 1e9
    assert len(d.X_target) == (tr.decision == "rejected").sum()


def test_leakage_report_flags_post_decision_feature(frames):
    tr, _ = frames
    rep = domain_leakage_report(tr, NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["credit_limit"], "decision", "rejected")
    assert rep.set_index("feature").loc["credit_limit", "flag_leakage"]


def test_density_ratio_weights(domain_data):
    dtr, dva, _ = domain_data
    w = DensityRatioModel(model="logistic").fit(dtr.X_source, dtr.X_target).weights(dva.X_source)
    assert w.shape == (len(dva.y_source),) and np.isfinite(w).all() and w.mean() == pytest.approx(1.0, rel=1e-5)


# ----------------------------------------------------------------- training
@pytest.mark.parametrize("loss", ["mse", "tweedie"])
def test_fit_logs_checkpoints_and_reload(domain_data, tmp_path, loss):
    dtr, dva, _ = domain_data
    cfg = DANNConfig(loss=loss, max_epochs=3, batch_size=64, device="cpu", verbose=False,
                     feature_hidden_dims=(32, 16), domain_hidden_dims=(16,), regressor_hidden_dims=(8,))
    tr = DANNTrainer(cfg, dtr.n_features, tmp_path)
    hist = tr.fit(dtr, dva)
    for col in ["train_rmse", "train_mae", "val_rmse", "val_mae", "val_domain_auc", "lambda", "lr", "is_best"]:
        assert col in hist.columns
    assert len(hist) == 3 and hist[["train_rmse", "val_rmse"]].notna().all().all()
    assert sorted(p.name for p in (tmp_path / "checkpoints").iterdir()) == [f"epoch_00{i}.pt" for i in (1, 2, 3)]
    assert (tmp_path / "best_model.pt").exists() and (tmp_path / "metrics.csv").exists()
    assert tr.best_epoch == int(hist.loc[hist.val_rmse.idxmin(), "epoch"])
    pred = tr.predict(dva.X_target)
    assert (pred >= 0).all() and np.isfinite(pred).all()
    # the restored in-memory model == best checkpoint on disk
    re = DANNTrainer.from_checkpoint(tmp_path / "best_model.pt", device="cpu")
    np.testing.assert_allclose(re.predict(dva.X_target), pred, rtol=1e-5)


def test_early_stopping_triggers(domain_data):
    dtr, dva, _ = domain_data
    # lr = 0 -> the model never changes -> no improvement after epoch 1
    cfg = DANNConfig(max_epochs=20, lr=0.0, early_stopping_patience=2, device="cpu", verbose=False,
                     save_every_epoch=False, batch_size=64)
    tr = DANNTrainer(cfg, dtr.n_features)
    hist = tr.fit(dtr, dva)
    assert tr.stopped_early and len(hist) == 3 and tr.best_epoch == 1


def test_min_epochs_delays_selection(domain_data):
    dtr, dva, _ = domain_data
    cfg = DANNConfig(max_epochs=4, min_epochs=3, batch_size=64, device="cpu", verbose=False)
    tr = DANNTrainer(cfg, dtr.n_features)
    hist = tr.fit(dtr, dva)
    assert tr.best_epoch >= 3 and not hist.loc[hist.epoch < 3, "is_best"].any()


def test_importance_weighted_metrics_and_training(domain_data):
    dtr, dva, _ = domain_data
    dr = DensityRatioModel(model="logistic").fit(dtr.X_source, dtr.X_target)
    dtr_w, dva_w = dtr.with_weights(dr.weights(dtr.X_source)), dva.with_weights(dr.weights(dva.X_source))
    cfg = DANNConfig(max_epochs=2, batch_size=64, device="cpu", verbose=False, monitor="val_rmse_iw",
                     train_with_importance_weights=True, lambda_max=0.0)
    hist = DANNTrainer(cfg, dtr.n_features).fit(dtr_w, dva_w)
    assert hist[["val_rmse_iw", "val_mae_iw"]].notna().all().all()
    with pytest.raises(ValueError):  # IW monitor without weights
        DANNTrainer(cfg.replace(train_with_importance_weights=False), dtr.n_features).fit(dtr, dva)


def test_lambda_zero_is_source_only(domain_data):
    """With lambda_max = 0 the domain head gets gradients but G_f receives none from it."""
    dtr, dva, _ = domain_data
    cfg = DANNConfig(max_epochs=1, lambda_max=0.0, batch_size=64, device="cpu", verbose=False, dropout=0.0)
    tr = DANNTrainer(cfg, dtr.n_features)
    xs = torch.as_tensor(dtr.X_source[:32]); xt = torch.as_tensor(dtr.X_target[:32])
    raw, d = tr.model(xs, xt, 0.0)
    dom_loss = torch.nn.functional.binary_cross_entropy_with_logits(d, torch.cat([torch.zeros(32), torch.ones(32)]))
    dom_loss.backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in tr.model.feature_extractor.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in tr.model.domain_classifier.parameters())


def test_tuning_smoke(domain_data, tmp_path):
    optuna = pytest.importorskip("optuna")
    from dann_ri.tuning import SearchSpace, best_config_from_study, run_hyperparameter_search, trials_dataframe
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dtr, dva, _ = domain_data
    base = DANNConfig(max_epochs=2, device="cpu", verbose=False)
    space = SearchSpace(n_feature_layers=(1, 2), feature_width=(16,), representation_dim=(8,),
                        regressor_width=(8,), domain_width=(8,), batch_size=(64,))
    study = run_hyperparameter_search(dtr, dva, base, space, n_trials=3, output_dir=tmp_path,
                                      objective="val_rmse_domain_penalized")
    df = trials_dataframe(study)
    assert len(df) == 3 and "val_rmse" in df.columns and "probe_domain_auc" in df.columns
    assert (tmp_path / "trials.csv").exists() and (tmp_path / "best_trial.json").exists()
    cfg = best_config_from_study(study, max_epochs=5)
    assert cfg.max_epochs == 5 and cfg.loss in ("mse", "tweedie")


# ------------------------------------------------- regression tests for review fixes
def test_seed_makes_runs_reproducible(domain_data):
    dtr, dva, _ = domain_data
    cfg = DANNConfig(max_epochs=2, batch_size=64, device="cpu", verbose=False, seed=7)
    torch.manual_seed(123)                         # disturb the global RNG between the two runs
    a = DANNTrainer(cfg, dtr.n_features); a.fit(dtr, dva)
    torch.manual_seed(999)
    b = DANNTrainer(cfg, dtr.n_features); b.fit(dtr, dva)
    np.testing.assert_allclose(a.predict(dva.X_target), b.predict(dva.X_target), rtol=1e-5)


def test_numpy_scalars_in_config_round_trip(domain_data, tmp_path):
    dtr, dva, _ = domain_data
    cfg = DANNConfig(lr=np.float64(1e-3), batch_size=np.int64(64), tweedie_power=np.float64(1.4), loss="tweedie",
                     max_epochs=1, device="cpu", verbose=False)
    assert type(cfg.lr) is float and type(cfg.batch_size) is int
    DANNTrainer(cfg, dtr.n_features, tmp_path).fit(dtr, dva)
    DANNTrainer.from_checkpoint(tmp_path / "best_model.pt", device="cpu")    # weights_only=True load


def test_small_target_domain_is_balanced_and_diagnostics_do_not_crash(domain_data):
    from dann_ri.diagnostics import domain_classifier_auc
    from dann_ri.trainer import balanced_domain_bce
    dtr, dva, _ = domain_data
    logits = torch.tensor([5.0] * 100 + [-5.0] * 2)   # 100 source rows, 2 target rows
    # class-balanced: both halves weigh 0.5 regardless of their size
    assert balanced_domain_bce(logits, 100).item() == pytest.approx(5.0067153, rel=1e-4)
    tiny = DomainData(dtr.X_source, dtr.y_source, dtr.X_target[:8])
    DANNTrainer(DANNConfig(max_epochs=1, batch_size=64, device="cpu", verbose=False), dtr.n_features).fit(tiny, dva)
    assert math.isnan(domain_classifier_auc(dtr.X_source, dtr.X_target[:8])["auc"])


def test_categorical_labels_do_not_depend_on_dtype():
    fit_df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "c": [1.0, 2.0, np.nan, 2.0]})   # float codes (NaN present)
    pre = TabularPreprocessor(["x"], ["c"], min_category_frequency=0.0).fit(fit_df)
    score_df = pd.DataFrame({"x": [1.0, 2.0], "c": pd.array([1, 2], dtype="int64")})  # int codes at scoring
    X = pre.transform(score_df)
    assert X[0, pre.feature_names_.index("c=1")] == 1.0 and X[1, pre.feature_names_.index("c=2")] == 1.0
    assert X[:, pre.feature_names_.index("c=__OTHER__")].sum() == 0


def test_missing_indicator_counts_coerced_placeholders():
    df = pd.DataFrame({"x": ["1", "2", "n/a", "4"]})
    pre = TabularPreprocessor(["x"]).fit(df)
    X = pre.transform(df)
    assert X[2, pre.feature_names_.index("x__missing")] == 1.0 and X[:, 1].sum() == 1.0


def test_min_delta_does_not_change_best_model_selection(domain_data):
    dtr, dva, _ = domain_data
    cfg = DANNConfig(max_epochs=6, batch_size=64, device="cpu", verbose=False, early_stopping_min_delta=1e9,
                     early_stopping_patience=100)
    tr = DANNTrainer(cfg, dtr.n_features)
    hist = tr.fit(dtr, dva)
    assert tr.best_epoch == int(hist.loc[hist.val_rmse.idxmin(), "epoch"])


def test_divergence_handling(domain_data):
    from dann_ri import TrainingDivergedError
    dtr, dva, _ = domain_data
    small = DomainData(dtr.X_source[:300], dtr.y_source[:300], dtr.X_target[:300])   # 1 step per epoch
    cfg = DANNConfig(max_epochs=3, optimizer="sgd", lr=1e8, grad_clip_norm=None, batch_size=256, device="cpu",
                     verbose=False, min_epochs=2)
    tr = DANNTrainer(cfg, dtr.n_features)
    with pytest.raises(TrainingDivergedError):
        tr.fit(small, dva)
    assert tr.diverged


def test_best_config_keeps_per_epoch_checkpoints(domain_data, tmp_path):
    optuna = pytest.importorskip("optuna")
    from dann_ri.tuning import SearchSpace, best_config_from_study, run_hyperparameter_search
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    dtr, dva, _ = domain_data
    space = SearchSpace(n_feature_layers=(1, 1), feature_width=(16,), representation_dim=(8,),
                        regressor_width=(8,), domain_width=(8,), batch_size=(64,), losses=("mse",))
    study = run_hyperparameter_search(dtr, dva, DANNConfig(max_epochs=1, device="cpu", verbose=False), space,
                                      n_trials=1, output_dir=tmp_path, save_trial_checkpoints=False,
                                      compute_domain_auc=False)
    assert not (tmp_path / "trial_000" / "checkpoints" / "epoch_001.pt").exists()
    assert best_config_from_study(study).save_every_epoch is True
