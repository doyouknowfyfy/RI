RI - Time Series

# DANN regression for reject inference

This package applies domain-adversarial training (DANN; Ganin et al., 2016, *Domain-Adversarial Training of Neural
Networks*, JMLR 17) to predict the **average balance of rejected applicants**. The balance is observed only for approved
applicants.

| | population | features | average balance |
|---|---|---|---|
| source domain | approved | observed | observed |
| target domain | rejected | observed | **not observed** |

The model learns a representation `z = G_f(x)` that predicts the balance well on approved applicants and that a domain
classifier cannot use to tell approved from rejected. A gradient reversal layer makes the two objectives adversarial.

```
                 +--> G_y (regressor) --------------> balance      L_y: MSE or Tweedie, approved rows only
x --> G_f(x) = z |
                 +--> GRL(lambda) --> G_d (domain) -> P(rejected)  L_d: BCE, approved + rejected rows
```

## Layout

```
dann_ri/
  config.py       DANNConfig: every hyper-parameter (architecture, loss, lambda, optimiser, early stopping, device)
  data.py         TabularPreprocessor, DomainData, make_domain_data, GPU-resident TensorBatcher
  losses.py       MSE and Tweedie deviance (log link, power in (1, 2)), optional sample weights
  model.py        Gradient reversal layer + DANNRegressor (G_f, G_y, G_d)
  trainer.py      DANNTrainer: training loop, per-epoch logging, checkpoints, early stopping, predict, reload
  tuning.py       Optuna search (SearchSpace, run_hyperparameter_search, best_config_from_study)
  diagnostics.py  leakage screen, domain-overlap AUC, density-ratio importance weights, effective sample size
  metrics.py      RMSE, MAE (optionally weighted), Tweedie deviance, AUC
  synthetic.py    simulated approved/rejected applicants for the demo
notebooks/
  dann_demo.ipynb end-to-end walkthrough (executed, with outputs)
tests/
  test_dann.py    unit and smoke tests (pytest -q)
```

## Quick start

```bash
pip install -r requirements.txt
```

```bash
pytest -q
```

```bash
jupyter notebook notebooks/dann_demo.ipynb
```

```python
from dann_ri import DANNConfig, DANNTrainer, TabularPreprocessor, make_domain_data
from dann_ri.tuning import SearchSpace, run_hyperparameter_search, best_config_from_study

pre = TabularPreprocessor(numeric_cols, categorical_cols, log1p_cols=skewed_cols).fit(train_df)  # approved + rejected rows
kw = dict(target_col="avg_balance", domain_col="decision", source_value="approved", target_value="rejected")
train, valid = make_domain_data(train_df, pre, **kw), make_domain_data(valid_df, pre, **kw)

cfg = DANNConfig(loss="tweedie", tweedie_power=1.5, lambda_max=0.5, max_epochs=100, early_stopping_patience=10)
trainer = DANNTrainer(cfg, train.n_features, output_dir="outputs/run1")   # uses the GPU when available
history = trainer.fit(train, valid)          # per-epoch metrics DataFrame; best model restored
pred_rejected = trainer.predict(valid.X_target)

study = run_hyperparameter_search(train, valid, cfg, SearchSpace(), n_trials=50, output_dir="outputs/tuning")
best_cfg = best_config_from_study(study, save_every_epoch=True)
```

## How the requirements map to the code

| Requirement | Where |
|---|---|
| GPU training | `device="auto"` selects CUDA. With `data_on_device=True` the whole tabular dataset sits on the GPU and batches are GPU slices, with no `DataLoader` or per-step host copies. Losses are averaged on the device and synced once per epoch. Tuning trials run one after another on the same GPU and free memory between trials. |
| MSE and Tweedie losses | `losses.RegressionLoss`. Tweedie uses a log link, and the loss is the unit deviance with power `p` in (1, 2). `loss` and `tweedie_power` are both in the Optuna search space; the power is sampled only when the loss is Tweedie. Both losses estimate the conditional **mean**, so RMSE and MAE compare them fairly. |
| Train, then validate on holdout RMSE and MAE every epoch | `DANNTrainer.fit`. Train and validation RMSE and MAE are computed in eval mode on the original balance scale. |
| Log metrics every epoch | `metrics.csv` and `train.log` in `output_dir`, plus `trainer.history` |
| Save the model every epoch | `checkpoints/epoch_XXX.pt` (model, optimizer, config, target scale, metrics) |
| Select the model by lowest holdout RMSE | `monitor="val_rmse"`. The best weights go to `best_model.pt` and are restored at the end of `fit`. |
| Early stopping | `early_stopping_patience`, `early_stopping_min_delta`, and `min_epochs` (no stopping or selection while λ is still ramping up) |
| Hyper-parameter tuning | `tuning.run_hyperparameter_search`: Optuna TPE with median pruning; each trial writes its own folder plus `trials.csv` and `best_trial.json` |

## Review: what was corrected after the first draft

<!-- REVIEW_PLACEHOLDER -->

## Concerns about the task

<!-- CONCERNS_PLACEHOLDER -->

## Reference

Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand, V. Lempitsky.
*Domain-Adversarial Training of Neural Networks.* JMLR 17(59):1-35, 2016.
