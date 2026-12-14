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

The first draft was reviewed twice: a line-by-line self-review that included experiments, and an independent review
that read the code without seeing my conclusions. Both confirmed the core algorithm matches the paper: the GRL is the
identity forward and multiplies the gradient by `-λ` backward, `λ` scales only the gradient into `G_f`, the λ and lr
schedules match, the batches are 50/50, the Tweedie deviance matches scikit-learn, and the target rescaling and
inverse link are correct. The rejected rows' target is never used. The issues below were found and fixed. Each has a
regression test in `tests/test_dann.py`.

| # | Problem in the first draft | Effect | Fix |
|---|---|---|---|
| 1 | The discriminator `G_d` lagged behind the feature extractor | DANN's own discriminator reported validation AUC ≈ 0.6, but a freshly trained classifier still separated the domains in the learned features with AUC 0.81. The domains were not actually aligned. | `domain_lr_mult` (default 10, tunable) trains `G_d` faster; the fresh-probe AUC drops to about 0.62. The notebook measures alignment with a fresh probe, not with DANN's own discriminator. |
| 2 | Weights were initialised *before* `config.seed` was applied | Runs were not reproducible. A tuned configuration did not reproduce its trial. λ comparisons mixed λ effects with init noise. | Seed before the model is built |
| 3 | `best_config_from_study` returned `save_every_epoch=False` (the trials' setting) | The final retrain silently wrote no per-epoch checkpoints, breaking requirement 3 | The trial config is stored before the trial-only override |
| 4 | `early_stopping_min_delta > 0` also blocked best-model updates | The selected epoch was not always the lowest validation RMSE | The best model is always the lowest score; `min_delta` only resets patience. `patience >= 1` is validated. |
| 5 | NaN weights from the last step of an epoch passed the loss-based divergence check | `roc_auc_score` crashed on NaN and aborted the whole Optuna study | A finite-weights check after each epoch; NaN-safe AUC; `TrainingDivergedError` makes the trial count as pruned |
| 6 | Unbalanced domain batches when the rejected set is smaller than `batch_size` | The domain loss was dominated by approved rows | Class-balanced BCE `0.5*(BCE_approved + BCE_rejected)`, identical to the paper's loss for 50/50 batches; balanced accuracy is logged |
| 7 | numpy scalars in `DANNConfig` (for example values read from a DataFrame) | `config.json` failed to write and checkpoints could not load with `weights_only=True` | Converted to Python types in `__post_init__` |
| 8 | Category labels depended on dtype (`2.0` vs `2`) | Scoring data stored as int silently fell into `__OTHER__` | Labels are normalised (`2`, `2.0` and `"2"` all become `"2"`) |
| 9 | Missing-indicators ignored placeholders coerced to NaN (`"n/a"`) | No indicator was created for those values | The indicator uses the coerced values |
| 10 | Diagnostics crashed on tiny rejected sets (gradient boosting's internal validation split) | The tuning study aborted | Minimum-size guards and `early_stopping="auto"`; the probe returns NaN instead of raising |
| 11 | Importance weights for *training* rows were computed in-sample | The weights were over-confident and too extreme, and the weighted baseline was unstable | `DensityRatioModel.cross_fit_weights` (out-of-fold) |
| 12 | Tuning with `monitor="val_task_loss"` | MSE and Tweedie deviances at different powers are not comparable across trials | Refused, with an error message |
| 13 | `data_on_device=False` pinned host memory but gathered unpinned batches | Doubled host memory with no transfer speed-up | Simplified. `data_on_device=True`, the default, keeps the data on the GPU. |

Behaviour to be aware of (by design):
- Missing-indicator columns are created only for columns that have missing values in the training data, as with
  scikit-learn's `add_indicator`.
- RMSE and MAE are computed against targets clipped at 0 (0.4% of approved rows in the demo).
- Both schedules use progress `p` measured against `max_epochs`, so changing `max_epochs` changes how fast λ ramps up.
  `min_epochs` keeps early stopping from acting while λ is still near 0.

## Concerns about the task

1. **Approved-holdout RMSE cannot see the rejected population.** It is the only label-based metric available, and it is
   what you asked to select on, so the code does select on it. But it is nearly blind to how much the model adapts. In
   the demo, models across the whole λ range score within 0.4% of each other on approved validation RMSE (3,118 to 3,130), while
   their mean predicted balance for rejected applicants differs by about 820, or roughly 22% (3,752 down to 2,929). An RMSE-only search will
   therefore choose λ more or less at random, or drift towards λ = 0, which is your existing model. Mitigations in the
   code:
   - λ has a strictly positive lower bound in the search space.
   - `val_rmse_iw` is logged every epoch.
   - `objective="val_rmse_domain_penalized"` is available.
   - The notebook includes a λ sensitivity sweep.

2. **Making the representation domain-invariant also makes the predictions domain-invariant.** If `G_f(x)` has the same
   distribution for approved and rejected applicants, one shared regressor gives them the same *predicted* balance
   distribution. Rejected applicants are, almost by definition, different (higher risk, higher utilisation), so full
   alignment pulls their predictions towards approved balances. This is a known limitation: Zhao et al., ICML 2019,
   *On Learning Invariant Representations for Domain Adaptation*; Johansson et al., AISTATS 2019. In the simulation,
   where the balance mechanism is identical for both populations, DANN **increased** the true error on rejected
   applicants: RMSE went from 6,127 at λ = 0 to 6,471 at λ = 3, and the bias from −529 to −1,290, all averaged over 3
   seeds. Importance weighting did not help there either. DANN helps when the approved-only model has latched
   onto patterns that do not transfer. It does not help when the populations genuinely differ in outcome.

3. **The target is counterfactual.** "Balance of a rejected applicant" means the balance they *would* carry if
   approved, which depends on the credit line, pricing and product they would have been given. That is a causal
   quantity. Decide which treatment you assume (for example, the line the current policy would assign), and do not
   use post-decision fields as features.

4. **Selection on unobservables.** If underwriters rejected applicants for reasons not in `x` (manual review,
   overrides, fraud flags, income verification), the balance mechanism differs between the populations. The approved
   data then cannot identify the rejected balance. This is true of DANN, importance weighting, and every other method.

5. **Overlap.** Run section 3.4 on your real data. A raw domain AUC close to 1 (for example a hard score cut-off)
   means rejected applicants sit where no balance was ever observed. Predictions there are pure extrapolation, and
   any validation estimate is optimistic.

6. **Optimistic validation numbers.** The same validation set drives early stopping, best-epoch selection and Optuna,
   so its RMSE is biased low. Keep an untouched test set, ideally out-of-time, for the number you report. In the demo,
   the top tuning trials are within about 1% of each other, which is comparable to the seed-to-seed spread. Re-run the
   best few configurations over several seeds before choosing one.

7. **Metric choice for a right-skewed target.** A handful of very large balances dominate RMSE. MAE rewards the
   *median*, not the mean, which both losses target. If the balance feeds portfolio sums (exposure, revenue), also
   check calibration by decile and the Tweedie deviance.

8. **Adversarial training is fiddly.** Check alignment with a fresh probe classifier, not with DANN's own
   discriminator. Results vary with the seed, so run a few seeds before trusting a λ effect.

**Ways to get *some* ground truth for rejected applicants**, which is what would actually let you choose λ:
- credit-bureau balances of rejected applicants on cards they opened elsewhere after the rejection (the classic
  reject-inference proxy)
- a small randomised "approve below cut-off" test
- accounts approved under an older, looser policy that the current policy would reject (a swap set)

Until one of these is available, report DANN as one estimate in a range alongside the source-only and
importance-weighted models, not as a single answer.

### What the demo shows (simulated data, CPU, 3 seeds per model)

| λ_max | approved val RMSE (selection metric) | fresh-probe domain AUC | mean predicted balance, rejected | **true** RMSE on rejected (oracle) |
|---|---|---|---|---|
| 0 (source-only) | 3,118 ± 5 | 0.789 | 3,690 | **6,127** |
| 0.1 | 3,119 ± 21 | 0.746 | 3,752 | 6,155 |
| 0.3 | 3,119 ± 12 | 0.746 | 3,617 | 6,181 |
| 1.0 | 3,123 ± 13 | 0.750 | 3,417 | 6,209 |
| 3.0 | 3,130 ± 13 | 0.763 | 2,929 | 6,471 |

The true mean balance of the rejected validation rows is 4,219; the observed mean for approved rows is 2,340.

## Reference

Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand, V. Lempitsky.
*Domain-Adversarial Training of Neural Networks.* JMLR 17(59):1-35, 2016.
