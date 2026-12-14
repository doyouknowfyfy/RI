"""Domain-Adversarial Neural Network (DANN) regression for reject inference.

Source domain = approved applicants (balance observed),
target domain = rejected applicants (balance unobserved).
"""
from .config import DANNConfig
from .data import DomainData, TabularPreprocessor, TensorBatcher, make_domain_data
from .diagnostics import (DensityRatioModel, domain_classifier_auc, domain_leakage_report,
                          effective_sample_size, proxy_a_distance)
from .losses import RegressionLoss, tweedie_deviance_from_log_mu
from .metrics import mae, mean_tweedie_deviance, regression_report, rmse
from .model import DANNRegressor, GradientReversal, grad_reverse
from .trainer import DANNTrainer, TrainingDivergedError, dann_lambda, dann_lr
from .utils import describe_device, resolve_device, set_seed

__all__ = [
    "DANNConfig", "DomainData", "TabularPreprocessor", "TensorBatcher", "make_domain_data",
    "DensityRatioModel", "domain_classifier_auc", "domain_leakage_report", "effective_sample_size",
    "proxy_a_distance",
    "RegressionLoss", "tweedie_deviance_from_log_mu",
    "mae", "mean_tweedie_deviance", "regression_report", "rmse",
    "DANNRegressor", "GradientReversal", "grad_reverse",
    "DANNTrainer", "TrainingDivergedError", "dann_lambda", "dann_lr",
    "describe_device", "resolve_device", "set_seed",
]
__version__ = "0.1.0"
