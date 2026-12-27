"""Explainable, Scanner-Invariant Automated Fazekas Grading via Biologically Constrained
Geometric Ordinal Regression (IAMLAB, Toronto Metropolitan University).
"""
from .feature_extraction import (
    PV_FEATURES_43,
    DW_FEATURES_43,
    PV_SIGNS_43,
    DW_SIGNS_43,
    extract_scan_features,
    add_derived_geometric_ratios,
    prepare_design_matrix,
)
from .ordinal_model import (
    fit_predict_sign_constrained_ppo,
    run_nested_cv_ppo,
    compute_exact_linear_shap,
)
from .calibration import (
    fit_temperature,
    apply_temperature,
    fit_loo_adaptive_delta,
    apply_logit_shift,
    paired_DeLong_test,
)

__all__ = [
    "PV_FEATURES_43",
    "DW_FEATURES_43",
    "PV_SIGNS_43",
    "DW_SIGNS_43",
    "extract_scan_features",
    "add_derived_geometric_ratios",
    "prepare_design_matrix",
    "fit_predict_sign_constrained_ppo",
    "run_nested_cv_ppo",
    "compute_exact_linear_shap",
    "fit_temperature",
    "apply_temperature",
    "fit_loo_adaptive_delta",
    "apply_logit_shift",
    "paired_DeLong_test",
]
