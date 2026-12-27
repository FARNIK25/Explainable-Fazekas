"""Canonical benchmark implementations evaluated head-to-head against the sign-constrained
geometric ordinal model under identical CCNA 5-fold splits and 10-scan LOO calibration draws:
  1. Compartment Volumetric Cutoff (V_PV / V_brain or V_DW / V_brain)
  2. Clinical Morphological Rule Tree (depth-regularized ordinal decision tree)
  3. IBSI 3D FLAIR Radiomics + ElasticNet Ordinal Logistic Regression
  4. Unmodified 3D DenseNet-121 (FLAIR only)
  5. Unmodified Pretrained 3D ResNet-18 ([FLAIR, WMH mask, Brain mask])
  6. Unmodified Pretrained 3D Swin Transformer Tiny ([FLAIR, WMH mask, Brain mask])
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RULE_TREE_PV_COLS = ["pv_reach_max_mm", "pv_ext_ml", "pv_thick_eff_mm", "pv_wall_cov_5mm", "pv_ml"]
RULE_TREE_DW_COLS = ["dw_max_diam_mm", "dw_ncomp", "dw_largest_ml", "dw_bridge", "dw_cluster_frac", "dw_ml"]


def fit_predict_volumetric_cutoff(X_tr_col: np.ndarray, y3_tr: np.ndarray, X_te_col: np.ndarray) -> np.ndarray:
    """Two-hurdle class-balanced ordinal logistic regression on compartment %ICV."""
    xtr = np.log1p(np.maximum(X_tr_col.reshape(-1, 1), 0.0))
    xte = np.log1p(np.maximum(X_te_col.reshape(-1, 1), 0.0))
    sc = StandardScaler().fit(xtr)
    ztr, zte = sc.transform(xtr), sc.transform(xte)

    m1 = LogisticRegression(C=1.0, class_weight="balanced").fit(ztr, (y3_tr >= 1).astype(int))
    up = y3_tr >= 1
    m2 = LogisticRegression(C=1.0, class_weight="balanced").fit(ztr[up], (y3_tr[up] == 2).astype(int))
    q1 = m1.predict_proba(zte)[:, 1]
    q2 = m2.predict_proba(zte)[:, 1]
    return np.stack([1.0 - q1, q1 * (1.0 - q2), q1 * q2], axis=1)


def fit_predict_clinical_rule_tree(X_tr: np.ndarray, y3_tr: np.ndarray, X_te: np.ndarray, max_depth: int = 3, min_samples_leaf: int = 25) -> np.ndarray:
    """Depth-regularized two-hurdle ordinal clinical morphological rule tree."""
    t1 = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=42)
    t1.fit(X_tr, (y3_tr >= 1).astype(int))
    up = y3_tr >= 1
    t2 = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=max(15, min_samples_leaf // 2), class_weight="balanced", random_state=42)
    t2.fit(X_tr[up], (y3_tr[up] == 2).astype(int))
    q1 = np.clip(t1.predict_proba(X_te)[:, 1], 0.02, 0.98)
    q2 = np.clip(t2.predict_proba(X_te)[:, 1], 0.02, 0.98)
    return np.stack([1.0 - q1, q1 * (1.0 - q2), q1 * q2], axis=1)


def fit_predict_ibsi_radiomics_elasticnet(X_tr: np.ndarray, y3_tr: np.ndarray, X_te: np.ndarray, C: float = 0.1, l1_ratio: float = 0.5) -> np.ndarray:
    """Two-hurdle ElasticNet ordinal logistic regression on 96 IBSI 3D FLAIR radiomics descriptors."""
    med = np.nanmedian(X_tr, axis=0)
    xtr = np.where(np.isfinite(X_tr), X_tr, med)
    xte = np.where(np.isfinite(X_te), X_te, med)
    sc = StandardScaler().fit(xtr)
    ztr, zte = np.clip(sc.transform(xtr), -8.0, 8.0), np.clip(sc.transform(xte), -8.0, 8.0)

    m1 = LogisticRegression(penalty="elasticnet", solver="saga", C=C, l1_ratio=l1_ratio, class_weight="balanced", max_iter=5000, random_state=42)
    m1.fit(ztr, (y3_tr >= 1).astype(int))
    up = y3_tr >= 1
    m2 = LogisticRegression(penalty="elasticnet", solver="saga", C=C, l1_ratio=l1_ratio, class_weight="balanced", max_iter=5000, random_state=42)
    m2.fit(ztr[up], (y3_tr[up] == 2).astype(int))
    q1 = m1.predict_proba(zte)[:, 1]
    q2 = m2.predict_proba(zte)[:, 1]
    return np.stack([1.0 - q1, q1 * (1.0 - q2), q1 * q2], axis=1)
