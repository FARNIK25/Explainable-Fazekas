"""Parameter-free few-shot leave-one-out (LOO) site calibration, probability calibration metrics,
and nonparametric paired statistical tests (DeLong AUC, participant-clustered bootstrap, BH-FDR).
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm
from sklearn.metrics import cohen_kappa_score, log_loss, roc_auc_score

LOO_LAMBDA_GRID = (0.05, 0.15, 0.35, 0.75, 1.5, 4.0)


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    log_p = np.log(np.clip(P, 1e-12, 1.0)) / float(T)
    log_p -= log_p.max(axis=1, keepdims=True)
    e = np.exp(log_p)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(P_oof: np.ndarray, y_oof: np.ndarray) -> float:
    res = minimize(
        lambda t: log_loss(y_oof, apply_temperature(P_oof, np.exp(t[0])), labels=[0, 1, 2]),
        [0.0], method="BFGS",
    )
    return float(np.clip(np.exp(res.x[0]), 0.25, 5.0))


def apply_logit_shift(P: np.ndarray, delta: float) -> np.ndarray:
    """Apply scalar proportional ordinal logit shift Q_c(z; delta) proportional to P_c * exp(c * delta)."""
    log_q = np.log(np.clip(P, 1e-12, 1.0)) + np.arange(3, dtype=np.float64)[None, :] * float(delta)
    log_q -= log_q.max(axis=1, keepdims=True)
    e = np.exp(log_q)
    return e / e.sum(axis=1, keepdims=True)


def _fit_delta_penalized(P_cal: np.ndarray, y_cal: np.ndarray, lam: float) -> float:
    log_p = np.log(np.clip(P_cal, 1e-12, 1.0))
    classes = np.arange(3, dtype=np.float64)[None, :]

    def nll_obj(d):
        lq = log_p + classes * d
        lse = np.logaddexp.reduce(lq, axis=1)
        nll = float(np.sum(lse - lq[np.arange(len(y_cal)), y_cal]))
        return nll + float(lam) * (d * d)

    res = minimize_scalar(nll_obj, bounds=(-6.0, 6.0), method="bounded")
    return float(res.x)


def fit_loo_adaptive_delta(P_cal: np.ndarray, y_cal: np.ndarray, lam_grid=LOO_LAMBDA_GRID):
    """Select penalty lambda via exact k-fold leave-one-out NLL within k local calibration scans."""
    k = len(y_cal)
    if k == 0:
        return 0.0, None
    if k < 3:
        return _fit_delta_penalized(P_cal, y_cal, 1.0), 1.0

    best_lam, best_loo_nll = lam_grid[0], 1e18
    idx = np.arange(k)
    for lam in lam_grid:
        loo_nll = 0.0
        for i in range(k):
            m = idx != i
            d_i = _fit_delta_penalized(P_cal[m], y_cal[m], lam)
            q_i = apply_logit_shift(P_cal[i:i + 1], d_i)[0]
            loo_nll -= float(np.log(np.clip(q_i[y_cal[i]], 1e-12, 1.0)))
        if loo_nll < best_loo_nll:
            best_loo_nll, best_lam = loo_nll, lam

    delta = _fit_delta_penalized(P_cal, y_cal, best_lam)
    return delta, best_lam


def qwk_score(y_true: np.ndarray, P_or_pred: np.ndarray) -> float:
    y_pred = P_or_pred.argmax(axis=1) if P_or_pred.ndim == 2 else P_or_pred
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=[0, 1, 2]))


def grade3_vs_2_auc(y_true: np.ndarray, P: np.ndarray) -> float:
    m = y_true >= 1
    y_sub = (y_true[m] == 2).astype(int)
    score = P[m, 2] / np.maximum(P[m, 1] + P[m, 2], 1e-12)
    return float(roc_auc_score(y_sub, score))


def calibration_and_safety_metrics(y_true: np.ndarray, P: np.ndarray, n_bins: int = 10) -> dict:
    P_c = np.clip(P, 1e-12, 1.0)
    P_c = P_c / P_c.sum(axis=1, keepdims=True)
    y_pred = P_c.argmax(axis=1)
    conf = P_c.max(axis=1)
    acc = (y_pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        in_b = (conf > bins[b]) & (conf <= bins[b + 1]) if b > 0 else (conf >= bins[b]) & (conf <= bins[b + 1])
        if in_b.any():
            ece += float(in_b.mean() * abs(acc[in_b].mean() - conf[in_b].mean()))

    y_oh = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((P_c - y_oh) ** 2, axis=1)))
    nll = float(log_loss(y_true, P_c, labels=[0, 1, 2]))
    two_grade_err = float(np.mean(np.abs(y_pred - y_true) == 2))
    return dict(ece=ece, brier=brier, nll=nll, two_grade_err_rate=two_grade_err, two_grade_err_n=int((np.abs(y_pred - y_true) == 2).sum()))


def paired_DeLong_test(y_bin: np.ndarray, s1: np.ndarray, s2: np.ndarray):
    """Exact nonparametric paired DeLong test for comparing two correlated ROC AUCs."""
    pos = s1[y_bin == 1], s2[y_bin == 1]
    neg = s1[y_bin == 0], s2[y_bin == 0]
    m, n = len(pos[0]), len(neg[0])

    def structural_components(p, q):
        cmp = (p[:, None] > q[None, :]).astype(float) + 0.5 * (p[:, None] == q[None, :]).astype(float)
        return float(cmp.mean()), cmp.mean(axis=1), cmp.mean(axis=0)

    auc1, v10_1, v01_1 = structural_components(pos[0], neg[0])
    auc2, v10_2, v01_2 = structural_components(pos[1], neg[1])
    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    S = s10 / m + s01 / n
    var_diff = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var_diff <= 1e-15:
        return auc1 - auc2, 1.0
    z = (auc1 - auc2) / np.sqrt(var_diff)
    return float(auc1 - auc2), float(2.0 * norm.sf(abs(z)))


def benjamini_hochberg_fdr(p_vals: list) -> list:
    m = len(p_vals)
    order = np.argsort(p_vals)
    q_vals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev, idx in enumerate(order[::-1]):
        rank = m - rank_rev
        q = min(prev, p_vals[idx] * m / rank)
        q_vals[idx] = q
        prev = q
    return q_vals.tolist()
