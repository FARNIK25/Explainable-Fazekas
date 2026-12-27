"""Biologically sign-constrained convex Hierarchical Partial Proportional Odds (PPO) ordinal
regression solver, nested cross-validation / 1-SE selector, and exact closed-form LinearSHAP.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler


def _balanced_sample_weights(y_bin: np.ndarray) -> np.ndarray:
    y = y_bin.astype(int)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.full(n, 1.0 / max(n, 1), dtype=np.float64)
    w = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
    return w.astype(np.float64)


def standardize_train_test(X_tr: np.ndarray, X_te: np.ndarray):
    """Impute training-fold medians, fit zero-mean unit-variance scaler on train, and clip to [-8, 8]."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr_c = np.where(np.isfinite(X_tr), X_tr, med)
    X_te_c = np.where(np.isfinite(X_te), X_te, med)
    scaler = StandardScaler().fit(X_tr_c)
    Z_tr = np.clip(scaler.transform(X_tr_c), -8.0, 8.0)
    Z_te = np.clip(scaler.transform(X_te_c), -8.0, 8.0)
    return Z_tr, Z_te, med, scaler


def build_sign_bounds(cols: list, sign_map: dict, enforce_signs: bool = True) -> list:
    """Build L-BFGS-B box bounds for [w_b (d), w_0 (d), w_1 (d), w_2 (d), b_0, b_1, b_2]."""
    d = len(cols)
    if not enforce_signs:
        return [(None, None)] * (4 * d + 3)

    b_wb, b_w0, b_w1, b_w2 = [], [], [], []
    for k in cols:
        s = int(sign_map.get(k, 0))
        if s == 1:
            bnd = (0.0, None)
            b_wb.append(bnd); b_w0.append(bnd); b_w1.append(bnd); b_w2.append(bnd)
        elif s == -1:
            bnd = (None, 0.0)
            b_wb.append(bnd); b_w0.append(bnd); b_w1.append(bnd); b_w2.append(bnd)
        elif s == 2:
            # Non-monotonic lesion fragmentation counts: >= 0 at Grade >= 1 and Grade >= 2, free at Grade 3
            b_wb.append((0.0, None)); b_w0.append((0.0, None)); b_w1.append((0.0, None)); b_w2.append((None, None))
        else:
            b_wb.append((None, None)); b_w0.append((None, None)); b_w1.append((None, None)); b_w2.append((None, None))
    return b_wb + b_w0 + b_w1 + b_w2 + [(None, None)] * 3


def fit_predict_sign_constrained_ppo(
    X_tr: np.ndarray,
    y4_tr: np.ndarray,
    X_te: np.ndarray,
    cols: list,
    sign_map: dict,
    lam_s: float = 15.0,
    ratio: float = 10.0,
    alpha_aux: float = 0.5,
    balanced: bool = True,
    enforce_signs: bool = True,
):
    """Fit sign-constrained convex Hierarchical PPO via exact-gradient L-BFGS-B."""
    xt, xv, med, scaler = standardize_train_test(X_tr, X_te)
    n, d = xt.shape
    lam_d = lam_s * ratio

    y0 = (y4_tr >= 1).astype(np.float64)
    y1 = (y4_tr >= 2).astype(np.float64)
    up = y4_tr >= 2
    xt2 = xt[up]
    y2 = (y4_tr[up] == 3).astype(np.float64)

    has_y0 = (y0.sum() > 2) and ((1.0 - y0).sum() > 2)
    sw0 = _balanced_sample_weights(y0) if (balanced and has_y0) else np.full(n, 1.0 / n)
    sw1 = _balanced_sample_weights(y1) if balanced else np.full(n, 1.0 / n)
    sw2 = _balanced_sample_weights(y2) if balanced else np.full(len(y2), 1.0 / max(len(y2), 1))

    bounds = build_sign_bounds(cols, sign_map, enforce_signs=enforce_signs)

    def obj_and_grad(p):
        wb, w0, w1, w2 = p[:d], p[d:2 * d], p[2 * d:3 * d], p[3 * d:4 * d]
        b0, b1, b2 = p[4 * d], p[4 * d + 1], p[4 * d + 2]
        d0, d1, d2 = w0 - wb, w1 - wb, w2 - wb

        loss = 0.5 * (lam_s / n) * float(np.dot(wb, wb))
        loss += 0.5 * (lam_d / n) * float(np.dot(d0, d0) + np.dot(d1, d1) + np.dot(d2, d2))
        g_wb = (lam_s / n) * wb - (lam_d / n) * (d0 + d1 + d2)
        g_w0, g_w1, g_w2 = (lam_d / n) * d0, (lam_d / n) * d1, (lam_d / n) * d2

        if has_y0 and alpha_aux > 0.0:
            s0 = xt @ w0 + b0
            q0 = expit(s0)
            loss += alpha_aux * float(np.dot(sw0, np.logaddexp(0.0, s0) - y0 * s0))
            r0 = alpha_aux * sw0 * (q0 - y0)
            g_w0 = g_w0 + (xt.T @ r0)
            gb0 = float(r0.sum())
        else:
            gb0 = 0.0

        s1 = xt @ w1 + b1
        q1 = expit(s1)
        loss += float(np.dot(sw1, np.logaddexp(0.0, s1) - y1 * s1))
        r1 = sw1 * (q1 - y1)
        g_w1 = g_w1 + (xt.T @ r1)
        gb1 = float(r1.sum())

        s2 = xt2 @ w2 + b2
        q2 = expit(s2)
        loss += float(np.dot(sw2, np.logaddexp(0.0, s2) - y2 * s2))
        r2 = sw2 * (q2 - y2)
        g_w2 = g_w2 + (xt2.T @ r2)
        gb2 = float(r2.sum())

        grad = np.empty_like(p)
        grad[:d], grad[d:2 * d], grad[2 * d:3 * d], grad[3 * d:4 * d] = g_wb, g_w0, g_w1, g_w2
        grad[4 * d], grad[4 * d + 1], grad[4 * d + 2] = gb0, gb1, gb2
        return loss, grad

    res = minimize(
        obj_and_grad, np.zeros(4 * d + 3, dtype=np.float64),
        jac=True, method="L-BFGS-B", bounds=bounds,
        options=dict(maxiter=1000, ftol=1e-12),
    )
    p = res.x
    wb, w0, w1, w2 = p[:d], p[d:2 * d], p[2 * d:3 * d], p[3 * d:4 * d]
    b0, b1, b2 = float(p[4 * d]), float(p[4 * d + 1]), float(p[4 * d + 2])
    q1 = expit(xv @ w1 + b1)
    q2 = expit(xv @ w2 + b2)
    probs = np.stack([1.0 - q1, q1 * (1.0 - q2), q1 * q2], axis=1)
    info = dict(
        wb=wb, w0=w0, w1=w1, w2=w2,
        b0=b0, b1=b1, b2=b2,
        z_train_mean=xt.mean(axis=0),
        med=med,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        converged=bool(res.success),
    )
    return probs, info


def run_nested_cv_ppo(
    Xc: np.ndarray,
    y4c: np.ndarray,
    y3c: np.ndarray,
    folds: np.ndarray,
    Xo: np.ndarray,
    cols: list,
    sign_map: dict,
    lam_grid: list,
    ratio_grid: list,
    use_one_se_rule: bool = False,
):
    """Run nested 5-fold cross-validation on development data and predict unseen external scans."""
    oof = np.zeros((len(y3c), 3), dtype=np.float64)
    uniq_folds = sorted(np.unique(folds))
    cfgs = [(float(l), float(r)) for l in lam_grid for r in ratio_grid]

    def select_hyperparams(Xtr, y4tr, y3tr, ftr):
        uf = sorted(np.unique(ftr))
        cfg_scores = []
        for lam_s, r in cfgs:
            po = np.zeros((len(y3tr), 3), dtype=np.float64)
            fold_nlls = []
            for f in uf:
                itr, ite = ftr != f, ftr == f
                po[ite], _ = fit_predict_sign_constrained_ppo(
                    Xtr[itr], y4tr[itr], Xtr[ite], cols, sign_map, lam_s=lam_s, ratio=r,
                )
                fold_nlls.append(log_loss(y3tr[ite], np.clip(po[ite], 1e-12, 1.0), labels=[0, 1, 2]))
            overall_nll = log_loss(y3tr, np.clip(po, 1e-12, 1.0), labels=[0, 1, 2])
            se_nll = float(np.std(fold_nlls, ddof=1) / np.sqrt(len(uf)))
            cfg_scores.append((lam_s, r, overall_nll, se_nll))

        best_idx = int(np.argmin([t[2] for t in cfg_scores]))
        if not use_one_se_rule:
            return cfg_scores[best_idx][0], cfg_scores[best_idx][1]

        thresh = cfg_scores[best_idx][2] + cfg_scores[best_idx][3]
        eligible = [t for t in cfg_scores if t[2] <= thresh]
        # Classical 1-SE rule: select strongest L2 penalty lam_s within 1 SE of minimum NLL
        eligible.sort(key=lambda t: (-t[0], t[2]))
        return eligible[0][0], eligible[0][1]

    for f in uniq_folds:
        tr, te = folds != f, folds == f
        lam_f, r_f = select_hyperparams(Xc[tr], y4c[tr], y3c[tr], folds[tr])
        oof[te], _ = fit_predict_sign_constrained_ppo(
            Xc[tr], y4c[tr], Xc[te], cols, sign_map, lam_s=lam_f, ratio=r_f,
        )

    lam_full, r_full = select_hyperparams(Xc, y4c, y3c, folds)
    ext_probs, info_full = fit_predict_sign_constrained_ppo(
        Xc, y4c, Xo, cols, sign_map, lam_s=lam_full, ratio=r_full,
    )
    info_full["selected_cfg"] = (lam_full, r_full)
    return oof, ext_probs, info_full


def compute_exact_linear_shap(Z_eval: np.ndarray, info: dict, hurdle: int = 2):
    """Exact analytical LinearSHAP log-odds attributions without post-hoc approximation."""
    if hurdle not in (1, 2):
        raise ValueError("hurdle must be 1 (Grade >= 2) or 2 (Grade 3 | >= 2)")
    w = np.asarray(info[f"w{hurdle}"], dtype=np.float64)
    b = float(info[f"b{hurdle}"])
    z_mean = np.asarray(info["z_train_mean"], dtype=np.float64)
    base_logit = float(b + np.dot(z_mean, w))
    phi = (Z_eval - z_mean[None, :]) * w[None, :]
    final_logits = base_logit + phi.sum(axis=1)
    return phi, base_logit, final_logits
