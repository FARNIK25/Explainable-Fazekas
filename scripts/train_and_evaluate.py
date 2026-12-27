"""CLI script to train and evaluate the sign-constrained geometric ordinal Fazekas models
(PVWMH 43 features; DWML 43 features with 1-SE rule), perform 10-scan LOO site calibration,
and export exact closed-form LinearSHAP feature attributions.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from explainable_fazekas.feature_extraction import (
    PV_FEATURES_43,
    DW_FEATURES_43,
    PV_SIGNS_43,
    DW_SIGNS_43,
    add_derived_geometric_ratios,
    prepare_design_matrix,
)
from explainable_fazekas.ordinal_model import (
    compute_exact_linear_shap,
    run_nested_cv_ppo,
    standardize_train_test,
)
from explainable_fazekas.calibration import (
    apply_logit_shift,
    apply_temperature,
    calibration_and_safety_metrics,
    fit_loo_adaptive_delta,
    fit_temperature,
    grade3_vs_2_auc,
    qwk_score,
)


def subject_of(scan_id: str) -> str:
    if "-time" in scan_id:
        return scan_id.split("-time")[0]
    if "_ses" in scan_id:
        return scan_id.split("_ses")[0]
    return scan_id.rsplit("_time", 1)[0]


def evaluate_head(head: str, dev_df: pd.DataFrame, ext_df: pd.DataFrame, draws_df: pd.DataFrame):
    if head == "pv":
        cols, signs = PV_FEATURES_43, PV_SIGNS_43
        lam_grid, ratio_grid, use_1se = [5.0, 15.0, 40.0, 100.0], [3.0, 10.0, 30.0], False
    else:
        cols, signs = DW_FEATURES_43, DW_SIGNS_43
        lam_grid, ratio_grid, use_1se = [5.0, 15.0, 40.0, 100.0, 250.0, 500.0], [0.25, 1.0, 3.0, 10.0], True

    Xc = prepare_design_matrix(dev_df, cols)
    Xo = prepare_design_matrix(ext_df, cols)
    y4c = dev_df[f"{head}_raw"].values.astype(int)
    y3c = dev_df[head].values.astype(int)
    y3o = ext_df[head].values.astype(int)
    folds = dev_df["fold"].values.astype(int)

    oof_raw, ext_raw, info = run_nested_cv_ppo(
        Xc, y4c, y3c, folds, Xo, cols, signs, lam_grid, ratio_grid, use_one_se_rule=use_1se,
    )
    T = fit_temperature(oof_raw, y3c)
    oof_t = apply_temperature(oof_raw, T)
    ext_t = apply_temperature(ext_raw, T)

    cohorts = ("ADNI", "ONDRI", "UKB", "CONP")
    coh_arr = ext_df["coh"].values
    zero_per_coh = {co: qwk_score(y3o[coh_arr == co], ext_t[coh_arr == co]) for co in cohorts}
    auc32_per_coh = {co: grade3_vs_2_auc(y3o[coh_arr == co], ext_t[coh_arr == co]) for co in cohorts}

    # 10-scan LOO adaptive site calibration across 200 participant-disjoint draws
    id2i = {sid: i for i, sid in enumerate(ext_df.index)}
    subjs = np.array([subject_of(sid) for sid in ext_df.index])
    loo_per_coh = {}
    for co in cohorts:
        sub_draws = draws_df[draws_df["cohort"] == co]
        qwks = []
        pos = np.where(coh_arr == co)[0]
        for _, r in sub_draws.iterrows():
            cal_idx = np.array([id2i[x] for x in r["cal_ids"].split(";")])
            cal_subjs = set(subjs[cal_idx])
            te_idx = pos[~np.isin(subjs[pos], list(cal_subjs))]
            delta, _ = fit_loo_adaptive_delta(ext_t[cal_idx], y3o[cal_idx])
            q_te = apply_logit_shift(ext_t[te_idx], delta)
            qwks.append(qwk_score(y3o[te_idx], q_te))
        loo_per_coh[co] = float(np.mean(qwks))

    Zc, Zo, _, _ = standardize_train_test(Xc, Xo)
    phi1_cc, _, _ = compute_exact_linear_shap(Zc, info, hurdle=1)
    phi2_cc, _, _ = compute_exact_linear_shap(Zc, info, hurdle=2)
    top_shap = sorted(
        [(cols[j], float(max(np.abs(phi1_cc[:, j]).mean(), np.abs(phi2_cc[:, j]).mean()))) for j in range(len(cols))],
        key=lambda t: t[1], reverse=True,
    )[:8]

    return dict(
        head=head,
        n_features=len(cols),
        selected_cfg=list(info["selected_cfg"]),
        temperature_ccna=round(T, 4),
        ccna_5fold_qwk=round(qwk_score(y3c, oof_t), 4),
        ccna_auc_3v2=round(grade3_vs_2_auc(y3c, oof_t), 4),
        ext_zeroshot_mean_qwk=round(float(np.mean(list(zero_per_coh.values()))), 4),
        ext_10scan_loo_mean_qwk=round(float(np.mean(list(loo_per_coh.values()))), 4),
        ext_10scan_loo_per_cohort={k: round(v, 4) for k, v in loo_per_coh.items()},
        ext_auc_3v2_mean=round(float(np.mean(list(auc32_per_coh.values()))), 4),
        zero_shot_safety=calibration_and_safety_metrics(y3o, ext_t),
        top8_global_linear_shap=top_shap,
    )


def main():
    ap = argparse.ArgumentParser(description="Train and evaluate sign-constrained geometric Fazekas models.")
    ap.add_argument("--dev_csv", required=True, help="CCNA development CSV (with 5-fold assignments)")
    ap.add_argument("--ext_csv", required=True, help="External multi-cohort validation CSV")
    ap.add_argument("--draws_csv", required=True, help="Participant-disjoint 10-scan calibration draws CSV")
    ap.add_argument("--output_dir", required=True, help="Output directory for evaluation JSON")
    args = ap.parse_args()

    dev_df = add_derived_geometric_ratios(pd.read_csv(args.dev_csv).set_index("id"))
    ext_df = add_derived_geometric_ratios(pd.read_csv(args.ext_csv).drop_duplicates("id").set_index("id"))
    ext_df["coh"] = ext_df["cohort"].replace({"other": "CONP"})
    ext_df = ext_df.loc[sorted(ext_df.index)]
    draws_df = pd.read_csv(args.draws_csv)

    results = dict(
        pvwmh=evaluate_head("pv", dev_df, ext_df, draws_df),
        dwml=evaluate_head("dw", dev_df, ext_df, draws_df),
    )

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for key, r in results.items():
        print(
            f"[{key.upper()}] CCNA 5-fold QWK={r['ccna_5fold_qwk']:.3f} | "
            f"Ext Zero-Shot={r['ext_zeroshot_mean_qwk']:.3f} | "
            f"Ext 10-Scan LOO={r['ext_10scan_loo_mean_qwk']:.3f} {r['ext_10scan_loo_per_cohort']} | "
            f"Ext AUC 3v2={r['ext_auc_3v2_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
