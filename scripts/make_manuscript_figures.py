"""Generate clean, publication-grade vector PDF Results figures (Figures 2, 3, and 4)
for the European Radiology manuscript (sn-jnl single-column textwidth = 11.8 cm / 4.65 in).

Design rules:
  - True vector PDF output (pdf.fonttype = 42, zero rasterized text)
  - Designed at journal proportions (figsize width 7.4--7.8 in -> ~0.62x scale in print,
    so 8--9.5 pt figure fonts print at crisp 5.2--6.2 pt native size)
  - Zero redundant suptitles (all titles/descriptions live in LaTeX \caption{})
  - Lowercase bold panel labels (a, b, c, d, ...) matching Figure 1
  - 100% human-readable clinical method and feature names (zero raw Python variable names,
    zero internal nicknames, zero novel-DL models)

Outputs in manuscript_esr/figures/:
  - Fig2_Benchmark_Performance.pdf
  - Fig3_Calibration_Budget_and_SegRobustness.pdf
  - Fig4_Explainability_SHAP_and_Cases.pdf
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import ndimage

warnings.filterwarnings("ignore")

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP = os.environ.get("FAZEKAS_PREP_DIR", "./data/Fazekas_prep")
AUD = os.environ.get("FAZEKAS_AUDIT_DIR", os.path.join(PROJ, "outputs", "evaluation"))
OUT_DIR = os.environ.get("FAZEKAS_FIG_DIR", os.path.join(PROJ, "outputs", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

from explainable_fazekas.feature_extraction import (
    PV_FEATURES_43,
    DW_FEATURES_43,
    PV_SIGNS_43,
    DW_SIGNS_43,
    add_derived_geometric_ratios,
    prepare_design_matrix,
)
from explainable_fazekas.ordinal_model import (
    fit_predict_sign_constrained_ppo as fit_predict_ppo_mono_full,
    standardize_train_test,
)
from explainable_fazekas.calibration import (
    LOO_LAMBDA_GRID as LOO_GRID,
    apply_logit_shift as apply_delta,
    qwk_score,
)

EXTRA5 = ["pv_ext_ml", "pv_ext_frac", "pv_irreg", "dw_bridge", "dw_cluster_frac"]
COHORTS = ("ADNI", "ONDRI", "UKB", "CONP")
CANONICAL_ORDER = {
    "pv": [
        "F1_VolCutoff_Comp", "F2_MorphRule_Engine", "F3_Radiomics_ElasticNet",
        "Std3D_DenseNet121", "Std3D_ResNet18", "Std3D_Swin3D_T", "Ours_v5B_NoAtrophy_PV",
    ],
    "dw": [
        "F1_VolCutoff_Comp", "F2_MorphRule_Engine", "F3_Radiomics_ElasticNet",
        "Std3D_DenseNet121", "Std3D_ResNet18", "Std3D_Swin3D_T", "Ours_v4_E5_1SE",
    ],
}


def clean_fit_transform(X_tr, X_te):
    ztr, zte, _, _ = standardize_train_test(X_tr, X_te)
    return ztr, zte


def subject_of(sid: str) -> str:
    return sid.split("-time")[0] if "-time" in sid else sid.split("_ses")[0] if "_ses" in sid else sid.rsplit("_time", 1)[0]

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.75,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

NAVY   = "#0F172A"
SLATE  = "#334155"
MUTED  = "#64748B"
BORDER = "#CBD5E1"
BLUE   = "#1D4ED8"
SKY    = "#60A5FA"
TEAL   = "#0D9488"
GREEN  = "#047857"
ORANGE = "#D97706"
RED    = "#BE123C"
VIOLET = "#6D28D9"

CLEAN_METHOD = {
    "F1_VolCutoff_Comp":       "Volumetric cutoff",
    "F2_MorphRule_Engine":     "Clinical rule tree",
    "F3_Radiomics_ElasticNet": "IBSI 3D radiomics",
    "Std3D_DenseNet121":       "3D DenseNet-121",
    "Std3D_ResNet18":          "3D ResNet-18",
    "Std3D_Swin3D_T":          "3D Swin-T",
    "Ours_v5B_NoAtrophy_PV":   "Proposed geometric model",
    "Ours_v4_E5_1SE":          "Proposed geometric model",
}

FEAT_CLINICAL = {
    "pv_min_hemi_local_thick": "Min-hemi local rim thick.",
    "pv_local_thick_mm":       "Covered-wall local thick.",
    "pv_att_local_thick_mm":   "Attached local rim thick.",
    "pv_thick_eff_mm":         "Whole-wall eff. thick.",
    "pv_att_thick_eff_mm":     "Attached eff. rim thick.",
    "pv_wall_cov_5mm":         "5-mm wall coverage",
    "pv_wall_dist_p50":        "Wall-to-lesion med. dist.",
    "pv_min_hemi_ml":          "Min-hemi PV volume",
    "pv_ml":                   "Total PV volume",
    "pv_frac_brain":           "PV / brain volume ratio",
    "pv_slices":               "PV axial slice span",
    "pv_n_large":              "Large PV count (\u22651 mL)",
    "pv_largest_ml":           "Largest PV lesion vol.",
    "pv_top3_frac":            "Top-3 PV lesion share",
    "pv_shell_0_3_frac":       "Inner 0-3 mm shell share",
    "pv_shell_3_6_frac":       "Mid 3-6 mm shell share",
    "pv_shell_6_10_frac":      "Outer 6-10 mm shell share",
    "pv_2d_vent_norm":         "2D PV area / sqrt(S_vent)",
    "pv_2d_brain_norm":        "Norm. 2D PV slice area",
    "pv_max_slice_cm2":        "Peak 2D PV slice area",
    "pv_reach_max_mm":         "Max attached radial reach",
    "pv_attached_ml":          "Attached lesion volume",
    "pv_ext_ml":               "Deep extension vol. (>10 mm)",
    "pv_ext_frac":             "Deep extension fraction",
    "att_d_p90":               "Attached p90 radial reach",
    "att_d_spread":            "3D radial thickness spread",
    "att_beyond_12mm_ml":      "Attached vol. >12 mm",
    "pv_ant_reach_p90":        "Frontal-horn p90 reach",
    "pv_post_reach_p90":       "Occipital-horn p90 reach",
    "pv_peak_slice_spread":    "Peak-slice radial spread",
    "pv_lr_asym":              "L-R PV asymmetry guard",
    "wml_slices":              "WMH axial slice span",
    "wml_top3_frac":           "Top-3 WMH lesion share",
    "wml_n_medium":            "Medium WMH count",
    "wml_n_large":             "Large WMH count (\u22651 mL)",
    "wml_largest_ml":          "Largest WMH lesion vol.",
    "wml_ml":                  "Total WMH volume",
    "wml_frac_brain":          "Total WMH / brain ratio",
    "wml_dist_p50":            "Median WMH vent. dist.",
    "brain_ml":                "Intracranial vol. guard",
    "infra_wml_frac":          "Infratentorial guard",
    "of_artifact_ml":          "Orbitofrontal guard",
    "dw_att_frac":             "PV-connected DW share",
    "dw_ml":                   "Total DW volume",
    "dw_frac_brain":           "DW / brain volume ratio",
    "dw_largest_ml":           "Largest DW lesion vol.",
    "dw_n_medium":             "Medium DW count (0.05-1 mL)",
    "dw_n_large":              "Large DW count (\u22651 mL)",
    "dw_ncomp":                "Total 3D DW lesion count",
    "dw_n_small":              "Punctate DW count (<0.05 mL)",
    "dw_top3_frac":            "Top-3 DW lesion share",
    "dw_slices":               "DW axial slice span",
    "dw_bridge":               "Gap-bridging ratio",
    "dw_cluster_frac":         "Clustered DW vol. share",
    "sep_dw_ml":               "Separate-deep volume",
    "sep_dw_largest_ml":       "Largest sep.-DW lesion",
    "sep_dw_n_large":          "Large sep.-DW count",
    "sep_dw_cluster_frac":     "Clustered sep.-DW share",
    "cs_dw_ml":                "Centrum semiovale DW vol.",
    "cs_dw_vol_cbrt":          "Centrum semiovale (vol.)^(1/3)",
    "dw_lr_asym":              "L-R DW asymmetry guard",
    "dw_bilat_largest_ml":     "2nd-hemi largest DW lesion",
    "sep_dw_bilat_largest_ml": "2nd-hemi largest sep.-DW",
    "dw_cortical_frac":        "Cortical-margin guard (<=6 mm)",
    "dw_bdist_p10":            "p10 depth from cortex",
    "dw_big_med_bdist":        "Largest lesion cortex depth",
    "dw_max_slice_cm2":        "Peak 2D DW slice area",
    "dw_max_diam_mm":          "Max 2D DW diameter",
    "dw_diam_brain_norm":      "Norm. 2D DW diameter",
    "dw_2d_brain_norm":        "Norm. 2D DW slice area",
    "dw_vol_brain_cbrt":       "Cube-root DW / brain ratio",
    "dw_largest_diam3d_norm":  "Norm. largest 3D diameter",
    "dw_bilat_diam3d_norm":    "Norm. 2nd-hemi 3D diameter",
    "dw_mean_comp_diam3d":     "Mean 3D component diameter",
    "dw_2d_compact":           "2D axial sheet compactness",
    "dw_share_wml":            "DW / total WMH ratio",
    "dw_cs_share_wml":         "Centrum semiovale share",
    "dw_2d_share":             "2D DW / (DW + PV) share",
    "dw_over_pv_thick":        "Max DW diam. / PV thick.",
}


def sig_stars(q):
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


BENCHMARK_SPECS = [
    ("F1_VolCutoff_Comp",       "VolCutoff",   "Volumetric cutoff",  "#64748B", "s", "--"),
    ("F2_MorphRule_Engine",     "RuleTree",    "Clinical rule tree", "#D97706", "D", "-."),
    ("F3_Radiomics_ElasticNet", "Radiomics",   "IBSI 3D radiomics",  "#E11D48", "^", "-."),
    ("Std3D_DenseNet121",       "DenseNet121", "3D DenseNet-121",    "#C084FC", "P", ":"),
    ("Std3D_ResNet18",          "ResNet18",    "3D ResNet-18",       "#8B5CF6", "X", ":"),
    ("Std3D_Swin3D_T",          "Swin3D",      "3D Swin-T",          "#5B21B6", "v", ":"),
]


# =============================================================================
# FIGURE 2: BENCHMARK PERFORMANCE (a, b: Overall + 95% CIs; c, d: Per-Hospital)
# =============================================================================
def make_fig2_benchmark(ci_df, pair_df, summ):
    fig = plt.figure(figsize=(7.6, 6.55))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.18, 1.0],
        hspace=0.58, wspace=0.22, left=0.25, right=0.98, top=0.935, bottom=0.095,
    )

    # Top row (a, b): Overall CCNA 5-fold, External Zero-Shot, External 10-Scan LOO QWK with 95% CIs
    row0_y1 = 0.935
    for col_i, (head, ptag, hname, ref_id) in enumerate([
        ("pv", "a", "PVWMH", "Ours_v5B_NoAtrophy_PV"),
        ("dw", "b", "DWML",  "Ours_v4_E5_1SE"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        row0_y1 = ax.get_position().y1
        ord_m = CANONICAL_ORDER[head]
        sub = ci_df[ci_df["head"] == head].set_index("model_id").loc[ord_m]
        p_df = pair_df[(pair_df["head"] == head) & (pair_df["ref_model"] == ref_id)].set_index("cmp_model")

        n = len(ord_m)
        y = np.arange(n)[::-1]  # 6,5,4 = Feature/Rule; 3,2,1 = 3D DL; 0 = Proposed
        h = 0.25

        # Visual family bands & dividers distinguishing Feature/Rule vs. 3D Deep Learning vs. Proposed
        ax.axhspan(0.5, 3.5, color="#FAF5FF", alpha=0.90, zorder=0)
        ax.axhspan(-0.5, 0.5, color="#EFF6FF", alpha=0.90, zorder=0)
        ax.axhline(3.5, color="#CBD5E1", ls="--", lw=0.75, zorder=1)
        ax.axhline(0.5, color="#CBD5E1", ls="--", lw=0.75, zorder=1)

        specs = [
            ("ccna_qwk", "ccna_qwk_lo", "ccna_qwk_hi", +h, "#93C5FD", "CCNA 5-fold CV"),
            ("ood_zero", "ood_zero_lo", "ood_zero_hi", 0.0, "#FBBF24", "External zero-shot (k = 0)"),
            ("ood_loo",  "ood_loo_lo",  "ood_loo_hi",  -h, BLUE,       "External 10-scan LOO (k = 10)"),
        ]
        for vcol, lcol, hcol, dy, col, lbl in specs:
            vals = sub[vcol].values
            elo = np.maximum(vals - sub[lcol].values, 0.0)
            ehi = np.maximum(sub[hcol].values - vals, 0.0)
            ax.barh(y + dy, vals, height=h * 0.88, color=col, alpha=0.93, label=lbl, zorder=3)
            ax.errorbar(vals, y + dy, xerr=[elo, ehi], fmt="none", ecolor=NAVY, elinewidth=0.75, capsize=1.6, zorder=4)

        ax.axvline(float(sub.loc[ref_id, "ood_loo"]), color=BLUE, ls=":", lw=0.95, alpha=0.7, zorder=2)

        for yi, mid in zip(y, ord_m):
            r = sub.loc[mid]
            l_hi = max(float(r["ood_loo_hi"]), float(r["ood_loo"]))
            st = ""
            if mid in p_df.index and float(p_df.loc[mid, "d_ood_loo"]) > 0:
                st = sig_stars(float(p_df.loc[mid, "q_loo_boot"]))
            txt = f"{r['ood_loo']:.3f}{st}"
            ax.text(
                l_hi + 0.012, yi - h, txt, va="center", ha="left",
                fontsize=6.3, fontweight="bold" if mid.startswith("Ours_") else "normal",
                color=BLUE if mid.startswith("Ours_") else SLATE,
            )

        ax.set_yticks(y)
        if col_i == 0:
            ax.set_yticklabels([CLEAN_METHOD[m] for m in ord_m], fontsize=7.2)
            for tick, mid in zip(ax.get_yticklabels(), ord_m):
                if mid.startswith("Ours_"):
                    tick.set_fontweight("bold"); tick.set_color(BLUE)
                elif mid.startswith("Std3D_"):
                    tick.set_color("#4C1D95")
                else:
                    tick.set_color(NAVY)
            # Family group brackets on the far left margin
            trans_bl = ax.get_yaxis_transform()
            for y_lo, y_hi, grp_lbl, grp_col in [
                (3.7, 6.3, "Feature / Rule", SLATE),
                (0.7, 3.3, "3D Deep Learning", "#5B21B6"),
            ]:
                ax.plot([-0.63, -0.60, -0.60, -0.63], [y_lo, y_lo, y_hi, y_hi],
                        transform=trans_bl, color=grp_col, lw=0.85, clip_on=False)
                ax.text(-0.66, 0.5 * (y_lo + y_hi), grp_lbl, transform=trans_bl,
                        rotation=90, ha="center", va="center", fontsize=6.4,
                        fontweight="bold", color=grp_col, clip_on=False)
        else:
            ax.set_yticklabels([])

        ax.set_xlim(0.10, 1.04)
        ax.set_ylim(-0.58, n - 0.42)
        ax.set_xlabel("Quadratic weighted kappa (QWK)", fontsize=7.4, color=NAVY)
        ax.text(
            0.5, -0.20, f"({ptag}) {hname} — Overall agreement",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=NAVY, clip_on=False,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.22, zorder=0)
        if col_i == 0:
            handles, labels = ax.get_legend_handles_labels()

    # Legend snugly ABOVE Row 1 (a, b)
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.61, row0_y1 + 0.010),
        ncol=3, fontsize=7.1, frameon=True, facecolor="white", edgecolor=BORDER,
    )

    # Bottom row (c, d): Per-Hospital External 10-Scan LOO QWK across ADNI, ONDRI, UKB, CONP
    cohs = ["ADNI", "ONDRI", "UKB", "CONP"]
    row1_y1 = 0.40

    for col_i, (head, ptag, hname, prop_id) in enumerate([
        ("pv", "c", "PVWMH — External cohorts (k = 10)", "Ours_v5B_NoAtrophy_PV"),
        ("dw", "d", "DWML — External cohorts (k = 10)",  "Ours_v4_E5_1SE"),
    ]):
        ax = fig.add_subplot(gs[1, col_i])
        row1_y1 = ax.get_position().y1
        sub = summ[summ["head"] == head].set_index("model_id")
        models_here = [(m, lb, c) for m, _, lb, c, _, _ in BENCHMARK_SPECS] + [(prop_id, "Proposed geometric model", BLUE)]
        x = np.arange(len(cohs))
        # Subtle visual spacing separating Feature/Rule (0..2), 3D DL (3..5), and Proposed (6)
        slot_pos = np.array([-3.25, -2.25, -1.25, -0.05, 0.95, 1.95, 3.15]) * 0.112
        bar_w = 0.098
        for mi, (mid, lbl, col) in enumerate(models_here):
            vals = [float(sub.loc[mid, f"loo_{co}"]) for co in cohs]
            bars = ax.bar(x + slot_pos[mi], vals, width=bar_w, color=col, alpha=0.92, label=lbl, zorder=3)
            if mid == prop_id:
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0, v + 0.018, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=BLUE,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(["ADNI\n(n=47)", "ONDRI\n(n=73)", "UKB\n(n=100)", "CONP\n(n=27)"], fontsize=7.0, color=NAVY)
        ax.set_ylim(0.0, 1.12)
        if col_i == 0:
            ax.set_ylabel("External 10-scan LOO QWK", fontsize=7.4, color=NAVY)
        ax.text(
            0.5, -0.24, f"({ptag}) {hname}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.1, fontweight="bold", color=NAVY, clip_on=False,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.22, zorder=0)
        if col_i == 0:
            h2, l2 = ax.get_legend_handles_labels()

    # Legend snugly ABOVE Row 2 (c, d)
    fig.legend(
        h2, l2, loc="lower center", bbox_to_anchor=(0.61, row1_y1 + 0.010),
        ncol=4, fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER,
        columnspacing=1.0, handlelength=1.3,
    )

    out_pdf = os.path.join(OUT_DIR, "Fig2_Benchmark_Performance.pdf")
    fig.savefig(out_pdf, dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", out_pdf)


# =============================================================================
# FIGURE 3: RELIABILITY (ALL 7 @ k=10), CALIBRATION BUDGET (ALL 7), & UKB SEG SWAP
# =============================================================================
def compute_capped_loo_budget():
    """Exact subject-disjoint LOO budget curve (k=0..30) across ALL 7 models."""
    cache_csv = os.path.join(AUD, "canonical_loo_budget_capped.csv")
    if os.path.exists(cache_csv):
        cached = pd.read_csv(cache_csv)
        if cached["mtag"].nunique() == 7:
            return cached
    o = pd.read_csv(os.path.join(PREP, "OOD_index.csv")).drop_duplicates("id").set_index("id")
    o["coh"] = o["cohort"].replace({"other": "CONP"})
    o = o.loc[sorted(o.index)]
    SUBJ = np.array([subject_of(k) for k in o.index])
    coh_arr = o["coh"].values

    pv_p = pd.read_csv(os.path.join(AUD, "pv_noatrophy_ood_probs.csv")).set_index("id").loc[o.index]
    dw_p = pd.read_csv(os.path.join(AUD, "dw_1se_ood_probs.csv")).set_index("id").loc[o.index]
    all_p = pd.read_csv(os.path.join(AUD, "esr_ood_probs.csv"))
    dl_p = pd.read_csv(os.path.join(AUD, "std_dl_ood_probs.csv"))

    C_VEC = np.array([0.0, 1.0, 2.0])

    def fit_d(L, y, lam):
        d = np.zeros(L.shape[:-2], dtype=np.float64)
        ysum = y.sum(axis=-1)
        for _ in range(7):
            s = L + d[..., None, None] * C_VEC
            s -= s.max(axis=-1, keepdims=True)
            e = np.exp(s)
            q = e / e.sum(axis=-1, keepdims=True)
            ec = (q * C_VEC).sum(axis=-1)
            vc = (q * (C_VEC ** 2)).sum(axis=-1) - ec ** 2
            d -= (ec.sum(axis=-1) - ysum + 2.0 * lam * d) / np.maximum(vc.sum(axis=-1) + 2.0 * lam, 1e-12)
        return d

    draws_10 = {co: [] for co in COHORTS}
    id2i = {k: i for i, k in enumerate(o.index)}
    for _, r in pd.read_csv(os.path.join(PROJ, "runs/strict10/calibration/draws.csv")).iterrows():
        cal = np.array([id2i[x] for x in r["cal_ids"].split(";")])
        pos = np.where(coh_arr == r["cohort"])[0]
        draws_10[r["cohort"]].append((cal, pos[~np.isin(SUBJ[pos], list(set(SUBJ[cal])))]))

    def get_arrays(head, mid):
        src = dl_p if mid.startswith("Std3D_") else all_p
        df_m = src[(src["head"] == head) & (src["model_id"] == mid)].set_index("id").loc[o.index]
        return df_m[["p0_raw", "p1_raw", "p2_raw"]].values, df_m[["p0", "p1", "p2"]].values

    ks = [0, 5, 10, 15, 20, 30]
    rows = []
    for head, y_col, prop_df in [("pv", "pv", pv_p), ("dw", "dw", dw_p)]:
        models = [("Proposed", prop_df[["p0_raw", "p1_raw", "p2_raw"]].values, prop_df[["p0", "p1", "p2"]].values)]
        for mid, mtag, _, _, _, _ in BENCHMARK_SPECS:
            pr, pt = get_arrays(head, mid)
            models.append((mtag, pr, pt))

        y = o[y_col].values.astype(int)
        for k in ks:
            coh_draws = {}
            for ci, co in enumerate(COHORTS):
                pos = np.where(coh_arr == co)[0]
                if k in (0, 10):
                    coh_draws[co] = draws_10[co]
                else:
                    u_sub = np.unique(SUBJ[pos])
                    k_cap = min(k, max(len(u_sub) // 2, 5))
                    rng = np.random.default_rng(1000 + 37 * ci + k)
                    dl = []
                    for _ in range(200):
                        perm_s = rng.permutation(u_sub)
                        cal_l, cal_s = [], set()
                        for s in perm_s:
                            if len(cal_s) >= k_cap:
                                break
                            cal_l.append(int(rng.choice(pos[SUBJ[pos] == s])))
                            cal_s.add(s)
                        dl.append((np.array(cal_l, int), pos[~np.isin(SUBJ[pos], list(cal_s))]))
                    coh_draws[co] = dl
            for mtag, Pr, Pt in models:
                cm = {}
                for co in COHORTS:
                    if k == 0:
                        cm[co] = float(np.mean([qwk_score(y[te], Pr[te].argmax(1)) for _, te in coh_draws[co]]))
                    else:
                        cal_mat = np.array([cal for cal, _ in coh_draws[co]])
                        kc = cal_mat.shape[1]
                        Lf = np.log(np.clip(Pt[cal_mat], 1e-12, 1.0))
                        yc = y[cal_mat]
                        eye_m = ~np.eye(kc, dtype=bool)
                        Ll = np.stack([Lf[:, eye_m[i], :] for i in range(kc)], axis=1)
                        yl = np.stack([yc[:, eye_m[i]] for i in range(kc)], axis=1)
                        nlls = []
                        for lam in LOO_GRID:
                            di = fit_d(Ll, yl, lam)
                            sv = Lf + di[:, :, None] * C_VEC
                            sv -= sv.max(axis=-1, keepdims=True)
                            qv = np.exp(sv); qv /= qv.sum(axis=-1, keepdims=True)
                            p_true = np.take_along_axis(qv, yc[:, :, None], axis=-1)[..., 0]
                            nlls.append(-np.sum(np.log(np.clip(p_true, 1e-12, 1.0)), axis=1))
                        best_idx = np.argmin(np.stack(nlls, axis=0), axis=0)
                        d_all = np.stack([fit_d(Lf, yc, lam) for lam in LOO_GRID], axis=0)
                        d_best = d_all[best_idx, np.arange(len(cal_mat))]
                        cm[co] = float(np.mean([
                            qwk_score(y[te], apply_delta(Pt[te], float(d_best[di])).argmax(1))
                            for di, (_, te) in enumerate(coh_draws[co])
                        ]))
                rows.append(dict(head=head, mtag=mtag, k=k, ood_mean=float(np.mean(list(cm.values()))), **cm))
    bdf_out = pd.DataFrame(rows)
    bdf_out.to_csv(cache_csv, index=False)
    for (h, mt), g in bdf_out.groupby(["head", "mtag"], sort=False):
        print(f"Budget {h} {mt:11s}: " + " | ".join([f"k={int(r.k)}:{r.ood_mean:.3f}" for _, r in g.iterrows()]))
    return bdf_out


def make_fig3_calibration_budget_seg(cal_df, stats_json, seg_df):
    bdf = compute_capped_loo_budget()

    fig = plt.figure(figsize=(7.6, 5.35))
    gs = gridspec.GridSpec(
        2, 2, height_ratios=[1.04, 0.96],
        hspace=0.48, wspace=0.26, left=0.09, right=0.98, top=0.895, bottom=0.11,
    )

    # Row 1 (a, b): Local Calibration Sample-Size Curve (k = 0..30) across ALL 7 models
    ks = [0, 5, 10, 15, 20, 30]
    row0_y1 = 0.895
    for col_i, (head, ptag, hname) in enumerate([
        ("pv", "a", "PVWMH — Local calibration sample size"),
        ("dw", "b", "DWML — Local calibration sample size"),
    ]):
        ax = fig.add_subplot(gs[0, col_i])
        row0_y1 = ax.get_position().y1
        for _, mtag, lbl, col, mk, ls in BENCHMARK_SPECS:
            s = bdf[(bdf["head"] == head) & (bdf["mtag"] == mtag)].set_index("k").loc[ks]
            ax.plot(ks, s["ood_mean"], color=col, marker=mk, ls=ls, lw=1.15, ms=3.8, alpha=0.88, label=lbl, zorder=3)
        sp = bdf[(bdf["head"] == head) & (bdf["mtag"] == "Proposed")].set_index("k").loc[ks]
        ax.plot(ks, sp["ood_mean"], color=BLUE, marker="o", ls="-", lw=1.75, ms=4.5, label="Proposed geometric model", zorder=6)

        ax.axvline(10, color=TEAL, ls=":", lw=1.0)
        ax.text(10.6, 0.30 if head == "pv" else 0.42, "k = 10", fontsize=6.6, fontweight="bold", color=TEAL)
        ax.set_xticks(ks)
        ax.set_xlim(-1.0, 31.5)
        ax.set_ylim(0.27 if head == "pv" else 0.40, 0.77 if head == "pv" else 0.80)
        ax.set_xlabel("Local hospital calibration scans (k)", fontsize=7.3, color=NAVY)
        if col_i == 0:
            ax.set_ylabel("4-site mean external QWK", fontsize=7.3, color=NAVY)
            h_top, l_top = ax.get_legend_handles_labels()
        ax.text(
            0.5, -0.23, f"({ptag}) {hname}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=8.0, fontweight="bold", color=NAVY, clip_on=False,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22)

    # Shared Legend snugly ABOVE Row 1 covering all 7 models in (a, b)
    fig.legend(
        h_top, l_top, loc="lower center", bbox_to_anchor=(0.535, row0_y1 + 0.014),
        ncol=4, fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER,
        columnspacing=1.05, handlelength=1.8,
    )

    # Row 2 (c, spanning both columns): Upstream WMH Segmentation-Backbone Sensitivity on UKB (n=100)
    ax3 = fig.add_subplot(gs[1, :])
    p3 = ax3.get_position()
    ax3.set_position([0.26, p3.y0, 0.72, p3.height])
    m_order = [
        ("pv", "F2_MorphRule_Engine",     "PVWMH — Clinical rule tree",      "#D97706"),
        ("dw", "F2_MorphRule_Engine",     "DWML — Clinical rule tree",       "#D97706"),
        ("dw", "F3_Radiomics_ElasticNet", "DWML — IBSI 3D radiomics",        "#E11D48"),
        ("dw", "Ours_v4_E5_1SE",          "DWML — Proposed geometric model", BLUE),
        ("pv", "F3_Radiomics_ElasticNet", "PVWMH — IBSI 3D radiomics",       "#E11D48"),
        ("pv", "Ours_v5B_NoAtrophy_PV",   "PVWMH — Proposed geometric model", BLUE),
        ("dw", "F1_VolCutoff_Comp",       "DWML — Volumetric cutoff",        "#64748B"),
        ("pv", "F1_VolCutoff_Comp",       "PVWMH — Volumetric cutoff",       "#64748B"),
    ]
    y3 = np.arange(len(m_order))[::-1]
    abs_d, raw_d, lbls3, cols3 = [], [], [], []
    for h, mid, lb, col in m_order:
        r = seg_df[(seg_df["head"] == h) & (seg_df["model_id"] == mid)].iloc[0]
        dv = float(r["d_ukb_d1"])
        abs_d.append(abs(dv))
        raw_d.append(dv)
        lbls3.append(lb)
        cols3.append(col)

    ax3.barh(y3, abs_d, height=0.62, color=cols3, alpha=0.90, zorder=3)
    for yi, av, rv, col in zip(y3, abs_d, raw_d, cols3):
        s_rv = "0.000" if abs(rv) < 5e-4 else f"{rv:+.3f}"
        ax3.text(av + 0.0008, yi, f"{av:.3f} ({s_rv})", va="center", ha="left",
                 fontsize=6.5, fontweight="bold" if col == BLUE else "normal",
                 color=BLUE if col == BLUE else SLATE)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(lbls3, fontsize=7.0)
    for tick, col in zip(ax3.get_yticklabels(), cols3):
        if col == BLUE:
            tick.set_fontweight("bold"); tick.set_color(BLUE)
        else:
            tick.set_color(NAVY)
    ax3.set_xlim(0.0, 0.041)
    ax3.set_xlabel("|Change in UK Biobank QWK| upon replacing upstream WMH segmentation model (lower = more robust)", fontsize=7.2, color=NAVY)
    ax3.text(
        0.38, -0.24, "(c) Upstream WMH segmentation-backbone sensitivity on UK Biobank (n = 100, median 3D mask Dice = 0.909)",
        transform=ax3.transAxes, ha="center", va="top",
        fontsize=8.0, fontweight="bold", color=NAVY, clip_on=False,
    )
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="x", alpha=0.22, zorder=0)

    out_pdf = os.path.join(OUT_DIR, "Fig3_Calibration_Budget_and_SegRobustness.pdf")
    fig.savefig(out_pdf, dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", out_pdf)


# =============================================================================
# FIGURE 4: GLOBAL LinearSHAP RANKINGS (a, b) + 4 EXTERNAL PATIENT AUDITS (c-f)
# =============================================================================
def make_fig4_explainability():
    c = pd.read_csv(os.path.join(PREP, "CCNA_index.csv")).set_index("id")
    o = pd.read_csv(os.path.join(PREP, "OOD_index.csv")).drop_duplicates("id").set_index("id")
    o["coh"] = o["cohort"].replace({"other": "CONP"})
    ex = pd.read_csv(os.path.join(PROJ, "runs/strict10/extra_features.csv")).drop_duplicates("id").set_index("id")
    pf = pd.read_csv(os.path.join(PROJ, "runs/pub_v1/features_all.csv")).drop_duplicates("id").set_index("id")
    pf_cols = [col for col in pf.columns if col not in ("id", "set")]

    c_full = add_derived_geometric_ratios(c.join(ex[list(EXTRA5)]).join(pf[pf_cols]))
    o_full = add_derived_geometric_ratios(o.join(ex[list(EXTRA5)]).join(pf[pf_cols]))

    pv_cols = list(PV_FEATURES_43)
    Xc_pv, Xo_pv = prepare_design_matrix(c_full, pv_cols), prepare_design_matrix(o_full, pv_cols)
    Po_pv, info_pv = fit_predict_ppo_mono_full(
        Xc_pv, c_full["pv_raw"].values.astype(int), Xo_pv, pv_cols,
        PV_SIGNS_43, lam_s=5.0, ratio=10.0, enforce_signs=True,
    )
    Zc_pv, Zo_pv = clean_fit_transform(Xc_pv, Xo_pv)

    dw_cols = list(DW_FEATURES_43)
    Xc_dw, Xo_dw = prepare_design_matrix(c_full, dw_cols), prepare_design_matrix(o_full, dw_cols)
    Po_dw, info_dw = fit_predict_ppo_mono_full(
        Xc_dw, c_full["dw_raw"].values.astype(int), Xo_dw, dw_cols,
        DW_SIGNS_43, lam_s=500.0, ratio=0.25, enforce_signs=True,
    )
    Zc_dw, Zo_dw = clean_fit_transform(Xc_dw, Xo_dw)

    W_IN, H_IN = 8.00, 7.75
    fig = plt.figure(figsize=(W_IN, H_IN))

    def add_box_in(x_in, y_in, w_in, h_in):
        return fig.add_axes([x_in / W_IN, y_in / H_IN, w_in / W_IN, h_in / H_IN])

    col_centers_x = [1.96 / W_IN, 6.04 / W_IN]

    # Row 1 (a, b): Top-8 Global Mean |LinearSHAP| across Hurdles h1 (Grade >= 2) & h2 (Grade 3 | >= 2)
    top_boxes = [
        (1.40, 5.25, 2.47, 2.08),
        (5.56, 5.25, 2.39, 2.08),
    ]
    for col_i, (ptag, htitle, cols, Zc, info) in enumerate([
        ("a", "PVWMH \u2014 Global feature importance", pv_cols, Zc_pv, info_pv),
        ("b", "DWML \u2014 Global feature importance",  dw_cols, Zc_dw, info_dw),
    ]):
        ax = add_box_in(*top_boxes[col_i])

        zm = Zc.mean(0)
        s1 = np.abs((Zc - zm) * np.asarray(info["w1"], float)).mean(0)
        s2 = np.abs((Zc - zm) * np.asarray(info["w2"], float)).mean(0)
        top_idx = np.argsort(np.maximum(s1, s2))[::-1][:8][::-1]

        y = np.arange(len(top_idx))
        h = 0.35
        ax.barh(y + h / 2, s1[top_idx], height=h * 0.92, color="#60A5FA", label="Hurdle $h_1$ (Grade $\\geq$ 2)", zorder=3)
        ax.barh(y - h / 2, s2[top_idx], height=h * 0.92, color=BLUE,      label="Hurdle $h_2$ (Grade 3 | $\\geq$ 2)", zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([FEAT_CLINICAL.get(cols[j], cols[j]) for j in top_idx], fontsize=6.5, color=NAVY)
        ax.set_xlabel("Mean |LinearSHAP| (log-odds)", fontsize=7.0, color=NAVY)
        fig.text(
            col_centers_x[col_i], 4.86 / H_IN, f"({ptag}) {htitle}",
            ha="center", va="top", fontsize=8.0, fontweight="bold", color=NAVY,
        )
        if col_i == 0:
            h_hurdle, l_hurdle = ax.get_legend_handles_labels()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.22, zorder=0)

    # Legend snugly ABOVE Row 1 (a, b)
    fig.legend(
        h_hurdle, l_hurdle, loc="lower center", bbox_to_anchor=(0.52, 7.41 / H_IN),
        ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor=BORDER,
    )

    # Rows 2 & 3 (c, d, e, f): 4 External Patient Audits (Enlarged Square FLAIR + Exact LinearSHAP Waterfall)
    cases = [
        dict(
            ptag="c", title="External ONDRI \u2014 PVWMH Grade 2 halo",
            sid="sub-OND01TWH1001_ses-01SE01MR_run-1_FLAIR_time0",
            head="pv", hurdle=2,
            cols=pv_cols, Zc=Zc_pv, Zo=Zo_pv, Po=Po_pv, info=info_pv,
        ),
        dict(
            ptag="d", title="External 1-mm UKB \u2014 PVWMH Grade 3",
            sid="UKB_1292530_T2_FLAIR_time2",
            head="pv", hurdle=2,
            cols=pv_cols, Zc=Zc_pv, Zo=Zo_pv, Po=Po_pv, info=info_pv,
        ),
        dict(
            ptag="e", title="External ONDRI \u2014 Right frontal infarct guard",
            sid="sub-OND01SMH5003_ses-01SE01MR_run-1_FLAIR_time0",
            head="dw", hurdle=1,
            cols=dw_cols, Zc=Zc_dw, Zo=Zo_dw, Po=Po_dw, info=info_dw,
        ),
        dict(
            ptag="f", title="External 1-mm UKB \u2014 Confluent DWML Grade 3",
            sid="UKB_4843495_T2_FLAIR_time3",
            head="dw", hurdle=2,
            cols=dw_cols, Zc=Zc_dw, Zo=Zo_dw, Po=Po_dw, info=info_dw,
        ),
    ]

    o_idx_list = list(o_full.index)
    g_names = ["Gr 0-1", "Gr 2", "Gr 3"]

    mri_side_in = 1.48
    wf_w_in = 1.18
    col_mri_x = [0.05, 4.13]
    col_wf_x  = [2.69, 6.77]
    row_y_bot = [2.73, 0.55]
    row_sub_y = [2.37, 0.19]

    for ci, cs in enumerate(cases):
        r_idx = ci // 2
        c_idx = ci % 2
        ax_mri = add_box_in(col_mri_x[c_idx], row_y_bot[r_idx], mri_side_in, mri_side_in)
        ax_wf  = add_box_in(col_wf_x[c_idx],  row_y_bot[r_idx], wf_w_in,     mri_side_in)

        fig.text(
            col_centers_x[c_idx], row_sub_y[r_idx] / H_IN,
            f"({cs['ptag']}) {cs['title']}",
            ha="center", va="top", fontsize=7.9, fontweight="bold", color=NAVY,
        )

        sid = cs["sid"]
        oi = o_idx_list.index(sid)
        y_true = int(o_full.loc[sid, cs["head"]])
        probs = cs["Po"][oi]
        y_pred = int(np.argmax(probs))

        z = np.load(os.path.join(PREP, "OOD", f"{sid}.npz"))
        img = z["img"].astype(np.float32)
        brain = z["brain"] > 0
        wml = (z["wml"] > 0) & brain
        vd = z["vdist"].astype(np.float32)
        vent = (vd == 0.0) & brain

        score_sl = (wml & (vd <= 10.0)).sum((1, 2)) + 0.15 * vent.sum((1, 2)) if cs["head"] == "pv" else (wml & (vd > 10.0)).sum((1, 2))
        z_sl = int(np.argmax(score_sl)) if score_sl.max() > 0 else img.shape[0] // 2

        sl_img, sl_br, sl_wml = img[z_sl], brain[z_sl], wml[z_sl]
        sl_pv, sl_dw, sl_vent = sl_wml & (vd[z_sl] <= 10.0), sl_wml & (vd[z_sl] > 10.0), vent[z_sl]

        ys_b, xs_b = np.nonzero(sl_br)
        pad = 4
        y0, y1 = max(0, int(ys_b.min()) - pad), min(sl_img.shape[0], int(ys_b.max()) + pad + 1)
        x0, x1 = max(0, int(xs_b.min()) - pad), min(sl_img.shape[1], int(xs_b.max()) + pad + 1)
        side = max(y1 - y0, x1 - x0)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        y0 = max(0, min(sl_img.shape[0] - side, cy - side // 2))
        x0 = max(0, min(sl_img.shape[1] - side, cx - side // 2))
        y1, x1 = y0 + side, x0 + side

        crop_i = np.flipud(sl_img[y0:y1, x0:x1])
        crop_br = np.flipud(sl_br[y0:y1, x0:x1])
        crop_pv = np.flipud(sl_pv[y0:y1, x0:x1])
        crop_dw = np.flipud(sl_dw[y0:y1, x0:x1])
        crop_v = np.flipud(sl_vent[y0:y1, x0:x1])

        lo_i, hi_i = np.percentile(crop_i[crop_br], [2.0, 99.2])
        norm_i = np.clip((crop_i - lo_i) / max(hi_i - lo_i, 1e-5), 0.0, 1.0)
        norm_i[~crop_br] = 0.03
        rgb = np.stack([norm_i, norm_i, norm_i], axis=-1)
        rgb[crop_v] = 0.20 * rgb[crop_v] + 0.80 * np.array([0.13, 0.72, 0.96])
        rgb[crop_pv] = 0.15 * rgb[crop_pv] + 0.85 * np.array([0.98, 0.45, 0.09])
        rgb[crop_dw] = 0.15 * rgb[crop_dw] + 0.85 * np.array([0.06, 0.73, 0.51])

        ax_mri.imshow(rgb, interpolation="bicubic", aspect="auto")
        ax_mri.set_xticks([]); ax_mri.set_yticks([])
        for sp in ax_mri.spines.values():
            sp.set_edgecolor(SLATE); sp.set_linewidth(0.85)
        ax_mri.set_xlabel(
            f"Ref: {g_names[y_true]} | Pred: {g_names[y_pred]}\nP=({probs[0]:.2f}, {probs[1]:.2f}, {probs[2]:.2f})",
            fontsize=6.1, fontweight="bold", color=GREEN, labelpad=3.0,
        )

        w_vec = np.asarray(cs["info"][f"w{cs['hurdle']}"], dtype=np.float64)
        b_int = float(cs["info"][f"b{cs['hurdle']}"])
        z_mean = cs["Zc"].mean(axis=0)
        base_logit = float(b_int + np.dot(z_mean, w_vec))
        phi = (cs["Zo"][oi] - z_mean) * w_vec
        final_logit = float(base_logit + phi.sum())
        ord_f = np.argsort(np.abs(phi))[::-1][:5]

        top_vals = [float(phi[j]) for j in ord_f]
        rest = float(phi.sum() - sum(top_vals))
        labels_wf = [FEAT_CLINICAL.get(cs["cols"][j], cs["cols"][j]) for j in ord_f] + ["Remaining 38 features"]
        vals_wf = top_vals + [rest]

        yy = np.arange(len(vals_wf))[::-1]
        bars_c = [ "#4F46E5" if v >= 0 else "#E11D48" for v in vals_wf ]
        ax_wf.barh(yy, vals_wf, height=0.60, color=bars_c, alpha=0.90, zorder=3)
        ax_wf.axvline(0.0, color=NAVY, lw=0.8, zorder=4)
        mx_v = max(0.45, max(abs(v) for v in vals_wf))
        for yi, v in zip(yy, vals_wf):
            ax_wf.text(
                v + (0.04 * mx_v if v >= 0 else -0.04 * mx_v), yi, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right",
                fontsize=5.8, fontweight="bold", color="#3730A3" if v >= 0 else "#BE123C",
            )
        ax_wf.set_yticks(yy)
        ax_wf.set_yticklabels(labels_wf, fontsize=5.85, color=NAVY)
        ax_wf.set_xlim(-mx_v * 1.46, mx_v * 1.46)
        hl = "h1" if cs["hurdle"] == 1 else "h2"
        ax_wf.set_xlabel(f"Hurdle {hl} log-odds ({base_logit:+.1f} \u2192 {final_logit:+.1f})", fontsize=6.1, color=NAVY, labelpad=2.5)
        ax_wf.tick_params(axis="x", labelsize=5.8, pad=1.5)
        ax_wf.spines["top"].set_visible(False)
        ax_wf.spines["right"].set_visible(False)
        ax_wf.grid(axis="x", alpha=0.22, zorder=0)

    # Compact color legend bar ABOVE Row 2 (c-f) for complete consistency!
    legend_handles = [
        mpatches.Patch(color=(0.13, 0.72, 0.96), label="Ventricles"),
        mpatches.Patch(color=(0.98, 0.45, 0.09), label="PVWMH (\u2264 10 mm)"),
        mpatches.Patch(color=(0.06, 0.73, 0.51), label="DWML (> 10 mm)"),
        mpatches.Patch(color="#4F46E5", label="Positive severity driver (+\u03c6)"),
        mpatches.Patch(color="#E11D48", label="Protective guard (\u2212\u03c6)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 4.30 / H_IN),
        ncol=5, fontsize=6.3, frameon=True, facecolor="#F8FAFC", edgecolor=BORDER,
        handlelength=1.1, handletextpad=0.45, columnspacing=1.1,
    )

    out_pdf = os.path.join(OUT_DIR, "Fig4_Explainability_SHAP_and_Cases.pdf")
    fig.savefig(out_pdf, dpi=400, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Saved:", out_pdf)


def main():
    summ = pd.read_csv(os.path.join(AUD, "canonical_summary.csv"))
    ci_df = pd.read_csv(os.path.join(AUD, "canonical_metrics_with_ci.csv"))
    pair_df = pd.read_csv(os.path.join(AUD, "canonical_pairwise_tests.csv"))
    cal_df = pd.read_csv(os.path.join(AUD, "canonical_calibration_audit.csv"))
    seg_df = pd.read_csv(os.path.join(AUD, "ukb_seg_sensitivity_summary.csv"))
    with open(os.path.join(AUD, "canonical_stats_full.json"), encoding="utf-8") as f:
        stats_json = json.load(f)

    make_fig2_benchmark(ci_df, pair_df, summ)
    make_fig3_calibration_budget_seg(cal_df, stats_json, seg_df)
    make_fig4_explainability()
    print("All 3 vector PDF Results figures generated successfully!")


if __name__ == "__main__":
    main()
