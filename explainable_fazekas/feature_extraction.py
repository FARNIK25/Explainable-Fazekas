"""Complete 3D/2D intensity-free, atrophy-free geometric feature extraction for PVWMH (43 features)
and DWML (43 features) on the standardized 3.0 x 0.9375 x 0.9375 mm RAS physical grid.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

SPACING_MM = (3.0, 0.9375, 0.9375)  # (dz, dy, dx) in mm
DZ, DY, DX = SPACING_MM
VOX_ML = DZ * DY * DX / 1000.0
PIX_CM2 = DY * DX / 100.0
PV_THRESHOLD_MM = 10.0
ATTACH_TOUCH_MM = 3.0

S26 = np.ones((3, 3, 3), dtype=bool)
S8 = np.ones((3, 3), dtype=bool)
S_INPLANE = np.ones((1, 3, 3), dtype=bool)

# Canonical 43 intensity-free, atrophy-free PVWMH geometric descriptors
PV_FEATURES_43 = [
    "brain_ml", "wml_ml", "wml_frac_brain", "wml_largest_ml", "wml_n_medium",
    "wml_n_large", "wml_top3_frac", "wml_slices", "pv_ml", "pv_frac_brain",
    "pv_largest_ml", "pv_n_large", "pv_top3_frac", "pv_slices", "wml_dist_p50",
    "pv_reach_max_mm", "pv_attached_ml", "pv_ext_ml", "pv_ext_frac", "dw_att_frac",
    "att_d_p90", "att_d_spread", "att_beyond_12mm_ml", "pv_thick_eff_mm",
    "pv_att_thick_eff_mm", "pv_wall_cov_5mm", "pv_wall_dist_p50", "infra_wml_frac",
    "of_artifact_ml", "pv_ant_reach_p90", "pv_post_reach_p90", "pv_lr_asym",
    "pv_min_hemi_ml", "pv_max_slice_cm2", "pv_peak_slice_spread",
    "pv_local_thick_mm", "pv_att_local_thick_mm", "pv_min_hemi_local_thick",
    "pv_2d_vent_norm", "pv_2d_brain_norm",
    "pv_shell_0_3_frac", "pv_shell_3_6_frac", "pv_shell_6_10_frac",
]

# Canonical 43 intensity-free, atrophy-free DWML geometric descriptors
DW_FEATURES_43 = [
    "brain_ml", "wml_ml", "wml_frac_brain", "wml_dist_p50",
    "dw_ml", "dw_frac_brain", "dw_ncomp", "dw_largest_ml", "dw_n_small",
    "dw_n_medium", "dw_n_large", "dw_top3_frac", "dw_slices",
    "dw_bridge", "dw_cluster_frac", "dw_att_frac",
    "sep_dw_ml", "sep_dw_largest_ml", "sep_dw_n_large", "sep_dw_cluster_frac",
    "infra_wml_frac", "cs_dw_ml",
    "dw_lr_asym", "dw_bilat_largest_ml", "sep_dw_bilat_largest_ml",
    "dw_cortical_frac", "dw_bdist_p10", "dw_big_med_bdist", "of_artifact_ml",
    "dw_max_slice_cm2", "dw_max_diam_mm",
    "dw_diam_brain_norm", "dw_2d_brain_norm", "dw_vol_brain_cbrt",
    "dw_largest_diam3d_norm", "dw_bilat_diam3d_norm", "dw_mean_comp_diam3d",
    "cs_dw_vol_cbrt", "dw_2d_compact", "dw_share_wml", "dw_cs_share_wml",
    "dw_2d_share", "dw_over_pv_thick",
]

# Biological monotonicity sign priors (+1: w >= 0; -1: w <= 0; +2: w0,w1 >= 0 & w2 free; 0: free)
PV_SIGNS_43 = {
    "brain_ml": -1, "pv_wall_dist_p50": -1, "infra_wml_frac": -1,
    "of_artifact_ml": -1, "pv_lr_asym": -1, "pv_shell_0_3_frac": -1,
    "pv_shell_3_6_frac": 0,
    **{k: 1 for k in PV_FEATURES_43 if k not in {
        "brain_ml", "pv_wall_dist_p50", "infra_wml_frac",
        "of_artifact_ml", "pv_lr_asym", "pv_shell_0_3_frac", "pv_shell_3_6_frac",
    }},
}

DW_SIGNS_43 = {
    "brain_ml": -1, "infra_wml_frac": -1, "dw_lr_asym": -1,
    "dw_cortical_frac": -1, "of_artifact_ml": -1,
    "dw_ncomp": 2, "dw_n_small": 2,
    "dw_top3_frac": 0, "dw_bdist_p10": 0, "dw_big_med_bdist": 0,
    **{k: 1 for k in DW_FEATURES_43 if k not in {
        "brain_ml", "infra_wml_frac", "dw_lr_asym", "dw_cortical_frac",
        "of_artifact_ml", "dw_ncomp", "dw_n_small",
        "dw_top3_frac", "dw_bdist_p10", "dw_big_med_bdist",
    }},
}

LOG1P_EXTRA = {
    "pv_local_thick_mm", "pv_att_local_thick_mm", "pv_min_hemi_local_thick",
    "pv_2d_vent_norm", "pv_2d_brain_norm",
    "dw_diam_brain_norm", "dw_2d_brain_norm", "dw_vol_brain_cbrt",
    "dw_largest_diam3d_norm", "dw_bilat_diam3d_norm", "dw_mean_comp_diam3d",
    "cs_dw_vol_cbrt", "dw_2d_compact", "dw_over_pv_thick",
}


def uses_log1p(col: str) -> bool:
    if col in ("pv_shell_0_3_frac", "pv_shell_3_6_frac", "pv_shell_6_10_frac"):
        return False
    return (
        col in LOG1P_EXTRA
        or col.endswith(("_ml", "_ncomp", "_slices", "_cm2", "_n_large"))
        or "_n_small" in col or "_n_medium" in col or "_n_large" in col
    )


def _vent_surface(vent: np.ndarray):
    """Face-weighted 3D lateral ventricular surface area (cm^2) and boundary voxel mask."""
    if not vent.any():
        return 0.0, np.zeros_like(vent, dtype=bool)
    p = np.pad(vent, 1, constant_values=False)
    fz = (p[1:-1, 1:-1, 1:-1] & ~p[:-2, 1:-1, 1:-1]).astype(np.int32) + (p[1:-1, 1:-1, 1:-1] & ~p[2:, 1:-1, 1:-1]).astype(np.int32)
    fy = (p[1:-1, 1:-1, 1:-1] & ~p[1:-1, :-2, 1:-1]).astype(np.int32) + (p[1:-1, 1:-1, 1:-1] & ~p[1:-1, 2:, 1:-1]).astype(np.int32)
    fx = (p[1:-1, 1:-1, 1:-1] & ~p[1:-1, 1:-1, :-2]).astype(np.int32) + (p[1:-1, 1:-1, 1:-1] & ~p[1:-1, 1:-1, 2:]).astype(np.int32)
    area_mm2 = float(fz.sum() * (DY * DX) + fy.sum() * (DZ * DX) + fx.sum() * (DZ * DY))
    return area_mm2 / 100.0, (fz + fy + fx) > 0


def _comp_stats(mask: np.ndarray):
    if not mask.any():
        return 0, 0.0, 0, 0, 0, 0.0
    lab, n = ndimage.label(mask, structure=S26)
    sizes = np.bincount(lab.ravel())[1:] * VOX_ML
    tot = float(sizes.sum())
    return (
        int(n),
        float(sizes.max()),
        int((sizes < 0.05).sum()),
        int(((sizes >= 0.05) & (sizes < 1.0)).sum()),
        int((sizes >= 1.0).sum()),
        float(np.sort(sizes)[-3:].sum() / max(tot, 1e-9)),
    )


def _inplane_peaks(mask: np.ndarray):
    if not mask.any():
        return 0.0, 0.0
    slice_counts = mask.sum((1, 2))
    max_area_cm2 = float(slice_counts.max() * PIX_CM2)
    max_diam = 0.0
    for z in np.where(slice_counts > 0)[0]:
        l2, n2 = ndimage.label(mask[z], structure=S8)
        for sl in ndimage.find_objects(l2):
            if sl is not None:
                d = float(np.hypot((sl[0].stop - sl[0].start) * DY, (sl[1].stop - sl[1].start) * DX))
                if d > max_diam:
                    max_diam = d
    return max_area_cm2, max_diam


def _bridging_metrics(mask: np.ndarray):
    """In-plane gap-bridging ratio (closing <= 3.75 mm gaps) and multi-component cluster share."""
    if not mask.any():
        return 1.0, 0.0
    ld, nd = ndimage.label(mask, structure=S26)
    grown = ndimage.binary_dilation(mask, structure=S_INPLANE, iterations=2)
    lg, ng = ndimage.label(grown, structure=S26)
    bridge = float(nd / max(ng, 1))
    pairs = np.unique(np.stack([lg[mask], ld[mask]], axis=1), axis=0)
    per_cluster = np.bincount(pairs[:, 0], minlength=ng + 1)
    cluster_frac = float((per_cluster[lg[mask]] >= 2).mean())
    return bridge, cluster_frac


def add_derived_geometric_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scale-invariant covered-wall rim thicknesses, normalized 2D/3D diameters, and PV shell shares."""
    d = df.copy()
    d["pv_local_thick_mm"] = d["pv_thick_eff_mm"] / np.maximum(d["pv_wall_cov_5mm"], 0.05)
    d["pv_att_local_thick_mm"] = d["pv_att_thick_eff_mm"] / np.maximum(d["pv_wall_cov_5mm"], 0.05)
    d["pv_min_hemi_local_thick"] = (
        d["pv_min_hemi_ml"] * 10.0 / np.maximum(d["vent_surf_cm2"] * 0.5, 1.0)
    ) / np.maximum(d["pv_wall_cov_5mm"], 0.05)
    d["pv_2d_vent_norm"] = d["pv_max_slice_cm2"] / np.sqrt(np.maximum(d["vent_surf_cm2"], 1.0))
    d["pv_2d_brain_norm"] = d["pv_max_slice_cm2"] / (np.maximum(d["brain_ml"], 100.0) ** (2.0 / 3.0)) * 100.0

    pv_tot = np.maximum(d["shell_0_3_ml"] + d["shell_3_6_ml"] + d["shell_6_10_ml"], 1e-6)
    has_pv = (d["shell_0_3_ml"] + d["shell_3_6_ml"] + d["shell_6_10_ml"]) > 1e-6
    d["pv_shell_0_3_frac"] = np.where(has_pv, d["shell_0_3_ml"] / pv_tot, 0.0)
    d["pv_shell_3_6_frac"] = np.where(has_pv, d["shell_3_6_ml"] / pv_tot, 0.0)
    d["pv_shell_6_10_frac"] = np.where(has_pv, d["shell_6_10_ml"] / pv_tot, 0.0)

    b_ml = np.maximum(d["brain_ml"].values, 100.0)
    b13, b23 = b_ml ** (1.0 / 3.0), b_ml ** (2.0 / 3.0)
    d["dw_diam_brain_norm"] = d["dw_max_diam_mm"] / b13 * 10.0
    d["dw_2d_brain_norm"] = d["dw_max_slice_cm2"] / b23 * 100.0
    d["dw_vol_brain_cbrt"] = (np.maximum(d["dw_ml"], 0.0) / b_ml) ** (1.0 / 3.0) * 100.0
    d["dw_largest_diam3d_norm"] = ((6.0 * np.maximum(d["dw_largest_ml"], 0.0) * 1000.0 / np.pi) ** (1.0 / 3.0)) / b13 * 10.0
    d["dw_bilat_diam3d_norm"] = ((6.0 * np.maximum(d["dw_bilat_largest_ml"], 0.0) * 1000.0 / np.pi) ** (1.0 / 3.0)) / b13 * 10.0
    d["dw_mean_comp_diam3d"] = (6.0 * (np.maximum(d["dw_ml"], 0.0) / np.maximum(d["dw_ncomp"], 1.0)) * 1000.0 / np.pi) ** (1.0 / 3.0)
    d["cs_dw_vol_cbrt"] = (np.maximum(d["cs_dw_ml"], 0.0) / b_ml) ** (1.0 / 3.0) * 100.0

    d["dw_2d_compact"] = d["dw_max_slice_cm2"] / (np.maximum(d["dw_ml"], 0.02) ** (2.0 / 3.0))
    d["dw_share_wml"] = d["dw_ml"] / np.maximum(d["wml_ml"], 0.05)
    d["dw_cs_share_wml"] = d["cs_dw_ml"] / np.maximum(d["wml_ml"], 0.05)
    d["dw_2d_share"] = d["dw_max_slice_cm2"] / np.maximum(d["dw_max_slice_cm2"] + d["pv_max_slice_cm2"], 0.05)
    d["dw_over_pv_thick"] = d["dw_max_diam_mm"] / np.maximum(d["pv_thick_eff_mm"], 0.5)
    return d


def extract_scan_features(brain: np.ndarray, wml: np.ndarray, vdist: np.ndarray = None, vent: np.ndarray = None) -> dict:
    """Extract all intensity-free, atrophy-free geometric descriptors for a single 3D RAS scan."""
    brain = brain.astype(bool)
    wml = wml.astype(bool) & brain
    if vdist is None:
        if vent is None:
            raise ValueError("Provide either Euclidean ventricular distance `vdist` or binary `vent` mask.")
        vent = vent.astype(bool) & brain
        vdist = np.minimum(ndimage.distance_transform_edt(~vent, sampling=SPACING_MM), 50.0).astype(np.float32)
    else:
        vdist = vdist.astype(np.float32)
        vent = (vdist == 0.0) & brain
        if not vent.any():
            vent = vdist == 0.0

    Z, H, W = brain.shape
    brain_ml = float(brain.sum() * VOX_ML)
    wml_ml = float(wml.sum() * VOX_ML)
    pv = wml & (vdist <= PV_THRESHOLD_MM)
    dw = wml & (vdist > PV_THRESHOLD_MM)
    pv_ml = float(pv.sum() * VOX_ML)
    dw_ml = float(dw.sum() * VOX_ML)

    wn, wlarg, wns, wnm, wnl, wtop3 = _comp_stats(wml)
    pn, plarg, pns, pnm, pnl, ptop3 = _comp_stats(pv)
    dn, dlarg, dns, dnm, dnl, dtop3 = _comp_stats(dw)
    dw_br, dw_cf = _bridging_metrics(dw)

    f = dict(
        brain_ml=brain_ml,
        wml_ml=wml_ml, wml_frac_brain=wml_ml / max(brain_ml, 1e-6),
        wml_ncomp=wn, wml_largest_ml=wlarg, wml_n_small=wns, wml_n_medium=wnm, wml_n_large=wnl,
        wml_top3_frac=wtop3, wml_slices=float(wml.any((1, 2)).sum()),
        wml_dist_p50=float(np.percentile(vdist[wml], 50)) if wml.any() else 0.0,
        pv_ml=pv_ml, pv_frac_brain=pv_ml / max(brain_ml, 1e-6),
        pv_largest_ml=plarg, pv_n_large=pnl, pv_top3_frac=ptop3, pv_slices=float(pv.any((1, 2)).sum()),
        dw_ml=dw_ml, dw_frac_brain=dw_ml / max(brain_ml, 1e-6),
        dw_ncomp=dn, dw_largest_ml=dlarg, dw_n_small=dns, dw_n_medium=dnm, dw_n_large=dnl,
        dw_top3_frac=dtop3, dw_slices=float(dw.any((1, 2)).sum()),
        dw_bridge=dw_br, dw_cluster_frac=dw_cf,
    )

    vent_surf_cm2, vent_surf_vox = _vent_surface(vent)
    f["vent_surf_cm2"] = vent_surf_cm2
    f["pv_thick_eff_mm"] = pv_ml / max(vent_surf_cm2, 1.0) * 10.0

    if wml.any() and vent_surf_vox.any():
        wdist = ndimage.distance_transform_edt(~wml, sampling=SPACING_MM)
        vsd = wdist[vent_surf_vox]
        f["pv_wall_cov_5mm"] = float((vsd <= 5.0).mean())
        f["pv_wall_dist_p50"] = float(np.percentile(vsd, 50))
    else:
        f["pv_wall_cov_5mm"] = 0.0
        f["pv_wall_dist_p50"] = 50.0

    wd_all = vdist[wml] if wml.any() else np.zeros(0, np.float32)
    for lo, hi, tag in ((0.0, 3.0, "0_3"), (3.0, 6.0, "3_6"), (6.0, 10.0, "6_10")):
        cnt = int(((wd_all > lo if lo > 0 else wd_all >= 0) & (wd_all <= hi)).sum())
        f[f"shell_{tag}_ml"] = cnt * VOX_ML

    lab, n_all = ndimage.label(wml, structure=S26) if wml.any() else (np.zeros_like(wml, np.int32), 0)
    if n_all > 0:
        touch = np.unique(lab[wml & (vdist <= ATTACH_TOUCH_MM)])
        touch = touch[touch > 0]
        att = np.isin(lab, touch) if len(touch) else np.zeros_like(wml, dtype=bool)
    else:
        att = np.zeros_like(wml, dtype=bool)

    sep_dw = dw & ~att
    att_ml = float(att.sum() * VOX_ML)
    ext_ml = float((att & (vdist > PV_THRESHOLD_MM)).sum() * VOX_ML)
    f["pv_attached_ml"] = att_ml
    f["pv_reach_max_mm"] = float(vdist[att].max()) if att.any() else 0.0
    f["pv_ext_ml"] = ext_ml
    f["pv_ext_frac"] = ext_ml / max(att_ml, 1e-9) if att_ml > 0 else 0.0
    f["pv_att_thick_eff_mm"] = att_ml / max(vent_surf_cm2, 1.0) * 10.0
    f["dw_att_frac"] = float((dw & att).sum() / max(dw.sum(), 1)) if dw.any() else 0.0

    if att.any():
        ad = vdist[att]
        p50, p90 = np.percentile(ad, [50, 90]).tolist()
        f["att_d_p90"] = p90
        f["att_d_spread"] = p90 - p50
        f["att_beyond_12mm_ml"] = float((ad > 12.0).sum() * VOX_ML)
        z_pk = int(np.argmax(att.sum((1, 2))))
        ad_pk = vdist[z_pk][att[z_pk]]
        f["pv_peak_slice_spread"] = float(np.percentile(ad_pk, 90) - np.percentile(ad_pk, 50)) if ad_pk.size else 0.0
    else:
        f.update(att_d_p90=0.0, att_d_spread=0.0, att_beyond_12mm_ml=0.0, pv_peak_slice_spread=0.0)

    _, slarg, _, _, snl, _ = _comp_stats(sep_dw)
    _, scf = _bridging_metrics(sep_dw)
    f.update(
        sep_dw_ml=float(sep_dw.sum() * VOX_ML),
        sep_dw_largest_ml=slarg,
        sep_dw_n_large=snl,
        sep_dw_cluster_frac=scf,
    )

    if vent.any():
        zv, yv, xv = np.nonzero(vent)
        zv_lo, zv_hi = float(np.percentile(zv, 5)), float(np.percentile(zv, 95))
        yv_post, yv_ant = float(np.percentile(yv, 5)), float(np.percentile(yv, 95))
        x_mid = float(np.median(xv))
    else:
        zb, yb, xb = np.nonzero(brain)
        zv_lo, zv_hi = float(np.percentile(zb, 35)), float(np.percentile(zb, 70))
        yv_post, yv_ant = float(np.percentile(yb, 25)), float(np.percentile(yb, 75))
        x_mid = float(np.median(xb))

    z_idx = np.arange(Z)[:, None, None]
    y_idx = np.arange(H)[None, :, None]
    x_idx = np.arange(W)[None, None, :]

    infra_mask = z_idx < (zv_lo - 2.0)
    supra_mask = ~infra_mask
    sup_cs_mask = z_idx > zv_hi

    infra_ml = float((wml & infra_mask).sum() * VOX_ML)
    f["infra_wml_frac"] = infra_ml / max(wml_ml, 1e-6) if wml_ml > 0 else 0.0
    f["cs_dw_ml"] = float((dw & sup_cs_mask).sum() * VOX_ML)

    y_span = max(yv_ant - yv_post, 10.0)
    y_t1, y_t2 = yv_post + y_span / 3.0, yv_post + 2.0 * y_span / 3.0
    att_ant = att & supra_mask & (y_idx > y_t2)
    att_post = att & supra_mask & (y_idx < y_t1)
    f["pv_ant_reach_p90"] = float(np.percentile(vdist[att_ant], 90)) if att_ant.any() else 0.0
    f["pv_post_reach_p90"] = float(np.percentile(vdist[att_post], 90)) if att_post.any() else 0.0

    left_m = x_idx < x_mid
    right_m = ~left_m
    supra_pv = pv & supra_mask
    supra_dw = dw & supra_mask
    supra_sep_dw = sep_dw & supra_mask

    for tag, m in (("pv", supra_pv), ("dw", supra_dw)):
        vl = float((m & left_m).sum() * VOX_ML)
        vr = float((m & right_m).sum() * VOX_ML)
        f[f"{tag}_lr_asym"] = abs(vl - vr) / max(vl + vr, 1e-4)
        if tag == "pv":
            f["pv_min_hemi_ml"] = min(vl, vr)

    _, ll_dw, _, _, _, _ = _comp_stats(supra_dw & left_m)
    _, lr_dw, _, _, _, _ = _comp_stats(supra_dw & right_m)
    f["dw_bilat_largest_ml"] = min(ll_dw, lr_dw)
    _, ll_sdw, _, _, _, _ = _comp_stats(supra_sep_dw & left_m)
    _, lr_sdw, _, _, _, _ = _comp_stats(supra_sep_dw & right_m)
    f["sep_dw_bilat_largest_ml"] = min(ll_sdw, lr_sdw)

    bdist = ndimage.distance_transform_edt(brain, sampling=SPACING_MM)
    if supra_dw.any():
        bd_dw = bdist[supra_dw]
        f["dw_cortical_frac"] = float((bd_dw <= 6.0).mean())
        f["dw_bdist_p10"] = float(np.percentile(bd_dw, 10))
        ld_s, _ = ndimage.label(supra_dw, structure=S26)
        big_id = int(np.argmax(np.bincount(ld_s.ravel())[1:])) + 1
        f["dw_big_med_bdist"] = float(np.median(bdist[ld_s == big_id]))
    else:
        f.update(dw_cortical_frac=0.0, dw_bdist_p10=30.0, dw_big_med_bdist=30.0)

    of_art = wml & (z_idx <= zv_lo) & (y_idx > y_t2) & (bdist <= 10.0)
    f["of_artifact_ml"] = float(of_art.sum() * VOX_ML)

    f["pv_max_slice_cm2"], _ = _inplane_peaks(pv)
    f["dw_max_slice_cm2"], f["dw_max_diam_mm"] = _inplane_peaks(dw)

    df_one = add_derived_geometric_ratios(pd.DataFrame([f]))
    return df_one.iloc[0].to_dict()


def prepare_design_matrix(df: pd.DataFrame, cols: list) -> np.ndarray:
    """Apply log(1 + max(x, 0)) transformation to heavy-tailed descriptors."""
    x = df[cols].astype(float).copy()
    for k in cols:
        if uses_log1p(k):
            x[k] = np.log1p(x[k].clip(lower=0.0))
    return x.values.astype(np.float64)
