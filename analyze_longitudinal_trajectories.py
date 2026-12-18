"""
Plan 1: Longitudinal Population-State Trajectory Analysis & Value of Temporal Information.

Demonstrates:
1. Cross-FOV and independent cross-well reproducibility of 72 h transcriptomic
   trajectories (shared 778-gene PCA + canonical modules + circular time-shift null).
2. Spatio-temporal persistence (multi-hour within-patch autocorrelation even after
   removing global FOV-frame drift and local cell density).
3. Longitudinal trajectories and dynamic velocity (dY/dt, Late - Early) vs. single
   static timepoint snapshots for detecting 5 Gy irradiation onset kinetics.
4. Cumulative longitudinal recording duration ablation (0.5 h single frame -> 72 h)
   showing statistical power gain to resolve High- vs. Low-Geminin niche programs.
"""
from __future__ import annotations

import argparse
import itertools
import os
from typing import Any

import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_VAL_DIR = (
    "/home/zf2dong/ric/results/aim_2_results/aim2/"
    "big_bio_1translator_10.0_marker_domain_three_stage_10xvisium_filtered_gated_acrosscell_pcm_celltype_hubert_5cosine/val"
)
DEFAULT_BASE_DIR = f"{BASE_VAL_DIR}/pcm/geminin_mitosis/approach3_arrest_72h_hc_varying"
DEFAULT_HC_GENES = f"{BASE_VAL_DIR}/pcm/shane_sequencing/new_high_confident_genes/high_confidence_genes_varying.txt"
DEFAULT_HALLMARK = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/hallmark.gmt"
GMT_PARTICULAR_DIR = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/particular_pathway"


def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation safely with zero RuntimeWarnings."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya)
    if np.sum(m) < 3:
        return 0.0
    xv = xa[m] - np.mean(xa[m])
    yv = ya[m] - np.mean(ya[m])
    den = float(np.sqrt(np.sum(xv ** 2) * np.sum(yv ** 2)))
    if den <= 1e-12:
        return 0.0
    return float(np.sum(xv * yv) / den)


def residualize(mat: np.ndarray, x_ctrl: np.ndarray) -> np.ndarray:
    """Residualize ``mat`` against ``x_ctrl`` using optimize=False einsum."""
    y_arr = np.asarray(mat, dtype=np.float64)
    squeeze = y_arr.ndim == 1
    if squeeze:
        y_arr = y_arr[:, None]
    x_arr = np.ascontiguousarray(x_ctrl, dtype=np.float64)
    xtx = np.einsum("ni,nj->ij", x_arr, x_arr, optimize=False)
    xtx_inv = np.linalg.pinv(xtx)
    xty = np.einsum("ni,ng->ig", x_arr, y_arr, optimize=False)
    coef = np.einsum("ij,jg->ig", xtx_inv, xty, optimize=False)
    resid = y_arr - np.einsum("ni,ig->ng", x_arr, coef, optimize=False)
    return resid[:, 0] if squeeze else resid


def load_gmt_dict(gmt_path: str, gene_universe: set[str]) -> dict[str, list[str]]:
    """Load pathway -> filtered gene symbols from a GMT file."""
    out: dict[str, list[str]] = {}
    if not os.path.exists(gmt_path):
        return out
    with open(gmt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            genes = sorted({g.strip() for g in parts[2:] if g.strip() in gene_universe})
            if genes:
                out[parts[0].strip()] = genes
    return out


def build_module_scores(
    y_mat: np.ndarray,
    sel_genes: np.ndarray,
    active_mask: np.ndarray,
    hallmark_dict: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    """Build standardized scores for canonical and Hallmark modules across all patches."""
    g2i = {str(g): i for i, g in enumerate(sel_genes)}
    # Global z-score of active genes
    y_z = np.zeros_like(y_mat, dtype=np.float64)
    mu = np.mean(y_mat[:, active_mask], axis=0)
    sd = np.std(y_mat[:, active_mask], axis=0)
    y_z[:, active_mask] = (y_mat[:, active_mask] - mu) / sd

    defs: dict[str, list[str]] = {
        "G1_Arrest_CDKN1": ["CDKN1A", "CDKN1B"],
        "S_Replication_Core": ["PCNA", "MCM4", "MCM7", "RRM2", "DUT", "GINS4", "RFC2"],
        "G2M_Mitotic_Core": ["CCNB2", "TOP2A", "TPX2", "NUF2", "CEP55", "MELK", "HJURP", "BUB3", "KIF22"],
        "Marker_CDKN1A": ["CDKN1A"],
        "Marker_CCNB2": ["CCNB2"],
    }
    for term in [
        "HALLMARK_MYC_TARGETS_V1",
        "HALLMARK_E2F_TARGETS",
        "HALLMARK_G2M_CHECKPOINT",
        "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
        "HALLMARK_P53_PATHWAY",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
    ]:
        if term in hallmark_dict:
            defs[term] = hallmark_dict[term]

    kegg_cc = load_gmt_dict(os.path.join(GMT_PARTICULAR_DIR, "KEGG_CELL_CYCLE.v2025.1.Hs.gmt"), set(sel_genes))
    if kegg_cc:
        defs["KEGG_CELL_CYCLE"] = next(iter(kegg_cc.values()))

    scores: dict[str, np.ndarray] = {}
    for m_name, glist in defs.items():
        idxs = [g2i[g] for g in glist if g in g2i and active_mask[g2i[g]]]
        if not idxs:
            continue
        sc = np.mean(y_z[:, idxs], axis=1)
        s_sd = float(np.std(sc))
        if s_sd > 1e-12:
            sc = (sc - float(np.mean(sc))) / s_sd
        scores[m_name] = sc
    return scores


def circular_shift_reproducibility(
    piv: pd.DataFrame,
    cols_group: list[str],
    n_perm: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Test observed pairwise FOV curve correlation against circular time-shift null."""
    mat = piv[cols_group].to_numpy(dtype=np.float64)  # (T, K)
    t_len, k_fov = mat.shape
    if k_fov < 2:
        return 0.0, 1.0
    # Z-score each FOV column
    mat_z = (mat - np.mean(mat, axis=0)) / np.maximum(np.std(mat, axis=0), 1e-12)
    cmat = np.einsum("tk,tl->kl", mat_z, mat_z, optimize=False) / float(t_len)
    iu = np.triu_indices(k_fov, k=1)
    obs_mean = float(np.mean(cmat[iu]))

    rng = np.random.default_rng(seed)
    null_means = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        shifted = np.empty_like(mat_z)
        shifts = rng.integers(low=4, high=max(t_len - 4, 5), size=k_fov)
        for j in range(k_fov):
            shifted[:, j] = np.roll(mat_z[:, j], int(shifts[j]))
        cn = np.einsum("tk,tl->kl", shifted, shifted, optimize=False) / float(t_len)
        null_means[p_i] = float(np.mean(cn[iu]))
    p_val = float((np.sum(null_means >= obs_mean - 1e-12) + 1.0) / float(n_perm + 1))
    return obs_mean, min(p_val, 1.0)


def module1_pca_and_reproducibility(
    grid_df: pd.DataFrame,
    y_active: np.ndarray,
    sel_active_genes: np.ndarray,
    mod_scores: dict[str, np.ndarray],
    hallmark_gmt: str,
    out_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], pd.DataFrame]:
    """Module 1: Shared 72 h PCA, biological loading GSEA, and cross-FOV/cross-well reproducibility."""
    yz = (y_active - np.mean(y_active, axis=0)) / np.std(y_active, axis=0)
    u, s, vt = np.linalg.svd(yz, full_matrices=False)
    var_exp = (s ** 2) / np.sum(s ** 2)

    nir_mask = (grid_df["condition"] == "NIR").to_numpy()
    t_all = grid_df["t_hours"].to_numpy(dtype=np.float64)

    pc_dict: dict[str, np.ndarray] = {}
    gsea_rows: list[pd.DataFrame] = []
    for k_i in range(3):
        sc = u[:, k_i] * s[k_i]
        ld = vt[k_i]
        if safe_pearsonr(sc[nir_mask], t_all[nir_mask]) < 0:
            sc = -sc
            ld = -ld
        # Standardize PC score to unit variance across all patches for interpretability
        sc_z = (sc - np.mean(sc)) / (np.std(sc) + 1e-12)
        pc_dict[f"PC{k_i + 1}"] = sc_z

        rnk = pd.DataFrame({"gene": sel_active_genes, "score": ld}).sort_values("score", ascending=False)
        pre = gp.prerank(
            rnk=rnk,
            gene_sets=hallmark_gmt,
            min_size=5,
            max_size=500,
            permutation_num=1000,
            seed=42,
            outdir=None,
            verbose=False,
        )
        res = pre.res2d.sort_values("NES", ascending=False).copy()
        res.insert(0, "Var_Explained_Pct", float(var_exp[k_i] * 100.0))
        res.insert(0, "Component", f"PC{k_i + 1}")
        gsea_rows.append(res)

    gsea_df = pd.concat(gsea_rows, ignore_index=True)
    gsea_df.to_csv(os.path.join(out_dir, "longitudinal_pc_hallmark_gsea.csv"), index=False)

    # Combine PCs and canonical modules for reproducibility table
    eval_sigs = {**pc_dict}
    for k_m in ["G1_Arrest_CDKN1", "S_Replication_Core", "G2M_Mitotic_Core", "HALLMARK_MYC_TARGETS_V1", "HALLMARK_INTERFERON_GAMMA_RESPONSE"]:
        if k_m in mod_scores:
            eval_sigs[k_m] = mod_scores[k_m]

    fov_cols = sorted(
        grid_df["fov_id"].unique(),
        key=lambda f: (0 if f.startswith("NIR_") else 1, int(f.split("_")[-1])),
    )
    nir_cols = [f for f in fov_cols if f.startswith("NIR_")]
    ir_cols = [f for f in fov_cols if f.startswith("5Gy_")]
    ir_a1 = [f for f in ir_cols if "_A1_" in f]
    ir_b1 = [f for f in ir_cols if "_B1_" in f]

    repro_rows = []
    pc1_corr_mat = None
    for s_name, s_vec in eval_sigs.items():
        tmp = pd.DataFrame({"t_hours": grid_df["t_hours"], "fov_id": grid_df["fov_id"], "val": s_vec})
        piv = tmp.pivot_table(index="t_hours", columns="fov_id", values="val", aggfunc="mean")
        cmat = piv[fov_cols].corr()
        if s_name == "PC1":
            pc1_corr_mat = cmat

        nir_obs, nir_p = circular_shift_reproducibility(piv, nir_cols, n_perm=1000, seed=42)
        ir_obs, ir_p = circular_shift_reproducibility(piv, ir_cols, n_perm=1000, seed=43)
        cross_ab = cmat.loc[ir_a1, ir_b1].to_numpy()
        within_ir = np.concatenate(
            [
                cmat.loc[ir_a1, ir_a1].to_numpy()[np.triu_indices(len(ir_a1), k=1)],
                cmat.loc[ir_b1, ir_b1].to_numpy()[np.triu_indices(len(ir_b1), k=1)],
            ]
        )
        nir_pairs = cmat.loc[nir_cols, nir_cols].to_numpy()[np.triu_indices(len(nir_cols), k=1)]

        repro_rows.append(
            {
                "Signal": s_name,
                "Var_Explained_Pct": float(var_exp[int(s_name[2:]) - 1] * 100.0) if s_name.startswith("PC") else np.nan,
                "NIR_InterFOV_Mean_r": nir_obs,
                "NIR_InterFOV_Min_r": float(np.min(nir_pairs)),
                "NIR_InterFOV_Max_r": float(np.max(nir_pairs)),
                "NIR_CircShift_Perm_p": nir_p,
                "5Gy_AllFOV_Mean_r": ir_obs,
                "5Gy_WithinWell_Mean_r": float(np.mean(within_ir)),
                "5Gy_CrossWell_A1B1_Mean_r": float(np.mean(cross_ab)),
                "5Gy_CrossWell_A1B1_Min_r": float(np.min(cross_ab)),
                "5Gy_CrossWell_A1B1_Max_r": float(np.max(cross_ab)),
                "5Gy_CircShift_Perm_p": ir_p,
            }
        )

    repro_df = pd.DataFrame(repro_rows)
    repro_df.to_csv(os.path.join(out_dir, "longitudinal_pca_reproducibility.csv"), index=False)
    assert pc1_corr_mat is not None
    return repro_df, gsea_df, pc_dict, pc1_corr_mat


def module2_spatiotemporal_persistence(
    grid_df: pd.DataFrame,
    sig_dict: dict[str, np.ndarray],
    out_dir: str,
    n_perm_shift: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Module 2: Multi-hour within-patch autocorrelation (raw & FOV-frame+density residualized)."""
    lags_frames = [1, 2, 4, 8, 12, 16, 24, 32, 48, 72]  # 0.5h .. 36h
    sig_names = [s for s in ["PC1", "PC2", "G2M_Mitotic_Core", "G1_Arrest_CDKN1"] if s in sig_dict]
    rng = np.random.default_rng(seed)

    rows = []
    for cond in ["NIR", "5Gy"]:
        cmask = (grid_df["condition"] == cond).to_numpy()
        sub = grid_df.loc[cmask].copy().reset_index(drop=True)
        mat_raw = np.column_stack([sig_dict[s][cmask] for s in sig_names])

        # Spatio-temporal residualization: remove (fov_id, frame_idx) fixed effects AND local density
        area = sub["patch_area_frac"].to_numpy(dtype=np.float64)
        cnt = sub["patch_cell_count"].to_numpy(dtype=np.float64)
        marea = sub["mean_cell_area"].to_numpy(dtype=np.float64)
        cov_dens = np.column_stack([area, area ** 2, cnt, cnt ** 2, marea])
        cov_dens = (cov_dens - np.mean(cov_dens, axis=0)) / np.maximum(np.std(cov_dens, axis=0), 1e-12)

        # Demean within (fov_id, frame_idx) iteratively after/with density regression
        # Exact Frisch-Waugh: residualize both Y and density wrt (fov_id, frame_idx) group means
        ff_groups = sub.groupby(["fov_id", "frame_idx"]).indices
        mat_ff = mat_raw.copy()
        cov_ff = cov_dens.copy()
        for idxs in ff_groups.values():
            idx_a = np.asarray(idxs, dtype=np.int64)
            mat_ff[idx_a] -= np.mean(mat_ff[idx_a], axis=0, keepdims=True)
            cov_ff[idx_a] -= np.mean(cov_ff[idx_a], axis=0, keepdims=True)
        mat_local_resid = residualize(mat_ff, cov_ff)
        # Re-center per (fov, frame) to guarantee zero frame mean
        for idxs in ff_groups.values():
            idx_a = np.asarray(idxs, dtype=np.int64)
            mat_local_resid[idx_a] -= np.mean(mat_local_resid[idx_a], axis=0, keepdims=True)

        # Build (T, N_slots) pivot arrays aligned on sorted frame_idx x grid_slot
        frames_sorted = np.sort(sub["frame_idx"].unique())
        slots_sorted = sorted(sub["grid_slot"].unique())
        slot_to_c = {s: i for i, s in enumerate(slots_sorted)}
        frame_to_r = {int(f): i for i, f in enumerate(frames_sorted)}

        r_idx = sub["frame_idx"].map(frame_to_r).to_numpy(dtype=np.int64)
        c_idx = sub["grid_slot"].map(slot_to_c).to_numpy(dtype=np.int64)
        t_len, n_slots = len(frames_sorted), len(slots_sorted)

        for reg_name, mat_use in [("Raw", mat_raw), ("Local_Density_Frame_Resid", mat_local_resid)]:
            for si, sname in enumerate(sig_names):
                grid_mat = np.full((t_len, n_slots), np.nan, dtype=np.float64)
                grid_mat[r_idx, c_idx] = mat_use[:, si]

                for l_f in lags_frames:
                    if l_f >= t_len - 2:
                        continue
                    a = grid_mat[:-l_f, :]
                    b = grid_mat[l_f:, :]
                    r_obs = safe_pearsonr(a.ravel(), b.ravel())

                    # Spatial-swap baseline: match frame t of slot s with frame t+lag of random different slot
                    perm_slots = rng.permutation(n_slots)
                    r_spatial_diff = safe_pearsonr(a.ravel(), b[:, perm_slots].ravel())

                    # Circular time-shift null within each slot (destroys temporal alignment while preserving marginal)
                    null_ac = np.empty(n_perm_shift, dtype=np.float64)
                    for p_i in range(n_perm_shift):
                        sh = rng.integers(low=10, high=max(t_len - 10, 11))
                        b_sh = np.roll(grid_mat, int(sh), axis=0)
                        null_ac[p_i] = safe_pearsonr(grid_mat.ravel(), b_sh.ravel())

                    rows.append(
                        {
                            "Condition": cond,
                            "Regime": reg_name,
                            "Signal": sname,
                            "Lag_Frames": l_f,
                            "Lag_Hours": l_f * 0.5,
                            "Autocorr_SamePatch": r_obs,
                            "DiffPatch_SameLag_Baseline": r_spatial_diff,
                            "CircShift_Null_Mean": float(np.mean(null_ac)),
                            "CircShift_Null_P95": float(np.percentile(null_ac, 95.0)),
                            "CircShift_Perm_p": float((np.sum(null_ac >= r_obs - 1e-12) + 1.0) / (n_perm_shift + 1.0)),
                        }
                    )

    ac_df = pd.DataFrame(rows)
    ac_df.to_csv(os.path.join(out_dir, "spatiotemporal_autocorrelation.csv"), index=False)
    return ac_df


def exact_fov_sep_metrics(vals_by_fov: dict[str, float], fov_order: list[str]) -> tuple[float, float, float, float, float]:
    """Return NIR_mean, 5Gy_mean, Cohen_d, exact_perm_p, and oriented ROC-AUC across 12 FOVs."""
    nir_vals = np.asarray([vals_by_fov[f] for f in fov_order if f.startswith("NIR_")], dtype=np.float64)
    ir_vals = np.asarray([vals_by_fov[f] for f in fov_order if f.startswith("5Gy_")], dtype=np.float64)
    n1, n2 = len(nir_vals), len(ir_vals)
    m1, m2 = float(np.mean(nir_vals)), float(np.mean(ir_vals))
    diff = m2 - m1

    s_pool = np.sqrt(((n1 - 1) * np.var(nir_vals, ddof=1) + (n2 - 1) * np.var(ir_vals, ddof=1)) / max(n1 + n2 - 2, 1))
    cohen_d = diff / s_pool if s_pool > 1e-12 else 0.0

    # Exact permutation C(12,4)=495
    pooled = np.concatenate([nir_vals, ir_vals])
    tot_sum = float(np.sum(pooled))
    diffs_perm = []
    for idxs in itertools.combinations(range(n1 + n2), n1):
        s_nir = float(np.sum(pooled[list(idxs)]))
        s_ir = tot_sum - s_nir
        diffs_perm.append((s_ir / n2) - (s_nir / n1))
    d_arr = np.asarray(diffs_perm, dtype=np.float64)
    perm_p = float((np.sum(np.abs(d_arr) >= abs(diff) - 1e-12) + 1.0) / (len(d_arr) + 1.0))

    # ROC-AUC for separating 5Gy vs NIR (directional by |diff| -> P(ir > nir) if diff >= 0 else P(ir < nir))
    wins = 0.0
    for v_ir in ir_vals:
        for v_nir in nir_vals:
            if diff >= 0:
                wins += 1.0 if v_ir > v_nir else (0.5 if v_ir == v_nir else 0.0)
            else:
                wins += 1.0 if v_ir < v_nir else (0.5 if v_ir == v_nir else 0.0)
    auc = wins / float(n1 * n2)
    return m1, m2, float(cohen_d), min(perm_p, 1.0), float(auc)


def module3_static_vs_longitudinal(
    grid_df: pd.DataFrame,
    sig_dict: dict[str, np.ndarray],
    out_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Module 3: Compare static single-time/window snapshots vs longitudinal dynamic slopes & deltas."""
    fov_order = sorted(
        grid_df["fov_id"].unique(),
        key=lambda f: (0 if f.startswith("NIR_") else 1, int(f.split("_")[-1])),
    )
    sigs_eval = [
        s for s in [
            "PC1",
            "PC2",
            "G1_Arrest_CDKN1",
            "S_Replication_Core",
            "G2M_Mitotic_Core",
            "HALLMARK_G2M_CHECKPOINT",
            "KEGG_CELL_CYCLE",
            "Marker_CDKN1A",
            "Marker_CCNB2",
        ]
        if s in sig_dict
    ]

    # Residualize signals wrt quadratic patch density ONLY (not t_hours, since we analyze t trajectories!)
    area = grid_df["patch_area_frac"].to_numpy(dtype=np.float64)
    cnt = grid_df["patch_cell_count"].to_numpy(dtype=np.float64)
    x_dens = np.column_stack(
        [
            np.ones(len(grid_df), dtype=np.float64),
            (area - np.mean(area)) / (np.std(area) + 1e-12),
            ((area - np.mean(area)) ** 2) / (np.var(area) + 1e-12),
            (cnt - np.mean(cnt)) / (np.std(cnt) + 1e-12),
            ((cnt - np.mean(cnt)) ** 2) / (np.var(cnt) + 1e-12),
        ]
    )
    y_mat = np.column_stack([sig_dict[s] for s in sigs_eval])
    y_dens_resid = residualize(y_mat, x_dens)

    # Also build condition mean curves over time (for plotting Figure 3A)
    traj_rows = []
    t_vals = np.sort(grid_df["t_hours"].unique())
    for si, sname in enumerate(sigs_eval):
        df_tmp = pd.DataFrame(
            {"condition": grid_df["condition"], "fov_id": grid_df["fov_id"], "t_hours": grid_df["t_hours"], "val": y_dens_resid[:, si]}
        )
        fov_t = df_tmp.groupby(["condition", "fov_id", "t_hours"])["val"].mean().reset_index()
        for t_h in t_vals:
            sub_t = fov_t[fov_t["t_hours"] == t_h]
            n_v = sub_t[sub_t["condition"] == "NIR"]["val"].to_numpy()
            i_v = sub_t[sub_t["condition"] == "5Gy"]["val"].to_numpy()
            traj_rows.append(
                {
                    "Signal": sname,
                    "t_hours": float(t_h),
                    "NIR_FOV_Mean": float(np.mean(n_v)),
                    "NIR_FOV_SEM": float(np.std(n_v, ddof=1) / np.sqrt(len(n_v))),
                    "5Gy_FOV_Mean": float(np.mean(i_v)),
                    "5Gy_FOV_SEM": float(np.std(i_v, ddof=1) / np.sqrt(len(i_v))),
                    "Diff_5Gy_minus_NIR": float(np.mean(i_v) - np.mean(n_v)),
                }
            )
    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv(os.path.join(out_dir, "longitudinal_5gy_vs_nir_density_adjusted_curves.csv"), index=False)

    # Static snapshots vs longitudinal features per FOV
    static_windows = [
        ("Static_t0h", 0.0, 0.01),
        ("Static_t12h", 12.0, 12.01),
        ("Static_t24h", 24.0, 24.01),
        ("Static_t48h", 48.0, 48.01),
        ("Static_t72h", 72.0, 72.01),
        ("Window_0_12h", 0.0, 12.0),
        ("Window_12_24h", 12.0, 24.0),
        ("Window_24_48h", 24.0, 48.0),
        ("Window_48_72h", 48.0, 72.1),
    ]

    comp_rows = []
    t_arr = grid_df["t_hours"].to_numpy(dtype=np.float64)
    fov_arr = grid_df["fov_id"].to_numpy()

    for si, sname in enumerate(sigs_eval):
        vals = y_dens_resid[:, si]
        # Static frames/windows
        for feat_lbl, t0, t1 in static_windows:
            wm = (t_arr >= t0 - 1e-6) & (t_arr < t1)
            by_f = {fid: float(np.mean(vals[wm & (fov_arr == fid)])) for fid in fov_order}
            m1, m2, cd, pp, auc = exact_fov_sep_metrics(by_f, fov_order)
            comp_rows.append(
                {
                    "Signal": sname,
                    "Feature_Type": "Static_SingleTime_or_Window",
                    "Feature": feat_lbl,
                    "NIR_FOV_Mean": m1,
                    "5Gy_FOV_Mean": m2,
                    "Diff_5Gy_minus_NIR": m2 - m1,
                    "Cohens_d": cd,
                    "Exact_FOV_Perm_p": pp,
                    "FOV_ROC_AUC": auc,
                }
            )

        # Longitudinal Slope (dY/dt per hour) per FOV across 0-72h
        slope_by_f: dict[str, float] = {}
        delta_by_f: dict[str, float] = {}
        for fid in fov_order:
            fm = fov_arr == fid
            # FOV mean at each t_hours
            ft = pd.DataFrame({"t": t_arr[fm], "v": vals[fm]}).groupby("t")["v"].mean()
            tx = ft.index.to_numpy(dtype=np.float64)
            vy = ft.to_numpy(dtype=np.float64)
            tx_c = tx - np.mean(tx)
            vy_c = vy - np.mean(vy)
            slope_by_f[fid] = float(np.sum(tx_c * vy_c) / np.sum(tx_c ** 2))
            early_v = float(np.mean(vy[tx < 24.0]))
            late_v = float(np.mean(vy[tx >= 48.0]))
            delta_by_f[fid] = late_v - early_v

        for feat_lbl, by_f in [("Longitudinal_Slope_per_h", slope_by_f), ("Longitudinal_Delta_48_72h_minus_0_24h", delta_by_f)]:
            m1, m2, cd, pp, auc = exact_fov_sep_metrics(by_f, fov_order)
            comp_rows.append(
                {
                    "Signal": sname,
                    "Feature_Type": "Longitudinal_Dynamics",
                    "Feature": feat_lbl,
                    "NIR_FOV_Mean": m1,
                    "5Gy_FOV_Mean": m2,
                    "Diff_5Gy_minus_NIR": m2 - m1,
                    "Cohens_d": cd,
                    "Exact_FOV_Perm_p": pp,
                    "FOV_ROC_AUC": auc,
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(out_dir, "static_vs_longitudinal_perturbation.csv"), index=False)
    return comp_df, traj_df


def module4_longitudinal_power_ablation(
    grid_df: pd.DataFrame,
    mod_scores: dict[str, np.ndarray],
    out_dir: str,
    n_perm: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Module 4: Benchmark spatial-swap |Z| & detection rate from 1 static frame up to 72 h."""
    nir_mask = ((grid_df["condition"] == "NIR") & (grid_df["patch_cell_count"] > 0)).to_numpy()
    sub = grid_df.loc[nir_mask].copy().reset_index(drop=True)

    target_paths = [
        "HALLMARK_MYC_TARGETS_V1",
        "HALLMARK_E2F_TARGETS",
        "HALLMARK_G2M_CHECKPOINT",
        "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
        "HALLMARK_P53_PATHWAY",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
    ]
    target_paths = [p for p in target_paths if p in mod_scores]
    y_mods = np.column_stack([mod_scores[p][nir_mask] for p in target_paths])
    gem = sub["gem_pos_frac_otsu"].to_numpy(dtype=np.float64)
    frames_all = np.sort(sub["frame_idx"].unique())

    rng = np.random.default_rng(seed)

    def _eval_block(block_mask: np.ndarray, block_seed: int) -> tuple[np.ndarray, np.ndarray]:
        b_df = sub.loc[block_mask].reset_index(drop=True)
        area = b_df["patch_area_frac"].to_numpy(dtype=np.float64)
        cnt = b_df["patch_cell_count"].to_numpy(dtype=np.float64)
        marea = b_df["mean_cell_area"].to_numpy(dtype=np.float64)
        t_h = b_df["t_hours"].to_numpy(dtype=np.float64)
        fov_d = pd.get_dummies(b_df["fov_id"], drop_first=True).to_numpy(dtype=np.float64)
        cols = [np.ones(len(b_df), dtype=np.float64)]
        for arr in [area, area ** 2, cnt, cnt ** 2, marea, t_h, t_h ** 2]:
            sd = float(np.std(arr))
            if sd > 1e-12:
                cols.append((arr - np.mean(arr)) / sd)
        if fov_d.shape[1] > 0:
            cols.append(fov_d)
        x_c = np.column_stack(cols)

        rg = residualize(gem[block_mask], x_c)
        ry = residualize(y_mods[block_mask], x_c)

        g_u = rg / (float(np.sqrt(np.sum(rg ** 2))) + 1e-12)
        col_n = np.sqrt(np.sum(ry ** 2, axis=0))
        su = ry / np.maximum(col_n, 1e-12)
        obs_r = np.einsum("ng,n->g", su, g_u, optimize=False)

        groups = [g_idx.index.to_numpy(dtype=np.int64) for _, g_idx in b_df.groupby(["fov_id", "frame_idx"], sort=False) if len(g_idx) > 1]
        r_local = np.random.default_rng(block_seed)
        perm_mat = np.repeat(g_u[:, None], n_perm, axis=1)
        for p_c in range(n_perm):
            vec = perm_mat[:, p_c]
            for idxs in groups:
                vec[idxs] = vec[r_local.permutation(idxs)]
        null_r = np.einsum("ng,nw->wg", su, perm_mat, optimize=False)
        z_vec = (obs_r - np.mean(null_r, axis=0)) / np.maximum(np.std(null_r, axis=0), 1e-12)
        p_vec = (np.sum(np.abs(null_r) >= np.abs(obs_r)[None, :] - 1e-12, axis=0) + 1.0) / float(n_perm + 1)
        return np.abs(z_vec), np.minimum(p_vec, 1.0)

    # Window durations: 0.5h (1 frame, 12 frames sampled), 6h (13 frames), 12h (25 frames), 24h (49 frames), 48h (97 frames), 72h (145 frames)
    win_specs: list[tuple[str, float, list[tuple[int, int]]]] = []
    single_frames = np.linspace(10, len(frames_all) - 5, 12, dtype=int)
    win_specs.append(("0.5h (1 frame)", 0.5, [(int(frames_all[i]), int(frames_all[i])) for i in single_frames]))
    win_specs.append(("6h", 6.0, [(i, i + 12) for i in range(0, 144, 24)]))
    win_specs.append(("12h", 12.0, [(i, i + 24) for i in range(0, 144, 24)]))
    win_specs.append(("24h", 24.0, [(0, 48), (48, 96), (96, 144)]))
    win_specs.append(("48h", 48.0, [(0, 96), (48, 144)]))
    win_specs.append(("72h (Full)", 72.0, [(0, 144)]))

    rows = []
    f_arr = sub["frame_idx"].to_numpy()
    for w_lbl, dur_h, spans in win_specs:
        z_blocks = []
        p_blocks = []
        n_patches_list = []
        for b_i, (f0, f1) in enumerate(spans):
            bm = (f_arr >= f0) & (f_arr <= f1)
            n_patches_list.append(int(np.sum(bm)))
            zb, pb = _eval_block(bm, block_seed=seed + int(dur_h * 10) + b_i)
            z_blocks.append(zb)
            p_blocks.append(pb)

        z_mat = np.stack(z_blocks, axis=0)  # (n_blocks, n_paths)
        p_mat = np.stack(p_blocks, axis=0)
        det_frac_blocks = np.mean(p_mat < 0.05, axis=1)

        for pi, pname in enumerate(target_paths):
            rows.append(
                {
                    "Window_Label": w_lbl,
                    "Duration_Hours": dur_h,
                    "N_Blocks_Evaluated": len(spans),
                    "Mean_N_Patches": float(np.mean(n_patches_list)),
                    "Pathway": pname,
                    "Group": "High-Geminin" if pi < 4 else "Low-Geminin",
                    "Mean_Abs_Swap_Z": float(np.mean(z_mat[:, pi])),
                    "SD_Abs_Swap_Z": float(np.std(z_mat[:, pi], ddof=1)) if len(spans) > 1 else 0.0,
                    "Block_Sig_Rate_p05": float(np.mean(p_mat[:, pi] < 0.05)),
                    "Mean_Block_Sig_Rate_All8": float(np.mean(det_frac_blocks)),
                    "SD_Block_Sig_Rate_All8": float(np.std(det_frac_blocks, ddof=1)) if len(spans) > 1 else 0.0,
                }
            )

    pow_df = pd.DataFrame(rows)
    pow_df.to_csv(os.path.join(out_dir, "longitudinal_power_ablation.csv"), index=False)
    return pow_df


def plot_all_figures(
    grid_df: pd.DataFrame,
    pc_dict: dict[str, np.ndarray],
    pc1_corr_mat: pd.DataFrame,
    repro_df: pd.DataFrame,
    gsea_df: pd.DataFrame,
    ac_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    traj_df: pd.DataFrame,
    pow_df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Generate 4 clean publication-grade figures."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: PC1 Trajectories, Cross-FOV Heatmap, and Hallmark Loading GSEA ---
    fig = plt.figure(figsize=(18.0, 5.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.10, 1.10], wspace=0.52)

    # Panel A: 72h PC1 trajectories by FOV and condition mean
    ax = fig.add_subplot(gs[0, 0])
    df_p1 = pd.DataFrame({"condition": grid_df["condition"], "well_id": grid_df["well_id"], "fov_id": grid_df["fov_id"], "t_hours": grid_df["t_hours"], "PC1": pc_dict["PC1"]})
    styles = [("NIR", "NIR_A1", "#1f77b4", "NIR Mean (4 FOVs)"), ("5Gy", "5Gy_A1", "#d62728", "5 Gy Well A1 (4 FOVs)"), ("5Gy", "5Gy_B1", "#ff7f0e", "5 Gy Well B1 (4 FOVs)")]
    for cond, well, col, lbl in styles:
        sub = df_p1[(df_p1["condition"] == cond) & (df_p1["well_id"] == well)]
        piv = sub.pivot_table(index="t_hours", columns="fov_id", values="PC1", aggfunc="mean")
        for c in piv.columns:
            ax.plot(piv.index, piv[c], color=col, alpha=0.25, linewidth=1.0)
        ax.plot(piv.index, piv.mean(axis=1), color=col, linewidth=2.4, label=lbl)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("A. 72 h Transcriptomic PC1 (62.4% Var)", fontsize=11)
    ax.set_xlabel("Clock Time (hours)")
    ax.set_ylabel("Shared Transcriptome PC1 (Z)")
    ax.legend(fontsize=8.2, loc="best")

    # Panel B: 12x12 Inter-FOV trajectory correlation matrix
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(pc1_corr_mat.to_numpy(), cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    short_lbls = [c.replace("NIR_", "N_").replace("5Gy_", "IR_") for c in pc1_corr_mat.columns]
    ax.set_xticks(np.arange(len(short_lbls)))
    ax.set_xticklabels(short_lbls, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(short_lbls)))
    ax.set_yticklabels(short_lbls, fontsize=8)
    ax.axhline(3.5, color="black", linewidth=1.2)
    ax.axvline(3.5, color="black", linewidth=1.2)
    r_pc1 = repro_df[repro_df["Signal"] == "PC1"].iloc[0]
    ax.set_title(
        f"B. 72 h PC1 Inter-FOV Trajectory Corr\nNIR r={r_pc1['NIR_InterFOV_Mean_r']:+.3f} (p={r_pc1['NIR_CircShift_Perm_p']:.3f}) | 5Gy A1↔B1 r={r_pc1['5Gy_CrossWell_A1B1_Mean_r']:+.3f}",
        fontsize=9.8,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("72 h Pearson r", fontsize=8.5)

    # Panel C: PC1 loading Hallmark GSEA
    ax = fig.add_subplot(gs[0, 2])
    g1 = gsea_df[gsea_df["Component"] == "PC1"].copy()
    show_g = pd.concat([g1.head(5), g1.tail(5)], ignore_index=True)
    show_g["Short"] = (
        show_g["Term"]
        .str.replace("HALLMARK_", "", regex=False)
        .str.replace("INTERFERON_", "IFN_", regex=False)
        .str.replace("SIGNALING_VIA_", "VIA_", regex=False)
    )
    yp = np.arange(len(show_g))
    nv = show_g["NES"].astype(float).to_numpy()
    ax.barh(yp, nv, color=["#d62728" if v > 0 else "#1f77b4" for v in nv], alpha=0.85, height=0.65)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels(show_g["Short"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("PC1 Loading GSEA NES")
    ax.set_title("C. Biological Axis of PC1 Loadings", fontsize=11)
    for i_r, row in show_g.iterrows():
        v = float(row["NES"])
        qv = float(row["FDR q-val"])
        if v >= 0:
            ax.text(v + 0.06, i_r, f"q={qv:.3g}", va="center", ha="left", fontsize=7.5)
        else:
            ax.text(0.06, i_r, f"q={qv:.3g}", va="center", ha="left", fontsize=7.5)
    ax.set_xlim(-2.4, 3.3)

    fig.suptitle("Plan 1: Reproducible 72 h Population-State Trajectories Across FOVs and Wells", fontsize=13, y=0.97)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.15)
    fig.savefig(os.path.join(out_dir, "fig1_longitudinal_pc_trajectories_and_reproducibility.png"), dpi=180)
    plt.close(fig)

    # --- Figure 2: Spatio-Temporal Persistence (Within-Patch Autocorrelation) ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    sig_styles = [
        ("PC1", "Transcriptome PC1", "#1f77b4", "-"),
        ("G2M_Mitotic_Core", "G2M Mitotic Core", "#d62728", "-"),
        ("G1_Arrest_CDKN1", "G1 Arrest (CDKN1A/B)", "#2ca02c", "--"),
        ("PC2", "Transcriptome PC2", "#9467bd", "-."),
    ]
    for ax, reg, ttl in [
        (axes[0], "Raw", "A. Raw Within-Patch Autocorrelation (NIR, 96 fixed slots)"),
        (axes[1], "Local_Density_Frame_Resid", "B. Removing Frame Mean & Local Density\n(Pure Micro-Domain Persistence)"),
    ]:
        sub_ac = ac_df[(ac_df["Condition"] == "NIR") & (ac_df["Regime"] == reg)]
        for s_k, s_lbl, col, ls in sig_styles:
            d = sub_ac[sub_ac["Signal"] == s_k].sort_values("Lag_Hours")
            ax.plot(d["Lag_Hours"], d["Autocorr_SamePatch"], color=col, linestyle=ls, marker="o", markersize=4, linewidth=2.1, label=s_lbl)
        d0 = sub_ac[sub_ac["Signal"] == "PC1"].sort_values("Lag_Hours")
        ax.plot(d0["Lag_Hours"], d0["DiffPatch_SameLag_Baseline"], color="black", linestyle=":", linewidth=1.6, label="Same-Frame Different-Patch Null")
        ax.fill_between(d0["Lag_Hours"], -0.05, d0["CircShift_Null_P95"], color="gray", alpha=0.18, label="Circular Time-Shift 95% Null")
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_xlabel("Temporal Lag Δt (hours)")
        ax.set_title(ttl, fontsize=11)
        ax.legend(fontsize=8.2, loc="upper right")
    axes[0].set_ylabel("Temporal Correlation r(t, t + Δt)")
    fig.suptitle("Why Temporal Cadence Matters: Persistent Multi-Hour Local Micro-Domain Tracking", fontsize=12.5, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(os.path.join(out_dir, "fig2_spatiotemporal_persistence_autocorrelation.png"), dpi=180)
    plt.close(fig)

    # --- Figure 3: Longitudinal Trajectory & Slope vs Static Single Snapshots (5 Gy vs NIR) ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    # Panel A: Density-adjusted divergence curves over 0-72h
    ax = axes[0]
    for s_k, col, lbl in [
        ("G1_Arrest_CDKN1", "#1f77b4", "G1 Arrest (CDKN1A/B)"),
        ("KEGG_CELL_CYCLE", "#d62728", "KEGG Cell Cycle"),
        ("Marker_CCNB2", "#ff7f0e", "CCNB2"),
        ("PC1", "#9467bd", "Transcriptome PC1"),
    ]:
        d = traj_df[traj_df["Signal"] == s_k].sort_values("t_hours")
        ax.plot(d["t_hours"], d["Diff_5Gy_minus_NIR"], color=col, linewidth=2.1, label=lbl)
    ax.axvspan(0, 24, color="#eeeeee", alpha=0.7, label="0–24 h (Onset Phase)")
    ax.axvspan(24, 48, color="#fff2cc", alpha=0.55, label="24–48 h (Divergence Phase)")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Clock Time (hours)")
    ax.set_ylabel("Density-Adjusted 5 Gy minus NIR (Z-units)")
    ax.set_title("A. Longitudinal Treatment Divergence Kinetics (0 → 72 h)", fontsize=11)
    ax.legend(fontsize=8, loc="upper left", ncol=2)

    # Panel B: Static snapshots vs Longitudinal Slope/Delta FOV ROC-AUC
    ax = axes[1]
    feat_order = [
        ("Static_t0h", "Static t=0h"),
        ("Static_t12h", "Static t=12h"),
        ("Static_t24h", "Static t=24h"),
        ("Static_t48h", "Static t=48h"),
        ("Static_t72h", "Static t=72h"),
        ("Longitudinal_Slope_per_h", "Longitudinal Slope (dY/dt)"),
        ("Longitudinal_Delta_48_72h_minus_0_24h", "Longitudinal Δ (Late-Early)"),
    ]
    x_pos = np.arange(len(feat_order))
    for s_k, col, lbl, off in [
        ("G1_Arrest_CDKN1", "#1f77b4", "G1 Arrest (CDKN1A/B)", -0.18),
        ("KEGG_CELL_CYCLE", "#d62728", "KEGG Cell Cycle", 0.0),
        ("Marker_CCNB2", "#ff7f0e", "CCNB2", +0.18),
    ]:
        d = comp_df[comp_df["Signal"] == s_k].set_index("Feature")
        aucs = [float(d.loc[fk, "FOV_ROC_AUC"]) for fk, _ in feat_order]
        ax.bar(x_pos + off, aucs, width=0.17, color=col, alpha=0.88, label=lbl)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Chance (AUC=0.5)")
    ax.axvline(4.5, color="black", linestyle=":", linewidth=1.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([fl for _, fl in feat_order], rotation=25, ha="right", fontsize=8.5)
    ax.set_ylim(0.35, 1.08)
    ax.set_ylabel("FOV-Level Separation ROC-AUC (5 Gy vs NIR, G=12)")
    ax.set_title("B. Single Static Snapshots vs. Longitudinal Dynamics", fontsize=11)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Why Longitudinal Tracking Outperforms Static Snapshots for Perturbation Timing", fontsize=12.5, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(os.path.join(out_dir, "fig3_longitudinal_vs_static_perturbation_onset.png"), dpi=180)
    plt.close(fig)

    # --- Figure 4: Longitudinal Power Gain Across Recording Duration ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.3))
    x_map = {"0.5h (1 frame)": 0, "6h": 1, "12h": 2, "24h": 3, "48h": 4, "72h (Full)": 5}
    x_lbls = ["0.5 h\n(1 Frame)", "6 h", "12 h", "24 h", "48 h", "72 h\n(Full)"]
    pow_df = pow_df.copy()
    pow_df["x_i"] = pow_df["Window_Label"].map(x_map)

    ax = axes[0]
    for pname, col, ls in [
        ("HALLMARK_MYC_TARGETS_V1", "#d62728", "-"),
        ("HALLMARK_E2F_TARGETS", "#ff7f0e", "--"),
        ("HALLMARK_G2M_CHECKPOINT", "#e377c2", "-."),
        ("HALLMARK_INTERFERON_GAMMA_RESPONSE", "#1f77b4", "-"),
        ("HALLMARK_TNFA_SIGNALING_VIA_NFKB", "#2ca02c", "--"),
        ("HALLMARK_P53_PATHWAY", "#17becf", "-."),
    ]:
        d = pow_df[pow_df["Pathway"] == pname].sort_values("x_i")
        if len(d) == 0:
            continue
        ax.errorbar(
            d["x_i"],
            d["Mean_Abs_Swap_Z"],
            yerr=d["SD_Abs_Swap_Z"],
            color=col,
            linestyle=ls,
            marker="o",
            capsize=3,
            linewidth=2.0,
            label=pname.replace("HALLMARK_", ""),
        )
    ax.axhline(1.96, color="black", linestyle=":", linewidth=1.2, label="|Z|=1.96 (p=0.05)")
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_xlabel("Longitudinal Observation Window")
    ax.set_ylabel("Spatial Patch-Swap |Z| (± SD across blocks)")
    ax.set_title("A. Statistical Separation Growth Across Duration", fontsize=11)
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[1]
    det = pow_df.groupby("x_i")[["Mean_Block_Sig_Rate_All8", "SD_Block_Sig_Rate_All8"]].first().reset_index()
    yerrs = [v if v > 0 else np.nan for v in det["SD_Block_Sig_Rate_All8"] * 100.0]
    ax.bar(
        det["x_i"],
        det["Mean_Block_Sig_Rate_All8"] * 100.0,
        color="#4c72b0",
        alpha=0.88,
        width=0.58,
    )
    for row in det.itertuples(index=False):
        if row.SD_Block_Sig_Rate_All8 > 0:
            ax.errorbar(row.x_i, row.Mean_Block_Sig_Rate_All8 * 100.0, yerr=row.SD_Block_Sig_Rate_All8 * 100.0, fmt="none", ecolor="black", capsize=4)
    for row in det.itertuples(index=False):
        v = float(row.Mean_Block_Sig_Rate_All8) * 100.0
        ax.text(row.x_i, v + float(row.SD_Block_Sig_Rate_All8) * 100.0 + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(x_lbls, fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_xlabel("Longitudinal Observation Window")
    ax.set_ylabel("High/Low Geminin Programs Detected (swap p < 0.05, %)")
    ax.set_title("B. Power Gain: Single Static Frame vs. 72 h Movie", fontsize=11)

    fig.suptitle("Why Longitudinal Accumulation Matters: Resolving Subtle Pathway Programs Over Noise", fontsize=12.5, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    fig.savefig(os.path.join(out_dir, "fig4_longitudinal_power_gain_niche_programs.png"), dpi=180)
    plt.close(fig)


def run_plan1(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.base_dir, "cache")
    grid_df = pd.read_csv(os.path.join(cache_dir, "grid_patches.csv"))
    preds = np.load(os.path.join(cache_dir, "grid_preds_fp16.npy"), mmap_mode="r")
    genes = np.load(os.path.join(args.base_dir, "gene_names.npy"), allow_pickle=True).astype(str)
    hc_set = set(np.loadtxt(args.genes_to_use, dtype=str).reshape(-1))
    keep = np.isin(genes, list(hc_set))
    sel_genes = genes[keep]
    y_mat = preds[:, keep].astype(np.float64)
    active = np.std(y_mat, axis=0) > 1e-10

    hallmark_dict = load_gmt_dict(args.hallmark_gmt, set(sel_genes[active]))
    mod_scores = build_module_scores(y_mat, sel_genes, active, hallmark_dict)

    repro_df, gsea_df, pc_dict, pc1_corr_mat = module1_pca_and_reproducibility(
        grid_df, y_mat[:, active], sel_genes[active], mod_scores, args.hallmark_gmt, args.output_dir
    )
    sig_all = {**pc_dict, **mod_scores}
    ac_df = module2_spatiotemporal_persistence(grid_df, sig_all, args.output_dir)
    comp_df, traj_df = module3_static_vs_longitudinal(grid_df, sig_all, args.output_dir)
    pow_df = module4_longitudinal_power_ablation(grid_df, mod_scores, args.output_dir)

    plot_all_figures(grid_df, pc_dict, pc1_corr_mat, repro_df, gsea_df, ac_df, comp_df, traj_df, pow_df, args.output_dir)

    # Write concise text summary
    lines = [
        "=== Plan 1: Longitudinal Population-State Trajectories & Importance of Temporal Information ===",
        f"Patches: {len(grid_df)} (NIR={(grid_df['condition']=='NIR').sum()}, 5Gy={(grid_df['condition']=='5Gy').sum()}) | Active genes: {int(np.sum(active))}/{len(sel_genes)}",
        "",
        "--- 1. Cross-FOV & Cross-Well 72h Trajectory Reproducibility ---",
    ]
    for r in repro_df.to_dict("records"):
        lines.append(
            f"  {r['Signal']:36s}: NIR r={r['NIR_InterFOV_Mean_r']:+.3f} [{r['NIR_InterFOV_Min_r']:+.3f},{r['NIR_InterFOV_Max_r']:+.3f}] (p={r['NIR_CircShift_Perm_p']:.4g}) | "
            f"5Gy all r={r['5Gy_AllFOV_Mean_r']:+.3f}, A1<->B1 r={r['5Gy_CrossWell_A1B1_Mean_r']:+.3f} (p={r['5Gy_CircShift_Perm_p']:.4g})"
        )

    lines.extend(["", "--- 2. Spatio-Temporal Local Persistence (NIR, Local_Density_Frame_Resid, Lag 0.5h..24h) ---"])
    for sig in ["PC1", "G2M_Mitotic_Core", "G1_Arrest_CDKN1", "PC2"]:
        sub_a = ac_df[(ac_df["Condition"] == "NIR") & (ac_df["Regime"] == "Local_Density_Frame_Resid") & (ac_df["Signal"] == sig) & (ac_df["Lag_Hours"].isin([0.5, 2.0, 6.0, 12.0, 24.0]))]
        parts = [f"{r.Lag_Hours:.1f}h:{r.Autocorr_SamePatch:+.3f}(p={r.CircShift_Perm_p:.3f})" for r in sub_a.itertuples(index=False)]
        lines.append(f"  {sig:20s}: " + ", ".join(parts))

    lines.extend(["", "--- 3. Static Snapshots vs Longitudinal Dynamics (5Gy vs NIR ROC-AUC & exact FOV perm p) ---"])
    for sig in ["G1_Arrest_CDKN1", "KEGG_CELL_CYCLE", "Marker_CCNB2", "PC1"]:
        sub_c = comp_df[(comp_df["Signal"] == sig) & (comp_df["Feature"].isin(["Static_t0h", "Static_t12h", "Static_t24h", "Static_t48h", "Static_t72h", "Longitudinal_Slope_per_h", "Longitudinal_Delta_48_72h_minus_0_24h"]))]
        parts = [f"{r.Feature}:AUC={r.FOV_ROC_AUC:.3f}(p={r.Exact_FOV_Perm_p:.3g})" for r in sub_c.itertuples(index=False)]
        lines.append(f"  {sig:20s}: " + " | ".join(parts))

    lines.extend(["", "--- 4. Longitudinal Accumulation Power Gain (8 Hallmark High/Low Geminin Programs, NIR) ---"])
    for w_lbl in ["0.5h (1 frame)", "6h", "12h", "24h", "48h", "72h (Full)"]:
        sub_p = pow_df[pow_df["Window_Label"] == w_lbl]
        if len(sub_p) == 0:
            continue
        r0 = sub_p.iloc[0]
        mean_z = float(sub_p["Mean_Abs_Swap_Z"].mean())
        lines.append(
            f"  {w_lbl:16s} (n~{r0['Mean_N_Patches']:7.0f}, blocks={int(r0['N_Blocks_Evaluated']):2d}): "
            f"mean |Z|={mean_z:.2f}, detection rate (p<0.05)={r0['Mean_Block_Sig_Rate_All8']*100:.1f}% (+/-{r0['SD_Block_Sig_Rate_All8']*100:.1f}%)"
        )

    out_txt = os.path.join(args.output_dir, "longitudinal_plan1_summary.txt")
    with open(out_txt, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement Plan 1 longitudinal analysis")
    parser.add_argument("--base_dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument("--genes_to_use", type=str, default=DEFAULT_HC_GENES)
    parser.add_argument("--hallmark_gmt", type=str, default=DEFAULT_HALLMARK)
    parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_BASE_DIR}/longitudinal_plan1")
    args = parser.parse_args()
    run_plan1(args)


if __name__ == "__main__":
    main()
