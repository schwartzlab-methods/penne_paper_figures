"""
Confluency-Controlled High- vs. Low-Geminin Gene Program Analysis.

Evaluates continuous partial correlations, high- vs. low-Geminin quartile
contrasts, preranked GSEA (Hallmark, MSigDB C2, TRRUST 2019), and sample-level
spatial patch-swap permutation validation on cached native 224x224 patch
predictions (NIR_only and Combined_NIR_5Gy).
"""
from __future__ import annotations

import argparse
import os
from typing import Any

import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t as student_t


BASE_VAL_DIR = (
    "/home/zf2dong/ric/results/aim_2_results/aim2/"
    "big_bio_1translator_10.0_marker_domain_three_stage_10xvisium_filtered_gated_acrosscell_pcm_celltype_hubert_5cosine/val"
)
DEFAULT_BASE_DIR = f"{BASE_VAL_DIR}/pcm/geminin_mitosis/approach3_arrest_72h_hc_varying"
DEFAULT_HC_GENES = f"{BASE_VAL_DIR}/pcm/shane_sequencing/new_high_confident_genes/high_confidence_genes_varying.txt"
DEFAULT_HALLMARK = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/hallmark.gmt"
DEFAULT_C2 = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/c2_gene_sets.gmt"
DEFAULT_TRRUST = (
    "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/"
    "trrust_transcription_factor_2019/TRRUST_Transcription_Factors_2019.gmt"
)

PCM_COLS = [
    "pcm_mean",
    "pcm_std",
    "pcm_p10",
    "pcm_p50",
    "pcm_p90",
    "pcm_laplacian_var",
    "pcm_grad_mag_mean",
    "pcm_bright_halo_frac",
]

HIGH_PATHWAYS_SHOW = [
    "HALLMARK_MYC_TARGETS_V1",
    "HALLMARK_E2F_TARGETS",
    "HALLMARK_G2M_CHECKPOINT",
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION",
]
LOW_PATHWAYS_SHOW = [
    "HALLMARK_P53_PATHWAY",
    "HALLMARK_INTERFERON_GAMMA_RESPONSE",
    "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
]

PROLIF_HIGHLIGHT_GENES = {
    "DONSON", "RAD18", "SPDL1", "ANAPC11", "SSNA1", "TUBB4B", "FAM111A",
    "MELK", "SPIN1", "PSMD4", "CDK2AP2", "KCMF1", "FBL", "DDX41", "TCF3",
    "MKI67", "TOP2A", "CCNB2", "TPX2", "MCM7", "RRM2", "PCNA",
}
ARREST_HIGHLIGHT_GENES = {
    "CDKN1A", "CDKN1B", "XAF1", "DDA1", "TP53", "BTG2", "GADD45A",
    "DRG2", "LAMTOR3", "TMEM131", "PHF23",
}


def load_gmt_dict(gmt_path: str, gene_universe: set[str]) -> dict[str, list[str]]:
    """Parse GMT file filtered to ``gene_universe``."""
    out: dict[str, list[str]] = {}
    if not os.path.exists(gmt_path):
        return out
    with open(gmt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = [g.strip() for g in parts[2:] if g.strip() in gene_universe]
            if genes:
                out[term] = sorted(set(genes))
    return out


def residualize(mat: np.ndarray, x_ctrl: np.ndarray) -> np.ndarray:
    """Residualize columns of ``mat`` against ``x_ctrl`` using optimize=False einsum."""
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


def cr1_ols_binary(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    target_col_idx: int,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OLS + CR1 cluster-robust SEs via optimize=False einsum."""
    y_arr = np.asarray(y_mat, dtype=np.float64)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    x_arr = np.ascontiguousarray(x_mat, dtype=np.float64)
    n_obs, n_targets = y_arr.shape
    k = x_arr.shape[1]

    xtx = np.einsum("ni,nj->ij", x_arr, x_arr, optimize=False)
    xtx_inv = np.linalg.pinv(xtx)
    xty = np.einsum("ni,ng->ig", x_arr, y_arr, optimize=False)
    coef = np.einsum("ij,jg->ig", xtx_inv, xty, optimize=False)
    resid = y_arr - np.einsum("ni,ig->ng", x_arr, coef, optimize=False)

    beta = coef[target_col_idx].copy()
    uniq_clusters, inv_idx = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(uniq_clusters)
    if n_clusters < 2 or n_obs <= k:
        nan_arr = np.full(n_targets, np.nan, dtype=np.float64)
        return beta, nan_arr, nan_arr, np.ones(n_targets, dtype=np.float64)

    z = np.einsum("ni,i->n", x_arr, xtx_inv[:, target_col_idx], optimize=False)
    z_resid = z[:, None] * resid
    cluster_sums = np.zeros((n_clusters, n_targets), dtype=np.float64)
    np.add.at(cluster_sums, inv_idx, z_resid)

    scale = (float(n_clusters) / float(n_clusters - 1)) * (
        float(n_obs - 1) / float(max(n_obs - k, 1))
    )
    var_b = scale * np.sum(cluster_sums ** 2, axis=0)
    se = np.sqrt(np.maximum(var_b, 0.0))

    y_std = np.std(y_arr, axis=0)
    valid = (se > 1e-12) & (y_std > 1e-12)
    se = np.where(valid, se, 0.0)
    t_stat = np.zeros(n_targets, dtype=np.float64)
    t_stat[valid] = beta[valid] / se[valid]
    p_val = np.ones(n_targets, dtype=np.float64)
    p_val[valid] = 2.0 * student_t.sf(np.abs(t_stat[valid]), df=n_clusters - 1)
    return beta, se, t_stat, p_val


def build_control_matrices(df_sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build Primary (Dens+Time+FOV) and Sensitivity (+PCM) control design matrices."""
    area = df_sub["patch_area_frac"].to_numpy(dtype=np.float64)
    cnt = df_sub["patch_cell_count"].to_numpy(dtype=np.float64)
    marea = df_sub["mean_cell_area"].to_numpy(dtype=np.float64)
    t_h = df_sub["t_hours"].to_numpy(dtype=np.float64)

    base_num = np.column_stack(
        [area, area ** 2, cnt, cnt ** 2, marea, t_h, t_h ** 2]
    )
    # Standardize numeric covariates for numerical stability in pinv
    mu = np.mean(base_num, axis=0)
    sd = np.where(np.std(base_num, axis=0) > 1e-12, np.std(base_num, axis=0), 1.0)
    base_z = (base_num - mu) / sd

    fov_dummies = pd.get_dummies(df_sub["fov_id"], drop_first=True).to_numpy(dtype=np.float64)
    x_dens = np.column_stack([np.ones(len(df_sub), dtype=np.float64), base_z, fov_dummies])

    pcm_num = df_sub[PCM_COLS].to_numpy(dtype=np.float64)
    p_mu = np.mean(pcm_num, axis=0)
    p_sd = np.where(np.std(pcm_num, axis=0) > 1e-12, np.std(pcm_num, axis=0), 1.0)
    pcm_z = (pcm_num - p_mu) / p_sd
    x_pcm = np.column_stack([x_dens, pcm_z])
    return x_dens, x_pcm


def partial_corr_vec(r_y: np.ndarray, r_g: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Compute column-wise Pearson correlation between residualized matrices."""
    g_ss = float(np.sum(r_g ** 2))
    if g_ss <= 1e-12:
        return np.zeros(r_y.shape[1], dtype=np.float64)
    y_ss = np.sum(r_y ** 2, axis=0)
    num = np.einsum("ng,n->g", r_y, r_g, optimize=False)
    den = np.sqrt(np.maximum(y_ss * g_ss, 1e-24))
    out = np.zeros(r_y.shape[1], dtype=np.float64)
    valid = active_mask & (y_ss > 1e-12)
    out[valid] = num[valid] / den[valid]
    return out


def spatial_swap_permutation_test(
    score_mat_resid: np.ndarray,
    target_resid: np.ndarray,
    active_cols: np.ndarray,
    df_sub: pd.DataFrame,
    n_perm: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swap residualized Geminin across grid patches within each (fov_id, frame_idx)."""
    n_obs, n_cols = score_mat_resid.shape
    g_norm = float(np.sqrt(np.sum(target_resid ** 2)))
    if g_norm <= 1e-12:
        return np.zeros(n_cols), np.zeros(n_cols), np.ones(n_cols)
    g_u = target_resid / g_norm

    col_norms = np.sqrt(np.sum(score_mat_resid ** 2, axis=0))
    valid = active_cols & (col_norms > 1e-12)
    s_u = np.zeros_like(score_mat_resid)
    s_u[:, valid] = score_mat_resid[:, valid] / col_norms[valid]

    obs_r = np.einsum("ng,n->g", s_u, g_u, optimize=False)

    # Pre-group indices by (fov_id, frame_idx)
    frame_groups = [
        grp.index.to_numpy(dtype=np.int64)
        for _, grp in df_sub.groupby(["fov_id", "frame_idx"], sort=False)
        if len(grp) > 1
    ]

    rng = np.random.default_rng(seed)
    null_r = np.zeros((n_perm, n_cols), dtype=np.float64)
    # Build permutation matrix of target_resid (n_obs, n_perm) chunked for memory safety
    chunk_size = 200
    for c0 in range(0, n_perm, chunk_size):
        c1 = min(c0 + chunk_size, n_perm)
        w = c1 - c0
        perm_mat = np.repeat(g_u[:, None], w, axis=1)
        for p_col in range(w):
            vec = perm_mat[:, p_col]
            for idxs in frame_groups:
                vec[idxs] = vec[rng.permutation(idxs)]
        # (n_cols, w) = s_u^T @ perm_mat via optimize=False einsum
        null_r[c0:c1, :] = np.einsum("ng,nw->wg", s_u, perm_mat, optimize=False)

    null_mean = np.mean(null_r, axis=0)
    null_sd = np.std(null_r, axis=0)
    z_scores = np.zeros(n_cols, dtype=np.float64)
    z_scores[valid] = (obs_r[valid] - null_mean[valid]) / np.maximum(null_sd[valid], 1e-12)
    ge = np.sum(np.abs(null_r) >= np.abs(obs_r)[None, :] - 1e-12, axis=0)
    p_vals = np.ones(n_cols, dtype=np.float64)
    p_vals[valid] = np.minimum((ge[valid] + 1.0) / float(n_perm + 1), 1.0)
    return obs_r, z_scores, p_vals


def per_fov_pathway_consistency(
    df_sub: pd.DataFrame,
    y_z: np.ndarray,
    active: np.ndarray,
    target_col: str,
    pathway_idxs: dict[str, list[int]],
    add_pcm: bool,
) -> dict[str, tuple[float, int, int]]:
    """Compute within-each-FOV partial r pathway enrichment shift and sign consistency."""
    fov_list = sorted(df_sub["fov_id"].unique())
    by_fov: dict[str, list[float]] = {k: [] for k in pathway_idxs}
    for fid in fov_list:
        m = (df_sub["fov_id"] == fid).to_numpy()
        sub_f = df_sub.loc[m].reset_index(drop=True)
        yf = y_z[m]
        area = sub_f["patch_area_frac"].to_numpy(dtype=np.float64)
        cnt = sub_f["patch_cell_count"].to_numpy(dtype=np.float64)
        marea = sub_f["mean_cell_area"].to_numpy(dtype=np.float64)
        t_h = sub_f["t_hours"].to_numpy(dtype=np.float64)
        num = np.column_stack([area, area ** 2, cnt, cnt ** 2, marea, t_h, t_h ** 2])
        if add_pcm:
            num = np.column_stack([num, sub_f[PCM_COLS].to_numpy(dtype=np.float64)])
        mu = np.mean(num, axis=0)
        sd = np.where(np.std(num, axis=0) > 1e-12, np.std(num, axis=0), 1.0)
        x_f = np.column_stack([np.ones(len(sub_f), dtype=np.float64), (num - mu) / sd])

        g_f = sub_f[target_col].to_numpy(dtype=np.float64)
        rg_f = residualize(g_f, x_f)
        ry_f = residualize(yf, x_f)
        act_f = active & (np.std(yf, axis=0) > 1e-10)
        pr_f = partial_corr_vec(ry_f, rg_f, act_f)
        bg_mean = float(np.mean(pr_f[act_f])) if np.any(act_f) else 0.0
        for pname, idxs in pathway_idxs.items():
            valid_i = [i for i in idxs if act_f[i]]
            if valid_i:
                by_fov[pname].append(float(np.mean(pr_f[valid_i]) - bg_mean))

    summary: dict[str, tuple[float, int, int]] = {}
    for pname, vals in by_fov.items():
        if not vals:
            summary[pname] = (0.0, 0, len(fov_list))
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        same_sign = int(np.sum((arr > 0) if mean_v >= 0 else (arr < 0)))
        summary[pname] = (mean_v, same_sign, len(arr))
    return summary


def run_prerank_with_sample_validation(
    rnk_scores: np.ndarray,
    sel_genes: np.ndarray,
    active: np.ndarray,
    gmt_path: str,
    df_sub: pd.DataFrame,
    ry_resid: np.ndarray,
    rg_resid: np.ndarray,
    y_z: np.ndarray,
    target_col: str,
    add_pcm: bool,
    n_perm_sample: int = 2000,
    top_k_validate: int | None = None,
) -> pd.DataFrame:
    """Run gp.prerank and augment with sample-level spatial patch-swap & FOV consistency."""
    gene_to_idx = {str(g): i for i, g in enumerate(sel_genes)}
    act_genes = sel_genes[active]
    rnk_df = pd.DataFrame({"gene": act_genes, "score": rnk_scores[active]}).sort_values(
        "score", ascending=False
    )
    pre = gp.prerank(
        rnk=rnk_df,
        gene_sets=gmt_path,
        min_size=5,
        max_size=500,
        permutation_num=1000,
        seed=42,
        outdir=None,
        verbose=False,
    )
    res_df = pre.res2d.copy()
    if len(res_df) == 0:
        return res_df

    res_df = res_df.sort_values("NES", ascending=False).reset_index(drop=True)
    gmt_dict = load_gmt_dict(gmt_path, set(act_genes))

    if top_k_validate is not None and len(res_df) > top_k_validate * 2:
        val_terms = set(res_df.head(top_k_validate)["Term"].tolist()) | set(
            res_df.tail(top_k_validate)["Term"].tolist()
        )
    else:
        val_terms = set(res_df["Term"].tolist())

    terms_valid = [t for t in res_df["Term"].tolist() if t in val_terms and t in gmt_dict]
    pathway_idxs: dict[str, list[int]] = {}
    mod_resid_cols = []
    for t in terms_valid:
        idxs = [gene_to_idx[g] for g in gmt_dict[t] if g in gene_to_idx and active[gene_to_idx[g]]]
        if idxs:
            pathway_idxs[t] = idxs
            mod_resid_cols.append(np.mean(ry_resid[:, idxs], axis=1))

    if mod_resid_cols:
        mod_mat_r = np.column_stack(mod_resid_cols)
        act_m = np.std(mod_mat_r, axis=0) > 1e-12
        obs_r, z_sw, p_sw = spatial_swap_permutation_test(
            mod_mat_r, rg_resid, act_m, df_sub, n_perm=n_perm_sample, seed=42
        )
        q_sw = false_discovery_control(p_sw, method="bh")
        fov_cons = per_fov_pathway_consistency(df_sub, y_z, active, target_col, pathway_idxs, add_pcm=add_pcm)
        term_to_pos = {t: i for i, t in enumerate(pathway_idxs.keys())}
    else:
        term_to_pos = {}
        obs_r = z_sw = p_sw = q_sw = np.empty(0)
        fov_cons = {}

    res_df["Sample_MeanPath_Partial_r"] = np.nan
    res_df["Spatial_Swap_Z"] = np.nan
    res_df["Spatial_Swap_p"] = np.nan
    res_df["Spatial_Swap_BH_Q"] = np.nan
    res_df["FOV_Mean_Enrich_Shift"] = np.nan
    res_df["FOV_SameSign_Count"] = np.nan
    res_df["FOV_Total"] = np.nan

    for row_i, term in enumerate(res_df["Term"].tolist()):
        if term in term_to_pos:
            pos = term_to_pos[term]
            res_df.loc[row_i, "Sample_MeanPath_Partial_r"] = float(obs_r[pos])
            res_df.loc[row_i, "Spatial_Swap_Z"] = float(z_sw[pos])
            res_df.loc[row_i, "Spatial_Swap_p"] = float(p_sw[pos])
            res_df.loc[row_i, "Spatial_Swap_BH_Q"] = float(q_sw[pos])
            m_sh, n_same, n_tot_f = fov_cons[term]
            res_df.loc[row_i, "FOV_Mean_Enrich_Shift"] = float(m_sh)
            res_df.loc[row_i, "FOV_SameSign_Count"] = int(n_same)
            res_df.loc[row_i, "FOV_Total"] = int(n_tot_f)

    return res_df


def compute_quartile_profiles(
    df_sub: pd.DataFrame,
    rg_dens: np.ndarray,
    ry_dens: np.ndarray,
    sel_genes: np.ndarray,
    active: np.ndarray,
    hallmark_dict: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-FOV Q1..Q4 dose-response for key pathways and top genes."""
    gene_to_idx = {str(g): i for i, g in enumerate(sel_genes)}
    # Assign quartiles within each FOV based on density- & time-residualized Geminin
    q_labels = np.empty(len(df_sub), dtype=object)
    for _, grp in df_sub.groupby("fov_id"):
        idxs = grp.index.to_numpy()
        vals = rg_dens[idxs]
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        lbls = np.where(
            vals <= q25,
            "Q1_Low",
            np.where(vals <= q50, "Q2_MidLow", np.where(vals <= q75, "Q3_MidHigh", "Q4_High")),
        )
        q_labels[idxs] = lbls

    # Standardize residualized gene matrix so units are Z-units within residualized space
    ry_z = np.zeros_like(ry_dens)
    ry_sd = np.std(ry_dens, axis=0)
    valid = active & (ry_sd > 1e-12)
    ry_z[:, valid] = (ry_dens[:, valid] - np.mean(ry_dens[:, valid], axis=0)) / ry_sd[valid]

    pathways_all = HIGH_PATHWAYS_SHOW + LOW_PATHWAYS_SHOW
    rows = []
    q_order = ["Q1_Low", "Q2_MidLow", "Q3_MidHigh", "Q4_High"]
    fov_list = sorted(df_sub["fov_id"].unique())
    for p_name in pathways_all:
        idxs = [gene_to_idx[g] for g in hallmark_dict.get(p_name, []) if g in gene_to_idx and valid[gene_to_idx[g]]]
        if not idxs:
            continue
        p_score = np.mean(ry_z[:, idxs], axis=1)
        p_score = p_score / (float(np.std(p_score)) + 1e-12)
        for fid in fov_list:
            fm = (df_sub["fov_id"] == fid).to_numpy()
            for qi, qn in enumerate(q_order):
                qm = fm & (q_labels == qn)
                rows.append(
                    {
                        "Pathway": p_name,
                        "Direction": "High-Geminin (+)" if p_name in HIGH_PATHWAYS_SHOW else "Low-Geminin (-)",
                        "fov_id": fid,
                        "Quartile": qn,
                        "Quartile_Idx": qi + 1,
                        "N_Patches": int(np.sum(qm)),
                        "Mean_Gem_Resid": float(np.mean(rg_dens[qm])),
                        "Mean_Pathway_Z": float(np.mean(p_score[qm])),
                    }
                )
    q_path_df = pd.DataFrame(rows)

    # Also store quartile assignments
    df_q = df_sub[["fov_id", "gem_pos_frac_otsu"]].copy()
    df_q["Quartile"] = q_labels
    return q_path_df, df_q


def plot_all_figures(
    hm_dens: pd.DataFrame,
    hm_pcm: pd.DataFrame,
    gene_df_nir: pd.DataFrame,
    q_path_df: pd.DataFrame,
    df_nir: pd.DataFrame,
    ry_nir_dens: np.ndarray,
    rg_nir_dens: np.ndarray,
    sel_genes: np.ndarray,
    active: np.ndarray,
    out_dir: str,
) -> None:
    """Generate 3 publication-grade figures with clean layout and zero label collisions."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: Hallmark GSEA NES diverging bar plot (Dens+Time vs +PCM) ---
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.6), sharex=False)
    for ax, df_h, panel_ttl in [
        (axes[0], hm_dens, "A. Control: Density + Time + FOV (NIR_only)"),
        (axes[1], hm_pcm, "B. Sensitivity: + 8 PCM Morphology Features (NIR_only)"),
    ]:
        if len(df_h) == 0:
            continue
        top_pos = df_h[df_h["NES"] > 0].sort_values("NES", ascending=False).head(8)
        top_neg = df_h[df_h["NES"] < 0].sort_values("NES", ascending=True).head(8)
        show = pd.concat([top_pos, top_neg.iloc[::-1]], ignore_index=True)
        show["Short_Term"] = show["Term"].str.replace("HALLMARK_", "", regex=False)
        y_pos = np.arange(len(show))
        nes_vals = show["NES"].astype(float).to_numpy()
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in nes_vals]
        ax.barh(y_pos, nes_vals, color=colors, alpha=0.86, height=0.68)
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(show["Short_Term"], fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlabel("GSEA Normalized Enrichment Score (NES)")
        ax.set_title(panel_ttl, fontsize=11.5, pad=8)

        for idx_r, row in show.iterrows():
            v = float(row["NES"])
            fdr_q = float(row["FDR q-val"])
            sw_p = row["Spatial_Swap_p"]
            k_f = row["FOV_SameSign_Count"]
            n_f = row["FOV_Total"]
            lbl = f"q={fdr_q:.3g}"
            if pd.notna(sw_p):
                lbl += f", sw_p={float(sw_p):.3f} ({int(k_f)}/{int(n_f)})"
            if v >= 0:
                ax.text(v + 0.08, idx_r, lbl, va="center", ha="left", fontsize=7.6)
            else:
                ax.text(0.08, idx_r, lbl, va="center", ha="left", fontsize=7.6)

        ax.set_xlim(-2.6, 5.8)

    fig.suptitle(
        "High- vs. Low-Geminin Hallmark Gene Programs (NIR Control, n=12,945 224×224 Patches)",
        fontsize=13,
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(os.path.join(out_dir, "fig1_hallmark_gsea_high_vs_low_geminin.png"), dpi=180)
    plt.close(fig)

    # --- Figure 2: Top High- and Low-Geminin Individual Genes & Per-FOV Q4-Q1 Contrast ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    act_df = gene_df_nir[~gene_df_nir["Is_Constant"]].copy()
    top15_hi = act_df.sort_values("Partial_r_DensTime", ascending=False).head(15)
    top15_lo = act_df.sort_values("Partial_r_DensTime", ascending=True).head(15).iloc[::-1]
    show_g = pd.concat([top15_hi, top15_lo], ignore_index=True)

    y_g = np.arange(len(show_g))
    r_vals = show_g["Partial_r_DensTime"].to_numpy()
    cols_g = ["#d62728" if v > 0 else "#1f77b4" for v in r_vals]
    ax1.barh(y_g, r_vals, color=cols_g, alpha=0.85, height=0.68)
    ax1.axvline(0.0, color="black", linewidth=0.9)
    ax1.axhline(14.5, color="gray", linestyle="--", linewidth=0.9)
    ax1.set_yticks(y_g)
    ylabels = []
    for row in show_g.itertuples(index=False):
        g = str(row.Gene)
        if g in PROLIF_HIGHLIGHT_GENES or g in ARREST_HIGHLIGHT_GENES:
            ylabels.append(f"* {g}")
        else:
            ylabels.append(g)
    ax1.set_yticklabels(ylabels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Partial Pearson r with Patch % Geminin+ (Density + Time + FOV Controlled)")
    ax1.set_title("A. Top 15 High- vs. Low-Geminin Genes (NIR_only)\n(* = known cell-cycle/replication/stress gene)", fontsize=10.5)
    for i_r, row in show_g.iterrows():
        v = float(row["Partial_r_DensTime"])
        p_sw = float(row["Spatial_Swap_p_DensTime"])
        n_pos = int(row["FOV_SameSign_Count"])
        x_txt = v + 0.0015 if v >= 0 else v - 0.0015
        ha = "left" if v >= 0 else "right"
        ax1.text(x_txt, i_r, f"sw_p={p_sw:.3f} ({n_pos}/4)", va="center", ha=ha, fontsize=7.5)
    ax1.set_xlim(-0.088, 0.092)

    # Panel B: Heatmap of Q4 (High Geminin) minus Q1 (Low Geminin) Z-effect per NIR FOV
    fov_list = sorted(df_nir["fov_id"].unique())
    gene_to_idx = {str(g): i for i, g in enumerate(sel_genes)}
    ry_sd = np.std(ry_nir_dens, axis=0)
    ry_z = np.zeros_like(ry_nir_dens)
    valid = active & (ry_sd > 1e-12)
    ry_z[:, valid] = (ry_nir_dens[:, valid] - np.mean(ry_nir_dens[:, valid], axis=0)) / ry_sd[valid]

    q_mat = np.zeros((len(show_g), len(fov_list)), dtype=np.float64)
    for fi, fid in enumerate(fov_list):
        fm = (df_nir["fov_id"] == fid).to_numpy()
        vals = rg_nir_dens[fm]
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        m_hi = fm & (rg_nir_dens >= q75)
        m_lo = fm & (rg_nir_dens <= q25)
        for gi, gname in enumerate(show_g["Gene"].tolist()):
            gidx = gene_to_idx[gname]
            q_mat[gi, fi] = float(np.mean(ry_z[m_hi, gidx]) - np.mean(ry_z[m_lo, gidx]))

    im = ax2.imshow(q_mat, aspect="auto", cmap="RdBu_r", vmin=-0.30, vmax=0.30)
    ax2.set_xticks(np.arange(len(fov_list)))
    ax2.set_xticklabels([f.replace("NIR_", "") for f in fov_list], fontsize=9)
    ax2.set_yticks(y_g)
    ax2.set_yticklabels(show_g["Gene"].tolist(), fontsize=8.2)
    ax2.axhline(14.5, color="black", linestyle="--", linewidth=0.9)
    ax2.set_title("B. Within-FOV High (Q4) minus Low (Q1) Contrast\n(Residualized Expression Z-units)", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("Q4 - Q1 Residual Z", fontsize=9)

    fig.suptitle("Top High- and Low-Geminin Single Genes & Across-FOV Consistency (NIR Control)", fontsize=12.5, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(os.path.join(out_dir, "fig2_top_genes_high_vs_low_geminin.png"), dpi=180)
    plt.close(fig)

    # --- Figure 3: 2x4 Quartile Dose-Response Curves ---
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), sharex=True, sharey=False)
    order_paths = HIGH_PATHWAYS_SHOW + LOW_PATHWAYS_SHOW
    q_xs = np.array([1, 2, 3, 4], dtype=np.float64)
    q_labels = ["Q1\n(Low)", "Q2", "Q3", "Q4\n(High)"]

    for idx_p, p_name in enumerate(order_paths):
        r_ax, c_ax = divmod(idx_p, 4)
        ax = axes[r_ax, c_ax]
        sub_p = q_path_df[q_path_df["Pathway"] == p_name]
        is_hi = p_name in HIGH_PATHWAYS_SHOW
        col_main = "#d62728" if is_hi else "#1f77b4"
        for fid, fgrp in sub_p.groupby("fov_id"):
            fgrp_s = fgrp.sort_values("Quartile_Idx")
            ax.plot(fgrp_s["Quartile_Idx"], fgrp_s["Mean_Pathway_Z"], color=col_main, alpha=0.28, linewidth=1.1)
        agg = sub_p.groupby("Quartile_Idx")["Mean_Pathway_Z"].agg(["mean", "std", "count"]).reset_index()
        sem = agg["std"] / np.sqrt(np.maximum(agg["count"], 1))
        ax.errorbar(
            agg["Quartile_Idx"],
            agg["mean"],
            yerr=sem,
            color=col_main,
            linewidth=2.3,
            marker="o",
            capsize=3,
        )
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_xticks(q_xs)
        ax.set_xticklabels(q_labels, fontsize=8.5)
        short = p_name.replace("HALLMARK_", "").replace("_", " ")
        prefix = "High-Gem: " if is_hi else "Low-Gem: "
        ax.set_title(prefix + short, fontsize=9.5, pad=5)
        if c_ax == 0:
            ax.set_ylabel("Residualized Program Score (Z ± SEM)")

    fig.suptitle(
        "Quartile Dose-Response Across Density- & Time-Adjusted Patch % Geminin+ (NIR Control, 4 FOVs)",
        fontsize=12.5,
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(os.path.join(out_dir, "fig3_quartile_dose_response_pathways.png"), dpi=180)
    plt.close(fig)


def run_analysis(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.base_dir, "cache")
    grid_df = pd.read_csv(os.path.join(cache_dir, "grid_patches.csv"))
    preds = np.load(os.path.join(cache_dir, "grid_preds_fp16.npy"), mmap_mode="r")
    genes = np.load(os.path.join(args.base_dir, "gene_names.npy"), allow_pickle=True).astype(str)
    hc_set = set(np.loadtxt(args.genes_to_use, dtype=str).reshape(-1))
    keep = np.isin(genes, list(hc_set))
    sel_genes = genes[keep]
    y_all = preds[:, keep].astype(np.float64)

    summary_lines = [
        "=== Confluency-Controlled High- vs. Low-Geminin Gene Program Analysis ===",
        f"Source base dir: {args.base_dir}",
        f"High-confidence varying genes: {len(sel_genes)}",
        "",
    ]

    per_gene_tables: list[pd.DataFrame] = []
    hallmark_tables: list[pd.DataFrame] = []
    c2_tables: list[pd.DataFrame] = []
    trrust_tables: list[pd.DataFrame] = []

    saved_nir: dict[str, Any] = {}

    for cohort, c_mask in [
        ("NIR_only", (grid_df["condition"] == "NIR") & (grid_df["patch_cell_count"] > 0)),
        ("Combined_NIR_5Gy", grid_df["patch_cell_count"] > 0),
    ]:
        df_sub = grid_df[c_mask].reset_index(drop=True)
        y_coh = y_all[c_mask.to_numpy()]
        sd_y = np.std(y_coh, axis=0)
        active = sd_y > 1e-10
        y_z = np.zeros_like(y_coh)
        y_z[:, active] = (y_coh[:, active] - np.mean(y_coh[:, active], axis=0)) / sd_y[active]

        x_dens, x_pcm = build_control_matrices(df_sub)
        ry_dens = residualize(y_z, x_dens)
        ry_pcm = residualize(y_z, x_pcm)

        g_pos = df_sub["gem_pos_frac_otsu"].to_numpy(dtype=np.float64)
        g_pos_z = (g_pos - np.mean(g_pos)) / (np.std(g_pos) + 1e-12)
        rg_dens = residualize(g_pos_z, x_dens)
        rg_pcm = residualize(g_pos_z, x_pcm)

        g_area = df_sub["gem_per_area"].to_numpy(dtype=np.float64)
        g_area_z = (g_area - np.mean(g_area)) / (np.std(g_area) + 1e-12)
        rga_dens = residualize(g_area_z, x_dens)

        pr_dens = partial_corr_vec(ry_dens, rg_dens, active)
        pr_pcm = partial_corr_vec(ry_pcm, rg_pcm, active)
        pr_garea = partial_corr_vec(ry_dens, rga_dens, active)
        raw_r = partial_corr_vec(y_z, g_pos_z - np.mean(g_pos_z), active)

        # Sample-level spatial patch-swap permutation test on all 778 genes (Primary Dens+Time+FOV)
        _, z_sw_d, p_sw_d = spatial_swap_permutation_test(
            ry_dens, rg_dens, active, df_sub, n_perm=args.n_perm, seed=42
        )
        _, z_sw_p, p_sw_p = spatial_swap_permutation_test(
            ry_pcm, rg_pcm, active, df_sub, n_perm=args.n_perm, seed=43
        )
        q_sw_d = np.ones(len(sel_genes), dtype=np.float64)
        q_sw_p = np.ones(len(sel_genes), dtype=np.float64)
        if np.any(active):
            q_sw_d[active] = false_discovery_control(p_sw_d[active], method="bh")
            q_sw_p[active] = false_discovery_control(p_sw_p[active], method="bh")

        # High (Q4) vs Low (Q1) within-FOV quartile contrast via CR1 cluster-robust OLS
        is_q4 = np.zeros(len(df_sub), dtype=bool)
        is_q1 = np.zeros(len(df_sub), dtype=bool)
        for _, grp in df_sub.groupby("fov_id"):
            idxs = grp.index.to_numpy()
            v = rg_dens[idxs]
            q25, q75 = np.percentile(v, [25.0, 75.0])
            is_q1[idxs[v <= q25]] = True
            is_q4[idxs[v >= q75]] = True
        q14_mask = is_q4 | is_q1
        treat_q = is_q4[q14_mask].astype(np.float64)
        # Drop any rank-deficient columns after subsetting
        x_q14 = np.column_stack([np.ones(int(np.sum(q14_mask))), treat_q, x_dens[q14_mask, 1:]])
        delta_q, se_q, t_q, p_q = cr1_ols_binary(
            y_z[q14_mask], x_q14, target_col_idx=1, cluster_ids=df_sub.loc[q14_mask, "fov_id"].to_numpy()
        )

        # Per-FOV sign consistency per gene
        fov_list = sorted(df_sub["fov_id"].unique())
        fov_prs = np.zeros((len(fov_list), len(sel_genes)), dtype=np.float64)
        for fi, fid in enumerate(fov_list):
            fm = (df_sub["fov_id"] == fid).to_numpy()
            sub_f = df_sub.loc[fm].reset_index(drop=True)
            xf, _ = build_control_matrices(sub_f)
            # drop fov_dummies cols since single FOV: first 8 cols = [1, 7 covs]
            xf_s = xf[:, :8]
            ry_f = residualize(y_z[fm], xf_s)
            rg_f = residualize(g_pos_z[fm], xf_s)
            fov_prs[fi] = partial_corr_vec(ry_f, rg_f, active)
        same_sign_cnt = np.where(
            pr_dens >= 0,
            np.sum(fov_prs > 0, axis=0),
            np.sum(fov_prs < 0, axis=0),
        )

        pg_df = pd.DataFrame(
            {
                "Cohort": cohort,
                "Gene": sel_genes,
                "Is_Constant": ~active,
                "Raw_r_GemPos": raw_r,
                "Partial_r_DensTime": pr_dens,
                "Partial_r_DensTimePCM": pr_pcm,
                "Partial_r_GemPerArea_DensTime": pr_garea,
                "Spatial_Swap_Z_DensTime": z_sw_d,
                "Spatial_Swap_p_DensTime": p_sw_d,
                "Spatial_Swap_BH_Q_DensTime": q_sw_d,
                "Spatial_Swap_p_PCM": p_sw_p,
                "Spatial_Swap_BH_Q_PCM": q_sw_p,
                "Q4_minus_Q1_BetaZ": delta_q,
                "Q4_minus_Q1_CR1_SE": se_q,
                "Q4_minus_Q1_CR1_p": p_q,
                "FOV_SameSign_Count": same_sign_cnt.astype(int),
                "FOV_Total": len(fov_list),
            }
        ).sort_values(["Partial_r_DensTime"], ascending=False)
        per_gene_tables.append(pg_df)

        # Pathway GSEA + Sample validation
        hm_d = run_prerank_with_sample_validation(
            pr_dens, sel_genes, active, args.hallmark_gmt, df_sub, ry_dens, rg_dens, y_z,
            "gem_pos_frac_otsu", add_pcm=False, n_perm_sample=args.n_perm, top_k_validate=None,
        )
        hm_d.insert(0, "Control", "Dens+Time+FOV")
        hm_d.insert(0, "Cohort", cohort)

        hm_p = run_prerank_with_sample_validation(
            pr_pcm, sel_genes, active, args.hallmark_gmt, df_sub, ry_pcm, rg_pcm, y_z,
            "gem_pos_frac_otsu", add_pcm=True, n_perm_sample=args.n_perm, top_k_validate=None,
        )
        hm_p.insert(0, "Control", "Dens+Time+FOV+PCM")
        hm_p.insert(0, "Cohort", cohort)
        hallmark_tables.extend([hm_d, hm_p])

        if os.path.exists(args.c2_gmt):
            c2_d = run_prerank_with_sample_validation(
                pr_dens, sel_genes, active, args.c2_gmt, df_sub, ry_dens, rg_dens, y_z,
                "gem_pos_frac_otsu", add_pcm=False, n_perm_sample=args.n_perm, top_k_validate=15,
            )
            c2_d.insert(0, "Control", "Dens+Time+FOV")
            c2_d.insert(0, "Cohort", cohort)
            c2_tables.append(c2_d)

        if os.path.exists(args.trrust_gmt):
            tr_d = run_prerank_with_sample_validation(
                pr_dens, sel_genes, active, args.trrust_gmt, df_sub, ry_dens, rg_dens, y_z,
                "gem_pos_frac_otsu", add_pcm=False, n_perm_sample=args.n_perm, top_k_validate=15,
            )
            tr_d.insert(0, "Control", "Dens+Time+FOV")
            tr_d.insert(0, "Cohort", cohort)
            trrust_tables.append(tr_d)

        if cohort == "NIR_only":
            saved_nir = {
                "df_sub": df_sub,
                "ry_dens": ry_dens,
                "rg_dens": rg_dens,
                "active": active,
                "pg_df": pg_df,
                "hm_dens": hm_d,
                "hm_pcm": hm_p,
            }

        summary_lines.extend(
            [
                f"--- {cohort} (N={len(df_sub)} patches, active_genes={int(np.sum(active))}/{len(sel_genes)}) ---",
                f"  Continuous Partial_r (Dens+Time+FOV) range: [{pr_dens[active].min():+.4f}, {pr_dens[active].max():+.4f}]",
                f"  Per-gene Spatial_Swap BH_Q<0.05 (Dens+Time+FOV): {int(np.sum(q_sw_d[active] < 0.05))}/{int(np.sum(active))} | p<0.05: {int(np.sum(p_sw_d[active] < 0.05))}",
                f"  Top 10 High-Geminin genes: {', '.join([f'{r.Gene}({r.Partial_r_DensTime:+.3f},sw_p={r.Spatial_Swap_p_DensTime:.3f})' for r in pg_df[~pg_df['Is_Constant']].head(10).itertuples(index=False)])}",
                f"  Top 10 Low-Geminin genes : {', '.join([f'{r.Gene}({r.Partial_r_DensTime:+.3f},sw_p={r.Spatial_Swap_p_DensTime:.3f})' for r in pg_df[~pg_df['Is_Constant']].tail(10).iloc[::-1].itertuples(index=False)])}",
                "  Top Hallmark High-Geminin (+NES, Dens+Time+FOV):",
            ]
        )
        for _, r in hm_d.head(6).iterrows():
            summary_lines.append(
                f"    {r['Term']:40s} NES={float(r['NES']):+.3f} GSEA_q={float(r['FDR q-val']):.4g} | "
                f"swap_p={float(r['Spatial_Swap_p']):.4g} ({int(r['FOV_SameSign_Count'])}/{int(r['FOV_Total'])} FOV)"
            )
        summary_lines.append("  Top Hallmark Low-Geminin (-NES, Dens+Time+FOV):")
        for _, r in hm_d.tail(6).iloc[::-1].iterrows():
            summary_lines.append(
                f"    {r['Term']:40s} NES={float(r['NES']):+.3f} GSEA_q={float(r['FDR q-val']):.4g} | "
                f"swap_p={float(r['Spatial_Swap_p']):.4g} ({int(r['FOV_SameSign_Count'])}/{int(r['FOV_Total'])} FOV)"
            )
        summary_lines.append("")

    # Save tables
    pd.concat(per_gene_tables, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "per_gene_high_low_geminin.csv"), index=False
    )
    pd.concat(hallmark_tables, ignore_index=True).to_csv(
        os.path.join(args.output_dir, "hallmark_gsea_high_low_geminin.csv"), index=False
    )
    if c2_tables:
        pd.concat(c2_tables, ignore_index=True).to_csv(
            os.path.join(args.output_dir, "c2_gsea_high_low_geminin.csv"), index=False
        )
    if trrust_tables:
        pd.concat(trrust_tables, ignore_index=True).to_csv(
            os.path.join(args.output_dir, "trrust_gsea_high_low_geminin.csv"), index=False
        )

    # Quartile dose-response & plots on NIR_only
    hallmark_dict = load_gmt_dict(args.hallmark_gmt, set(sel_genes))
    q_path_df, _ = compute_quartile_profiles(
        saved_nir["df_sub"],
        saved_nir["rg_dens"],
        saved_nir["ry_dens"],
        sel_genes,
        saved_nir["active"],
        hallmark_dict,
    )
    q_path_df.to_csv(os.path.join(args.output_dir, "high_low_quartile_pathway_summary.csv"), index=False)

    plot_all_figures(
        saved_nir["hm_dens"],
        saved_nir["hm_pcm"],
        saved_nir["pg_df"],
        q_path_df,
        saved_nir["df_sub"],
        saved_nir["ry_dens"],
        saved_nir["rg_dens"],
        sel_genes,
        saved_nir["active"],
        args.output_dir,
    )

    summary_path = os.path.join(args.output_dir, "high_low_geminin_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    print("\n".join(summary_lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze gene programs associated with high vs low Geminin")
    parser.add_argument("--base_dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument("--genes_to_use", type=str, default=DEFAULT_HC_GENES)
    parser.add_argument("--hallmark_gmt", type=str, default=DEFAULT_HALLMARK)
    parser.add_argument("--c2_gmt", type=str, default=DEFAULT_C2)
    parser.add_argument("--trrust_gmt", type=str, default=DEFAULT_TRRUST)
    parser.add_argument("--n_perm", type=int, default=2000)
    parser.add_argument("--output_dir", type=str, default=f"{DEFAULT_BASE_DIR}/high_low_geminin_programs")
    args = parser.parse_args()
    run_analysis(args)


if __name__ == "__main__":
    main()
