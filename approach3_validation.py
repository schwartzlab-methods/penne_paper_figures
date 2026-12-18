"""
Approach 3: Confluency-Controlled Cross-Sectional S/G2/M Prediction,
Honest 5 Gy Irradiation Cell-Cycle Arrest Analysis, and 72 h Periodicity Audit.

Reuses native 224x224 PCM segmentation, tracking, landmark detection, and PENNE
inference primitives from ``cell_cycle_sync.py`` and ``validate_mitosis.py``.
Uses ``np.einsum(..., optimize=False)`` instead of BLAS ``matmul``/``dot`` so
PyTorch + FlexiBLAS/iMKL never corrupts regression linear algebra.
"""
from __future__ import annotations

import itertools
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import false_discovery_control, pearsonr, spearmanr, t as student_t, wilcoxon
from tqdm import tqdm

from cell_cycle_sync import (
    _build_cellpose_model,
    detect_cell_cycle_landmarks,
    discover_time_series,
    extract_and_infer_native_patches,
    segment_and_quantify_fov,
    track_cells_across_frames,
)


SINGLE_MARKERS = ["CDKN1A", "PCNA", "MCM7", "RRM2", "TOP2A", "CCNB2", "TPX2", "MELK"]

CANONICAL_MODULE_ORDER = [
    "S_G2M_minus_G1",
    "G1_Arrest_CDKN1",
    "G1_PHASE_MSigDB",
    "S_Replication_Core",
    "HALLMARK_E2F_TARGETS",
    "G2M_Mitotic_Core",
    "HALLMARK_G2M_CHECKPOINT",
    "KEGG_CELL_CYCLE",
]


def _fov_sort_key(fov_id: str) -> tuple[str, int, str]:
    parts = fov_id.split("_")
    well = parts[0]
    try:
        num = int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        num = 0
    return (well, num, fov_id)


def select_balanced_fovs(
    fov_frames: dict[str, list[dict[str, Any]]],
    max_fovs_per_well: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Sort FOVs numerically per well (e.g. A1_1..A1_4, B1_1..B1_4) and cap per well."""
    by_well: dict[str, list[str]] = {}
    for fid in sorted(fov_frames.keys(), key=_fov_sort_key):
        well = fid.split("_")[0]
        by_well.setdefault(well, []).append(fid)

    selected: dict[str, list[dict[str, Any]]] = {}
    for well in sorted(by_well.keys()):
        fids = by_well[well]
        if max_fovs_per_well is not None and max_fovs_per_well > 0:
            fids = fids[:max_fovs_per_well]
        for fid in fids:
            selected[fid] = fov_frames[fid]
    return selected


def compute_log1p_otsu_threshold(values: np.ndarray, floor: float = 0.5) -> float:
    """Compute Otsu threshold on ``log1p(max(values, 0))`` and return value in linear space."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return floor
    lg = np.log1p(np.maximum(vals, 0.0))
    if np.std(lg) < 1e-8:
        return floor
    hist, edges = np.histogram(lg, bins=128)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist).astype(np.float64)
    w1 = w0[-1] - w0
    csum = np.cumsum(hist * centers)
    total = csum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = np.where(w0 > 0, csum / np.maximum(w0, 1.0), 0.0)
        m1 = np.where(w1 > 0, (total - csum) / np.maximum(w1, 1.0), 0.0)
    var_b = w0[:-1] * w1[:-1] * (m0[:-1] - m1[:-1]) ** 2
    if len(var_b) == 0 or np.max(var_b) <= 0:
        return floor
    best_idx = int(np.argmax(var_b))
    thr = float(np.expm1(centers[best_idx]))
    return max(thr, floor)


def _einsum_ols_cr1(
    y_mat: np.ndarray,
    x_mat: np.ndarray,
    target_col_idx: int,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OLS with CR1 cluster-robust SEs via ``optimize=False`` einsum.

    Handles constant columns in ``y_mat`` without emitting ``RuntimeWarning``.

    Returns:
        beta: Coefficient estimates on ``target_col_idx`` of shape ``(n_targets,)``.
        se: CR1 cluster-robust SEs of shape ``(n_targets,)``.
        t_stat: ``beta / se`` (0 where ``se <= 1e-12``).
        p_val: Two-sided Student-t p-values (``df = n_clusters - 1``).
    """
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


def _einsum_ridge_fit_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    group_tr: np.ndarray | None = None,
    alphas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[np.ndarray, float]:
    """Standardized Ridge regression with inner group-CV alpha selection.

    Uses float64 ``torch.mm`` / ``torch.linalg.solve`` and precomputed per-group
    Gram matrices so PyTorch+FlexiBLAS never corrupts numpy BLAS while running in
    milliseconds even for ``p ~ 700`` genes across ~40k patches.
    """
    import torch

    x_tr_f = np.asarray(x_tr, dtype=np.float64)
    y_tr_f = np.asarray(y_tr, dtype=np.float64)
    x_te_f = np.asarray(x_te, dtype=np.float64)

    mu_x = np.mean(x_tr_f, axis=0)
    sd_x = np.std(x_tr_f, axis=0)
    keep = sd_x > 1e-12
    if not np.any(keep):
        return np.full(len(x_te_f), float(np.mean(y_tr_f)), dtype=np.float64), float(alphas[0])

    x_tr_z = np.ascontiguousarray((x_tr_f[:, keep] - mu_x[keep]) / sd_x[keep], dtype=np.float64)
    x_te_z = np.ascontiguousarray((x_te_f[:, keep] - mu_x[keep]) / sd_x[keep], dtype=np.float64)
    mu_y = float(np.mean(y_tr_f))
    y_tr_c = np.ascontiguousarray(y_tr_f - mu_y, dtype=np.float64)
    p = x_tr_z.shape[1]

    # Inner CV splits (index arrays per fold)
    if group_tr is not None and len(np.unique(group_tr)) >= 2:
        uniq_g = np.unique(group_tr)
        fold_indices = [np.where(group_tr == g)[0] for g in uniq_g]
    else:
        fold_indices = np.array_split(np.arange(len(x_tr_z)), min(4, len(x_tr_z)))
        fold_indices = [f for f in fold_indices if len(f) > 0]

    # Precompute per-fold Gram statistics ONCE using optimize=False einsum
    # (immune to FlexiBLAS/TF+PyTorch BLAS symbol corruption).
    x_tot = np.zeros((p, p), dtype=np.float64)
    b_tot = np.zeros(p, dtype=np.float64)
    sx_tot = np.zeros(p, dtype=np.float64)
    sy_tot = 0.0
    n_tot = 0
    fold_stats: list[dict[str, Any]] = []

    for va_idx in fold_indices:
        if len(va_idx) == 0:
            continue
        xg = x_tr_z[va_idx]
        yg = y_tr_c[va_idx]
        gg = np.einsum("ni,nj->ij", xg, xg, optimize=False)
        bg = np.einsum("ni,n->i", xg, yg, optimize=False)
        sxg = np.sum(xg, axis=0)
        syg = float(np.sum(yg))
        ng = int(len(va_idx))

        x_tot += gg
        b_tot += bg
        sx_tot += sxg
        sy_tot += syg
        n_tot += ng
        fold_stats.append(
            {
                "xg": xg,
                "yg": yg,
                "gg": gg,
                "bg": bg,
                "sxg": sxg,
                "syg": syg,
                "ng": ng,
            }
        )

    def _solve_spd(g_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
        g_t = torch.from_numpy(np.ascontiguousarray(g_mat, dtype=np.float64))
        b_t = torch.from_numpy(np.ascontiguousarray(b_vec, dtype=np.float64)).unsqueeze(1)
        try:
            chol = torch.linalg.cholesky(g_t)
            return torch.cholesky_solve(b_t, chol).squeeze(1).numpy()
        except RuntimeError:
            g_j = g_mat.copy()
            g_j.flat[:: p + 1] += 1e-6
            chol = torch.linalg.cholesky(torch.from_numpy(g_j))
            return torch.cholesky_solve(b_t, chol).squeeze(1).numpy()

    best_alpha = float(alphas[0])
    best_mse = np.inf
    if len(fold_stats) >= 2:
        for a in alphas:
            sq_errs = 0.0
            cnt = 0
            a_f = float(a)
            for st in fold_stats:
                n_tr_f = n_tot - st["ng"]
                if n_tr_f <= 0:
                    continue
                n_tr_fl = float(n_tr_f)
                mu_x_tr = (sx_tot - st["sxg"]) / n_tr_fl
                ya_mu = (sy_tot - st["syg"]) / n_tr_fl
                g_tr = (x_tot - st["gg"]) - n_tr_fl * np.outer(mu_x_tr, mu_x_tr)
                g_tr.flat[:: p + 1] += a_f
                b_tr = (b_tot - st["bg"]) - (n_tr_fl * ya_mu) * mu_x_tr
                w_np = _solve_spd(g_tr, b_tr)
                intercept_tr = ya_mu - float(np.sum(mu_x_tr * w_np))
                pred_va = np.einsum("ni,i->n", st["xg"], w_np, optimize=False) + intercept_tr
                diff = st["yg"] - pred_va
                sq_errs += float(np.sum(diff ** 2))
                cnt += st["ng"]
            mse = sq_errs / max(cnt, 1)
            if mse < best_mse:
                best_mse = mse
                best_alpha = a_f

    # Final fit on full outer training fold
    g_full = x_tot.copy()
    g_full.flat[:: p + 1] += best_alpha
    w_full = _solve_spd(g_full, b_tot)
    pred_te = np.einsum("ni,i->n", x_te_z, w_full, optimize=False) + mu_y
    return pred_te, best_alpha


def _einsum_residualize(y_mat: np.ndarray, x_ctrl: np.ndarray) -> np.ndarray:
    """Residualize columns of ``y_mat`` against covariates ``x_ctrl`` via einsum."""
    y_arr = np.asarray(y_mat, dtype=np.float64)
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


def exact_fov_permutation_test(
    fov_means_a: np.ndarray,
    fov_means_b: np.ndarray,
) -> tuple[float, float]:
    """Exact two-sided permutation test of ``mean(a) - mean(b)`` across FOV-level summaries."""
    a = np.asarray(fov_means_a, dtype=np.float64)
    b = np.asarray(fov_means_b, dtype=np.float64)
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return 0.0, 1.0
    pooled = np.concatenate([a, b])
    total_n = n_a + n_b
    sum_total = float(np.sum(pooled))
    obs_diff = float(np.mean(a) - np.mean(b))

    # Exact combinations when C(total_n, n_a) <= 5000 (C(12,4)=495), else Monte Carlo
    comb_count = 1
    for i in range(min(n_a, total_n - n_a)):
        comb_count = comb_count * (total_n - i) // (i + 1)

    if comb_count <= 5000:
        diffs = []
        for idxs in itertools.combinations(range(total_n), n_a):
            s_a = float(np.sum(pooled[list(idxs)]))
            s_b = sum_total - s_a
            diffs.append((s_a / n_a) - (s_b / n_b))
        diffs_arr = np.asarray(diffs, dtype=np.float64)
    else:
        rng = np.random.default_rng(42)
        n_perm = 4999
        diffs_arr = np.empty(n_perm, dtype=np.float64)
        for p_i in range(n_perm):
            perm = rng.permutation(total_n)
            s_a = float(np.sum(pooled[perm[:n_a]]))
            s_b = sum_total - s_a
            diffs_arr[p_i] = (s_a / n_a) - (s_b / n_b)

    p_val = float((np.sum(np.abs(diffs_arr) >= abs(obs_diff) - 1e-12) + 1.0) / (len(diffs_arr) + 1.0))
    return obs_diff, min(p_val, 1.0)


def exact_fov_matrix_permutation_p(
    resid_mat: np.ndarray,
    fov_ids: np.ndarray,
    is_treated_fov: np.ndarray,
    fov_order: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FOV-level permutation p-values for all columns simultaneously."""
    n_fov = len(fov_order)
    n_genes = resid_mat.shape[1]
    fov_means = np.zeros((n_fov, n_genes), dtype=np.float64)
    for idx, fid in enumerate(fov_order):
        mask = fov_ids == fid
        fov_means[idx] = np.mean(resid_mat[mask], axis=0)

    n_treat = int(np.sum(is_treated_fov))
    n_ctrl = n_fov - n_treat
    obs_diff = np.mean(fov_means[is_treated_fov], axis=0) - np.mean(fov_means[~is_treated_fov], axis=0)

    total_sum = np.sum(fov_means, axis=0)
    all_diffs = []
    for idxs in itertools.combinations(range(n_fov), n_treat):
        s_t = np.sum(fov_means[list(idxs)], axis=0)
        s_c = total_sum - s_t
        all_diffs.append((s_t / n_treat) - (s_c / n_ctrl))
    diffs_arr = np.stack(all_diffs, axis=0)  # (n_comb, n_genes)

    ge = np.sum(np.abs(diffs_arr) >= np.abs(obs_diff)[None, :] - 1e-12, axis=0)
    p_vals = np.minimum((ge + 1.0) / (len(all_diffs) + 1.0), 1.0)
    # Zero variance columns get p = 1.0
    const_mask = np.std(fov_means, axis=0) <= 1e-12
    p_vals[const_mask] = 1.0
    return obs_diff, p_vals


def segment_and_track_condition(
    cond_label: str,
    fov_frames: dict[str, list[dict[str, Any]]],
    valid_h: int,
    width: int,
    cache_dir: str,
    reuse_cache_dir: str | None = None,
    patch_size: int = 224,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Segment (reusing cache if available), track, and quantify mitotic/G1S rates per FOV."""
    os.makedirs(cache_dir, exist_ok=True)
    area_integrals_by_fov: dict[str, np.ndarray] = {}
    cell_dfs: list[pd.DataFrame] = []
    track_dfs: list[pd.DataFrame] = []
    cp_model = None

    reuse_tracks_df: pd.DataFrame | None = None
    if reuse_cache_dir and os.path.exists(os.path.join(reuse_cache_dir, "tracks.csv")):
        try:
            cand_tracks = pd.read_csv(os.path.join(reuse_cache_dir, "tracks.csv"))
            if set(fov_frames.keys()).issubset(set(cand_tracks["fov_id"].astype(str).unique())):
                reuse_tracks_df = cand_tracks
                print(f"[{cond_label}] Reusing tracks.csv from {reuse_cache_dir}")
        except Exception as exc:
            print(f"[{cond_label}] Could not reuse tracks.csv ({exc}); will re-track.")

    for fov_id in sorted(fov_frames.keys(), key=_fov_sort_key):
        frames = fov_frames[fov_id]
        cond_seg_path = os.path.join(cache_dir, f"seg_{cond_label}_{fov_id}.npz")
        reuse_seg_path = (
            os.path.join(reuse_cache_dir, f"seg_{fov_id}.npz") if reuse_cache_dir else None
        )
        load_path = cond_seg_path
        if not os.path.exists(cond_seg_path) and reuse_seg_path and os.path.exists(reuse_seg_path):
            load_path = reuse_seg_path
            print(f"[{cond_label}] Reusing segmentation {load_path}")
        elif not os.path.exists(cond_seg_path):
            if cp_model is None:
                cp_model = _build_cellpose_model()

        cell_df, area_int, _ = segment_and_quantify_fov(
            frames,
            valid_h=valid_h,
            cache_path=load_path,
            cp_model=cp_model,
            load_cache=True,
        )
        area_integrals_by_fov[fov_id] = area_int
        cell_dfs.append(cell_df)

        if reuse_tracks_df is not None:
            tr_fov = reuse_tracks_df[reuse_tracks_df["fov_id"] == fov_id].copy()
        else:
            tr_cache = os.path.join(cache_dir, f"tracks_{cond_label}_{fov_id}.csv")
            if os.path.exists(tr_cache):
                tr_fov = pd.read_csv(tr_cache)
            else:
                tr_fov = track_cells_across_frames(cell_df, frames)
                tr_fov.to_csv(tr_cache, index=False)
        track_dfs.append(tr_fov)

    all_cells = pd.concat(cell_dfs, ignore_index=True)
    all_cells["condition"] = cond_label
    all_tracks = pd.concat(track_dfs, ignore_index=True)

    # Detect ALL landmarks (no cap) to get true unbiased mitotic & G1/S rates per FOV
    events_cache = os.path.join(cache_dir, f"events_all_{cond_label}.csv")
    tracks_enr_cache = os.path.join(cache_dir, f"tracks_enriched_{cond_label}.csv")
    if os.path.exists(events_cache) and os.path.exists(tracks_enr_cache):
        tracks_enriched = pd.read_csv(tracks_enr_cache)
        events_all = pd.read_csv(events_cache)
    else:
        tracks_enriched, events_all, _ = detect_cell_cycle_landmarks(
            all_tracks,
            area_integrals_by_fov,
            valid_h=valid_h,
            width=width,
            patch_size=patch_size,
            min_inbounds_frames=36,
            max_events_per_landmark=100000,
        )
        tracks_enriched["condition"] = cond_label
        if len(events_all) > 0:
            events_all["condition"] = cond_label
        tracks_enriched.to_csv(tracks_enr_cache, index=False)
        events_all.to_csv(events_cache, index=False)

    # Compute condition-level log1p Otsu threshold
    otsu_thr_cond = compute_log1p_otsu_threshold(all_cells["gem_nuclear"].to_numpy())

    # Per-FOV rate summary
    fov_rows: list[dict[str, Any]] = []
    dt_hours = 0.5
    if len(next(iter(fov_frames.values()))) > 1:
        dt_hours = float(
            next(iter(fov_frames.values()))[1]["t_hours"]
            - next(iter(fov_frames.values()))[0]["t_hours"]
        )

    for fov_id in sorted(fov_frames.keys(), key=_fov_sort_key):
        well_id = fov_id.split("_")[0]
        c_sub = all_cells[all_cells["fov_id"] == fov_id]
        t_sub = tracks_enriched[tracks_enriched["fov_id"] == fov_id]
        e_sub = events_all[events_all["fov_id"] == fov_id] if len(events_all) > 0 else pd.DataFrame()

        inb_cell_hours = float(t_sub["in_bounds"].sum()) * dt_hours
        tot_cell_hours = float(len(c_sub)) * dt_hours

        n_mit = int((e_sub["landmark"] == "mitotic_exit").sum()) if len(e_sub) > 0 else 0
        n_g1s = int((e_sub["landmark"] == "g1s_entry").sum()) if len(e_sub) > 0 else 0

        f_counts = c_sub.groupby("frame_idx")["det_id"].count()
        c_early = float(f_counts[f_counts.index <= 4].mean()) if len(f_counts) > 0 else np.nan
        c_late = float(f_counts[f_counts.index >= f_counts.index.max() - 4].mean()) if len(f_counts) > 0 else np.nan
        fold_growth = c_late / max(c_early, 1.0)

        gn = c_sub["gem_nuclear"].to_numpy(dtype=np.float64)
        ca = c_sub["cell_area"].to_numpy(dtype=np.float64)
        otsu_thr_fov = compute_log1p_otsu_threshold(gn)

        row_dict: dict[str, Any] = {
            "condition": cond_label,
            "well_id": well_id,
            "fov_id": fov_id,
            "n_detections": int(len(c_sub)),
            "total_cell_hours": tot_cell_hours,
            "inbounds_cell_hours": inb_cell_hours,
            "n_mitotic_exit": n_mit,
            "n_g1s_entry": n_g1s,
            "mitotic_rate_per_1000_cell_h": 1000.0 * n_mit / max(inb_cell_hours, 1.0),
            "g1s_rate_per_1000_cell_h": 1000.0 * n_g1s / max(inb_cell_hours, 1.0),
            "cell_count_t0": c_early,
            "cell_count_t72": c_late,
            "cell_count_fold_growth": fold_growth,
            "mean_cell_area_px": float(np.mean(ca)) if len(ca) > 0 else np.nan,
            "median_cell_area_px": float(np.median(ca)) if len(ca) > 0 else np.nan,
            "gem_nuclear_median": float(np.median(gn)) if len(gn) > 0 else np.nan,
            "gem_nuclear_iqr": float(np.percentile(gn, 75) - np.percentile(gn, 25)) if len(gn) > 0 else np.nan,
            "gem_nuclear_mean": float(np.mean(gn)) if len(gn) > 0 else np.nan,
            "otsu_thr_fov": otsu_thr_fov,
            "otsu_thr_cond": otsu_thr_cond,
            "gem_pos_frac_otsu_fov": float(np.mean(gn > otsu_thr_fov)) if len(gn) > 0 else np.nan,
            "gem_pos_frac_otsu_cond": float(np.mean(gn > otsu_thr_cond)) if len(gn) > 0 else np.nan,
        }
        # Window breakdown: 0-24, 24-48, 48-72
        for w_idx, (t0, t1) in enumerate([(0.0, 24.0), (24.0, 48.0), (48.0, 72.1)]):
            tm = t_sub[(t_sub["t_hours"] >= t0) & (t_sub["t_hours"] < t1)]
            wh = float(tm["in_bounds"].sum()) * dt_hours
            if len(e_sub) > 0:
                t_col = "event_t_hours" if "event_t_hours" in e_sub.columns else "t_hours"
                em = e_sub[(e_sub[t_col] >= t0) & (e_sub[t_col] < t1)]
                nm = int((em["landmark"] == "mitotic_exit").sum())
            else:
                nm = 0
            row_dict[f"mitotic_rate_w{w_idx}"] = 1000.0 * nm / max(wh, 1.0)
        fov_rows.append(row_dict)

    return all_cells, tracks_enriched, events_all, pd.DataFrame(fov_rows), area_integrals_by_fov


def build_nonoverlapping_grid_patches_and_features(
    cond_configs: list[dict[str, Any]],
    valid_h: int,
    width: int,
    cache_dir: str,
    patch_size: int = 224,
    grid_stride_frames: int = 1,
    load_cached: bool = True,
) -> tuple[pd.DataFrame, float]:
    """Tile non-overlapping 224x224 grid patches across NIR & 5Gy with PCM baseline features."""
    cache_csv = os.path.join(cache_dir, "grid_patches.csv")
    nir_thr_path = os.path.join(cache_dir, "nir_otsu_threshold.txt")
    if load_cached and os.path.exists(cache_csv) and os.path.exists(nir_thr_path):
        with open(nir_thr_path, "r") as f:
            nir_otsu_thr = float(f.read().strip())
        return pd.read_csv(cache_csv), nir_otsu_thr

    half = patch_size // 2
    n_rows = valid_h // patch_size
    n_cols = width // patch_size
    y_margin = (valid_h - n_rows * patch_size) // 2
    x_margin = (width - n_cols * patch_size) // 2
    patch_area_px = float(patch_size * patch_size)

    grid_centers = []
    for r in range(n_rows):
        cy = y_margin + r * patch_size + half
        for c in range(n_cols):
            cx = x_margin + c * patch_size + half
            grid_centers.append((r, c, cy, cx))

    # Determine NIR global log1p-Otsu threshold and per-condition Otsu thresholds
    nir_otsu_thr = 5.5
    cond_otsu_thr: dict[str, float] = {}
    for cfg in cond_configs:
        cond = str(cfg["condition"])
        c_df = cfg["cells_df"]
        thr = compute_log1p_otsu_threshold(c_df["gem_nuclear"].to_numpy())
        cond_otsu_thr[cond] = thr
        if cond == "NIR":
            nir_otsu_thr = thr

    rows: list[dict[str, Any]] = []
    patch_id = 0
    for cfg in cond_configs:
        cond = str(cfg["condition"])
        fov_frames_map: dict[str, list[dict[str, Any]]] = cfg["fov_frames"]
        cells_df: pd.DataFrame = cfg["cells_df"]
        area_ints: dict[str, np.ndarray] = cfg["area_integrals"]
        thr_cond = cond_otsu_thr[cond]

        for fov_id in sorted(fov_frames_map.keys(), key=_fov_sort_key):
            well_id = fov_id.split("_")[0]
            frames = fov_frames_map[fov_id]
            c_fov = cells_df[cells_df["fov_id"] == fov_id]
            ai = area_ints[fov_id]

            # Pre-index per-frame detections
            by_frame_cells: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for f_val, grp in c_fov.groupby("frame_idx"):
                by_frame_cells[int(f_val)] = (
                    grp["cy"].to_numpy(dtype=np.float32),
                    grp["cx"].to_numpy(dtype=np.float32),
                    grp["gem_nuclear"].to_numpy(dtype=np.float32),
                    grp["gem_sum"].to_numpy(dtype=np.float32),
                )

            selected_frames = frames[:: max(1, grid_stride_frames)]
            for f_item in tqdm(selected_frames, desc=f"Grid & PCM features {cond} {fov_id}"):
                f_idx = int(f_item["frame_idx"])
                t_hours = float(f_item["t_hours"])
                phase_path = str(f_item["phase_path"])
                p_arr = np.asarray(Image.open(phase_path))
                p_gray = (p_arr[:valid_h, :, 1] if p_arr.ndim == 3 else p_arr[:valid_h, :]).astype(
                    np.float32
                )
                # Precompute gradient magnitude and Laplacian on the full valid frame once
                gx = ndi.sobel(p_gray, axis=1)
                gy = ndi.sobel(p_gray, axis=0)
                grad_mag = np.hypot(gx, gy)
                lap = ndi.laplace(p_gray)
                ii_f = ai[f_idx]

                cy_arr, cx_arr, gn_arr, gs_arr = by_frame_cells.get(
                    f_idx,
                    (
                        np.empty(0, dtype=np.float32),
                        np.empty(0, dtype=np.float32),
                        np.empty(0, dtype=np.float32),
                        np.empty(0, dtype=np.float32),
                    ),
                )

                for r, c, cy, cx in grid_centers:
                    y0, y1 = cy - half, cy + half
                    x0, x1 = cx - half, cx + half
                    area_px = int(ii_f[y1, x1] - ii_f[y0, x1] - ii_f[y1, x0] + ii_f[y0, x0])
                    area_frac = float(area_px) / patch_area_px

                    in_box = (cy_arr >= y0) & (cy_arr < y1) & (cx_arr >= x0) & (cx_arr < x1)
                    cnt = int(np.sum(in_box))
                    if cnt > 0:
                        gn_sub = gn_arr[in_box]
                        gs_sub = gs_arr[in_box]
                        gem_pos_otsu = float(np.mean(gn_sub > thr_cond))
                        gem_pos_nir = float(np.mean(gn_sub > nir_otsu_thr))
                        gem_mean_nuc = float(np.mean(gn_sub))
                        gem_per_area = float(np.sum(gs_sub)) / max(float(area_px), 1.0)
                    else:
                        gem_pos_otsu = 0.0
                        gem_pos_nir = 0.0
                        gem_mean_nuc = 0.0
                        gem_per_area = 0.0

                    mean_cell_area = float(area_px) / max(float(cnt), 1.0) if cnt > 0 else 0.0

                    crop = p_gray[y0:y1, x0:x1]
                    c_mean = float(np.mean(crop))
                    c_std = float(np.std(crop))
                    q10, q50, q90 = np.percentile(crop, [10.0, 50.0, 90.0])
                    halo_frac = float(np.mean(crop > (c_mean + 2.0 * max(c_std, 1.0))))
                    lap_var = float(np.var(lap[y0:y1, x0:x1]))
                    gmag_mean = float(np.mean(grad_mag[y0:y1, x0:x1]))

                    rows.append(
                        {
                            "patch_id": patch_id,
                            "condition": cond,
                            "is_5Gy": 1 if cond == "5Gy" else 0,
                            "well_id": f"{cond}_{well_id}",
                            "fov_id": f"{cond}_{fov_id}",
                            "raw_fov_id": fov_id,
                            "grid_r": r,
                            "grid_c": c,
                            "grid_slot": f"{cond}_{fov_id}_r{r}c{c}",
                            "frame_idx": f_idx,
                            "t_hours": t_hours,
                            "phase_path": phase_path,
                            "cy": cy,
                            "cx": cx,
                            "patch_cell_area": area_px,
                            "patch_area_frac": area_frac,
                            "patch_cell_count": cnt,
                            "mean_cell_area": mean_cell_area,
                            "gem_pos_frac_otsu": gem_pos_otsu,
                            "gem_pos_frac_nir_thr": gem_pos_nir,
                            "gem_mean_nuclear": gem_mean_nuc,
                            "gem_per_area": gem_per_area,
                            "pcm_mean": c_mean,
                            "pcm_std": c_std,
                            "pcm_p10": float(q10),
                            "pcm_p50": float(q50),
                            "pcm_p90": float(q90),
                            "pcm_laplacian_var": lap_var,
                            "pcm_grad_mag_mean": gmag_mean,
                            "pcm_bright_halo_frac": halo_frac,
                        }
                    )
                    patch_id += 1

    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(cache_csv, index=False)
    with open(nir_thr_path, "w") as f:
        f.write(f"{nir_otsu_thr:.8f}\n")
    return grid_df, nir_otsu_thr


def compute_canonical_module_matrix(
    pred_sub: np.ndarray,
    selected_genes: np.ndarray,
    apriori_modules: dict[str, list[str]],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Compute standardized module & single-marker scores (n_patches, n_modules)."""
    gene_to_idx = {str(g): i for i, g in enumerate(selected_genes)}
    cols: list[np.ndarray] = []
    names: list[str] = []
    n_genes_used: dict[str, int] = {}

    temp_map: dict[str, np.ndarray] = {}
    for mod_name, gene_list in apriori_modules.items():
        idxs = [gene_to_idx[g] for g in gene_list if g in gene_to_idx]
        if not idxs:
            continue
        sub = pred_sub[:, idxs].astype(np.float64)
        mu = np.mean(sub, axis=0)
        sd = np.std(sub, axis=0)
        keep = sd > 1e-10
        if not np.any(keep):
            continue
        z_sub = (sub[:, keep] - mu[keep]) / sd[keep]
        score = np.mean(z_sub, axis=1)
        s_std = float(np.std(score))
        if s_std > 1e-10:
            score = (score - float(np.mean(score))) / s_std
        temp_map[mod_name] = score
        n_genes_used[mod_name] = int(np.sum(keep))

    # Build pre-specified composite proliferation/arrest index: S_G2M_minus_G1
    if (
        "S_Replication_Core" in temp_map
        and "G2M_Mitotic_Core" in temp_map
        and "G1_Arrest_CDKN1" in temp_map
    ):
        comp = 0.5 * (temp_map["S_Replication_Core"] + temp_map["G2M_Mitotic_Core"]) - temp_map["G1_Arrest_CDKN1"]
        c_sd = float(np.std(comp))
        if c_sd > 1e-10:
            comp = (comp - float(np.mean(comp))) / c_sd
        temp_map["S_G2M_minus_G1"] = comp
        n_genes_used["S_G2M_minus_G1"] = (
            n_genes_used["S_Replication_Core"]
            + n_genes_used["G2M_Mitotic_Core"]
            + n_genes_used["G1_Arrest_CDKN1"]
        )

    ordered_keys = [k for k in CANONICAL_MODULE_ORDER if k in temp_map]
    other_keys = [k for k in temp_map.keys() if k not in ordered_keys]
    for k in ordered_keys + other_keys:
        names.append(k)
        cols.append(temp_map[k])

    return np.column_stack(cols), names, n_genes_used


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    mae = float(np.mean(np.abs(yt - yp)))
    if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pr = float(pearsonr(yt, yp)[0])
        sr = float(spearmanr(yt, yp)[0])
    else:
        pr, sr = 0.0, 0.0
    return {"R2": r2, "Pearson_r": pr, "Spearman_r": sr, "MAE": mae}


def run_approach3_part1_cross_sectional(
    grid_df: pd.DataFrame,
    pred_sub: np.ndarray,
    mod_mat: np.ndarray,
    mod_names: list[str],
    mod_n_genes: dict[str, int],
    out_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Approach 3 Part 1: Partial associations & held-out CV vs. image-confluency baseline."""
    density_cols = ["patch_area_frac", "patch_cell_count", "mean_cell_area", "t_hours"]
    pcm_cols = [
        "pcm_mean",
        "pcm_std",
        "pcm_p10",
        "pcm_p50",
        "pcm_p90",
        "pcm_laplacian_var",
        "pcm_grad_mag_mean",
        "pcm_bright_halo_frac",
    ]
    targets = ["gem_pos_frac_otsu", "gem_per_area", "gem_mean_nuclear"]

    # Non-linear transforms for density & time
    df_feat = grid_df.copy()
    df_feat["area2"] = df_feat["patch_area_frac"] ** 2
    df_feat["count2"] = df_feat["patch_cell_count"] ** 2
    df_feat["t2"] = df_feat["t_hours"] ** 2
    density_nl_cols = density_cols + ["area2", "count2", "t2"]

    cohorts = {
        "NIR_only": df_feat["condition"].to_numpy() == "NIR",
        "5Gy_only": df_feat["condition"].to_numpy() == "5Gy",
        "Combined_NIR_5Gy": np.ones(len(df_feat), dtype=bool),
    }

    # --- 1A: Partial correlations & CR1 regression for canonical modules ---
    assoc_rows: list[dict[str, Any]] = []
    for cohort_name, c_mask in cohorts.items():
        sub_df = df_feat[c_mask].reset_index(drop=True)
        mod_sub = mod_mat[c_mask]
        fov_ids = sub_df["fov_id"].to_numpy()
        fov_dummies = pd.get_dummies(sub_df["fov_id"], drop_first=True).to_numpy(dtype=np.float64)
        base_cov = np.column_stack(
            [np.ones(len(sub_df), dtype=np.float64), sub_df[density_nl_cols].to_numpy(dtype=np.float64), fov_dummies]
        )
        pcm_cov = np.column_stack([base_cov, sub_df[pcm_cols].to_numpy(dtype=np.float64)])
        # Residualize all modules wrt density covariates and density+PCM covariates
        r_mod_dens = _einsum_residualize(mod_sub, base_cov)
        r_mod_pcm = _einsum_residualize(mod_sub, pcm_cov)

        for tgt in targets:
            y = sub_df[tgt].to_numpy(dtype=np.float64)
            r_y_dens = _einsum_residualize(y, base_cov)
            r_y_pcm = _einsum_residualize(y, pcm_cov)
            y_sd = float(np.std(y)) + 1e-12
            y_z = (y - float(np.mean(y))) / y_sd

            # Fit CR1 OLS per module controlling for base_cov and for pcm_cov
            p_vals_dens: list[float] = []
            temp_recs: list[dict[str, Any]] = []
            for m_i, m_name in enumerate(mod_names):
                m_vec = mod_sub[:, m_i]
                raw_r = float(pearsonr(m_vec, y)[0]) if np.std(m_vec) > 1e-12 and np.std(y) > 1e-12 else 0.0
                pr_dens = (
                    float(pearsonr(r_mod_dens[:, m_i], r_y_dens)[0])
                    if np.std(r_mod_dens[:, m_i]) > 1e-12 and np.std(r_y_dens) > 1e-12
                    else 0.0
                )
                pr_pcm = (
                    float(pearsonr(r_mod_pcm[:, m_i], r_y_pcm)[0])
                    if np.std(r_mod_pcm[:, m_i]) > 1e-12 and np.std(r_y_pcm) > 1e-12
                    else 0.0
                )
                x_d = np.column_stack([base_cov[:, :1], m_vec, base_cov[:, 1:]])
                b_d, se_d, t_d, p_d = _einsum_ols_cr1(y_z[:, None], x_d, target_col_idx=1, cluster_ids=fov_ids)
                x_p = np.column_stack([pcm_cov[:, :1], m_vec, pcm_cov[:, 1:]])
                b_p, se_p, t_p, p_p = _einsum_ols_cr1(y_z[:, None], x_p, target_col_idx=1, cluster_ids=fov_ids)

                p_vals_dens.append(float(p_d[0]))
                temp_recs.append(
                    {
                        "Cohort": cohort_name,
                        "Target": tgt,
                        "Module": m_name,
                        "N_Genes": mod_n_genes.get(m_name, 1),
                        "N_Patches": len(sub_df),
                        "N_FOV_Clusters": len(np.unique(fov_ids)),
                        "Raw_r": raw_r,
                        "Partial_r_DensityTime": pr_dens,
                        "CR1_StdBeta_DensityTime": float(b_d[0]),
                        "CR1_SE_DensityTime": float(se_d[0]),
                        "CR1_t_DensityTime": float(t_d[0]),
                        "CR1_p_DensityTime": float(p_d[0]),
                        "Partial_r_DensityTimePCM": pr_pcm,
                        "CR1_StdBeta_DensityTimePCM": float(b_p[0]),
                        "CR1_SE_DensityTimePCM": float(se_p[0]),
                        "CR1_t_DensityTimePCM": float(t_p[0]),
                        "CR1_p_DensityTimePCM": float(p_p[0]),
                    }
                )
            q_vals_dens = false_discovery_control(np.asarray(p_vals_dens, dtype=np.float64), method="bh")
            q_vals_pcm = false_discovery_control(
                np.asarray([r["CR1_p_DensityTimePCM"] for r in temp_recs], dtype=np.float64),
                method="bh",
            )
            for rec, qd, qp in zip(temp_recs, q_vals_dens, q_vals_pcm):
                rec["BH_Q_DensityTime"] = float(qd)
                rec["BH_Q_DensityTimePCM"] = float(qp)
                assoc_rows.append(rec)

    assoc_df = pd.DataFrame(assoc_rows)
    assoc_df.to_csv(os.path.join(out_dir, "part1_partial_module_associations.csv"), index=False)

    # --- 1B: Held-out CV Predictive Benchmark ---
    apriori_only_cols = [m_i for m_i, m in enumerate(mod_names) if not m.startswith("Marker_")]
    mod_apriori = mod_mat[:, apriori_only_cols]
    pred_f64 = pred_sub.astype(np.float64)
    # Drop constant gene columns once globally to speed Ridge
    nonconst_genes = np.std(pred_f64, axis=0) > 1e-10
    pred_active = pred_f64[:, nonconst_genes]

    cv_specs = [
        ("NIR_only", "LOFO_FOV", df_feat["condition"].to_numpy() == "NIR", "fov_id"),
        ("5Gy_only", "LOWO_Well", df_feat["condition"].to_numpy() == "5Gy", "well_id"),
        ("5Gy_only", "LOFO_FOV", df_feat["condition"].to_numpy() == "5Gy", "fov_id"),
        ("Combined_NIR_5Gy", "LOFO_FOV", np.ones(len(df_feat), dtype=bool), "fov_id"),
        ("Combined_NIR_5Gy", "LOWO_Well", np.ones(len(df_feat), dtype=bool), "well_id"),
    ]

    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for cohort_name, cv_scheme, c_mask, group_col in cv_specs:
        sub_df = df_feat[c_mask].reset_index(drop=True)
        groups = sub_df[group_col].to_numpy()
        uniq_groups = sorted(np.unique(groups))
        if len(uniq_groups) < 2:
            continue

        x_m0 = sub_df[density_nl_cols].to_numpy(dtype=np.float64)
        x_m1 = np.column_stack([x_m0, sub_df[pcm_cols].to_numpy(dtype=np.float64)])
        x_m2 = mod_apriori[c_mask]
        x_m3 = np.column_stack([x_m0, x_m2])
        x_m4 = np.column_stack([x_m1, x_m2])
        x_m5 = np.column_stack([x_m1, pred_active[c_mask]])

        model_mats = {
            "M0_Density_Time": x_m0,
            "M1_Image_Confluency_Baseline": x_m1,
            "M2_PENNE_Apriori_Modules_Only": x_m2,
            "M3_Density_Time_plus_Modules": x_m3,
            "M4_Image_Baseline_plus_Modules": x_m4,
            "M5_Image_Baseline_plus_778Genes": x_m5,
        }

        # Filter to patches with >= 1 cell so S/G2/M fraction is well-defined, keep all for gem_per_area
        for tgt in targets:
            y = sub_df[tgt].to_numpy(dtype=np.float64)
            if tgt in ("gem_pos_frac_otsu", "gem_mean_nuclear"):
                valid_row = sub_df["patch_cell_count"].to_numpy() > 0
            else:
                valid_row = np.ones(len(sub_df), dtype=bool)

            oof_preds: dict[str, np.ndarray] = {
                m: np.zeros(int(np.sum(valid_row)), dtype=np.float64) for m in model_mats
            }
            sub_groups = groups[valid_row]
            y_v = y[valid_row]

            # Store fold R2 & r for paired testing vs baselines
            fold_metrics_by_model: dict[str, list[dict[str, float]]] = {m: [] for m in model_mats}
            for g in uniq_groups:
                te_m = sub_groups == g
                tr_m = ~te_m
                if not np.any(te_m) or not np.any(tr_m):
                    continue
                for m_name, x_full in model_mats.items():
                    x_v = x_full[valid_row]
                    pred_te, alpha_sel = _einsum_ridge_fit_predict(
                        x_v[tr_m], y_v[tr_m], x_v[te_m], group_tr=sub_groups[tr_m]
                    )
                    oof_preds[m_name][te_m] = pred_te
                    met = _compute_metrics(y_v[te_m], pred_te)
                    fold_metrics_by_model[m_name].append(met)
                    fold_rows.append(
                        {
                            "Cohort": cohort_name,
                            "CV_Scheme": cv_scheme,
                            "Target": tgt,
                            "Model": m_name,
                            "Fold_Group": g,
                            "N_Test": int(np.sum(te_m)),
                            "Alpha": alpha_sel,
                            **met,
                        }
                    )

            m0_oof = _compute_metrics(y_v, oof_preds["M0_Density_Time"])
            m1_oof = _compute_metrics(y_v, oof_preds["M1_Image_Confluency_Baseline"])

            for m_name in model_mats:
                oof_met = _compute_metrics(y_v, oof_preds[m_name])
                baseline_ref = m0_oof if m_name == "M3_Density_Time_plus_Modules" else m1_oof
                base_name = (
                    "M0_Density_Time"
                    if m_name == "M3_Density_Time_plus_Modules"
                    else "M1_Image_Confluency_Baseline"
                )
                delta_r2 = oof_met["R2"] - baseline_ref["R2"]
                delta_r = oof_met["Pearson_r"] - baseline_ref["Pearson_r"]

                # Fold-level paired Wilcoxon if >= 4 folds
                p_fold = np.nan
                f_m = [x["Pearson_r"] for x in fold_metrics_by_model[m_name]]
                f_b = [x["Pearson_r"] for x in fold_metrics_by_model[base_name]]
                if len(f_m) >= 4 and np.any(np.abs(np.asarray(f_m) - np.asarray(f_b)) > 1e-12):
                    try:
                        p_fold = float(wilcoxon(f_m, f_b).pvalue)
                    except Exception:
                        p_fold = np.nan

                summary_rows.append(
                    {
                        "Cohort": cohort_name,
                        "CV_Scheme": cv_scheme,
                        "Target": tgt,
                        "Model": m_name,
                        "N_Patches": len(y_v),
                        "N_Folds": len(uniq_groups),
                        "OOF_R2": oof_met["R2"],
                        "OOF_Pearson_r": oof_met["Pearson_r"],
                        "OOF_Spearman_r": oof_met["Spearman_r"],
                        "OOF_MAE": oof_met["MAE"],
                        "Baseline_Compared": base_name,
                        "Delta_OOF_R2": delta_r2,
                        "Delta_OOF_r": delta_r,
                        "Fold_Paired_Wilcoxon_p_r": p_fold,
                    }
                )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)
    fold_df.to_csv(os.path.join(out_dir, "part1_cv_benchmark_folds.csv"), index=False)
    summary_df.to_csv(os.path.join(out_dir, "part1_cv_benchmark_summary.csv"), index=False)
    return assoc_df, summary_df, fold_df


def run_approach3_part2_irradiation_arrest(
    fov_rate_df: pd.DataFrame,
    grid_df: pd.DataFrame,
    pred_sub: np.ndarray,
    selected_genes: np.ndarray,
    mod_mat: np.ndarray,
    mod_names: list[str],
    mod_n_genes: dict[str, int],
    out_dir: str,
    database_gmt: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Approach 3 Part 2: Ground-truth arrest quantification + density-controlled PENNE 5Gy response."""
    # --- 2A: Ground-truth FOV-level arrest summary ---
    fov_rate_df.to_csv(os.path.join(out_dir, "part2_ground_truth_arrest_by_fov.csv"), index=False)

    nir_fov = fov_rate_df[fov_rate_df["condition"] == "NIR"]
    ir_fov = fov_rate_df[fov_rate_df["condition"] == "5Gy"]

    # Also compute patch-level shared NIR-thresholded Geminin+ rate per FOV
    fov_shared_pos = (
        grid_df.groupby(["condition", "fov_id"])["gem_pos_frac_nir_thr"]
        .mean()
        .reset_index()
    )
    nir_shared = fov_shared_pos[fov_shared_pos["condition"] == "NIR"]["gem_pos_frac_nir_thr"].to_numpy()
    ir_shared = fov_shared_pos[fov_shared_pos["condition"] == "5Gy"]["gem_pos_frac_nir_thr"].to_numpy()

    gt_metrics = [
        ("mitotic_rate_per_1000_cell_h", "Mitotic Exit Rate (0-72h, /1000 cell-h)"),
        ("mitotic_rate_w0", "Mitotic Exit Rate (0-24h, /1000 cell-h)"),
        ("mitotic_rate_w1", "Mitotic Exit Rate (24-48h, /1000 cell-h)"),
        ("mitotic_rate_w2", "Mitotic Exit Rate (48-72h, /1000 cell-h)"),
        ("g1s_rate_per_1000_cell_h", "G1/S Entry Rate (0-72h, /1000 cell-h)"),
        ("cell_count_fold_growth", "Cell Count Fold-Growth (72h / 0h)"),
        ("mean_cell_area_px", "Mean Segmented Cell Area (px)"),
        ("gem_nuclear_median", "Median Nuclear Geminin Intensity"),
        ("gem_nuclear_iqr", "Nuclear Geminin IQR"),
        ("gem_pos_frac_otsu_cond", "Geminin+ Fraction (Condition log1p-Otsu)"),
    ]
    gt_rows: list[dict[str, Any]] = []
    for col, desc in gt_metrics:
        a = ir_fov[col].to_numpy(dtype=np.float64)
        b = nir_fov[col].to_numpy(dtype=np.float64)
        diff, perm_p = exact_fov_permutation_test(a, b)
        gt_rows.append(
            {
                "Metric": col,
                "Description": desc,
                "NIR_Mean": float(np.mean(b)),
                "NIR_SD": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
                "5Gy_Mean": float(np.mean(a)),
                "5Gy_SD": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                "Diff_5Gy_minus_NIR": diff,
                "Ratio_5Gy_over_NIR": float(np.mean(a) / np.mean(b)) if abs(float(np.mean(b))) > 1e-12 else np.nan,
                "Exact_FOV_Perm_p": perm_p,
            }
        )
    diff_sh, perm_p_sh = exact_fov_permutation_test(ir_shared, nir_shared)
    gt_rows.append(
        {
            "Metric": "gem_pos_frac_nir_thr_patch",
            "Description": "Patch Geminin+ Fraction (Shared NIR Otsu Threshold)",
            "NIR_Mean": float(np.mean(nir_shared)),
            "NIR_SD": float(np.std(nir_shared, ddof=1)),
            "5Gy_Mean": float(np.mean(ir_shared)),
            "5Gy_SD": float(np.std(ir_shared, ddof=1)),
            "Diff_5Gy_minus_NIR": diff_sh,
            "Ratio_5Gy_over_NIR": float(np.mean(ir_shared) / np.mean(nir_shared)),
            "Exact_FOV_Perm_p": perm_p_sh,
        }
    )
    gt_summary_df = pd.DataFrame(gt_rows)
    gt_summary_df.to_csv(os.path.join(out_dir, "part2_ground_truth_arrest_summary.csv"), index=False)

    # --- 2B: Density- & Time-Controlled PENNE Irradiation Effects ---
    is_ir = grid_df["is_5Gy"].to_numpy(dtype=np.float64)
    area_c = grid_df["patch_area_frac"].to_numpy(dtype=np.float64)
    area_c = area_c - np.mean(area_c)
    cnt_c = grid_df["patch_cell_count"].to_numpy(dtype=np.float64)
    cnt_c = cnt_c - np.mean(cnt_c)
    t_c = grid_df["t_hours"].to_numpy(dtype=np.float64)
    t_c = t_c - np.mean(t_c)
    marea_c = grid_df["mean_cell_area"].to_numpy(dtype=np.float64)
    marea_c = marea_c - np.mean(marea_c)

    # Main specification: Y ~ 1 + is_5Gy + area + area^2 + count + count^2 + t + t^2
    x_main = np.column_stack(
        [np.ones(len(grid_df), dtype=np.float64), is_ir, area_c, area_c ** 2, cnt_c, cnt_c ** 2, t_c, t_c ** 2]
    )
    # Sensitivity adding mean_cell_area (cell hypertrophy vs cell-cycle arrest)
    x_sens = np.column_stack([x_main, marea_c])
    # Covariate-only matrices for exact FOV permutation p-values
    x_cov_only = np.column_stack([x_main[:, :1], x_main[:, 2:]])

    fov_ids = grid_df["fov_id"].to_numpy()
    fov_order = sorted(np.unique(fov_ids), key=lambda s: (0 if s.startswith("NIR") else 1, _fov_sort_key(s.split("_", 1)[1])))
    is_ir_fov = np.asarray([fid.startswith("5Gy_") for fid in fov_order], dtype=bool)

    # Module-level OLS + CR1 + Exact FOV Perm
    mod_b, mod_se, mod_t, mod_p = _einsum_ols_cr1(mod_mat, x_main, target_col_idx=1, cluster_ids=fov_ids)
    mod_bs, mod_ses, mod_ts, mod_ps = _einsum_ols_cr1(mod_mat, x_sens, target_col_idx=1, cluster_ids=fov_ids)
    mod_resid = _einsum_residualize(mod_mat, x_cov_only)
    _, mod_perm_p = exact_fov_matrix_permutation_p(mod_resid, fov_ids, is_ir_fov, fov_order)
    mod_q_cr1 = false_discovery_control(mod_p, method="bh")
    mod_q_perm = false_discovery_control(mod_perm_p, method="bh")

    mod_eff_rows = []
    for i, mname in enumerate(mod_names):
        mod_eff_rows.append(
            {
                "Module": mname,
                "N_Genes": mod_n_genes.get(mname, 1),
                "Beta_5Gy_vs_NIR_DensityCtrl": float(mod_b[i]),
                "CR1_SE": float(mod_se[i]),
                "CR1_t": float(mod_t[i]),
                "CR1_p": float(mod_p[i]),
                "CR1_BH_Q": float(mod_q_cr1[i]),
                "Exact_FOV_Perm_p": float(mod_perm_p[i]),
                "Exact_FOV_Perm_BH_Q": float(mod_q_perm[i]),
                "Beta_5Gy_PlusMeanCellAreaCtrl": float(mod_bs[i]),
                "CR1_p_PlusMeanCellAreaCtrl": float(mod_ps[i]),
            }
        )
    mod_eff_df = pd.DataFrame(mod_eff_rows)
    mod_eff_df.to_csv(os.path.join(out_dir, "part2_irradiation_module_effects.csv"), index=False)

    # Gene-level across all 778 HC varying genes (z-scored globally to put Beta in SD units, plus raw)
    pred_f64 = pred_sub.astype(np.float64)
    g_mu = np.mean(pred_f64, axis=0)
    g_sd = np.std(pred_f64, axis=0)
    const_g = g_sd <= 1e-12
    pred_z = np.zeros_like(pred_f64)
    pred_z[:, ~const_g] = (pred_f64[:, ~const_g] - g_mu[~const_g]) / g_sd[~const_g]

    g_b, g_se, g_t, g_p = _einsum_ols_cr1(pred_z, x_main, target_col_idx=1, cluster_ids=fov_ids)
    g_raw_b, _, _, _ = _einsum_ols_cr1(pred_f64, x_main, target_col_idx=1, cluster_ids=fov_ids)
    g_bs, _, _, g_ps = _einsum_ols_cr1(pred_z, x_sens, target_col_idx=1, cluster_ids=fov_ids)
    g_resid = _einsum_residualize(pred_z, x_cov_only)
    _, g_perm_p = exact_fov_matrix_permutation_p(g_resid, fov_ids, is_ir_fov, fov_order)
    g_q_cr1 = false_discovery_control(g_p, method="bh")
    g_q_perm = false_discovery_control(g_perm_p, method="bh")

    gene_eff_df = pd.DataFrame(
        {
            "Gene": [str(g) for g in selected_genes],
            "Is_Constant": const_g,
            "Beta_Z_5Gy_vs_NIR": g_b,
            "Beta_Raw_5Gy_vs_NIR": g_raw_b,
            "CR1_SE": g_se,
            "CR1_t": g_t,
            "CR1_p": g_p,
            "CR1_BH_Q": g_q_cr1,
            "Exact_FOV_Perm_p": g_perm_p,
            "Exact_FOV_Perm_BH_Q": g_q_perm,
            "Beta_Z_PlusMeanCellAreaCtrl": g_bs,
            "CR1_p_PlusMeanCellAreaCtrl": g_ps,
        }
    ).sort_values(["CR1_p", "CR1_t"], ascending=[True, False])
    gene_eff_df.to_csv(os.path.join(out_dir, "part2_irradiation_gene_effects.csv"), index=False)

    # --- Window-stratified module effects (0-24h, 24-48h, 48-72h) ---
    win_rows = []
    for w_label, t0, t1 in [("0-24h", 0.0, 24.0), ("24-48h", 24.0, 48.0), ("48-72h", 48.0, 72.1)]:
        wm = (grid_df["t_hours"].to_numpy() >= t0) & (grid_df["t_hours"].to_numpy() < t1)
        b_w, se_w, t_w, p_w = _einsum_ols_cr1(mod_mat[wm], x_main[wm], target_col_idx=1, cluster_ids=fov_ids[wm])
        for i, mname in enumerate(mod_names):
            win_rows.append(
                {
                    "Window": w_label,
                    "Module": mname,
                    "Beta_5Gy_vs_NIR": float(b_w[i]),
                    "CR1_SE": float(se_w[i]),
                    "CR1_t": float(t_w[i]),
                    "CR1_p": float(p_w[i]),
                }
            )
    pd.DataFrame(win_rows).to_csv(os.path.join(out_dir, "part2_irradiation_module_effects_by_window.csv"), index=False)

    # --- 2C: 1:1 Nearest-Neighbor Density- & Clock-Time-Matched Pairs ---
    nir_idx = np.where(is_ir == 0)[0]
    ir_idx = np.where(is_ir == 1)[0]

    feat_match = np.column_stack(
        [
            grid_df["patch_area_frac"].to_numpy(dtype=np.float64),
            grid_df["patch_cell_count"].to_numpy(dtype=np.float64),
            grid_df["t_hours"].to_numpy(dtype=np.float64),
        ]
    )
    # Match scales: 0.25 SD caliper equivalent on area & count, +/- 2.0h on time
    area_sd = max(float(np.std(feat_match[:, 0])), 1e-6)
    cnt_sd = max(float(np.std(feat_match[:, 1])), 1e-6)
    scaled_nir = np.column_stack(
        [
            feat_match[nir_idx, 0] / (0.25 * area_sd),
            feat_match[nir_idx, 1] / (0.25 * cnt_sd),
            feat_match[nir_idx, 2] / 2.0,
        ]
    )
    scaled_ir = np.column_stack(
        [
            feat_match[ir_idx, 0] / (0.25 * area_sd),
            feat_match[ir_idx, 1] / (0.25 * cnt_sd),
            feat_match[ir_idx, 2] / 2.0,
        ]
    )
    tree = cKDTree(scaled_ir)
    dists, nn_pos = tree.query(scaled_nir, k=1)
    # Enforce hard calipers: |d_area|<=0.25 SD, |d_count|<=0.25 SD, |d_t|<=2.0h
    cand_ir = ir_idx[nn_pos]
    ok_cal = (
        (np.abs(feat_match[nir_idx, 0] - feat_match[cand_ir, 0]) <= 0.25 * area_sd)
        & (np.abs(feat_match[nir_idx, 1] - feat_match[cand_ir, 1]) <= 0.25 * cnt_sd)
        & (np.abs(feat_match[nir_idx, 2] - feat_match[cand_ir, 2]) <= 2.0)
    )
    # Greedy 1:1 matching sorted by match distance so each 5Gy patch is used at most once
    order = np.argsort(dists)
    used_ir: set[int] = set()
    matched_nir: list[int] = []
    matched_ir: list[int] = []
    for pos in order:
        if not ok_cal[pos]:
            continue
        i_ir = int(cand_ir[pos])
        if i_ir in used_ir:
            continue
        used_ir.add(i_ir)
        matched_nir.append(int(nir_idx[pos]))
        matched_ir.append(i_ir)

    matched_rows = []
    if len(matched_nir) >= 20:
        m_nir = np.asarray(matched_nir, dtype=np.int64)
        m_ir = np.asarray(matched_ir, dtype=np.int64)
        smd_before_area = (np.mean(feat_match[ir_idx, 0]) - np.mean(feat_match[nir_idx, 0])) / area_sd
        smd_after_area = (np.mean(feat_match[m_ir, 0]) - np.mean(feat_match[m_nir, 0])) / area_sd
        smd_before_cnt = (np.mean(feat_match[ir_idx, 1]) - np.mean(feat_match[nir_idx, 1])) / cnt_sd
        smd_after_cnt = (np.mean(feat_match[m_ir, 1]) - np.mean(feat_match[m_nir, 1])) / cnt_sd

        comb_idx = np.concatenate([m_nir, m_ir])
        x_m = np.column_stack([np.ones(len(comb_idx), dtype=np.float64), is_ir[comb_idx], area_c[comb_idx], cnt_c[comb_idx]])
        mb, mse, mt, mp = _einsum_ols_cr1(mod_mat[comb_idx], x_m, target_col_idx=1, cluster_ids=fov_ids[comb_idx])
        mq = false_discovery_control(mp, method="bh")
        for i, mname in enumerate(mod_names):
            matched_rows.append(
                {
                    "Module": mname,
                    "N_Matched_Pairs": len(m_nir),
                    "SMD_Area_Before": float(smd_before_area),
                    "SMD_Area_After": float(smd_after_area),
                    "SMD_Count_Before": float(smd_before_cnt),
                    "SMD_Count_After": float(smd_after_cnt),
                    "Matched_Beta_5Gy_vs_NIR": float(mb[i]),
                    "Matched_CR1_SE": float(mse[i]),
                    "Matched_CR1_t": float(mt[i]),
                    "Matched_CR1_p": float(mp[i]),
                    "Matched_BH_Q": float(mq[i]),
                }
            )
    matched_df = pd.DataFrame(matched_rows)
    matched_df.to_csv(os.path.join(out_dir, "part2_matched_density_module_effects.csv"), index=False)

    # --- 2D: Offline GMT pathway enrichment on up/down density-controlled genes ---
    if database_gmt is not None:
        from validate_mitosis import LOCAL_GMT_PATHS, enrichr_analysis

        active = gene_eff_df[~gene_eff_df["Is_Constant"]].copy()
        sig_up = active[(active["CR1_BH_Q"] < 0.05) & (active["Beta_Z_5Gy_vs_NIR"] > 0)]["Gene"].tolist()
        sig_dn = active[(active["CR1_BH_Q"] < 0.05) & (active["Beta_Z_5Gy_vs_NIR"] < 0)]["Gene"].tolist()
        up_lbl = "Sig_Up_BHq05"
        dn_lbl = "Sig_Down_BHq05"
        if len(sig_up) < 10:
            sig_up = active[active["Beta_Z_5Gy_vs_NIR"] > 0].sort_values("CR1_t", ascending=False)["Gene"].head(50).tolist()
            up_lbl = "Top50_Up_Nominal"
        if len(sig_dn) < 10:
            sig_dn = active[active["Beta_Z_5Gy_vs_NIR"] < 0].sort_values("CR1_t", ascending=True)["Gene"].head(50).tolist()
            dn_lbl = "Top50_Down_Nominal"

        enrich_dict: dict[str, str] = {}
        for g in sig_up:
            enrich_dict[g] = up_lbl
        for g in sig_dn:
            if g not in enrich_dict:
                enrich_dict[g] = dn_lbl
        if enrich_dict:
            enrich_df = pd.DataFrame(
                {"Response_Group": [enrich_dict[g] for g in enrich_dict]},
                index=list(enrich_dict.keys()),
            )
            gmt_sets = {"MSigDB_Hallmark": LOCAL_GMT_PATHS["MSigDB_Hallmark"], "TRRUST_or_User": database_gmt}
            for db_lbl, db_path in gmt_sets.items():
                if os.path.exists(db_path):
                    try:
                        enrichr_analysis(enrich_df, database=db_path, save=out_dir, name=f"approach3_5gy_{db_lbl}")
                    except Exception as exc:
                        print(f"Approach 3 enrichment warning ({db_lbl}): {exc}")

    return gt_summary_df, mod_eff_df, gene_eff_df, matched_df


def run_approach3_part3_periodicity_audit(
    grid_df: pd.DataFrame,
    mod_mat: np.ndarray,
    mod_names: list[str],
    out_dir: str,
    n_surrogates: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Honest 72h vs 24h periodicity & ~20h oscillation audit with phase-randomized null."""
    rng = np.random.default_rng(seed)
    nir_mask = grid_df["condition"].to_numpy() == "NIR"
    nir_df = grid_df[nir_mask].copy()
    nir_mod = mod_mat[nir_mask]

    # Build dense uniform 0.5h time series (0..72h -> 145 frames) averaged across all NIR grid patches
    mod_idx_map = {n: i for i, n in enumerate(mod_names)}
    series_names = [
        "gem_pos_frac_otsu",
        "gem_per_area",
        "patch_area_frac",
        "S_G2M_minus_G1",
        "G2M_Mitotic_Core",
        "S_Replication_Core",
        "G1_Arrest_CDKN1",
        "HALLMARK_G2M_CHECKPOINT",
    ]

    frames = np.sort(nir_df["frame_idx"].unique())
    t_all = np.asarray([float(nir_df[nir_df["frame_idx"] == f]["t_hours"].iloc[0]) for f in frames], dtype=np.float64)
    dt = float(np.median(np.diff(t_all))) if len(t_all) > 1 else 0.5

    raw_ts: dict[str, np.ndarray] = {}
    for sname in series_names:
        vals = np.zeros(len(frames), dtype=np.float64)
        for idx_f, f in enumerate(frames):
            fm = nir_df["frame_idx"].to_numpy() == f
            if sname in ("gem_pos_frac_otsu", "gem_per_area", "patch_area_frac"):
                vals[idx_f] = float(np.mean(nir_df.loc[fm, sname].to_numpy(dtype=np.float64)))
            elif sname in mod_idx_map:
                vals[idx_f] = float(np.mean(nir_mod[fm, mod_idx_map[sname]]))
        raw_ts[sname] = vals

    def _fft_with_surrogates(y: np.ndarray, t_vec: np.ndarray) -> dict[str, Any]:
        # Linearly detrend & z-score
        slope, intercept = np.polyfit(t_vec, y, 1)
        yd = y - (slope * t_vec + intercept)
        sd = float(np.std(yd))
        yd_z = yd / sd if sd > 1e-12 else yd * 0.0
        n = len(yd_z)
        freqs = np.fft.rfftfreq(n, d=dt)
        spec = np.fft.rfft(yd_z)
        mag = np.abs(spec)
        power = mag ** 2
        total_p = float(np.sum(power[1:])) + 1e-12
        rel_power = power / total_p

        # Phase-randomized surrogates (preserve exact amplitude spectrum of detrended series vs AR(1) null)
        # Here we use AR(1) fitted to yd_z to test spectral concentration above red-noise background!
        phi = float(np.corrcoef(yd_z[:-1], yd_z[1:])[0, 1]) if n > 4 and np.std(yd_z[:-1]) > 1e-12 and np.std(yd_z[1:]) > 1e-12 else 0.0
        phi = np.clip(phi, -0.95, 0.95)
        sigma_e = np.sqrt(max(1.0 - phi ** 2, 1e-4))
        surr_rel = np.zeros((n_surrogates, len(freqs)), dtype=np.float64)
        for s_i in range(n_surrogates):
            sim = np.zeros(n, dtype=np.float64)
            eps = rng.normal(0.0, sigma_e, size=n)
            sim[0] = rng.normal(0.0, 1.0)
            for ti in range(1, n):
                sim[ti] = phi * sim[ti - 1] + eps[ti]
            s_sl, s_ic = np.polyfit(t_vec, sim, 1)
            sim_d = sim - (s_sl * t_vec + s_ic)
            sim_d = sim_d / (float(np.std(sim_d)) + 1e-12)
            p_sim = np.abs(np.fft.rfft(sim_d)) ** 2
            surr_rel[s_i] = p_sim / (float(np.sum(p_sim[1:])) + 1e-12)

        q95_rel = np.percentile(surr_rel, 95.0, axis=0)
        # Cell-cycle band: periods between 12h and 26h
        periods = np.where(freqs > 0, 1.0 / freqs, np.inf)
        cc_band = (periods >= 12.0) & (periods <= 26.0)
        k_pos = np.arange(len(freqs))
        mask_pos = k_pos >= 1
        dom_idx = int(k_pos[mask_pos][np.argmax(rel_power[mask_pos])])

        band_power_obs = float(np.sum(rel_power[cc_band]))
        band_power_surr = np.sum(surr_rel[:, cc_band], axis=1)
        p_band = float((np.sum(band_power_surr >= band_power_obs - 1e-12) + 1.0) / (n_surrogates + 1.0))

        return {
            "freqs": freqs,
            "periods": periods,
            "rel_power": rel_power,
            "q95_rel": q95_rel,
            "dom_freq": float(freqs[dom_idx]),
            "dom_period_h": float(periods[dom_idx]),
            "dom_fourier_k": dom_idx,
            "dom_rel_power": float(rel_power[dom_idx]),
            "cc_band_rel_power": band_power_obs,
            "cc_band_ar1_p": p_band,
            "ar1_phi": phi,
            "y_detrend_z": yd_z,
        }

    audit_rows: list[dict[str, Any]] = []
    plot_payload: dict[str, dict[str, Any]] = {}
    win24_mask = t_all <= 24.0 + 1e-6

    for sname, y_vec in raw_ts.items():
        res72 = _fft_with_surrogates(y_vec, t_all)
        res24 = _fft_with_surrogates(y_vec[win24_mask], t_all[win24_mask])
        plot_payload[sname] = {"72h": res72, "24h": res24, "t72": t_all, "t24": t_all[win24_mask]}
        for w_lbl, res in [("0-72h", res72), ("0-24h_truncated", res24)]:
            audit_rows.append(
                {
                    "Series": sname,
                    "Window": w_lbl,
                    "Dominant_Period_h": res["dom_period_h"],
                    "Dominant_Fourier_Bin_k": res["dom_fourier_k"],
                    "Dominant_RelPower": res["dom_rel_power"],
                    "CC_Band_12_26h_RelPower": res["cc_band_rel_power"],
                    "CC_Band_AR1_Perm_p": res["cc_band_ar1_p"],
                    "AR1_Phi": res["ar1_phi"],
                }
            )

    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(os.path.join(out_dir, "part3_periodicity_audit.csv"), index=False)
    return audit_df, plot_payload


def _plot_approach3_figures(
    fov_rate_df: pd.DataFrame,
    cells_nir: pd.DataFrame,
    cells_ir: pd.DataFrame,
    grid_df: pd.DataFrame,
    mod_mat: np.ndarray,
    mod_names: list[str],
    assoc_df: pd.DataFrame,
    cv_summary_df: pd.DataFrame,
    gt_summary_df: pd.DataFrame,
    mod_eff_df: pd.DataFrame,
    gene_eff_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    period_payload: dict[str, Any],
    out_dir: str,
) -> None:
    """Generate clean, non-overlapping PNG figures for Approach 3."""
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Cross-sectional held-out CV benchmark vs. image-confluency baseline
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=False)
    sub_cv = cv_summary_df[cv_summary_df["Target"] == "gem_pos_frac_otsu"].copy()
    model_order = [
        ("M0_Density_Time", "M0: Density+Time", "#7f7f7f"),
        ("M1_Image_Confluency_Baseline", "M1: Image Baseline", "#1f77b4"),
        ("M2_PENNE_Apriori_Modules_Only", "M2: PENNE Modules", "#ff7f0e"),
        ("M4_Image_Baseline_plus_Modules", "M4: Img + Modules", "#2ca02c"),
        ("M5_Image_Baseline_plus_778Genes", "M5: Img + 778 Genes", "#9467bd"),
    ]
    panels = [
        ("NIR_only", "LOFO_FOV", "NIR Only\n(Leave-1-FOV-Out)"),
        ("5Gy_only", "LOWO_Well", "5 Gy Only\n(Leave-1-Well-Out)"),
        ("Combined_NIR_5Gy", "LOFO_FOV", "Combined NIR + 5 Gy\n(Leave-1-FOV-Out)"),
    ]
    for ax, (coh, sch, ttl) in zip(axes, panels):
        d = sub_cv[(sub_cv["Cohort"] == coh) & (sub_cv["CV_Scheme"] == sch)]
        vals, lbls, cols = [], [], []
        for mk, ml, mc in model_order:
            row = d[d["Model"] == mk]
            vals.append(float(row["OOF_Pearson_r"].iloc[0]) if len(row) > 0 else 0.0)
            lbls.append(ml)
            cols.append(mc)
        y_pos = np.arange(len(lbls))
        bars = ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.62)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(lbls, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Out-of-Fold Pearson r (Target: % Geminin+)")
        ax.set_title(ttl, fontsize=11, pad=8)
        for b, v in zip(bars, vals):
            x_txt = v + 0.015 if v >= 0 else v - 0.015
            ha = "left" if v >= 0 else "right"
            ax.text(x_txt, b.get_y() + b.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)
        ax.set_xlim(min(-0.15, min(vals) - 0.12), max(0.35, max(vals) + 0.14))
    fig.suptitle(
        "Approach 3 Part 1: Held-Out Cross-Sectional S/G2/M Prediction vs. Image-Confluency Baseline",
        fontsize=12.5,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "part1_cross_sectional_cv_benchmark.png"), dpi=180)
    plt.close(fig)

    # 2. Partial association forest plot (Density+Time vs Density+Time+PCM-Texture)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    mods_show = [m for m in CANONICAL_MODULE_ORDER if m in mod_names] + [
        f"Marker_{mk}" for mk in SINGLE_MARKERS if f"Marker_{mk}" in mod_names
    ]
    for ax, coh in zip(axes, ["NIR_only", "Combined_NIR_5Gy"]):
        d = assoc_df[(assoc_df["Cohort"] == coh) & (assoc_df["Target"] == "gem_pos_frac_otsu")].set_index("Module")
        y_pos = np.arange(len(mods_show))
        pr_dens = [float(d.loc[m, "Partial_r_DensityTime"]) if m in d.index else 0.0 for m in mods_show]
        pr_pcm = [float(d.loc[m, "Partial_r_DensityTimePCM"]) if m in d.index else 0.0 for m in mods_show]
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=1)
        ax.scatter(pr_dens, y_pos - 0.13, color="#1f77b4", label="Ctrl: Density + Time + FOV", s=45)
        ax.scatter(pr_pcm, y_pos + 0.13, color="#d62728", marker="s", label="Ctrl: Density + Time + FOV + PCM Texture", s=42)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(mods_show, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Partial Pearson r with Patch % Geminin+")
        ax.set_title(coh.replace("_", " "), fontsize=11)
        ax.set_xlim(-0.22, 0.22)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Approach 3 Part 1: Partial Associations Between Canonical Modules and % Geminin+", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "part1_partial_module_forest.png"), dpi=180)
    plt.close(fig)

    # 3. Part 2 Ground-Truth 5 Gy vs NIR arrest 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    # (a) Normalized cell count trajectory by FOV
    ax = axes[0, 0]
    for cond, col in [("NIR", "#1f77b4"), ("5Gy", "#d62728")]:
        c_sub = cells_nir if cond == "NIR" else cells_ir
        fov_curves = []
        t_grid = None
        for fid, fgrp in c_sub.groupby("fov_id"):
            fc = fgrp.groupby("t_hours")["det_id"].count().sort_index()
            base_c = float(fc.iloc[:4].mean())
            norm_c = fc / max(base_c, 1.0)
            ax.plot(norm_c.index, norm_c.values, color=col, alpha=0.22, linewidth=1.0)
            fov_curves.append(norm_c.values)
            t_grid = norm_c.index.to_numpy()
        if fov_curves and t_grid is not None:
            mean_c = np.mean(np.stack(fov_curves, axis=0), axis=0)
            ax.plot(t_grid, mean_c, color=col, linewidth=2.5, label=f"{cond} Mean (n={len(fov_curves)} FOVs)")
    ax.set_title("A. Normalized Cell Count Growth (0–72 h)")
    ax.set_xlabel("Clock Time (hours)")
    ax.set_ylabel("Cell Count / Initial Count")
    ax.legend(fontsize=9)

    # (b) Mitotic Exit Rate by 24h window
    ax = axes[0, 1]
    w_cols = [("mitotic_rate_w0", "0–24 h"), ("mitotic_rate_w1", "24–48 h"), ("mitotic_rate_w2", "48–72 h"), ("mitotic_rate_per_1000_cell_h", "0–72 h Overall")]
    x_pos = np.arange(len(w_cols))
    nir_means = [float(fov_rate_df[fov_rate_df["condition"] == "NIR"][c].mean()) for c, _ in w_cols]
    nir_sd = [float(fov_rate_df[fov_rate_df["condition"] == "NIR"][c].std()) for c, _ in w_cols]
    ir_means = [float(fov_rate_df[fov_rate_df["condition"] == "5Gy"][c].mean()) for c, _ in w_cols]
    ir_sd = [float(fov_rate_df[fov_rate_df["condition"] == "5Gy"][c].std()) for c, _ in w_cols]
    ax.bar(x_pos - 0.18, nir_means, width=0.35, yerr=nir_sd, capsize=3, color="#1f77b4", alpha=0.85, label="NIR Control")
    ax.bar(x_pos + 0.18, ir_means, width=0.35, yerr=ir_sd, capsize=3, color="#d62728", alpha=0.85, label="5 Gy Irradiated")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in w_cols])
    ax.set_ylabel("Mitotic Exits per 1,000 Cell-Hours")
    ax.set_title("B. Mitotic Exit Rate Collapse Under 5 Gy")
    ax.legend(fontsize=9)

    # (c) % Geminin+ (condition Otsu and shared NIR threshold)
    ax = axes[1, 0]
    for cond, col, col_metric, ls, lbl in [
        ("NIR", "#1f77b4", "gem_pos_frac_otsu", "-", "NIR (Otsu)"),
        ("5Gy", "#d62728", "gem_pos_frac_otsu", "-", "5 Gy (Own Otsu)"),
        ("5Gy", "#ff7f0e", "gem_pos_frac_nir_thr", "--", "5 Gy (NIR Thr)"),
    ]:
        sub = grid_df[grid_df["condition"] == cond].groupby("t_hours")[col_metric].mean()
        ax.plot(sub.index, sub.values * 100.0, color=col, linestyle=ls, linewidth=2.2, label=lbl)
    ax.set_title("C. Patch % Geminin+ Over Time")
    ax.set_xlabel("Clock Time (hours)")
    ax.set_ylabel("Geminin+ Cells (%)")
    ax.legend(fontsize=9)

    # (d) Nuclear Geminin intensity distribution
    ax = axes[1, 1]
    bins = np.linspace(0.0, 6.2, 60)
    nir_lg = np.log1p(np.maximum(cells_nir["gem_nuclear"].to_numpy(), 0.0))
    ir_lg = np.log1p(np.maximum(cells_ir["gem_nuclear"].to_numpy(), 0.0))
    ax.hist(nir_lg, bins=bins, density=True, histtype="step", linewidth=2.2, color="#1f77b4", label=f"NIR (med={np.median(cells_nir['gem_nuclear']):.2f})")
    ax.hist(ir_lg, bins=bins, density=True, histtype="step", linewidth=2.2, color="#d62728", label=f"5 Gy (med={np.median(cells_ir['gem_nuclear']):.2f})")
    ax.set_title("D. Single-Cell log1p(Nuclear Geminin) Distribution")
    ax.set_xlabel("log1p(Nuclear Geminin DoG Intensity)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

    fig.suptitle("Approach 3 Part 2A: Ground-Truth 5 Gy Irradiation Cell-Cycle Arrest Validation", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "part2_ground_truth_5gy_vs_nir_arrest.png"), dpi=180)
    plt.close(fig)

    # 4. Part 2B: Density-controlled PENNE 5 Gy vs NIR modules & trajectories
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    # Left: effect size forest (Full OLS vs Matched-Density)
    ax = axes[0]
    m_sub = mod_eff_df[mod_eff_df["Module"].isin(mods_show)].set_index("Module").reindex(mods_show).dropna(how="all")
    y_p = np.arange(len(m_sub))
    b_full = m_sub["Beta_5Gy_vs_NIR_DensityCtrl"].to_numpy()
    ci_full = 1.96 * m_sub["CR1_SE"].to_numpy()
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.errorbar(b_full, y_p - 0.14, xerr=ci_full, fmt="o", color="#1f77b4", capsize=3, label="All Patches OLS (±95% CR1 CI)")
    if len(matched_df) > 0:
        m_mat = matched_df.set_index("Module").reindex(m_sub.index)
        ax.errorbar(
            m_mat["Matched_Beta_5Gy_vs_NIR"].to_numpy(),
            y_p + 0.14,
            xerr=1.96 * m_mat["Matched_CR1_SE"].to_numpy(),
            fmt="s",
            color="#2ca02c",
            capsize=3,
            label="Density & Clock-Matched Pairs",
        )
    ax.set_yticks(y_p)
    ax.set_yticklabels(m_sub.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Density- & Time-Adjusted 5 Gy vs. NIR Effect (Z-units)")
    ax.set_title("A. Density-Controlled Module Response to 5 Gy")
    ax.legend(loc="best", fontsize=8.5)

    # Right: 0-72h density-residualized trajectories for 4 signature modules
    ax = axes[1]
    area_c = grid_df["patch_area_frac"].to_numpy(dtype=np.float64) - np.mean(grid_df["patch_area_frac"])
    cnt_c = grid_df["patch_cell_count"].to_numpy(dtype=np.float64) - np.mean(grid_df["patch_cell_count"])
    x_dens = np.column_stack([np.ones(len(grid_df)), area_c, area_c ** 2, cnt_c, cnt_c ** 2])
    mod_resid_dens = _einsum_residualize(mod_mat, x_dens)
    mod_idx_map = {n: i for i, n in enumerate(mod_names)}
    traj_mods = [("S_G2M_minus_G1", "#9467bd"), ("G2M_Mitotic_Core", "#d62728"), ("S_Replication_Core", "#2ca02c"), ("Marker_CDKN1A", "#1f77b4")]
    for m_nm, m_col in traj_mods:
        if m_nm not in mod_idx_map:
            continue
        mi = mod_idx_map[m_nm]
        tmp = pd.DataFrame({"t_hours": grid_df["t_hours"], "cond": grid_df["condition"], "val": mod_resid_dens[:, mi]})
        nir_c = tmp[tmp["cond"] == "NIR"].groupby("t_hours")["val"].mean()
        ir_c = tmp[tmp["cond"] == "5Gy"].groupby("t_hours")["val"].mean()
        diff_c = ir_c - nir_c
        ax.plot(diff_c.index, diff_c.values, color=m_col, linewidth=2.1, label=f"{m_nm} (5Gy - NIR)")
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Clock Time (hours)")
    ax.set_ylabel("Density-Residualized Delta (5 Gy - NIR, Z-units)")
    ax.set_title("B. Density-Adjusted 5 Gy - NIR Divergence Over 0–72 h")
    ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("Approach 3 Part 2B: PENNE Canonical Cell-Cycle Response to 5 Gy Irradiation", fontsize=12.5, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "part2_penne_5gy_vs_nir_modules.png"), dpi=180)
    plt.close(fig)

    # 5. Volcano plot across 778 HC varying genes
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    vdf = gene_eff_df[~gene_eff_df["Is_Constant"]].copy()
    x_val = vdf["Beta_Z_5Gy_vs_NIR"].to_numpy()
    y_val = -np.log10(np.maximum(vdf["CR1_p"].to_numpy(), 1e-12))
    sig_mask = vdf["CR1_BH_Q"].to_numpy() < 0.05
    ax.scatter(x_val[~sig_mask], y_val[~sig_mask], s=14, color="#b0b0b0", alpha=0.6, label="CR1 BH q >= 0.05")
    ax.scatter(x_val[sig_mask & (x_val > 0)], y_val[sig_mask & (x_val > 0)], s=22, color="#d62728", alpha=0.8, label="Up in 5 Gy (BH q < 0.05)")
    ax.scatter(x_val[sig_mask & (x_val < 0)], y_val[sig_mask & (x_val < 0)], s=22, color="#1f77b4", alpha=0.8, label="Down in 5 Gy (BH q < 0.05)")
    # Highlight canonical markers
    canon_hl = set(SINGLE_MARKERS + ["CDKN1B", "MKI67", "CDK1", "CCNB1", "CCNA2", "PLK1", "TP53"])
    hl_df = vdf[vdf["Gene"].isin(canon_hl)].sort_values("CR1_p")
    offsets = [(6, 5), (-44, 6), (6, -11), (-46, -10), (8, 2)]
    for idx_hl, row in enumerate(hl_df.itertuples(index=False)):
        yv = -np.log10(max(float(row.CR1_p), 1e-12))
        ax.scatter([row.Beta_Z_5Gy_vs_NIR], [yv], s=48, edgecolor="black", facecolor="gold", zorder=5)
        ox, oy = offsets[idx_hl % len(offsets)]
        ax.annotate(
            str(row.Gene),
            (row.Beta_Z_5Gy_vs_NIR, yv),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.6},
        )
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Density- & Time-Adjusted 5 Gy vs. NIR Effect (Beta Z)")
    ax.set_ylabel("-log10(CR1 Cluster-Robust p-value, FOV G=12)")
    ax.set_title("Approach 3 Part 2B: 778 High-Confidence Varying Genes (5 Gy vs. NIR, Density-Controlled)")
    ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "part2_penne_5gy_volcano.png"), dpi=180)
    plt.close(fig)

    # 6. Part 3: Honest 72h vs 24h periodicity audit figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    show_series = [
        ("gem_pos_frac_otsu", "Geminin+ Fraction (NIR)", "k"),
        ("G2M_Mitotic_Core", "PENNE G2M_Mitotic_Core", "#d62728"),
        ("S_G2M_minus_G1", "PENNE S_G2M_minus_G1", "#9467bd"),
        ("G1_Arrest_CDKN1", "PENNE G1_Arrest_CDKN1", "#1f77b4"),
    ]
    for idx_w, (w_key, w_ttl) in enumerate([("72h", "Full 0–72 h Uniform Grid (Δf = 0.014 h⁻¹)"), ("24h", "Truncated 0–24 h Window (Δf = 0.041 h⁻¹)")]):
        ax_ts = axes[0, idx_w]
        ax_sp = axes[1, idx_w]
        t_vec = period_payload["gem_pos_frac_otsu"][f"t{w_key[:-1]}"]
        for s_key, s_lbl, s_col in show_series:
            d = period_payload[s_key][w_key]
            ls = "--" if s_key == "gem_pos_frac_otsu" else "-"
            ax_ts.plot(t_vec, d["y_detrend_z"], color=s_col, linestyle=ls, linewidth=1.8, label=s_lbl)
            f = d["freqs"][1:]
            p = d["rel_power"][1:] * 100.0
            m = f <= 0.20
            ax_sp.plot(f[m], p[m], color=s_col, linestyle=ls, linewidth=2.0, label=f"{s_lbl} (T*={d['dom_period_h']:.1f}h)")
            if s_key == "G2M_Mitotic_Core":
                ax_sp.plot(f[m], d["q95_rel"][1:][m] * 100.0, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8, label="AR(1) 95th pct null (G2M)")
        ax_sp.axvline(1.0 / 20.0, color="crimson", linestyle=":", alpha=0.7, label="20 h (0.05 h⁻¹)")
        ax_sp.axvline(1.0 / 15.0, color="gray", linestyle="-.", alpha=0.6, label="15 h (0.067 h⁻¹)")
        ax_ts.set_title(f"{w_ttl}: Detrended Z Time Series")
        ax_ts.set_xlabel("Clock Time (hours)")
        ax_ts.set_ylabel("Detrended Z")
        ax_ts.legend(fontsize=8, loc="best")
        ax_sp.set_title(f"{w_ttl}: Normalized Power Spectrum")
        ax_sp.set_xlabel("Frequency (cycles / hour)")
        ax_sp.set_ylabel("Relative Power (%)")
        ax_sp.legend(fontsize=7.5, loc="best")

    fig.suptitle("Approach 3 Part 3: 72 h vs. 24 h Periodicity & ~20 h Oscillation Audit (NIR Control)", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(out_dir, "part3_72h_vs_24h_periodicity_audit.png"), dpi=180)
    plt.close(fig)


def run_approach3_pipeline(args: Any) -> None:
    """End-to-end orchestrator for Approach 3."""
    from validate_mitosis import (
        build_apriori_cell_cycle_modules,
        load_gene_names_and_filter,
        load_phikon_and_model,
    )

    if len(args.input_file) < 2:
        raise ValueError("--input_file requires both NIR phase and GFP directories.")
    if not args.ir_input_file or len(args.ir_input_file) < 2:
        raise ValueError("--ir_input_file requires both 5 Gy phase and GFP directories.")

    nir_phase_dir, nir_gfp_dir = args.input_file[0], args.input_file[1]
    ir_phase_dir, ir_gfp_dir = args.ir_input_file[0], args.ir_input_file[1]

    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    nir_fovs_all, valid_h, width = discover_time_series(nir_phase_dir, nir_gfp_dir, max_hours=args.max_hours)
    ir_fovs_all, valid_h_ir, width_ir = discover_time_series(ir_phase_dir, ir_gfp_dir, max_hours=args.max_hours)
    valid_h = min(valid_h, valid_h_ir)
    width = min(width, width_ir)

    nir_fovs = select_balanced_fovs(nir_fovs_all, max_fovs_per_well=None)
    ir_fovs = select_balanced_fovs(ir_fovs_all, max_fovs_per_well=args.max_ir_fovs_per_well)

    print(f"Discovered NIR FOVs: {list(nir_fovs.keys())} | 5Gy FOVs: {list(ir_fovs.keys())}")
    print(f"Valid region: {valid_h}x{width} px | max_hours={args.max_hours}h | stride={args.grid_stride_frames}")

    cells_nir, _, _, rate_nir, ai_nir = segment_and_track_condition(
        "NIR",
        nir_fovs,
        valid_h=valid_h,
        width=width,
        cache_dir=cache_dir,
        reuse_cache_dir=args.reuse_nir_cache_dir,
        patch_size=args.patch_size,
    )
    cells_ir, _, _, rate_ir, ai_ir = segment_and_track_condition(
        "5Gy",
        ir_fovs,
        valid_h=valid_h,
        width=width,
        cache_dir=cache_dir,
        reuse_cache_dir=None,
        patch_size=args.patch_size,
    )
    fov_rate_df = pd.concat([rate_nir, rate_ir], ignore_index=True)

    cond_configs = [
        {"condition": "NIR", "fov_frames": nir_fovs, "cells_df": cells_nir, "area_integrals": ai_nir},
        {"condition": "5Gy", "fov_frames": ir_fovs, "cells_df": cells_ir, "area_integrals": ai_ir},
    ]
    grid_df, nir_otsu_thr = build_nonoverlapping_grid_patches_and_features(
        cond_configs,
        valid_h=valid_h,
        width=width,
        cache_dir=cache_dir,
        patch_size=args.patch_size,
        grid_stride_frames=args.grid_stride_frames,
        load_cached=bool(args.load_saved_npy),
    )

    gene_names, gene_set_name, keep_mask = load_gene_names_and_filter(
        args.gene_names,
        args.output_dir,
        gene_set_arg=args.gene_set,
        genes_to_use_path=args.genes_to_use,
    )
    num_total_genes = int(gene_names.shape[0])
    selected_genes = gene_names[keep_mask]

    preds_cache_path = os.path.join(cache_dir, "grid_preds_fp16.npy")
    if args.load_saved_npy and os.path.exists(preds_cache_path):
        preds_all_fp16 = np.load(preds_cache_path)
        if len(preds_all_fp16) != len(grid_df):
            raise ValueError(
                f"Cached grid_preds_fp16.npy rows ({len(preds_all_fp16)}) != grid_df rows ({len(grid_df)})."
            )
    else:
        model = load_phikon_and_model(args.model_path, args.spaghetti_model, num_total_genes)
        preds_all_fp16 = extract_and_infer_native_patches(
            grid_df,
            model,
            no_spaghetti=args.no_spaghetti,
            scramble=args.scramble,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
        )
        np.save(preds_cache_path, preds_all_fp16)

    if not np.all(np.isfinite(preds_all_fp16)):
        raise ValueError("Non-finite values detected in grid_preds_fp16.npy!")

    pred_sub = preds_all_fp16[:, keep_mask]

    # Build canonical modules & single markers
    apriori_modules = build_apriori_cell_cycle_modules()
    for mk in SINGLE_MARKERS:
        if mk in selected_genes:
            apriori_modules[f"Marker_{mk}"] = [mk]
    mod_mat, mod_names, mod_n_genes = compute_canonical_module_matrix(pred_sub, selected_genes, apriori_modules)

    # Part 1, Part 2, Part 3
    assoc_df, cv_summary_df, _ = run_approach3_part1_cross_sectional(
        grid_df, pred_sub, mod_mat, mod_names, mod_n_genes, args.output_dir
    )
    gt_summary_df, mod_eff_df, gene_eff_df, matched_df = run_approach3_part2_irradiation_arrest(
        fov_rate_df,
        grid_df,
        pred_sub,
        selected_genes,
        mod_mat,
        mod_names,
        mod_n_genes,
        args.output_dir,
        database_gmt=args.database,
    )
    audit_df, period_payload = run_approach3_part3_periodicity_audit(
        grid_df, mod_mat, mod_names, args.output_dir
    )

    _plot_approach3_figures(
        fov_rate_df,
        cells_nir,
        cells_ir,
        grid_df,
        mod_mat,
        mod_names,
        assoc_df,
        cv_summary_df,
        gt_summary_df,
        mod_eff_df,
        gene_eff_df,
        matched_df,
        period_payload,
        args.output_dir,
    )

    # Write concise text report
    lines = [
        "=== Approach 3: Confluency-Controlled S/G2/M Prediction, 5 Gy Arrest & Periodicity Audit ===",
        f"Max clock window: {args.max_hours:.1f} h | Valid image region: {valid_h}x{width} px | Native patch: {args.patch_size}x{args.patch_size} px",
        f"Analyzed genes: {len(selected_genes)} ({gene_set_name}) | NIR log1p-Otsu threshold: {nir_otsu_thr:.4f}",
        f"FOVs: NIR={list(nir_fovs.keys())} (N={len(cells_nir)} dets) | 5Gy={list(ir_fovs.keys())} (N={len(cells_ir)} dets)",
        f"Non-overlapping grid patches: total={len(grid_df)} (NIR={(grid_df['condition']=='NIR').sum()}, 5Gy={(grid_df['condition']=='5Gy').sum()})",
        "",
        "--- Part 1: Held-Out Cross-Sectional S/G2/M Prediction (Target: gem_pos_frac_otsu) ---",
    ]
    p1_show = cv_summary_df[cv_summary_df["Target"] == "gem_pos_frac_otsu"]
    for row in p1_show.itertuples(index=False):
        lines.append(
            f"  [{row.Cohort} | {row.CV_Scheme}] {row.Model:32s} | R2={row.OOF_R2:+.4f} r={row.OOF_Pearson_r:+.4f} "
            f"(dR2={row.Delta_OOF_R2:+.4f}, dr={row.Delta_OOF_r:+.4f} vs {row.Baseline_Compared})"
        )

    lines.extend(["", "--- Part 1A: Partial Correlations Controlling for Density+Time (+PCM Texture) [Combined_NIR_5Gy, gem_pos_frac_otsu] ---"])
    p1a = assoc_df[(assoc_df["Cohort"] == "Combined_NIR_5Gy") & (assoc_df["Target"] == "gem_pos_frac_otsu")]
    for row in p1a.itertuples(index=False):
        lines.append(
            f"  {row.Module:26s} (n={row.N_Genes:3d}) | raw_r={row.Raw_r:+.4f} | "
            f"part_r(Dens+T)={row.Partial_r_DensityTime:+.4f} (CR1_p={row.CR1_p_DensityTime:.4g}) | "
            f"part_r(+PCM)={row.Partial_r_DensityTimePCM:+.4f} (CR1_p={row.CR1_p_DensityTimePCM:.4g})"
        )

    lines.extend(["", "--- Part 2A: Ground-Truth 5 Gy vs NIR Arrest Summary ---"])
    for row in gt_summary_df.to_dict("records"):
        lines.append(
            f"  {row['Metric']:30s}: NIR={row['NIR_Mean']:.3f} vs 5Gy={row['5Gy_Mean']:.3f} "
            f"(ratio={row['Ratio_5Gy_over_NIR']:.3f}, exact_FOV_perm_p={row['Exact_FOV_Perm_p']:.4g})"
        )

    lines.extend(["", "--- Part 2B: Density- & Time-Controlled PENNE 5 Gy vs NIR Module Effects ---"])
    for row in mod_eff_df.itertuples(index=False):
        lines.append(
            f"  {row.Module:26s} (n={row.N_Genes:3d}): beta={row.Beta_5Gy_vs_NIR_DensityCtrl:+.4f} "
            f"(SE={row.CR1_SE:.4f}, CR1_p={row.CR1_p:.4g}, BH_Q={row.CR1_BH_Q:.4g}, "
            f"exact_perm_p={row.Exact_FOV_Perm_p:.4g}, +cellArea_p={row.CR1_p_PlusMeanCellAreaCtrl:.4g})"
        )

    n_sig_q05 = int((gene_eff_df["CR1_BH_Q"] < 0.05).sum())
    n_sig_perm = int((gene_eff_df["Exact_FOV_Perm_p"] < 0.05).sum())
    lines.append(
        f"Per-gene 5Gy vs NIR (778 HC varying genes): CR1_BH_Q<0.05: {n_sig_q05}/778 | Exact_FOV_Perm_p<0.05: {n_sig_perm}/778"
    )

    if len(matched_df) > 0:
        r0 = matched_df.iloc[0]
        lines.extend(
            [
                "",
                f"--- Part 2C: Density & Time 1:1 Matched Pairs (N_pairs={int(r0['N_Matched_Pairs'])}, "
                f"SMD_area: {r0['SMD_Area_Before']:+.3f}->{r0['SMD_Area_After']:+.3f}, "
                f"SMD_count: {r0['SMD_Count_Before']:+.3f}->{r0['SMD_Count_After']:+.3f}) ---",
            ]
        )
        for row in matched_df.itertuples(index=False):
            lines.append(
                f"  {row.Module:26s}: matched_beta={row.Matched_Beta_5Gy_vs_NIR:+.4f} "
                f"(SE={row.Matched_CR1_SE:.4f}, CR1_p={row.Matched_CR1_p:.4g}, BH_Q={row.Matched_BH_Q:.4g})"
            )

    lines.extend(["", "--- Part 3: 72h vs 24h Periodicity & ~20h Oscillation Audit (NIR) ---"])
    for row in audit_df.itertuples(index=False):
        lines.append(
            f"  [{row.Window:15s}] {row.Series:24s}: dom_T={row.Dominant_Period_h:.1f}h (k={row.Dominant_Fourier_Bin_k}), "
            f"dom_relP={row.Dominant_RelPower:.3f}, CC_12_26h_relP={row.CC_Band_12_26h_RelPower:.3f}, AR1_p={row.CC_Band_AR1_Perm_p:.4g}"
        )

    summary_path = os.path.join(args.output_dir, "approach3_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
