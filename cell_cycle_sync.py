"""Approach 1 in silico cell-cycle synchronization engine on native 224x224 PCM patches.

Implements:
1. 0-72h multi-FOV frame discovery and burned-in overlay exclusion.
2. Whole-frame Cellpose segmentation + DoG nuclear Geminin quantification + watershed splitting.
3. Frame-to-frame Hungarian cell tracking with gap closing and daughter-following across division.
4. Detection of mitotic exit (sharp Geminin drop) and G1/S entry (hinge-fit Geminin rise onset).
5. Clock-time-matched and local-density-matched non-synchronized control patch pairing.
6. Batched native 224x224 PENNE inference (no zooming or rescaling).
7. Density-regressed OLS with CR1 cluster-robust SEs, permutation omnibus tests, and within-track
   cross-correlation vs. patch-swap surrogate checks.
"""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.signal import detrend
from scipy.stats import false_discovery_control, pearsonr, spearmanr, t as student_t
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from tqdm import tqdm


FRAME_PATTERN = re.compile(
    r"^(?P<treat>[^_]+)_(?P<well>[^_]+)_(?P<fov>[^_]+)_(?P<d>\d+)d(?P<h>\d+)h(?P<m>\d+)m\.(tif|tiff|png|jpg)$",
    re.IGNORECASE,
)


def discover_time_series(
    phase_dir: str,
    gfp_dir: str,
    max_hours: float = 72.0,
) -> tuple[dict[str, list[dict[str, Any]]], int, int]:
    """Discover matched phase/GFP time-series frames up to ``max_hours`` grouped by FOV.

    Args:
        phase_dir: Directory containing phase-contrast images.
        gfp_dir: Directory containing matched GFP (Geminin-Clover) images.
        max_hours: Maximum clock time in hours to include (inclusive).

    Returns:
        Tuple of ``(fov_frames, valid_h, img_width)`` where ``fov_frames`` maps
        ``fov_id`` (e.g. ``"A1_1"``) to a time-sorted list of frame dicts.
    """
    phase_files = set(os.listdir(phase_dir))
    gfp_files = set(os.listdir(gfp_dir))
    common_files = sorted(phase_files & gfp_files)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for fname in common_files:
        match = FRAME_PATTERN.match(fname)
        if match is None:
            continue
        t_hours = (
            int(match.group("d")) * 24.0
            + int(match.group("h"))
            + int(match.group("m")) / 60.0
        )
        if t_hours < 0.0 or t_hours > max_hours + 1e-6:
            continue
        well_id = match.group("well")
        fov_num = match.group("fov")
        fov_id = f"{well_id}_{fov_num}"
        grouped.setdefault(fov_id, []).append(
            {
                "filename": fname,
                "treat": match.group("treat"),
                "well_id": well_id,
                "fov_id": fov_id,
                "t_hours": float(t_hours),
                "phase_path": os.path.join(phase_dir, fname),
                "gfp_path": os.path.join(gfp_dir, fname),
            }
        )

    if not grouped:
        raise ValueError(
            f"No matched phase/GFP frames found within [0, {max_hours}]h in {phase_dir} and {gfp_dir}."
        )

    fov_frames: dict[str, list[dict[str, Any]]] = {}
    for fov_id in sorted(grouped.keys()):
        frames = sorted(grouped[fov_id], key=lambda d: d["t_hours"])
        for idx, item in enumerate(frames):
            item["frame_idx"] = idx
        fov_frames[fov_id] = frames

    # Detect burned-in scalebar/timestamp rows in the bottom quarter of frame 0.
    first_fov = next(iter(fov_frames))
    sample_arr = np.asarray(Image.open(fov_frames[first_fov][0]["phase_path"]))
    if sample_arr.ndim == 2:
        h_img, w_img = sample_arr.shape
        valid_h = min(948, h_img)
    else:
        h_img, w_img, _ = sample_arr.shape
        non_gray = (sample_arr[:, :, 0] != sample_arr[:, :, 1]) | (
            sample_arr[:, :, 1] != sample_arr[:, :, 2]
        )
        bottom_start = int(0.75 * h_img)
        ys_bottom = np.where(non_gray[bottom_start:, :])[0] + bottom_start
        if len(ys_bottom) > 0:
            valid_h = min(948, int(ys_bottom.min()) - 4)
        else:
            valid_h = min(948, h_img)

    return fov_frames, int(valid_h), int(w_img)


def _normalize_phase_for_cellpose(p_gray: np.ndarray) -> np.ndarray:
    """Apply median/MAD contrast stretch centered on background so sparse frames work reliably."""
    med = float(np.median(p_gray))
    mad = float(np.median(np.abs(p_gray - med)))
    scale = max(mad * 4.0, 10.0)
    return np.clip((p_gray - (med - 3.0 * scale)) / (6.0 * scale), 0.0, 1.0).astype(
        np.float32
    )


def _split_multinucleated_masks(
    masks: np.ndarray,
    g_dog: np.ndarray,
    min_distance: int = 18,
    threshold_abs: float = 8.0,
) -> np.ndarray:
    """Split Cellpose masks that contain >=2 distinct Geminin nuclear peaks via watershed."""
    if masks.max() == 0:
        return masks

    peaks = peak_local_max(g_dog, min_distance=min_distance, threshold_abs=threshold_abs)
    if len(peaks) < 2:
        return masks

    peak_labels = masks[peaks[:, 0], peaks[:, 1]]
    valid_peaks = peak_labels > 0
    if not np.any(valid_peaks):
        return masks
    peaks = peaks[valid_peaks]
    peak_labels = peak_labels[valid_peaks]

    unique_lbls, counts = np.unique(peak_labels, return_counts=True)
    to_split = unique_lbls[counts >= 2]
    if len(to_split) == 0:
        return masks

    out_masks = masks.copy()
    next_lbl = int(out_masks.max()) + 1
    slices = ndi.find_objects(masks)

    for lbl in to_split:
        slc = slices[lbl - 1]
        if slc is None:
            continue
        sub_mask = out_masks[slc] == lbl
        sub_g = g_dog[slc]
        r0, c0 = slc[0].start, slc[1].start
        in_lbl = peak_labels == lbl
        sub_peaks = peaks[in_lbl]
        markers = np.zeros(sub_mask.shape, dtype=np.int32)
        for idx_p, (py, px) in enumerate(sub_peaks, start=1):
            markers[py - r0, px - c0] = idx_p
        split_sub = watershed(-sub_g, markers=markers, mask=sub_mask)
        out_masks[slc][sub_mask] = 0
        for idx_p in range(1, len(sub_peaks) + 1):
            comp = split_sub == idx_p
            if np.sum(comp) >= 40:
                out_masks[slc][comp] = next_lbl
                next_lbl += 1

    return out_masks


def _build_cellpose_model() -> Any:
    """Initialize Cellpose cyto3 model with CPU mkldnn overflow workaround when needed."""
    from cellpose import models

    use_gpu = torch.cuda.is_available()
    cp = models.CellposeModel(model_type="cyto3", gpu=use_gpu)
    if not use_gpu:
        cp.mkldnn = False
        cp.net.mkldnn = False
    return cp


def _compute_integral_image(binary_mask: np.ndarray) -> np.ndarray:
    """Compute padded 2D integral image of shape (H+1, W+1) in int32."""
    integ = np.zeros((binary_mask.shape[0] + 1, binary_mask.shape[1] + 1), dtype=np.int32)
    integ[1:, 1:] = binary_mask.astype(np.int32).cumsum(axis=0).cumsum(axis=1)
    return integ


def query_patch_area_fraction(
    integral_img: np.ndarray,
    cy: int,
    cx: int,
    patch_size: int = 224,
) -> float:
    """Query exact cell-area fraction inside [cy-half:cy+half, cx-half:cx+half] in O(1)."""
    half = patch_size // 2
    r0, r1 = cy - half, cy + half
    c0, c1 = cx - half, cx + half
    total = (
        int(integral_img[r1, c1])
        - int(integral_img[r0, c1])
        - int(integral_img[r1, c0])
        + int(integral_img[r0, c0])
    )
    return float(total) / float(patch_size * patch_size)


def segment_and_quantify_fov(
    fov_frames: list[dict[str, Any]],
    valid_h: int,
    cache_path: str | None = None,
    diameter: float = 50.0,
    cp_model: Any | None = None,
    load_cache: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, dict[int, np.ndarray]]:
    """Segment all frames of one FOV and quantify nuclear Geminin + cell area masks.

    Returns:
        cell_df: Per-detection DataFrame with coordinates, areas, and Geminin intensities.
        area_integrals: Integer array of shape ``(T, valid_h + 1, W + 1)`` for O(1) patch area lookup.
        frame_masks_dict: Mapping ``frame_idx -> label_mask (valid_h, W)`` (int32, kept in memory
            during tracking if computed fresh, or reconstructed empty if loaded from cache).
    """
    if load_cache and cache_path is not None and os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        cell_df = pd.DataFrame(
            {
                "fov_id": [str(fov_frames[0]["fov_id"])] * len(data["frame_idx"]),
                "well_id": [str(fov_frames[0]["well_id"])] * len(data["frame_idx"]),
                "frame_idx": data["frame_idx"].astype(np.int32),
                "t_hours": data["t_hours"].astype(np.float32),
                "det_id": data["det_id"].astype(np.int32),
                "cy": data["cy"].astype(np.float32),
                "cx": data["cx"].astype(np.float32),
                "y0": data["y0"].astype(np.int32),
                "y1": data["y1"].astype(np.int32),
                "x0": data["x0"].astype(np.int32),
                "x1": data["x1"].astype(np.int32),
                "cell_area": data["cell_area"].astype(np.int32),
                "gem_nuclear": data["gem_nuclear"].astype(np.float32),
                "gem_mean": data["gem_mean"].astype(np.float32),
                "gem_sum": data["gem_sum"].astype(np.float32),
            }
        )
        packed_fg = data["packed_fg"]
        w_img = int(data["w_img"][0])
        n_frames = len(fov_frames)
        area_integrals = np.zeros((n_frames, valid_h + 1, w_img + 1), dtype=np.int32)
        for t in range(n_frames):
            fg_t = np.unpackbits(packed_fg[t], axis=1)[:, :w_img].astype(bool)
            area_integrals[t] = _compute_integral_image(fg_t)
        return cell_df, area_integrals, {}

    if cp_model is None:
        cp_model = _build_cellpose_model()

    fov_id = str(fov_frames[0]["fov_id"])
    well_id = str(fov_frames[0]["well_id"])
    n_frames = len(fov_frames)

    first_phase = np.asarray(Image.open(fov_frames[0]["phase_path"]))
    w_img = first_phase.shape[1]
    area_integrals = np.zeros((n_frames, valid_h + 1, w_img + 1), dtype=np.int32)
    packed_bytes_w = (w_img + 7) // 8
    packed_fg = np.zeros((n_frames, valid_h, packed_bytes_w), dtype=np.uint8)
    frame_masks_dict: dict[int, np.ndarray] = {}

    records: list[dict[str, Any]] = []
    for f_item in tqdm(fov_frames, desc=f"Segmenting {fov_id}"):
        f_idx = int(f_item["frame_idx"])
        t_hours = float(f_item["t_hours"])

        p_arr = np.asarray(Image.open(f_item["phase_path"]))
        g_arr = np.asarray(Image.open(f_item["gfp_path"]))
        p_gray = (p_arr[:valid_h, :, 1] if p_arr.ndim == 3 else p_arr[:valid_h, :]).astype(
            np.float32
        )
        g_gray = (g_arr[:valid_h, :, 1] if g_arr.ndim == 3 else g_arr[:valid_h, :]).astype(
            np.float32
        )

        p_norm = _normalize_phase_for_cellpose(p_gray)
        masks, _, _ = cp_model.eval(
            p_norm,
            diameter=diameter,
            channels=[0, 0],
            normalize=False,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            min_size=80,
        )
        masks = masks.astype(np.int32)
        g_dog = np.maximum(
            ndi.gaussian_filter(g_gray, sigma=1.8) - ndi.gaussian_filter(g_gray, sigma=30.0),
            0.0,
        )
        masks = _split_multinucleated_masks(masks, g_dog)
        frame_masks_dict[f_idx] = masks

        fg_bin = masks > 0
        area_integrals[f_idx] = _compute_integral_image(fg_bin)
        packed_fg[f_idx] = np.packbits(fg_bin.astype(np.uint8), axis=1)

        slices = ndi.find_objects(masks)
        for lbl, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_mask = masks[slc] == lbl
            area = int(np.sum(sub_mask))
            if area < 40:
                continue
            ys_sub, xs_sub = np.where(sub_mask)
            cy = float(slc[0].start + np.mean(ys_sub))
            cx = float(slc[1].start + np.mean(xs_sub))
            vals = g_dog[slc][sub_mask]
            k_top = min(area, 200)
            if k_top < area:
                top_vals = np.partition(vals, -k_top)[-k_top:]
            else:
                top_vals = vals
            records.append(
                {
                    "fov_id": fov_id,
                    "well_id": well_id,
                    "frame_idx": f_idx,
                    "t_hours": t_hours,
                    "det_id": lbl,
                    "cy": cy,
                    "cx": cx,
                    "y0": int(slc[0].start),
                    "y1": int(slc[0].stop),
                    "x0": int(slc[1].start),
                    "x1": int(slc[1].stop),
                    "cell_area": area,
                    "gem_nuclear": float(np.mean(top_vals)),
                    "gem_mean": float(np.mean(vals)),
                    "gem_sum": float(np.sum(vals)),
                }
            )

    cell_df = pd.DataFrame(records)
    if cache_path is not None and len(cell_df) > 0:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(
            cache_path,
            frame_idx=cell_df["frame_idx"].to_numpy(dtype=np.int32),
            t_hours=cell_df["t_hours"].to_numpy(dtype=np.float32),
            det_id=cell_df["det_id"].to_numpy(dtype=np.int32),
            cy=cell_df["cy"].to_numpy(dtype=np.float32),
            cx=cell_df["cx"].to_numpy(dtype=np.float32),
            y0=cell_df["y0"].to_numpy(dtype=np.int32),
            y1=cell_df["y1"].to_numpy(dtype=np.int32),
            x0=cell_df["x0"].to_numpy(dtype=np.int32),
            x1=cell_df["x1"].to_numpy(dtype=np.int32),
            cell_area=cell_df["cell_area"].to_numpy(dtype=np.int32),
            gem_nuclear=cell_df["gem_nuclear"].to_numpy(dtype=np.float32),
            gem_mean=cell_df["gem_mean"].to_numpy(dtype=np.float32),
            gem_sum=cell_df["gem_sum"].to_numpy(dtype=np.float32),
            packed_fg=packed_fg,
            w_img=np.array([w_img], dtype=np.int32),
        )

    return cell_df, area_integrals, frame_masks_dict


def _bbox_iou(row_a: dict[str, Any], row_b: dict[str, Any]) -> float:
    """Compute fast axis-aligned bounding-box IoU between two cell detections."""
    iy0 = max(int(row_a["y0"]), int(row_b["y0"]))
    iy1 = min(int(row_a["y1"]), int(row_b["y1"]))
    if iy1 <= iy0:
        return 0.0
    ix0 = max(int(row_a["x0"]), int(row_b["x0"]))
    ix1 = min(int(row_a["x1"]), int(row_b["x1"]))
    if ix1 <= ix0:
        return 0.0
    inter = float((iy1 - iy0) * (ix1 - ix0))
    area_a = float((int(row_a["y1"]) - int(row_a["y0"])) * (int(row_a["x1"]) - int(row_a["x0"])))
    area_b = float((int(row_b["y1"]) - int(row_b["y0"])) * (int(row_b["x1"]) - int(row_b["x0"])))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def track_cells_across_frames(
    cell_df: pd.DataFrame,
    fov_frames: list[dict[str, Any]],
    max_link_dist: float = 45.0,
    max_gap: int = 2,
    max_gap_dist: float = 50.0,
) -> pd.DataFrame:
    """Track single cells across frames using Hungarian assignment, gap closing, and daughter-following.

    Returns:
        DataFrame with one row per tracked `(lineage_id, frame_idx)` observation including
        linearly interpolated points across closed 1-2 frame gaps.
    """
    if len(cell_df) == 0:
        return pd.DataFrame()

    fov_id = str(cell_df["fov_id"].iloc[0])
    well_id = str(cell_df["well_id"].iloc[0])
    n_frames = len(fov_frames)
    t_hours_by_frame = {int(f["frame_idx"]): float(f["t_hours"]) for f in fov_frames}

    by_frame: dict[int, list[dict[str, Any]]] = {t: [] for t in range(n_frames)}
    for rec in cell_df.to_dict("records"):
        by_frame[int(rec["frame_idx"])].append(rec)

    tracks: dict[int, list[dict[str, Any]]] = {}
    last_obs: dict[int, dict[str, Any]] = {}
    parent_of: dict[int, int] = {}
    next_tid = 1

    def _spawn(obs: dict[str, Any], parent_tid: int = -1) -> int:
        nonlocal next_tid
        tid = next_tid
        next_tid += 1
        rec = dict(obs)
        rec["track_id"] = tid
        rec["interpolated"] = False
        tracks[tid] = [rec]
        last_obs[tid] = rec
        if parent_tid > 0:
            parent_of[tid] = parent_tid
        return tid

    for rec in by_frame.get(0, []):
        _spawn(rec)

    for t in range(1, n_frames):
        curr_dets = by_frame.get(t, [])
        if not curr_dets:
            continue

        # 1. Link active tracks from t-1 -> t
        active_tids = [tid for tid, obs in last_obs.items() if int(obs["frame_idx"]) == t - 1]
        matched_det_indices: set[int] = set()
        matched_tids: set[int] = set()
        drop_events: list[tuple[int, dict[str, Any]]] = []

        if active_tids:
            cost = np.full((len(active_tids), len(curr_dets)), 1e6, dtype=np.float64)
            dists = np.full((len(active_tids), len(curr_dets)), 1e6, dtype=np.float64)
            for i, tid in enumerate(active_tids):
                prev = last_obs[tid]
                for j, det in enumerate(curr_dets):
                    d = float(np.hypot(prev["cy"] - det["cy"], prev["cx"] - det["cx"]))
                    dists[i, j] = d
                    if d <= max_link_dist:
                        iou = _bbox_iou(prev, det)
                        cost[i, j] = d - 12.0 * iou
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if dists[i, j] <= max_link_dist:
                    tid = active_tids[i]
                    prev = last_obs[tid]
                    det = dict(curr_dets[j])
                    det["track_id"] = tid
                    det["interpolated"] = False
                    tracks[tid].append(det)
                    last_obs[tid] = det
                    matched_det_indices.add(j)
                    matched_tids.add(tid)
                    if (
                        prev["gem_nuclear"] > 8.0
                        and det["gem_nuclear"] < 0.55 * prev["gem_nuclear"]
                    ):
                        drop_events.append((tid, prev))

        # 2. Close short gaps (1..max_gap missed frames)
        unmatched_dets = [j for j in range(len(curr_dets)) if j not in matched_det_indices]
        gap_tids = [
            tid
            for tid, obs in last_obs.items()
            if 2 <= (t - int(obs["frame_idx"])) <= (max_gap + 1)
        ]
        if gap_tids and unmatched_dets:
            cost_g = np.full((len(gap_tids), len(unmatched_dets)), 1e6, dtype=np.float64)
            dist_g = np.full((len(gap_tids), len(unmatched_dets)), 1e6, dtype=np.float64)
            for i, tid in enumerate(gap_tids):
                prev = last_obs[tid]
                for jj, det_idx in enumerate(unmatched_dets):
                    det = curr_dets[det_idx]
                    d = float(np.hypot(prev["cy"] - det["cy"], prev["cx"] - det["cx"]))
                    dist_g[i, jj] = d
                    if d <= max_gap_dist:
                        cost_g[i, jj] = d
            r_g, c_g = linear_sum_assignment(cost_g)
            for i, jj in zip(r_g, c_g):
                if dist_g[i, jj] <= max_gap_dist:
                    tid = gap_tids[i]
                    prev = last_obs[tid]
                    det_idx = unmatched_dets[jj]
                    det = dict(curr_dets[det_idx])
                    t_prev = int(prev["frame_idx"])
                    gap_len = t - t_prev
                    for step in range(1, gap_len):
                        alpha = float(step) / float(gap_len)
                        f_interp = t_prev + step
                        tracks[tid].append(
                            {
                                "fov_id": fov_id,
                                "well_id": well_id,
                                "frame_idx": f_interp,
                                "t_hours": t_hours_by_frame.get(
                                    f_interp, prev["t_hours"] + 0.5 * step
                                ),
                                "det_id": -1,
                                "cy": float((1.0 - alpha) * prev["cy"] + alpha * det["cy"]),
                                "cx": float((1.0 - alpha) * prev["cx"] + alpha * det["cx"]),
                                "y0": int(round((1.0 - alpha) * prev["y0"] + alpha * det["y0"])),
                                "y1": int(round((1.0 - alpha) * prev["y1"] + alpha * det["y1"])),
                                "x0": int(round((1.0 - alpha) * prev["x0"] + alpha * det["x0"])),
                                "x1": int(round((1.0 - alpha) * prev["x1"] + alpha * det["x1"])),
                                "cell_area": int(
                                    round((1.0 - alpha) * prev["cell_area"] + alpha * det["cell_area"])
                                ),
                                "gem_nuclear": float(
                                    (1.0 - alpha) * prev["gem_nuclear"]
                                    + alpha * det["gem_nuclear"]
                                ),
                                "gem_mean": float(
                                    (1.0 - alpha) * prev["gem_mean"] + alpha * det["gem_mean"]
                                ),
                                "gem_sum": float(
                                    (1.0 - alpha) * prev["gem_sum"] + alpha * det["gem_sum"]
                                ),
                                "track_id": tid,
                                "interpolated": True,
                            }
                        )
                    det["track_id"] = tid
                    det["interpolated"] = False
                    tracks[tid].append(det)
                    last_obs[tid] = det
                    matched_det_indices.add(det_idx)

        # 3. Spawn remaining unmatched detections, recording sister daughter links near mitotic drops
        for j in range(len(curr_dets)):
            if j in matched_det_indices:
                continue
            det = curr_dets[j]
            parent_tid = -1
            best_d = 42.0
            for mother_tid, mother_prev in drop_events:
                d = float(np.hypot(mother_prev["cy"] - det["cy"], mother_prev["cx"] - det["cx"]))
                if d <= best_d:
                    best_d = d
                    parent_tid = mother_tid
            _spawn(det, parent_tid=parent_tid)

    # 4. If a matched daughter ends quickly (<12 frames) while its sister lives longer, graft sister
    daughters_by_parent: dict[int, list[int]] = {}
    for child_tid, mom_tid in parent_of.items():
        daughters_by_parent.setdefault(mom_tid, []).append(child_tid)

    absorbed_children: set[int] = set()
    for mom_tid, child_list in daughters_by_parent.items():
        if mom_tid not in tracks or mom_tid in absorbed_children:
            continue
        for child_tid in child_list:
            if child_tid in absorbed_children or child_tid not in tracks:
                continue
            split_frame = int(tracks[child_tid][0]["frame_idx"])
            mom_post = [r for r in tracks[mom_tid] if int(r["frame_idx"]) >= split_frame]
            child_post = tracks[child_tid]
            if len(mom_post) < 12 and len(child_post) > len(mom_post) + 12:
                tracks[mom_tid] = [r for r in tracks[mom_tid] if int(r["frame_idx"]) < split_frame]
                for r in child_post:
                    r_copy = dict(r)
                    r_copy["track_id"] = mom_tid
                    tracks[mom_tid].append(r_copy)
                absorbed_children.add(child_tid)
                break

    # Assign root lineage_id so sister tracks share a lineage cluster for conservative inference
    def _find_root(tid: int) -> int:
        seen = {tid}
        cur = tid
        while cur in parent_of and parent_of[cur] not in seen:
            cur = parent_of[cur]
            seen.add(cur)
        return cur

    rows: list[dict[str, Any]] = []
    for tid, obs_list in tracks.items():
        if tid in absorbed_children or len(obs_list) < 10:
            continue
        obs_sorted = sorted(obs_list, key=lambda r: int(r["frame_idx"]))
        root_id = f"{fov_id}_L{_find_root(tid)}"
        full_tid = f"{fov_id}_T{tid}"
        for obs in obs_sorted:
            rec = dict(obs)
            rec["track_id_str"] = full_tid
            rec["lineage_id"] = root_id
            rec["is_daughter_branch"] = tid in parent_of
            rows.append(rec)

    out_df = pd.DataFrame(rows)
    if len(out_df) > 0:
        out_df = out_df.sort_values(["track_id_str", "frame_idx"]).reset_index(drop=True)
    return out_df


def _median_filter_1d(arr: np.ndarray, size: int = 3) -> np.ndarray:
    """Apply edge-replicated 1D median filter for landmark calling only."""
    return ndi.median_filter(arr.astype(np.float64), size=size, mode="nearest")


def _fit_g1s_hinge(y: np.ndarray, center_idx: int, search_rad: int = 3) -> int:
    """Refine G1/S onset frame index via piecewise-linear hinge y = a + b * max(0, t - t0)."""
    lo_win = max(0, center_idx - 8)
    hi_win = min(len(y), center_idx + 13)
    ts = np.arange(lo_win, hi_win, dtype=np.float64)
    ys = y[lo_win:hi_win]
    if len(ys) < 10:
        return center_idx

    best_idx = center_idx
    best_sse = np.inf
    for cand in range(max(lo_win + 2, center_idx - search_rad), min(hi_win - 4, center_idx + search_rad + 1)):
        hinge = np.maximum(0.0, ts - float(cand))
        design = np.column_stack([np.ones_like(hinge), hinge])
        coef, _, _, _ = np.linalg.lstsq(design, ys, rcond=None)
        if coef[1] <= 0.0:
            continue
        sse = float(np.sum((ys - design @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_idx = cand
    return best_idx


def detect_cell_cycle_landmarks(
    tracks_df: pd.DataFrame,
    area_integrals_by_fov: dict[str, np.ndarray],
    valid_h: int,
    width: int,
    patch_size: int = 224,
    min_inbounds_frames: int = 36,
    max_events_per_landmark: int = 400,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Detect mitotic exit and G1/S entry landmarks on contiguous in-bounds track segments.

    Returns:
        tracks_enriched_df: ``tracks_df`` augmented with ``gem_norm``, ``in_bounds``,
            ``patch_cell_area``, ``patch_cell_count``, and ``segment_id``.
        events_df: Selected landmark events for ``mitotic_exit`` and ``g1s_entry``.
        period_df: Empirical single-cell inter-mitotic cycle periods (hours).
    """
    if len(tracks_df) == 0:
        return tracks_df, pd.DataFrame(), pd.DataFrame()

    half = patch_size // 2
    df = tracks_df.copy()

    # Robust per-FOV Geminin scaling (25th percentile G1 floor, 90th percentile S/G2 high)
    fov_stats: dict[str, tuple[float, float]] = {}
    for fov_id, sub in df.groupby("fov_id"):
        q25 = float(np.percentile(sub["gem_nuclear"], 25))
        q90 = float(np.percentile(sub["gem_nuclear"], 90))
        fov_stats[str(fov_id)] = (q25, max(q90 - q25, 5.0))

    df["gem_norm"] = [
        (float(val) - fov_stats[str(fid)][0]) / fov_stats[str(fid)][1]
        for fid, val in zip(df["fov_id"], df["gem_nuclear"])
    ]

    cy_int = np.rint(df["cy"].to_numpy()).astype(np.int32)
    cx_int = np.rint(df["cx"].to_numpy()).astype(np.int32)
    df["cy_int"] = cy_int
    df["cx_int"] = cx_int
    df["in_bounds"] = (
        (cy_int >= half)
        & (cy_int <= valid_h - half)
        & (cx_int >= half)
        & (cx_int <= width - half)
    )

    # Pre-index all cell centroids per (fov_id, frame_idx) for fast patch cell count lookup
    centroids_by_ff: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for (fid, fidx), sub in df.groupby(["fov_id", "frame_idx"]):
        centroids_by_ff[(str(fid), int(fidx))] = (
            sub["cy"].to_numpy(dtype=np.float32),
            sub["cx"].to_numpy(dtype=np.float32),
        )

    patch_area = np.full(len(df), np.nan, dtype=np.float32)
    patch_count = np.full(len(df), np.nan, dtype=np.float32)
    for idx, row in enumerate(df.itertuples(index=False)):
        if not row.in_bounds:
            continue
        fid = str(row.fov_id)
        fidx = int(row.frame_idx)
        cy_i = int(row.cy_int)
        cx_i = int(row.cx_int)
        patch_area[idx] = query_patch_area_fraction(
            area_integrals_by_fov[fid][fidx], cy_i, cx_i, patch_size=patch_size
        )
        cys, cxs = centroids_by_ff[(fid, fidx)]
        in_box = (
            (cys >= cy_i - half)
            & (cys < cy_i + half)
            & (cxs >= cx_i - half)
            & (cxs < cx_i + half)
        )
        patch_count[idx] = float(np.sum(in_box))

    df["patch_cell_area"] = patch_area
    df["patch_cell_count"] = patch_count

    # Extract maximal contiguous in-bounds segments (>= min_inbounds_frames, consecutive frames)
    segment_ids = [""] * len(df)
    seg_records: list[tuple[str, pd.DataFrame]] = []

    for tid, grp in df.groupby("track_id_str", sort=False):
        idxs = grp.index.to_numpy()
        fnums = grp["frame_idx"].to_numpy()
        inb = grp["in_bounds"].to_numpy()

        run_start = None
        seg_num = 0
        for pos in range(len(idxs)):
            cont = (
                inb[pos]
                and run_start is not None
                and fnums[pos] == fnums[pos - 1] + 1
            )
            if inb[pos] and not cont:
                if run_start is not None and (pos - run_start) >= min_inbounds_frames:
                    seg_id = f"{tid}_S{seg_num}"
                    seg_num += 1
                    segment_ids[idxs[run_start] : idxs[pos - 1] + 1] = [seg_id] * (pos - run_start)
                    seg_records.append((seg_id, df.loc[idxs[run_start:pos]].copy()))
                run_start = pos
            elif not inb[pos] and run_start is not None:
                if (pos - run_start) >= min_inbounds_frames:
                    seg_id = f"{tid}_S{seg_num}"
                    seg_num += 1
                    segment_ids[idxs[run_start] : idxs[pos - 1] + 1] = [seg_id] * (pos - run_start)
                    seg_records.append((seg_id, df.loc[idxs[run_start:pos]].copy()))
                run_start = None
        if run_start is not None and (len(idxs) - run_start) >= min_inbounds_frames:
            seg_id = f"{tid}_S{seg_num}"
            segment_ids[idxs[run_start] : idxs[-1] + 1] = [seg_id] * (len(idxs) - run_start)
            seg_records.append((seg_id, df.loc[idxs[run_start:]].copy()))

    df["segment_id"] = segment_ids

    mit_cands: list[dict[str, Any]] = []
    g1s_cands: list[dict[str, Any]] = []
    period_rows: list[dict[str, Any]] = []

    for seg_id, seg_df in seg_records:
        seg_df = seg_df.reset_index(drop=True)
        g_norm = seg_df["gem_norm"].to_numpy(dtype=np.float64)
        g_med = _median_filter_1d(g_norm, size=3)
        fnums = seg_df["frame_idx"].to_numpy(dtype=np.int32)
        thrs = seg_df["t_hours"].to_numpy(dtype=np.float64)
        p_areas = seg_df["patch_cell_area"].to_numpy(dtype=np.float64)
        n_seg = len(seg_df)
        fov_id = str(seg_df["fov_id"].iloc[0])
        well_id = str(seg_df["well_id"].iloc[0])
        tid = str(seg_df["track_id_str"].iloc[0])
        lin_id = str(seg_df["lineage_id"].iloc[0])
        is_branch = bool(seg_df["is_daughter_branch"].iloc[0])

        # --- 1. Mitotic Exit (sharp Geminin drop) ---
        seg_mit_peaks: list[tuple[int, float, float]] = []
        dg = np.diff(g_med, prepend=g_med[0])
        for k in range(8, n_seg - 8):
            if dg[k] >= -0.15:
                continue
            if dg[k] > dg[k - 1] or dg[k] > dg[k + 1]:
                continue
            pre_win = g_med[k - 8 : k]
            if np.max(g_med[k - 6 : k]) < 0.50 or np.mean(pre_win) < 0.32:
                continue
            if np.sum(pre_win >= 0.25) < 5:
                continue
            pre_peak = float(np.max(g_med[k - 3 : k + 1]))
            post_min = float(np.min(g_med[k : k + 4]))
            drop_mag = pre_peak - post_min
            if drop_mag < 0.38 or post_min > 0.42 * pre_peak:
                continue
            if float(np.median(g_med[k + 1 : k + 7])) > 0.22:
                continue
            seg_mit_peaks.append((k, drop_mag, float(dg[k])))

        # Refractory period >= 20 frames (10h), keeping sharpest drop
        seg_mit_peaks.sort(key=lambda x: -x[1])
        kept_mit: list[tuple[int, float]] = []
        for k, drop_mag, _ in seg_mit_peaks:
            if all(abs(k - k2) >= 20 for k2, _ in kept_mit):
                kept_mit.append((k, drop_mag))
        kept_mit.sort(key=lambda x: x[0])

        # Record empirical inter-mitotic periods on this segment
        for i_p in range(1, len(kept_mit)):
            k_prev = kept_mit[i_p - 1][0]
            k_curr = kept_mit[i_p][0]
            dt_h = float(thrs[k_curr] - thrs[k_prev])
            period_rows.append(
                {
                    "fov_id": fov_id,
                    "well_id": well_id,
                    "lineage_id": lin_id,
                    "segment_id": seg_id,
                    "t_prev_hours": float(thrs[k_prev]),
                    "t_curr_hours": float(thrs[k_curr]),
                    "period_hours": dt_h,
                }
            )

        for idx_m, (k, drop_mag) in enumerate(kept_mit):
            # Avoid double-counting the initial division frame of a daughter branch when mother also observed
            if is_branch and k < 10:
                continue
            mit_cands.append(
                {
                    "landmark": "mitotic_exit",
                    "fov_id": fov_id,
                    "well_id": well_id,
                    "track_id_str": tid,
                    "lineage_id": lin_id,
                    "segment_id": seg_id,
                    "event_frame": int(fnums[k]),
                    "event_t_hours": float(thrs[k]),
                    "seg_start_frame": int(fnums[0]),
                    "seg_end_frame": int(fnums[-1]),
                    "seg_len": int(n_seg),
                    "pre_frames": int(k),
                    "post_frames": int(n_seg - 1 - k),
                    "patch_area_at_event": float(p_areas[k]),
                    "signal_strength": float(drop_mag),
                    "event_subidx": idx_m,
                }
            )

        # --- 2. G1/S Entry (Geminin rise onset) ---
        seg_g1s_raw: list[tuple[int, float]] = []
        for k in range(8, n_seg - 14):
            g1_pre = g_med[k - 8 : k + 1]
            if float(np.median(g1_pre)) > 0.18 or float(np.max(g_med[k - 6 : k + 1])) > 0.28:
                continue
            s_post = g_med[k + 6 : k + 13]
            rise_amp = float(np.mean(s_post) - np.mean(g_med[k - 6 : k + 1]))
            if rise_amp < 0.28:
                continue
            hi_end = min(n_seg, k + 17)
            if float(np.max(g_med[k + 4 : hi_end])) < 0.45:
                continue
            t_loc = np.arange(11, dtype=np.float64)
            slope = float(np.polyfit(t_loc, g_med[k : k + 11], 1)[0])
            if slope <= 0.02:
                continue
            k_ref = _fit_g1s_hinge(g_norm, k, search_rad=3)
            if k_ref < 8 or k_ref > n_seg - 13:
                continue
            seg_g1s_raw.append((k_ref, rise_amp))

        seg_g1s_raw.sort(key=lambda x: -x[1])
        kept_g1s: list[tuple[int, float]] = []
        for k_ref, rise_amp in seg_g1s_raw:
            if all(abs(k_ref - k2) >= 20 for k2, _ in kept_g1s):
                kept_g1s.append((k_ref, rise_amp))
        kept_g1s.sort(key=lambda x: x[0])

        for idx_g, (k_ref, rise_amp) in enumerate(kept_g1s):
            g1s_cands.append(
                {
                    "landmark": "g1s_entry",
                    "fov_id": fov_id,
                    "well_id": well_id,
                    "track_id_str": tid,
                    "lineage_id": lin_id,
                    "segment_id": seg_id,
                    "event_frame": int(fnums[k_ref]),
                    "event_t_hours": float(thrs[k_ref]),
                    "seg_start_frame": int(fnums[0]),
                    "seg_end_frame": int(fnums[-1]),
                    "seg_len": int(n_seg),
                    "pre_frames": int(k_ref),
                    "post_frames": int(n_seg - 1 - k_ref),
                    "patch_area_at_event": float(p_areas[k_ref]),
                    "signal_strength": float(rise_amp),
                    "event_subidx": idx_g,
                }
            )

    def _select_top_events(cands: list[dict[str, Any]]) -> pd.DataFrame:
        if not cands:
            return pd.DataFrame()
        ev_df = pd.DataFrame(cands)
        # Prefer multi-cycle coverage & earlier/subconfluent fields (lower patch area at event)
        ev_df["rank_score"] = (
            0.35 * np.minimum(ev_df["seg_len"].astype(np.float64), 96.0)
            + 12.0 * ev_df["signal_strength"].astype(np.float64)
            - 100.0 * ev_df["patch_area_at_event"].astype(np.float64)
        )
        ev_df = ev_df.sort_values("rank_score", ascending=False).head(max_events_per_landmark)
        ev_df = ev_df.sort_values(["fov_id", "event_frame"]).reset_index(drop=True)
        return ev_df

    mit_df = _select_top_events(mit_cands)
    g1s_df = _select_top_events(g1s_cands)
    events_df = pd.concat([mit_df, g1s_df], ignore_index=True)
    if len(events_df) > 0:
        events_df["event_id"] = [
            f"{row.landmark}_{i:04d}" for i, row in enumerate(events_df.itertuples(index=False))
        ]
    period_df = pd.DataFrame(period_rows)
    return df, events_df, period_df


def build_clock_and_density_matched_controls(
    events_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    area_integrals_by_fov: dict[str, np.ndarray],
    fov_frames_map: dict[str, list[dict[str, Any]]],
    valid_h: int,
    width: int,
    tau_min_frames: int = -56,
    tau_max_frames: int = 56,
    patch_size: int = 224,
    min_sep_px: float = 160.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair every aligned focal observation (event, clock_frame) with a clock- and density-matched control.

    Returns:
        pair_df: Paired focal & control metadata across all events and relative offsets ``tau_frames``.
        unique_patches_df: Deduplicated list of native 224x224 crops to run through PENNE.
    """
    if len(events_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    rng = np.random.default_rng(seed)
    half = patch_size // 2

    # Index segment observations by (segment_id) -> dict[frame_idx -> row]
    seg_obs_map: dict[str, dict[int, dict[str, Any]]] = {}
    for seg_id, sub in tracks_df[tracks_df["segment_id"] != ""].groupby("segment_id"):
        seg_obs_map[str(seg_id)] = {
            int(r["frame_idx"]): r for r in sub.to_dict("records")
        }

    # Mark segments that have a landmark event within +-8 frames of each clock frame
    event_frames_by_seg: dict[str, list[int]] = {}
    for row in events_df.itertuples(index=False):
        event_frames_by_seg.setdefault(str(row.segment_id), []).append(int(row.event_frame))

    # Build candidate non-synchronized in-bounds cell detections per (fov_id, frame_idx)
    inb_df = tracks_df[tracks_df["in_bounds"]].copy()
    cands_by_ff: dict[tuple[str, int], list[dict[str, Any]]] = {}
    cands_by_frame: dict[int, list[dict[str, Any]]] = {}
    for rec in inb_df.to_dict("records"):
        ff = (str(rec["fov_id"]), int(rec["frame_idx"]))
        cands_by_ff.setdefault(ff, []).append(rec)
        cands_by_frame.setdefault(int(rec["frame_idx"]), []).append(rec)

    # Pre-build segment -> frames lookup for selecting long non-sync control tracks
    seg_meta: list[dict[str, Any]] = []
    for seg_id, fdict in seg_obs_map.items():
        first_row = next(iter(fdict.values()))
        seg_meta.append(
            {
                "segment_id": seg_id,
                "fov_id": str(first_row["fov_id"]),
                "frames": set(fdict.keys()),
                "ev_frames": event_frames_by_seg.get(seg_id, []),
            }
        )

    fov_path_lookup: dict[tuple[str, int], tuple[str, float]] = {}
    for fid, flist in fov_frames_map.items():
        for item in flist:
            fov_path_lookup[(fid, int(item["frame_idx"]))] = (
                str(item["phase_path"]),
                float(item["t_hours"]),
            )

    pair_records: list[dict[str, Any]] = []
    patch_registry: dict[tuple[str, int, int, int], int] = {}
    unique_patch_rows: list[dict[str, Any]] = []

    def _register_patch(fov_id: str, frame_idx: int, cy_i: int, cx_i: int) -> int:
        key = (fov_id, frame_idx, cy_i, cx_i)
        pid = patch_registry.get(key)
        if pid is not None:
            return pid
        pid = len(unique_patch_rows)
        patch_registry[key] = pid
        phase_path, t_hours = fov_path_lookup[(fov_id, frame_idx)]
        unique_patch_rows.append(
            {
                "patch_id": pid,
                "fov_id": fov_id,
                "frame_idx": frame_idx,
                "t_hours": t_hours,
                "phase_path": phase_path,
                "cy": cy_i,
                "cx": cx_i,
            }
        )
        return pid

    for ev in tqdm(events_df.itertuples(index=False), total=len(events_df), desc="Matching controls"):
        ev_id = str(ev.event_id)
        landmark = str(ev.landmark)
        fov_e = str(ev.fov_id)
        well_e = str(ev.well_id)
        lin_e = str(ev.lineage_id)
        seg_e = str(ev.segment_id)
        k_e = int(ev.event_frame)
        fdict_focal = seg_obs_map[seg_e]

        obs_frames = sorted(
            f
            for f in fdict_focal.keys()
            if (k_e + tau_min_frames) <= f <= (k_e + tau_max_frames)
        )
        if not obs_frames:
            continue
        obs_set = set(obs_frames)
        focal_area_at_event = float(fdict_focal[k_e]["patch_cell_area"])

        # Try to pick a single primary non-synchronized track at clock frame k_e with best overlap + area match
        best_ctrl_seg: str | None = None
        best_ctrl_score = -1e9
        for sm in seg_meta:
            if sm["segment_id"] == seg_e:
                continue
            if any(abs(k_e - ef) <= 8 for ef in sm["ev_frames"]):
                continue
            if k_e not in sm["frames"]:
                continue
            c_row_k = seg_obs_map[sm["segment_id"]][k_e]
            if sm["fov_id"] == fov_e:
                f_row_k = fdict_focal[k_e]
                if np.hypot(f_row_k["cy"] - c_row_k["cy"], f_row_k["cx"] - c_row_k["cx"]) < min_sep_px:
                    continue
            overlap = len(obs_set & sm["frames"])
            area_diff = abs(float(c_row_k["patch_cell_area"]) - focal_area_at_event)
            fov_bonus = 5.0 if sm["fov_id"] == fov_e else 0.0
            score = overlap + fov_bonus - 60.0 * area_diff
            if score > best_ctrl_score:
                best_ctrl_score = score
                best_ctrl_seg = sm["segment_id"]

        ctrl_seg_obs = seg_obs_map.get(best_ctrl_seg, {}) if best_ctrl_seg else {}

        for t in obs_frames:
            f_row = fdict_focal[t]
            f_cy, f_cx = int(f_row["cy_int"]), int(f_row["cx_int"])
            f_area = float(f_row["patch_cell_area"])
            f_count = float(f_row["patch_cell_count"])

            chosen_ctrl: dict[str, Any] | None = None
            # 1) Prefer primary non-sync control track if valid and separated at frame t
            if t in ctrl_seg_obs:
                cand = ctrl_seg_obs[t]
                c_fov = str(cand["fov_id"])
                sep_ok = (c_fov != fov_e) or (
                    np.hypot(f_row["cy"] - cand["cy"], f_row["cx"] - cand["cx"]) >= min_sep_px
                )
                if sep_ok:
                    chosen_ctrl = cand

            # 2) Fallback: closest area-matched non-sync cell at the exact same clock frame t
            if chosen_ctrl is None:
                best_diff = 1e9
                for pool in (cands_by_ff.get((fov_e, t), []), cands_by_frame.get(t, [])):
                    for cand in pool:
                        c_seg = str(cand["segment_id"])
                        if c_seg == seg_e:
                            continue
                        if c_seg and any(abs(t - ef) <= 6 for ef in event_frames_by_seg.get(c_seg, [])):
                            continue
                        if str(cand["fov_id"]) == fov_e:
                            if np.hypot(f_row["cy"] - cand["cy"], f_row["cx"] - cand["cx"]) < min_sep_px:
                                continue
                        diff = abs(float(cand["patch_cell_area"]) - f_area)
                        if diff < best_diff:
                            best_diff = diff
                            chosen_ctrl = cand
                    if chosen_ctrl is not None:
                        break

            # 3) Final fallback: random in-bounds coordinate >= min_sep_px away at same clock frame t
            if chosen_ctrl is not None:
                c_fov = str(chosen_ctrl["fov_id"])
                c_cy = int(chosen_ctrl["cy_int"])
                c_cx = int(chosen_ctrl["cx_int"])
                c_area = float(chosen_ctrl["patch_cell_area"])
                c_count = float(chosen_ctrl["patch_cell_count"])
                c_gem = float(chosen_ctrl["gem_nuclear"])
                c_gem_norm = float(chosen_ctrl["gem_norm"])
            else:
                c_fov = fov_e
                c_cy, c_cx = half, half
                for _ in range(30):
                    rcy = int(rng.integers(half, valid_h - half + 1))
                    rcx = int(rng.integers(half, width - half + 1))
                    if np.hypot(f_cy - rcy, f_cx - rcx) >= min_sep_px:
                        c_cy, c_cx = rcy, rcx
                        break
                c_area = query_patch_area_fraction(
                    area_integrals_by_fov[c_fov][t], c_cy, c_cx, patch_size=patch_size
                )
                c_count = float("nan")
                c_gem = 0.0
                c_gem_norm = 0.0
                c_count = 0.0

            f_pid = _register_patch(fov_e, t, f_cy, f_cx)
            c_pid = _register_patch(c_fov, t, c_cy, c_cx)

            tau_frames = int(t - k_e)
            pair_records.append(
                {
                    "event_id": ev_id,
                    "landmark": landmark,
                    "well_id": well_e,
                    "fov_id": fov_e,
                    "lineage_id": lin_e,
                    "segment_id": seg_e,
                    "event_frame": k_e,
                    "frame_idx": int(t),
                    "tau_frames": tau_frames,
                    "tau_hours": float(tau_frames * 0.5),
                    "t_hours": float(f_row["t_hours"]),
                    "focal_patch_id": f_pid,
                    "ctrl_patch_id": c_pid,
                    "focal_cy": f_cy,
                    "focal_cx": f_cx,
                    "ctrl_cy": c_cy,
                    "ctrl_cx": c_cx,
                    "ctrl_fov_id": c_fov,
                    "focal_area": f_area,
                    "ctrl_area": c_area,
                    "focal_count": f_count,
                    "ctrl_count": c_count,
                    "focal_gem_nuclear": float(f_row["gem_nuclear"]),
                    "ctrl_gem_nuclear": c_gem,
                    "focal_gem_norm": float(f_row["gem_norm"]),
                    "ctrl_gem_norm": c_gem_norm,
                }
            )

    pair_df = pd.DataFrame(pair_records)
    unique_patches_df = pd.DataFrame(unique_patch_rows)
    return pair_df, unique_patches_df


def extract_and_infer_native_patches(
    unique_patches_df: pd.DataFrame,
    model: torch.nn.Module,
    no_spaghetti: bool = False,
    scramble: bool = False,
    patch_size: int = 224,
    batch_size: int = 64,
) -> np.ndarray:
    """Crop native-resolution 224x224 PCM patches (no zooming/rescaling) and run PENNE inference."""
    n_patches = len(unique_patches_df)
    if n_patches == 0:
        raise ValueError("No patches provided for inference.")

    half = patch_size // 2
    device = model.device
    preds_fp16: np.ndarray | None = None

    batch_tensors: list[torch.Tensor] = []
    batch_pids: list[int] = []

    def _flush() -> None:
        nonlocal preds_fp16
        if not batch_tensors:
            return
        batch = torch.stack(batch_tensors, dim=0).to(device, non_blocking=True)
        with torch.no_grad():
            out = model(batch, if_convert=not no_spaghetti, scramble=scramble)
        out_np = out.detach().cpu().numpy().astype(np.float16)
        if preds_fp16 is None:
            preds_fp16 = np.empty((n_patches, out_np.shape[1]), dtype=np.float16)
        preds_fp16[np.asarray(batch_pids, dtype=np.int64)] = out_np
        batch_tensors.clear()
        batch_pids.clear()

    grouped = unique_patches_df.groupby("phase_path", sort=False)
    for phase_path, grp in tqdm(grouped, total=len(grouped), desc="Native 224x224 PENNE inference"):
        img_np = np.asarray(Image.open(str(phase_path)).convert("RGB"))
        for row in grp.itertuples(index=False):
            cy = int(row.cy)
            cx = int(row.cx)
            crop = img_np[cy - half : cy + half, cx - half : cx + half, :]
            if crop.shape != (patch_size, patch_size, 3):
                raise ValueError(
                    f"Unexpected crop shape {crop.shape} at ({cy},{cx}) in {phase_path}"
                )
            tensor = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float() / 255.0
            batch_tensors.append(tensor)
            batch_pids.append(int(row.patch_id))
            if len(batch_tensors) >= batch_size:
                _flush()

    _flush()
    assert preds_fp16 is not None
    return preds_fp16


def _cr1_ols_binary_treatment(
    y_mat: np.ndarray,
    treat: np.ndarray,
    area: np.ndarray,
    count: np.ndarray,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit Y = b0 + b1*I + b2*A_c + b3*C_c across all genes with CR1 cluster-robust SEs.

    Returns:
        b0: Control density-adjusted mean (G_genes,).
        b1: Focal minus control density-adjusted difference beta_sync (G_genes,).
        se: CR1 cluster-robust standard error on b1 (G_genes,).
        t_stat: Student-t statistic b1 / se (G_genes,).
        p_val: Two-sided Student-t p-value with df = n_clusters - 1 (G_genes,).
        n_clusters: Number of clusters G.
    """
    n_obs, n_genes = y_mat.shape
    a_c = area - np.mean(area)
    c_c = count - np.mean(count)

    cols = [np.ones(n_obs, dtype=np.float64), treat.astype(np.float64)]
    if np.std(a_c) > 1e-12:
        cols.append(a_c.astype(np.float64))
    if np.std(c_c) > 1e-12:
        cols.append(c_c.astype(np.float64))
    x_mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)
    k = x_mat.shape[1]

    # Use optimize=False einsum instead of BLAS matmul because PyTorch+FlexiBLAS MKL
    # symbols corrupt multi-threaded numpy DGEMM when torch is imported in the same process.
    xtx = np.einsum("ni,nj->ij", x_mat, x_mat, optimize=False)
    xtx_inv = np.linalg.pinv(xtx)
    xty = np.einsum("ni,ng->ig", x_mat, y_mat, optimize=False)
    coef = np.einsum("ij,jg->ig", xtx_inv, xty, optimize=False)  # (k, n_genes)
    resid = y_mat - np.einsum("ni,ig->ng", x_mat, coef, optimize=False)  # (n_obs, n_genes)

    b0 = coef[0]
    b1 = coef[1]

    uniq_clusters, inv_idx = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(uniq_clusters)
    if n_clusters < 2 or n_obs <= k:
        nan_arr = np.full(n_genes, np.nan, dtype=np.float64)
        return b0, b1, nan_arr, nan_arr, np.ones(n_genes, dtype=np.float64), n_clusters

    # Meat projection vector z = X @ xtx_inv[:, 1]
    z = np.einsum("ni,i->n", x_mat, xtx_inv[:, 1], optimize=False)
    z_resid = z[:, None] * resid  # (n_obs, n_genes)
    cluster_sums = np.zeros((n_clusters, n_genes), dtype=np.float64)
    np.add.at(cluster_sums, inv_idx, z_resid)

    scale = (float(n_clusters) / float(n_clusters - 1)) * (
        float(n_obs - 1) / float(n_obs - k)
    )
    var_b1 = scale * np.sum(cluster_sums ** 2, axis=0)
    se = np.sqrt(np.maximum(var_b1, 0.0))
    t_stat = np.divide(b1, se, out=np.zeros_like(b1), where=se > 1e-12)
    p_val = np.where(
        se > 1e-12,
        2.0 * student_t.sf(np.abs(t_stat), df=n_clusters - 1),
        1.0,
    )
    return b0, b1, se, t_stat, p_val, n_clusters


def compute_aligned_sync_statistics(
    pair_df: pd.DataFrame,
    pred_matrix: np.ndarray,
    gene_names: np.ndarray,
    min_pairs_per_tau: int = 15,
    n_perm_omnibus: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute density-regressed, cluster-robust aligned trajectories and per-gene omnibus tests."""
    results: dict[str, dict[str, Any]] = {}
    if len(pair_df) == 0:
        return results

    n_unique_wells = int(pair_df["well_id"].nunique())
    spatial_col = "well_id" if n_unique_wells >= 2 else "fov_id"
    rng = np.random.default_rng(seed)

    for landmark in ("mitotic_exit", "g1s_entry"):
        sub_lm = pair_df[pair_df["landmark"] == landmark].copy()
        if len(sub_lm) == 0:
            continue

        tau_vals = sorted(sub_lm["tau_hours"].unique().tolist())
        kept_taus: list[float] = []
        n_pairs_list: list[int] = []
        focal_gem_mean: list[float] = []
        ctrl_gem_mean: list[float] = []
        focal_area_mean: list[float] = []
        ctrl_area_mean: list[float] = []
        focal_count_mean: list[float] = []
        ctrl_count_mean: list[float] = []

        focal_raw_list: list[np.ndarray] = []
        ctrl_raw_list: list[np.ndarray] = []
        ctrl_adj_list: list[np.ndarray] = []
        beta_sync_list: list[np.ndarray] = []
        se_spatial_list: list[np.ndarray] = []
        p_spatial_list: list[np.ndarray] = []
        se_lineage_list: list[np.ndarray] = []
        p_lineage_list: list[np.ndarray] = []
        n_spatial_clusters_list: list[int] = []
        n_lineage_clusters_list: list[int] = []

        # Store per-tau paired diffs (focal - ctrl) and cluster ids for omnibus permutation
        perm_pair_diffs: list[np.ndarray] = []
        perm_pair_clusters: list[np.ndarray] = []

        for tau_h in tau_vals:
            sub_t = sub_lm[sub_lm["tau_hours"] == tau_h]
            n_p = len(sub_t)
            if n_p < min_pairs_per_tau:
                continue

            f_pids = sub_t["focal_patch_id"].to_numpy(dtype=np.int64)
            c_pids = sub_t["ctrl_patch_id"].to_numpy(dtype=np.int64)
            y_focal = pred_matrix[f_pids].astype(np.float64)
            y_ctrl = pred_matrix[c_pids].astype(np.float64)
            y_pool = np.vstack([y_focal, y_ctrl])

            treat = np.concatenate([np.ones(n_p), np.zeros(n_p)])
            area_pool = np.concatenate(
                [
                    sub_t["focal_area"].to_numpy(dtype=np.float64),
                    sub_t["ctrl_area"].to_numpy(dtype=np.float64),
                ]
            )
            count_pool = np.concatenate(
                [
                    sub_t["focal_count"].to_numpy(dtype=np.float64),
                    sub_t["ctrl_count"].to_numpy(dtype=np.float64),
                ]
            )
            sp_clust = np.concatenate(
                [sub_t[spatial_col].to_numpy(), sub_t[spatial_col].to_numpy()]
            )
            lin_clust = np.concatenate(
                [sub_t["lineage_id"].to_numpy(), sub_t["lineage_id"].to_numpy()]
            )

            b0_sp, b1_sp, se_sp, _, p_sp, g_sp = _cr1_ols_binary_treatment(
                y_pool, treat, area_pool, count_pool, sp_clust
            )
            _, _, se_lin, _, p_lin, g_lin = _cr1_ols_binary_treatment(
                y_pool, treat, area_pool, count_pool, lin_clust
            )

            kept_taus.append(float(tau_h))
            n_pairs_list.append(int(n_p))
            focal_gem_mean.append(float(sub_t["focal_gem_norm"].mean()))
            ctrl_gem_mean.append(float(sub_t["ctrl_gem_norm"].mean()))
            focal_area_mean.append(float(sub_t["focal_area"].mean()))
            ctrl_area_mean.append(float(sub_t["ctrl_area"].mean()))
            focal_count_mean.append(float(sub_t["focal_count"].mean()))
            ctrl_count_mean.append(float(sub_t["ctrl_count"].mean()))

            focal_raw_list.append(np.mean(y_focal, axis=0))
            ctrl_raw_list.append(np.mean(y_ctrl, axis=0))
            ctrl_adj_list.append(b0_sp)
            beta_sync_list.append(b1_sp)
            se_spatial_list.append(se_sp)
            p_spatial_list.append(p_sp)
            se_lineage_list.append(se_lin)
            p_lineage_list.append(p_lin)
            n_spatial_clusters_list.append(g_sp)
            n_lineage_clusters_list.append(g_lin)

            # Residualized paired difference for omnibus sign-flip test across lineage clusters
            area_diff = (
                sub_t["focal_area"].to_numpy(dtype=np.float64)
                - sub_t["ctrl_area"].to_numpy(dtype=np.float64)
            )
            count_diff = (
                sub_t["focal_count"].to_numpy(dtype=np.float64)
                - sub_t["ctrl_count"].to_numpy(dtype=np.float64)
            )
            xd = np.ascontiguousarray(
                np.column_stack([area_diff - area_diff.mean(), count_diff - count_diff.mean()]),
                dtype=np.float64,
            )
            d_raw = y_focal - y_ctrl
            xd_x = np.einsum("ni,nj->ij", xd, xd, optimize=False)
            if np.linalg.matrix_rank(xd_x) > 0:
                xd_pinv = np.linalg.pinv(xd_x)
                d_centered = d_raw - d_raw.mean(axis=0, keepdims=True)
                xtd = np.einsum("ni,ng->ig", xd, d_centered, optimize=False)
                coef_d = np.einsum("ij,jg->ig", xd_pinv, xtd, optimize=False)
                d_res = d_raw - np.einsum("ni,ig->ng", xd, coef_d, optimize=False)
            else:
                d_res = d_raw
            perm_pair_diffs.append(d_res)
            perm_pair_clusters.append(sub_t["lineage_id"].to_numpy())

        if not kept_taus:
            continue

        tau_arr = np.asarray(kept_taus, dtype=np.float64)
        beta_mat = np.vstack(beta_sync_list)  # (T_tau, N_genes)
        se_sp_mat = np.vstack(se_spatial_list)
        p_sp_mat = np.vstack(p_spatial_list)
        se_lin_mat = np.vstack(se_lineage_list)
        p_lin_mat = np.vstack(p_lineage_list)
        focal_raw_mat = np.vstack(focal_raw_list)
        ctrl_raw_mat = np.vstack(ctrl_raw_list)
        ctrl_adj_mat = np.vstack(ctrl_adj_list)
        focal_gem_arr = np.asarray(focal_gem_mean, dtype=np.float64)
        ctrl_gem_arr = np.asarray(ctrl_gem_mean, dtype=np.float64)

        # Omnibus paired cluster sign-flip permutation test across tau for each gene
        # Map every lineage appearing in this landmark to an integer 0..L-1
        all_lins = sorted({str(x) for arr in perm_pair_clusters for x in arr})
        lin_to_idx = {l: i for i, l in enumerate(all_lins)}
        n_lin_total = len(all_lins)
        lin_idx_per_tau = [
            np.asarray([lin_to_idx[str(x)] for x in arr], dtype=np.int64)
            for arr in perm_pair_clusters
        ]

        # Observed mean squared t-like signal (standardized by mean across tau)
        obs_stat = np.mean(beta_mat ** 2, axis=0)
        exceed_counts = np.zeros(len(gene_names), dtype=np.int64)
        inv_n_pairs = [1.0 / float(len(d)) for d in perm_pair_diffs]

        for _ in range(n_perm_omnibus):
            signs_lin = rng.choice([-1.0, 1.0], size=n_lin_total)
            acc = np.zeros(len(gene_names), dtype=np.float64)
            for t_i, d_res in enumerate(perm_pair_diffs):
                s = signs_lin[lin_idx_per_tau[t_i]][:, None]
                mean_perm = np.sum(s * d_res, axis=0) * inv_n_pairs[t_i]
                acc += mean_perm ** 2
            perm_stat = acc / float(len(perm_pair_diffs))
            exceed_counts += (perm_stat >= obs_stat - 1e-12)

        omnibus_p = (exceed_counts + 1.0) / float(n_perm_omnibus + 1)
        omnibus_q = false_discovery_control(omnibus_p, method="bh")

        # Per-gene phase & correlation metrics
        gem_diff = focal_gem_arr - ctrl_gem_arr
        gene_rows: list[dict[str, Any]] = []
        for g_idx, g_name in enumerate(gene_names):
            b_curve = beta_mat[:, g_idx]
            pk_i = int(np.argmax(b_curve))
            tr_i = int(np.argmin(b_curve))
            amp = float(b_curve[pk_i] - b_curve[tr_i])
            if np.std(b_curve) > 1e-12 and np.std(gem_diff) > 1e-12:
                r_gem = float(pearsonr(b_curve, gem_diff)[0])
                rho_gem = float(spearmanr(b_curve, gem_diff).correlation)
            else:
                r_gem, rho_gem = 0.0, 0.0
            min_p_sp = float(np.min(p_sp_mat[:, g_idx]))
            min_p_lin = float(np.min(p_lin_mat[:, g_idx]))
            gene_rows.append(
                {
                    "Gene": str(g_name),
                    "Landmark": landmark,
                    "Cluster_Type_Primary": spatial_col,
                    "N_Clusters_Primary_Median": float(np.median(n_spatial_clusters_list)),
                    "N_Clusters_Lineage_Median": float(np.median(n_lineage_clusters_list)),
                    "Tau_Peak_Hours": float(tau_arr[pk_i]),
                    "Tau_Trough_Hours": float(tau_arr[tr_i]),
                    "Beta_Peak": float(b_curve[pk_i]),
                    "Beta_Trough": float(b_curve[tr_i]),
                    "Amplitude": amp,
                    "Min_P_Spatial": min_p_sp,
                    "Min_P_Lineage": min_p_lin,
                    "Omnibus_Perm_P": float(omnibus_p[g_idx]),
                    "Omnibus_BH_Q": float(omnibus_q[g_idx]),
                    "Pearson_With_Aligned_Geminin": r_gem,
                    "Spearman_With_Aligned_Geminin": rho_gem,
                }
            )

        metrics_df = pd.DataFrame(gene_rows).sort_values(
            ["Omnibus_BH_Q", "Omnibus_Perm_P", "Amplitude"],
            ascending=[True, True, False],
        )

        results[landmark] = {
            "spatial_cluster_col": spatial_col,
            "tau_hours": tau_arr,
            "n_pairs": np.asarray(n_pairs_list, dtype=np.int32),
            "n_spatial_clusters": np.asarray(n_spatial_clusters_list, dtype=np.int32),
            "n_lineage_clusters": np.asarray(n_lineage_clusters_list, dtype=np.int32),
            "focal_gem_mean": focal_gem_arr,
            "ctrl_gem_mean": ctrl_gem_arr,
            "focal_area_mean": np.asarray(focal_area_mean, dtype=np.float64),
            "ctrl_area_mean": np.asarray(ctrl_area_mean, dtype=np.float64),
            "focal_count_mean": np.asarray(focal_count_mean, dtype=np.float64),
            "ctrl_count_mean": np.asarray(ctrl_count_mean, dtype=np.float64),
            "focal_raw": focal_raw_mat,
            "ctrl_raw": ctrl_raw_mat,
            "ctrl_adj": ctrl_adj_mat,
            "focal_adj": ctrl_adj_mat + beta_mat,
            "beta_sync": beta_mat,
            "se_spatial": se_sp_mat,
            "p_spatial": p_sp_mat,
            "se_lineage": se_lin_mat,
            "p_lineage": p_lin_mat,
            "metrics_df": metrics_df,
        }

    return results


def compute_module_sync_curves(
    pair_df: pd.DataFrame,
    pred_matrix: np.ndarray,
    gene_names: np.ndarray,
    module_defs: dict[str, list[str]],
    min_pairs_per_tau: int = 15,
    n_perm_omnibus: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a priori cell-cycle modules using z-scored per-gene averages and CR1 OLS."""
    # Z-score each gene across all unique patches so modules weight member genes equally
    pred_f64 = pred_matrix.astype(np.float64)
    g_mean = np.mean(pred_f64, axis=0, keepdims=True)
    g_std = np.std(pred_f64, axis=0, keepdims=True)
    g_std = np.where(g_std > 1e-8, g_std, 1.0)
    pred_z = (pred_f64 - g_mean) / g_std

    gene_to_idx = {str(g): i for i, g in enumerate(gene_names)}
    mod_names: list[str] = []
    mod_cols: list[np.ndarray] = []
    mod_sizes: dict[str, int] = {}

    for m_name, m_genes in module_defs.items():
        idxs = [gene_to_idx[g] for g in m_genes if g in gene_to_idx]
        if not idxs:
            continue
        mod_names.append(m_name)
        mod_sizes[m_name] = len(idxs)
        mod_cols.append(np.mean(pred_z[:, idxs], axis=1))

    if not mod_cols:
        return pd.DataFrame(), pd.DataFrame()

    mod_mat = np.column_stack(mod_cols)
    res = compute_aligned_sync_statistics(
        pair_df,
        mod_mat,
        np.asarray(mod_names),
        min_pairs_per_tau=min_pairs_per_tau,
        n_perm_omnibus=n_perm_omnibus,
        seed=seed,
    )

    curve_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for lm, lm_dict in res.items():
        tau_arr = lm_dict["tau_hours"]
        for m_i, m_name in enumerate(mod_names):
            for t_i, tau_h in enumerate(tau_arr):
                curve_rows.append(
                    {
                        "Landmark": lm,
                        "Module": m_name,
                        "N_Module_Genes": mod_sizes[m_name],
                        "Tau_Hours": float(tau_h),
                        "N_Pairs": int(lm_dict["n_pairs"][t_i]),
                        "Spatial_Cluster_Type": lm_dict["spatial_cluster_col"],
                        "N_Spatial_Clusters": int(lm_dict["n_spatial_clusters"][t_i]),
                        "N_Lineage_Clusters": int(lm_dict["n_lineage_clusters"][t_i]),
                        "Focal_Raw": float(lm_dict["focal_raw"][t_i, m_i]),
                        "Ctrl_Raw": float(lm_dict["ctrl_raw"][t_i, m_i]),
                        "Focal_Adj": float(lm_dict["focal_adj"][t_i, m_i]),
                        "Ctrl_Adj": float(lm_dict["ctrl_adj"][t_i, m_i]),
                        "Beta_Sync": float(lm_dict["beta_sync"][t_i, m_i]),
                        "SE_Spatial": float(lm_dict["se_spatial"][t_i, m_i]),
                        "P_Spatial": float(lm_dict["p_spatial"][t_i, m_i]),
                        "SE_Lineage": float(lm_dict["se_lineage"][t_i, m_i]),
                        "P_Lineage": float(lm_dict["p_lineage"][t_i, m_i]),
                        "Focal_Geminin_Norm": float(lm_dict["focal_gem_mean"][t_i]),
                        "Ctrl_Geminin_Norm": float(lm_dict["ctrl_gem_mean"][t_i]),
                    }
                )
        mdf = lm_dict["metrics_df"].copy()
        mdf["N_Module_Genes"] = [mod_sizes[g] for g in mdf["Gene"]]
        summary_rows.append(mdf)

    summary_df = pd.concat(summary_rows, ignore_index=True) if summary_rows else pd.DataFrame()
    return pd.DataFrame(curve_rows), summary_df


def compute_within_track_xcorr_vs_patch_swap(
    tracks_df: pd.DataFrame,
    unique_patches_df: pd.DataFrame,
    pred_matrix: np.ndarray,
    module_defs: dict[str, list[str]],
    gene_names: np.ndarray,
    min_seg_frames: int = 72,
    max_lag_frames: int = 48,
    seed: int = 42,
) -> pd.DataFrame:
    """Companion Approach 2 check: within-track normalized Geminin cross-correlation vs patch-swap null."""
    patch_lookup = {
        (str(r.fov_id), int(r.frame_idx), int(r.cy), int(r.cx)): int(r.patch_id)
        for r in unique_patches_df.itertuples(index=False)
    }
    segs = [
        (sid, grp.sort_values("frame_idx"))
        for sid, grp in tracks_df[tracks_df["segment_id"] != ""].groupby("segment_id")
        if len(grp) >= min_seg_frames
    ]
    if len(segs) < 4:
        return pd.DataFrame()

    pred_f64 = pred_matrix.astype(np.float64)
    g_mean = np.mean(pred_f64, axis=0, keepdims=True)
    g_std = np.where(np.std(pred_f64, axis=0, keepdims=True) > 1e-8, np.std(pred_f64, axis=0, keepdims=True), 1.0)
    pred_z = (pred_f64 - g_mean) / g_std
    gene_to_idx = {str(g): i for i, g in enumerate(gene_names)}

    mod_indices: dict[str, list[int]] = {
        m: [gene_to_idx[g] for g in gs if g in gene_to_idx]
        for m, gs in module_defs.items()
    }
    mod_indices = {m: idxs for m, idxs in mod_indices.items() if idxs}
    if not mod_indices:
        return pd.DataFrame()

    # Build per-segment aligned traces indexed by frame_idx
    seg_traces: list[dict[str, Any]] = []
    for sid, grp in segs:
        pids = [
            patch_lookup.get((str(r.fov_id), int(r.frame_idx), int(r.cy_int), int(r.cx_int)))
            for r in grp.itertuples(index=False)
        ]
        if any(p is None for p in pids):
            continue
        pid_arr = np.asarray(pids, dtype=np.int64)
        f_arr = grp["frame_idx"].to_numpy(dtype=np.int32)
        gem = detrend(grp["gem_norm"].to_numpy(dtype=np.float64))
        gem_s = gem / max(float(np.std(gem)), 1e-8)

        area = grp["patch_cell_area"].to_numpy(dtype=np.float64)
        cnt = grp["patch_cell_count"].to_numpy(dtype=np.float64)
        x_cov = np.ascontiguousarray(
            np.column_stack([np.ones(len(area)), np.arange(len(area), dtype=np.float64), area, cnt]),
            dtype=np.float64,
        )
        xc_pinv = np.linalg.pinv(np.einsum("ni,nj->ij", x_cov, x_cov, optimize=False))

        mod_sig: dict[str, np.ndarray] = {}
        for m, idxs in mod_indices.items():
            raw_m = np.mean(pred_z[pid_arr][:, idxs], axis=1)
            coef = np.einsum("ij,j->i", xc_pinv, np.einsum("ni,n->i", x_cov, raw_m, optimize=False), optimize=False)
            res_m = raw_m - np.einsum("ni,i->n", x_cov, coef, optimize=False)
            mod_sig[m] = res_m / max(float(np.std(res_m)), 1e-8)

        seg_traces.append(
            {
                "segment_id": sid,
                "f_arr": f_arr,
                "frame_to_pos": {int(f): idx for idx, f in enumerate(f_arr)},
                "gem": gem_s,
                "mod_sig": mod_sig,
            }
        )

    if len(seg_traces) < 4:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    lags = np.arange(-max_lag_frames, max_lag_frames + 1, dtype=np.int32)
    rows: list[dict[str, Any]] = []

    for m_name in mod_indices:
        real_curves = []
        swap_curves = []
        for idx_a, tr_a in enumerate(seg_traces):
            # Pair with a different segment maximizing clock-frame overlap
            cands = [
                (idx_b, len(set(tr_a["f_arr"]) & set(tr_b["f_arr"])))
                for idx_b, tr_b in enumerate(seg_traces)
                if idx_b != idx_a
            ]
            cands.sort(key=lambda x: -x[1])
            top_cands = [c[0] for c in cands[: min(5, len(cands))] if c[1] >= 36]
            if not top_cands:
                continue
            tr_b = seg_traces[int(rng.choice(top_cands))]

            sig_a = tr_a["mod_sig"][m_name]
            gem_a = tr_a["gem"]
            r_curve = np.full(len(lags), np.nan, dtype=np.float64)
            s_curve = np.full(len(lags), np.nan, dtype=np.float64)

            # Shared clock frames for patch-swap surrogate
            shared_f = sorted(set(tr_a["f_arr"]) & set(tr_b["f_arr"]))
            pos_a_sh = [tr_a["frame_to_pos"][f] for f in shared_f]
            pos_b_sh = [tr_b["frame_to_pos"][f] for f in shared_f]
            sig_a_sh = sig_a[pos_a_sh]
            gem_b_sh = tr_b["gem"][pos_b_sh]

            for l_i, lag in enumerate(lags):
                if lag >= 0:
                    x1 = sig_a[lag:]
                    g1 = gem_a[: len(gem_a) - lag]
                    xs = sig_a_sh[lag:]
                    gs = gem_b_sh[: len(gem_b_sh) - lag]
                else:
                    k = -lag
                    x1 = sig_a[: len(sig_a) - k]
                    g1 = gem_a[k:]
                    xs = sig_a_sh[: len(sig_a_sh) - k]
                    gs = gem_b_sh[k:]
                if len(x1) >= 24:
                    r_curve[l_i] = float(np.mean(x1 * g1))
                if len(xs) >= 24:
                    s_curve[l_i] = float(np.mean(xs * gs))
            real_curves.append(r_curve)
            swap_curves.append(s_curve)

        if not real_curves:
            continue
        r_mat = np.vstack(real_curves)
        s_mat = np.vstack(swap_curves)
        for l_i, lag in enumerate(lags):
            r_vals = r_mat[:, l_i]
            s_vals = s_mat[:, l_i]
            r_vals = r_vals[np.isfinite(r_vals)]
            s_vals = s_vals[np.isfinite(s_vals)]
            if len(r_vals) == 0 or len(s_vals) == 0:
                continue
            rows.append(
                {
                    "Module": m_name,
                    "Lag_Hours": float(lag * 0.5),
                    "N_Tracks": int(len(r_vals)),
                    "Real_XCorr_Mean": float(np.mean(r_vals)),
                    "Real_XCorr_SEM": float(np.std(r_vals, ddof=1) / np.sqrt(len(r_vals)))
                    if len(r_vals) > 1
                    else 0.0,
                    "PatchSwap_XCorr_Mean": float(np.mean(s_vals)),
                    "PatchSwap_XCorr_SEM": float(np.std(s_vals, ddof=1) / np.sqrt(len(s_vals)))
                    if len(s_vals) > 1
                    else 0.0,
                }
            )

    return pd.DataFrame(rows)
