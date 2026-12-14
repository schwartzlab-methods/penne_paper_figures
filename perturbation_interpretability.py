"""Post-hoc interpretability and EnrichR pathway analysis across image perturbations.

Decomposes high-confidence varying genes identified on unperturbed (real) images
into:
1. morphology_only: retained when global intensity is removed (hist_match),
   lost when spatial structure is destroyed (within_pixel / phase_random).
2. intensity_only: retained under spatial scrambling while preserving intensity,
   lost when global intensity is removed (hist_match).
3. both: splits into `both_redundant` (retained under both probes) and
   `both_synergistic` (requires intact morphology and intensity jointly).
"""

from __future__ import annotations

import argparse
import os

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

if True:  # Bypass isort when saving
    from altairThemes import altairThemes
from correlation_validation import parse_gt_files

alt.themes.register("publishTheme", altairThemes.publishTheme)

PERTURBATION_ORDER: list[tuple[str, str]] = [
    ("real", "Real (Unperturbed)"),
    ("hist_match", "Hist-Matched (Morphology Only)"),
    ("phase_random", "Phase-Randomized (Intensity+Power)"),
    ("within_pixel", "Within-Image Pixel Perm (Intensity)"),
    ("row_col", "Row/Col Scramble (Legacy)"),
    ("global_pixel", "Global Pixel Perm (Null)"),
    ("permute_image", "Image-to-Sample Perm (Null)"),
]

SUBCAT_ORDER: list[str] = [
    "morphology_only",
    "intensity_only",
    "both_redundant",
    "both_synergistic",
]

SUBCAT_COLORS: dict[str, str] = {
    "morphology_only": "#1f77b4",
    "intensity_only": "#d62728",
    "both_redundant": "#2ca02c",
    "both_synergistic": "#9467bd",
}

CAT_ORDER: list[str] = ["morphology_only", "intensity_only", "both"]


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation, returning 0.0 for constant vectors."""
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    val = float(pearsonr(x, y)[0])
    return val if np.isfinite(val) else 0.0


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman correlation, returning 0.0 for constant vectors."""
    if len(x) < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    val = float(spearmanr(x, y)[0])
    return val if np.isfinite(val) else 0.0


def _signed_r2(r: float) -> float:
    """Return R^2 for positive Pearson correlations, 0.0 otherwise."""
    return float(r * r) if (np.isfinite(r) and r > 0.0) else 0.0


def _residualize_against(target: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Return OLS residuals of `target` regressed on `[1, ctrl]`."""
    design = np.column_stack([np.ones(len(ctrl), dtype=np.float64), ctrl])
    beta, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return target - design @ beta


def _partial_pearson(y: np.ndarray, x_target: np.ndarray, x_ctrl: np.ndarray) -> float:
    """Compute partial Pearson r(y, x_target | x_ctrl)."""
    if np.std(x_ctrl) <= 1e-12:
        return _safe_pearson(y, x_target)
    res_y = _residualize_against(y, x_ctrl)
    res_x = _residualize_against(x_target, x_ctrl)
    return _safe_pearson(res_y, res_x)


def _load_and_group_pred(
    pred_path: str,
    exp_label: np.ndarray,
    gene_symbols: np.ndarray,
    sample_labels: np.ndarray,
    common_genes: list[str],
) -> np.ndarray:
    """Load an image-level `.npy` prediction matrix and align to `(N_samples, N_common_genes)`."""
    pred_raw = np.load(pred_path)
    if pred_raw.shape[0] != len(exp_label):
        raise ValueError(
            f"Prediction rows ({pred_raw.shape[0]}) in {pred_path} do not match "
            f"exp_label length ({len(exp_label)})."
        )
    if pred_raw.shape[1] != len(gene_symbols):
        raise ValueError(
            f"Prediction columns ({pred_raw.shape[1]}) in {pred_path} do not match "
            f"gene_list length ({len(gene_symbols)})."
        )
    pred_df = pd.DataFrame(pred_raw, columns=gene_symbols, index=exp_label).groupby(exp_label).mean()
    aligned = pred_df.reindex(index=sample_labels, columns=common_genes)
    if aligned.isna().any().any():
        raise ValueError(f"NaNs encountered after aligning {pred_path} to samples/common_genes.")
    return np.ascontiguousarray(aligned.to_numpy(dtype=np.float64))


def _load_hc_csv(csv_path: str) -> pd.DataFrame:
    """Load `high_confidence_gene_evaluation.csv` indexed by `Gene`."""
    df = pd.read_csv(csv_path)
    required = {"Gene", "Is_Varying", "Is_High_Confidence", "BH_Q_Value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns {sorted(missing)} in {csv_path}.")
    return df.drop_duplicates(subset=["Gene"]).set_index("Gene")


def _select_intensity_probes(args: argparse.Namespace, available_modes: set[str]) -> tuple[list[str], str]:
    """Resolve which perturbation(s) serve as the intensity-preserving spatial control."""
    probe = args.intensity_probe
    if probe == "auto":
        for cand in ("within_pixel", "phase_random", "row_col"):
            if cand in available_modes:
                return [cand], cand
        raise ValueError(
            "Need at least one spatial scrambling baseline (`--within_pixel_*`, `--phase_random_*`, "
            "or `--row_col_*`) to separate intensity-driven from morphology-driven genes."
        )
    if probe == "within_or_phase":
        probes = [cand for cand in ("within_pixel", "phase_random") if cand in available_modes]
        if not probes:
            raise ValueError("--intensity_probe within_or_phase requires within_pixel and/or phase_random.")
        primary = "within_pixel" if "within_pixel" in probes else "phase_random"
        return probes, primary
    if probe not in available_modes:
        raise ValueError(f"Requested --intensity_probe {probe!r} was not provided in inputs.")
    return [probe], probe


def _cue_survives(
    gene: str,
    r_gt: float,
    r_real: float,
    hc_df: pd.DataFrame | None,
    has_pred: bool,
    classification_mode: str,
    min_corr_retain: float,
) -> bool:
    """Determine whether a gene retains predictive signal under a perturbation probe."""
    is_hc_var = False
    err_imp = 0.0
    if hc_df is not None and gene in hc_df.index:
        row = hc_df.loc[gene]
        is_hc_var = bool(row["Is_High_Confidence"]) and bool(row["Is_Varying"])
        err_imp = float(row.get("Error_Improvement", 0.0))

    if not has_pred:
        # CSV-only fallback when prediction array was not passed for that mode.
        return is_hc_var and (err_imp > 0.0)

    hc_pass = is_hc_var and (r_gt > 0.0)
    corr_pass = (r_gt >= min_corr_retain) and (r_real >= min_corr_retain)

    if classification_mode == "hc_only":
        return hc_pass
    if classification_mode == "corr_only":
        return corr_pass
    return hc_pass or corr_pass


def _compute_overview_row(
    mode: str,
    label: str,
    pred_mat: np.ndarray | None,
    hc_df: pd.DataFrame | None,
    gt_mat: np.ndarray,
    real_pred_mat: np.ndarray,
    real_hc_var_indices: np.ndarray,
    real_hc_var_genes: set[str],
    common_genes: list[str],
) -> dict:
    """Compute summary metrics across all genes and Real varying HC genes for one mode."""
    n_hc_var = np.nan
    n_hc_nonvar = np.nan
    n_hc_total = np.nan
    overlap_cnt = np.nan
    overlap_pct = np.nan
    if hc_df is not None:
        sub = hc_df.reindex(common_genes).dropna(subset=["Is_High_Confidence", "Is_Varying"])
        hc_var_mask = sub["Is_High_Confidence"].astype(bool) & sub["Is_Varying"].astype(bool)
        hc_nonvar_mask = sub["Is_High_Confidence"].astype(bool) & (~sub["Is_Varying"].astype(bool))
        n_hc_var = int(hc_var_mask.sum())
        n_hc_nonvar = int(hc_nonvar_mask.sum())
        n_hc_total = n_hc_var + n_hc_nonvar
        mode_var_genes = set(sub.index[hc_var_mask])
        overlap_cnt = len(mode_var_genes & real_hc_var_genes)
        overlap_pct = 100.0 * overlap_cnt / max(len(real_hc_var_genes), 1)

    metrics = {
        "Mode": mode,
        "Label": label,
        "N_HC_Varying": n_hc_var,
        "N_HC_NonVarying": n_hc_nonvar,
        "N_HC_Total": n_hc_total,
        "Overlap_With_Real_Varying_HC": overlap_cnt,
        "Overlap_With_Real_Varying_HC_Pct": overlap_pct,
        "RealHC_Median_Pearson_r": np.nan,
        "RealHC_Mean_Pearson_r": np.nan,
        "RealHC_Median_Spearman_rho": np.nan,
        "RealHC_Mean_Spearman_rho": np.nan,
        "RealHC_Median_Signed_R2": np.nan,
        "RealHC_Median_Pearson_With_Real": np.nan,
        "RealHC_AUROC_GT_gt_1": np.nan,
        "RealHC_PerSample_Spearman_Median": np.nan,
    }
    if pred_mat is None or len(real_hc_var_indices) == 0:
        return metrics

    gt_sub = gt_mat[:, real_hc_var_indices]
    pred_sub = pred_mat[:, real_hc_var_indices]
    real_sub = real_pred_mat[:, real_hc_var_indices]

    r_gt_list = [_safe_pearson(pred_sub[:, k], gt_sub[:, k]) for k in range(pred_sub.shape[1])]
    sp_gt_list = [_safe_spearman(pred_sub[:, k], gt_sub[:, k]) for k in range(pred_sub.shape[1])]
    r2_list = [_signed_r2(r) for r in r_gt_list]
    r_real_list = [_safe_pearson(pred_sub[:, k], real_sub[:, k]) for k in range(pred_sub.shape[1])]

    gt_mean = np.mean(gt_sub, axis=0)
    pred_mean = np.mean(pred_sub, axis=0)
    y_bin = (gt_mean > 1.0).astype(int)
    auroc_1 = float(roc_auc_score(y_bin, pred_mean)) if (0 < y_bin.sum() < len(y_bin)) else np.nan
    ps_sp = [
        _safe_spearman(gt_sub[i], pred_sub[i])
        for i in range(gt_sub.shape[0])
        if np.std(gt_sub[i]) > 1e-12 and np.std(pred_sub[i]) > 1e-12
    ]

    metrics.update({
        "RealHC_Median_Pearson_r": float(np.median(r_gt_list)),
        "RealHC_Mean_Pearson_r": float(np.mean(r_gt_list)),
        "RealHC_Median_Spearman_rho": float(np.median(sp_gt_list)),
        "RealHC_Mean_Spearman_rho": float(np.mean(sp_gt_list)),
        "RealHC_Median_Signed_R2": float(np.median(r2_list)),
        "RealHC_Median_Pearson_With_Real": float(np.median(r_real_list)),
        "RealHC_AUROC_GT_gt_1": auroc_1,
        "RealHC_PerSample_Spearman_Median": float(np.median(ps_sp)) if ps_sp else np.nan,
    })
    return metrics


def _save_overview_plots(overview_df: pd.DataFrame, out_dir: str) -> None:
    """Save 2x2 PNG and interactive Altair HTML comparing Real and perturbation baselines."""
    panels = [
        ("N_HC_Varying", "# Varying HC Genes"),
        ("RealHC_Median_Pearson_r", "Median Pearson r (Real Varying HC)"),
        ("RealHC_PerSample_Spearman_Median", "Per-Sample Spearman Median (Real HC)"),
        ("RealHC_AUROC_GT_gt_1", "AUROC GT > 1.0 (Real Varying HC)"),
    ]
    labels_order = overview_df["Label"].tolist()
    colors = ["#222222" if m == "real" else "#4c78a8" for m in overview_df["Mode"]]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, (col, title) in zip(axes.flat, panels):
        sub = overview_df[overview_df[col].notna()]
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue
        sub_colors = ["#222222" if m == "real" else "#4c78a8" for m in sub["Mode"]]
        ax.barh(sub["Label"], sub[col], color=sub_colors, edgecolor="black", linewidth=0.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Perturbation Baseline Overview vs. Unperturbed Real Predictions", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(out_dir, "perturbation_overview.png"), dpi=150)
    plt.close(fig)

    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        charts = []
        for col, title in panels:
            sub = overview_df[overview_df[col].notna()].copy()
            if sub.empty:
                continue
            sub["MetricVal"] = np.round(sub[col].to_numpy(dtype=np.float64), 4)
            c = (
                alt.Chart(sub)
                .mark_bar()
                .encode(
                    y=alt.Y("Label:N", sort=labels_order, title=None),
                    x=alt.X("MetricVal:Q", title=title),
                    color=alt.condition(
                        alt.datum.Mode == "real", alt.value("#222222"), alt.value("#4c78a8")
                    ),
                    tooltip=["Label:N", alt.Tooltip("MetricVal:Q", format=".4f")],
                )
                .properties(width=300, height=max(140, 28 * len(sub)), title=title)
            )
            charts.append(c)
        if charts:
            rows_alt = [
                alt.hconcat(*charts[i : i + 2]).resolve_scale(x="independent", y="independent")
                for i in range(0, len(charts), 2)
            ]
            alt.vconcat(*rows_alt).properties(
                title="Perturbation Baseline Overview vs. Unperturbed Real Predictions"
            ).save(os.path.join(out_dir, "perturbation_overview.html"))


def _save_scatter_plots(
    gene_df: pd.DataFrame,
    primary_int_probe: str,
    has_hist_match: bool,
    min_corr_retain: float,
    out_dir: str,
) -> None:
    """Save 2D Intensity vs Morphology retention scatter plot (PNG + Altair HTML)."""
    x_col = f"{primary_int_probe}_Pearson_r_GT"
    y_col = "hist_match_Pearson_r_GT" if has_hist_match else "real_Pearson_r_GT"
    y_title = "Morphology Retained: Hist-Match Pearson r(Pred, GT)" if has_hist_match else "Real Pearson r(Pred, GT)"
    x_title = f"Intensity Retained: {primary_int_probe} Pearson r(Pred, GT)"

    if x_col not in gene_df.columns or y_col not in gene_df.columns or gene_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    for subcat in SUBCAT_ORDER:
        sub = gene_df[gene_df["Cue_Subcategory"] == subcat]
        if sub.empty:
            continue
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=20,
            alpha=0.72,
            color=SUBCAT_COLORS[subcat],
            label=f"{subcat} (n={len(sub)})",
        )
    ax.axvline(min_corr_retain, color="gray", linestyle="--", linewidth=1.0, label=f"r = {min_corr_retain:.2f}")
    if has_hist_match:
        ax.axhline(min_corr_retain, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.set_title("High-Confidence Varying Genes: Intensity vs. Morphology Retention")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cue_decomposition_scatter.png"), dpi=150)
    plt.close(fig)

    plot_df = pd.DataFrame({
        "Gene": gene_df["Gene"].astype(str),
        "Cue_Category": gene_df["Cue_Category"].astype(str),
        "Cue_Subcategory": gene_df["Cue_Subcategory"].astype(str),
        "X_Intensity": np.round(gene_df[x_col].to_numpy(dtype=np.float64), 4),
        "Y_Morphology": np.round(gene_df[y_col].to_numpy(dtype=np.float64), 4),
        "Real_Pearson_r": np.round(gene_df["real_Pearson_r_GT"].to_numpy(dtype=np.float64), 4),
        "Partial_r_Real_Given_Intensity": np.round(
            gene_df["Partial_r_Real_Given_Intensity"].to_numpy(dtype=np.float64), 4
        ),
    })
    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        pts = (
            alt.Chart(plot_df)
            .mark_circle(size=34, opacity=0.75)
            .encode(
                x=alt.X("X_Intensity:Q", title=x_title),
                y=alt.Y("Y_Morphology:Q", title=y_title),
                color=alt.Color(
                    "Cue_Subcategory:N",
                    scale=alt.Scale(
                        domain=SUBCAT_ORDER,
                        range=[SUBCAT_COLORS[s] for s in SUBCAT_ORDER],
                    ),
                ),
                tooltip=[
                    "Gene:N",
                    "Cue_Subcategory:N",
                    alt.Tooltip("Real_Pearson_r:Q", format=".3f"),
                    alt.Tooltip("X_Intensity:Q", title=x_col, format=".3f"),
                    alt.Tooltip("Y_Morphology:Q", title=y_col, format=".3f"),
                    alt.Tooltip("Partial_r_Real_Given_Intensity:Q", format=".3f"),
                ],
            )
            .interactive()
        )
        rules = [
            alt.Chart(pd.DataFrame({"x": [min_corr_retain]}))
            .mark_rule(color="gray", strokeDash=[5, 5])
            .encode(x="x:Q")
        ]
        if has_hist_match:
            rules.append(
                alt.Chart(pd.DataFrame({"y": [min_corr_retain]}))
                .mark_rule(color="gray", strokeDash=[5, 5])
                .encode(y="y:Q")
            )
        alt.layer(pts, *rules).properties(
            width=480,
            height=400,
            title="High-Confidence Varying Genes: Intensity vs. Morphology Retention",
        ).save(os.path.join(out_dir, "cue_decomposition_scatter.html"))


def _save_category_summary_and_heatmap(
    gene_df: pd.DataFrame,
    pred_modes: list[tuple[str, str]],
    out_dir: str,
) -> None:
    """Save category counts + perturbation boxplots (PNG + HTML) and gene-by-perturbation heatmap."""
    counts = gene_df["Cue_Subcategory"].value_counts().reindex(SUBCAT_ORDER, fill_value=0)
    total_genes = max(len(gene_df), 1)
    count_df = pd.DataFrame({
        "Cue_Subcategory": counts.index.tolist(),
        "Count": counts.values.astype(int),
        "Pct": np.round(100.0 * counts.values / total_genes, 2),
    })

    # Melt per-gene Pearson r across perturbations for boxplot
    long_rows = []
    mode_labels = [lbl for _, lbl in pred_modes]
    for mode, lbl in pred_modes:
        col = f"{mode}_Pearson_r_GT"
        if col not in gene_df.columns:
            continue
        for cat, val in zip(gene_df["Cue_Category"], gene_df[col]):
            long_rows.append({"Cue_Category": cat, "Perturbation": lbl, "Pearson_r_GT": float(val)})
    long_df = pd.DataFrame(long_rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.0, 1.8]})
    bar_colors = [SUBCAT_COLORS[s] for s in count_df["Cue_Subcategory"]]
    axes[0].barh(count_df["Cue_Subcategory"], count_df["Count"], color=bar_colors, edgecolor="black", linewidth=0.5)
    axes[0].invert_yaxis()
    axes[0].set_title(f"Real Varying HC Gene Breakdown (n={len(gene_df)})")
    axes[0].set_xlabel("Number of Genes")
    for idx, row in count_df.iterrows():
        axes[0].text(row["Count"] + max(1, 0.015 * total_genes), idx, f"{row['Count']} ({row['Pct']:.1f}%)", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(count_df["Count"].max() * 1.25, 5))

    if not long_df.empty:
        sns.boxplot(
            data=long_df,
            x="Perturbation",
            y="Pearson_r_GT",
            hue="Cue_Category",
            order=mode_labels,
            hue_order=[c for c in CAT_ORDER if c in long_df["Cue_Category"].values],
            ax=axes[1],
            showfliers=False,
        )
        axes[1].set_title("Per-Gene Pearson r(Pred, GT) Across Perturbations by Category")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Pearson r(Pred, GT)")
        axes[1].tick_params(axis="x", rotation=25)
        axes[1].axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        axes[1].legend(title="Cue_Category", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cue_category_summary.png"), dpi=150)
    plt.close(fig)

    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        c_bar = (
            alt.Chart(count_df)
            .mark_bar()
            .encode(
                y=alt.Y("Cue_Subcategory:N", sort=SUBCAT_ORDER, title=None),
                x=alt.X("Count:Q", title="Number of Genes"),
                color=alt.Color(
                    "Cue_Subcategory:N",
                    scale=alt.Scale(domain=SUBCAT_ORDER, range=[SUBCAT_COLORS[s] for s in SUBCAT_ORDER]),
                    legend=None,
                ),
                tooltip=["Cue_Subcategory:N", "Count:Q", alt.Tooltip("Pct:Q", format=".1f")],
            )
            .properties(width=240, height=220, title=f"Gene Counts (n={len(gene_df)})")
        )
        if not long_df.empty:
            c_box = (
                alt.Chart(long_df)
                .mark_boxplot(outliers=False)
                .encode(
                    x=alt.X("Perturbation:N", sort=mode_labels, title=None),
                    xOffset="Cue_Category:N",
                    y=alt.Y("Pearson_r_GT:Q", title="Pearson r(Pred, GT)"),
                    color=alt.Color("Cue_Category:N", sort=CAT_ORDER),
                )
                .properties(width=440, height=240, title="Per-Gene Pearson r Across Perturbations")
            )
            alt.hconcat(c_bar, c_box).resolve_scale(color="independent", x="independent", y="independent").save(
                os.path.join(out_dir, "cue_category_summary.html")
            )
        else:
            c_bar.save(os.path.join(out_dir, "cue_category_summary.html"))

    # Heatmap of gene x perturbation Pearson r sorted by subcategory and Real Pearson r
    r_cols = [(f"{m}_Pearson_r_GT", lbl) for m, lbl in pred_modes if f"{m}_Pearson_r_GT" in gene_df.columns]
    if r_cols and not gene_df.empty:
        heat_df = gene_df.copy()
        heat_df["_sub_rank"] = heat_df["Cue_Subcategory"].map({s: i for i, s in enumerate(SUBCAT_ORDER)})
        heat_df = heat_df.sort_values(["_sub_rank", "real_Pearson_r_GT"], ascending=[True, False])
        mat = heat_df[[c for c, _ in r_cols]].to_numpy(dtype=np.float64)

        fig, ax = plt.subplots(figsize=(max(6.5, 1.5 * len(r_cols) + 2.0), 8.5))
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_xticks(range(len(r_cols)))
        ax.set_xticklabels([lbl for _, lbl in r_cols], rotation=25, ha="right", fontsize=9)
        ax.set_yticks([])
        ax.set_ylabel(f"Real Varying High-Confidence Genes (n={len(heat_df)})")
        ax.set_title("Per-Gene Pearson r(Pred, GT) Retention Across Perturbations")

        # Mark category boundaries on y-axis
        cum = 0
        for subcat in SUBCAT_ORDER:
            n_sub = int((heat_df["Cue_Subcategory"] == subcat).sum())
            if n_sub == 0:
                continue
            mid = cum + n_sub / 2.0
            ax.text(-0.55, mid, f"{subcat}\n(n={n_sub})", ha="right", va="center", fontsize=8.5, color=SUBCAT_COLORS[subcat])
            if cum > 0:
                ax.axhline(cum - 0.5, color="black", linewidth=1.2)
            cum += n_sub

        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cbar.set_label("Pearson r(Pred, GT)")
        fig.subplots_adjust(left=0.25, bottom=0.22, right=0.92, top=0.93)
        fig.savefig(os.path.join(out_dir, "perturbation_retention_heatmap.png"), dpi=150)
        plt.close(fig)


def _run_enrichr_group(
    group_name: str,
    gene_list: list[str],
    out_dir: str,
    gene_sets: str | list[str],
    cutoff: float,
    top_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Run EnrichR for a single cue category and save tables + bar plots."""
    grp_dir = os.path.join(out_dir, group_name)
    os.makedirs(grp_dir, exist_ok=True)
    if len(gene_list) < 3:
        msg = f"Skipped EnrichR for {group_name}: only {len(gene_list)} genes (minimum 3)."
        with open(os.path.join(grp_dir, "enrichr_status.txt"), "w") as f:
            f.write(msg + "\n")
        return pd.DataFrame(), pd.DataFrame(), msg

    try:
        from gseapy import enrichr

        enr_res = enrichr(
            gene_list=gene_list,
            gene_sets=gene_sets,
            outdir=grp_dir,
            cutoff=cutoff,
            verbose=False,
        )
        results_df = enr_res.results
    except Exception as exc:
        msg = f"EnrichR failed for {group_name} ({len(gene_list)} genes): {exc}"
        with open(os.path.join(grp_dir, "enrichr_status.txt"), "w") as f:
            f.write(msg + "\n")
        return pd.DataFrame(), pd.DataFrame(), msg

    results_df.to_csv(os.path.join(grp_dir, "enrichr_results.csv"), index=False)
    sig_df = results_df[(results_df["Adjusted P-value"] < cutoff) & (results_df["Combined Score"] > 0)].sort_values(
        "Combined Score", ascending=False
    )
    sig_df.to_csv(os.path.join(grp_dir, "enrichr_significant.csv"), index=False)

    msg = (
        f"{group_name}: input={len(gene_list)} genes, total_terms={len(results_df)}, "
        f"significant_positive_terms={len(sig_df)} (adj p < {cutoff})"
    )
    with open(os.path.join(grp_dir, "enrichr_status.txt"), "w") as f:
        f.write(msg + "\n")

    if not sig_df.empty:
        plot_df = sig_df.head(top_n).copy()
        fig, ax = plt.subplots(figsize=(10, max(4.0, 0.35 * len(plot_df) + 1.5)))
        sns.barplot(x="Combined Score", y="Term", data=plot_df, orient="h", color="indianred", ax=ax)
        ax.set_title(f"EnrichR ({group_name}, n={len(gene_list)} genes, adj p < {cutoff})")
        ax.set_xlabel("Combined Score")
        ax.set_ylabel("Term")
        fig.tight_layout()
        fig.savefig(os.path.join(grp_dir, "enrichr_top_pathways.png"), dpi=150)
        plt.close(fig)

        with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
            adf = pd.DataFrame({
                "Term": plot_df["Term"].astype(str),
                "Combined Score": np.round(plot_df["Combined Score"].to_numpy(dtype=np.float64), 4),
                "Adjusted P-value": plot_df["Adjusted P-value"].to_numpy(dtype=np.float64),
                "Overlap": plot_df["Overlap"].astype(str),
                "Genes": plot_df["Genes"].astype(str),
            })
            alt.Chart(adf).mark_bar().encode(
                x=alt.X("Combined Score:Q", title="Combined Score"),
                y=alt.Y("Term:N", sort="-x", title="Term"),
                color=alt.value("indianred"),
                tooltip=[
                    "Term:N",
                    alt.Tooltip("Combined Score:Q", format=".2f"),
                    alt.Tooltip("Adjusted P-value:Q", format=".4g"),
                    "Overlap:N",
                    "Genes:N",
                ],
            ).properties(
                title=f"EnrichR ({group_name}, n={len(gene_list)} genes, adj p < {cutoff})"
            ).interactive().save(os.path.join(grp_dir, "enrichr_top_pathways.html"))

    return results_df, sig_df, msg


def _save_cross_category_pathway_dotplot(
    all_results: dict[str, pd.DataFrame],
    sig_results: dict[str, pd.DataFrame],
    enrichr_dir: str,
    cutoff: float,
) -> None:
    """Compare union of top 10 significant terms across morphology_only, intensity_only, and both."""
    top_terms: list[str] = []
    seen: set[str] = set()
    for cat in CAT_ORDER:
        sig_df = sig_results.get(cat, pd.DataFrame())
        if sig_df.empty:
            continue
        for term in sig_df["Term"].head(10).astype(str):
            if term not in seen:
                seen.add(term)
                top_terms.append(term)

    if not top_terms:
        return

    rows = []
    for term in top_terms:
        for cat in CAT_ORDER:
            res_df = all_results.get(cat, pd.DataFrame())
            if res_df.empty:
                continue
            match = res_df[res_df["Term"].astype(str) == term]
            if match.empty:
                adj_p, comb, overlap = 1.0, 0.0, "0/0"
            else:
                best = match.sort_values("Adjusted P-value").iloc[0]
                adj_p = float(best["Adjusted P-value"])
                comb = max(0.0, float(best["Combined Score"]))
                overlap = str(best["Overlap"])
            neg_log10 = float(-np.log10(max(adj_p, 1e-300)))
            rows.append({
                "Term": term,
                "Category": cat,
                "Adjusted_P": adj_p,
                "NegLog10_Adj_P": neg_log10,
                "Combined_Score": comb,
                "Overlap": overlap,
                "Significant": adj_p < cutoff,
            })

    if not rows:
        return
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(os.path.join(enrichr_dir, "pathway_comparison_across_categories.csv"), index=False)

    # PNG dotplot
    fig_h = max(4.5, 0.36 * len(top_terms) + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    x_map = {c: i for i, c in enumerate(CAT_ORDER)}
    y_map = {t: i for i, t in enumerate(top_terms)}
    max_comb = max(float(comp_df["Combined_Score"].max()), 1.0)
    sizes = 25.0 + 260.0 * (comp_df["Combined_Score"].to_numpy() / max_comb)
    sc = ax.scatter(
        [x_map[c] for c in comp_df["Category"]],
        [y_map[t] for t in comp_df["Term"]],
        s=sizes,
        c=comp_df["NegLog10_Adj_P"],
        cmap="Reds",
        edgecolors=np.where(comp_df["Significant"], "black", "lightgray"),
        linewidths=np.where(comp_df["Significant"], 1.3, 0.5),
    )
    ax.set_xticks(range(len(CAT_ORDER)))
    ax.set_xticklabels(CAT_ORDER)
    ax.set_yticks(range(len(top_terms)))
    ax.set_yticklabels(top_terms, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.5, len(CAT_ORDER) - 0.5)
    ax.grid(alpha=0.25)
    ax.set_title(f"Top Enriched Pathways Across Cue Categories (black border: adj p < {cutoff})")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("-log10(Adjusted P-value)")
    fig.tight_layout()
    fig.savefig(os.path.join(enrichr_dir, "pathway_comparison_dotplot.png"), dpi=150)
    plt.close(fig)

    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        alt.Chart(comp_df).mark_circle(stroke="black", strokeWidth=0.6).encode(
            x=alt.X("Category:N", sort=CAT_ORDER, title="Cue Category"),
            y=alt.Y("Term:N", sort=top_terms, title="Pathway"),
            size=alt.Size("Combined_Score:Q", title="Combined Score"),
            color=alt.Color("NegLog10_Adj_P:Q", scale=alt.Scale(scheme="reds"), title="-log10(Adj P)"),
            opacity=alt.condition("datum.Significant", alt.value(0.95), alt.value(0.35)),
            tooltip=[
                "Term:N",
                "Category:N",
                alt.Tooltip("Adjusted_P:Q", format=".4g"),
                alt.Tooltip("Combined_Score:Q", format=".2f"),
                "Overlap:N",
            ],
        ).properties(
            width=260,
            height=max(260, 22 * len(top_terms)),
            title=f"Pathway Enrichment Across Cue Categories (adj p < {cutoff})",
        ).interactive().save(os.path.join(enrichr_dir, "pathway_comparison_dotplot.html"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify real high-confidence varying genes by morphology vs. intensity reliance and run EnrichR."
    )
    # Real (non-permuted) inputs
    parser.add_argument("--real_pred", type=str, required=True, help="Path to real (unperturbed) predictions .npy")
    parser.add_argument("--real_hc_csv", type=str, required=True, help="Path to real high_confidence_gene_evaluation.csv")
    parser.add_argument(
        "--exp_label",
        type=str,
        required=True,
        help="Path to 18-sample experiment label .npy (e.g., test_visiumregular_experiment_types.npy)",
    )
    parser.add_argument("--gene_list", type=str, required=True, help="Path to gene names .npy")
    parser.add_argument("--ground_truth", type=str, required=True, help="Path to GT RNA-seq counts directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    # Optional perturbation inputs
    for mode_name in ("hist_match", "within_pixel", "phase_random", "global_pixel", "row_col"):
        parser.add_argument(f"--{mode_name}_pred", type=str, default=None, help=f"Path to {mode_name} predictions .npy")
        parser.add_argument(
            f"--{mode_name}_hc_csv",
            type=str,
            default=None,
            help=f"Path to {mode_name} high_confidence_gene_evaluation.csv",
        )
    parser.add_argument(
        "--permute_image_hc_csv",
        type=str,
        default=None,
        help="Path to --permute_image high_confidence_gene_evaluation.csv",
    )

    # Classification & EnrichR options
    parser.add_argument("--alpha", type=float, default=0.05, help="BH FDR threshold reference")
    parser.add_argument(
        "--intensity_probe",
        type=str,
        default="auto",
        choices=["auto", "within_pixel", "within_or_phase", "phase_random", "row_col"],
        help="Which intensity-preserving spatial scramble represents the intensity cue.",
    )
    parser.add_argument(
        "--classification_mode",
        type=str,
        default="hc_and_corr",
        choices=["hc_and_corr", "hc_only", "corr_only"],
        help="Rule for deciding whether a gene survives a perturbation probe.",
    )
    parser.add_argument(
        "--min_corr_retain",
        type=float,
        default=0.40,
        help="Minimum Pearson r(pred_p, GT) and r(pred_p, pred_real) to retain a cue in corr_only/hc_and_corr.",
    )
    parser.add_argument(
        "--enrichr_gene_sets",
        type=str,
        default="GO_Biological_Process_2025",
        help="EnrichR gene set library (or comma-separated list).",
    )
    parser.add_argument("--enrichr_cutoff", type=float, default=0.25, help="EnrichR adjusted p-value cutoff")
    parser.add_argument("--top_n", type=int, default=20, help="Top pathways plotted per EnrichR group")
    parser.add_argument("--skip_enrichr", action="store_true", help="Skip EnrichR pathway enrichment analysis")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    gene_lists_dir = os.path.join(args.output, "gene_lists")
    os.makedirs(gene_lists_dir, exist_ok=True)

    # 1. Align GT and predictions across common genes and grouped samples
    gt_files = sorted(
        os.path.join(args.ground_truth, f)
        for f in os.listdir(args.ground_truth)
        if f.endswith("_gene_symbols.txt")
    )
    gene_symbols = np.load(args.gene_list, allow_pickle=True).reshape(-1)
    exp_label = np.load(args.exp_label, allow_pickle=True).reshape(-1)

    real_raw = np.load(args.real_pred)
    real_df_tmp = pd.DataFrame(real_raw, columns=gene_symbols, index=exp_label).groupby(exp_label).mean()
    sample_labels = real_df_tmp.index.values
    gt_df = parse_gt_files(gt_files).reindex(sample_labels)

    common_set = set(gt_df.columns.intersection(gene_symbols))
    common_genes = [g for g in gene_symbols if g in common_set]
    gt_mat = np.ascontiguousarray(gt_df.reindex(columns=common_genes).to_numpy(dtype=np.float64))

    preds: dict[str, np.ndarray] = {
        "real": _load_and_group_pred(args.real_pred, exp_label, gene_symbols, sample_labels, common_genes)
    }
    hc_tables: dict[str, pd.DataFrame] = {"real": _load_hc_csv(args.real_hc_csv)}

    for mode_name, _ in PERTURBATION_ORDER[1:]:
        p_path = getattr(args, f"{mode_name}_pred", None)
        c_path = getattr(args, f"{mode_name}_hc_csv", None)
        if p_path:
            preds[mode_name] = _load_and_group_pred(p_path, exp_label, gene_symbols, sample_labels, common_genes)
        if c_path:
            hc_tables[mode_name] = _load_hc_csv(c_path)

    available_modes = set(preds.keys()) | set(hc_tables.keys())
    int_probes, primary_int_probe = _select_intensity_probes(args, available_modes - {"real", "global_pixel", "hist_match", "permute_image"})

    # 2. Extract Real varying HC genes
    real_hc = hc_tables["real"]
    real_nonvar_hc_count = int(
        (
            real_hc.reindex(common_genes)["Is_High_Confidence"].fillna(False).astype(bool)
            & (~real_hc.reindex(common_genes)["Is_Varying"].fillna(False).astype(bool))
        ).sum()
    )
    common_idx = {g: i for i, g in enumerate(common_genes)}
    real_hc_var_genes = [
        g
        for g in common_genes
        if g in real_hc.index
        and bool(real_hc.loc[g, "Is_High_Confidence"])
        and bool(real_hc.loc[g, "Is_Varying"])
    ]
    real_hc_var_indices = np.array([common_idx[g] for g in real_hc_var_genes], dtype=np.int64)
    real_hc_var_set = set(real_hc_var_genes)

    # 3. Perturbation-level overview
    overview_rows = []
    for mode_name, label in PERTURBATION_ORDER:
        if mode_name not in available_modes:
            continue
        overview_rows.append(
            _compute_overview_row(
                mode_name,
                label,
                preds.get(mode_name),
                hc_tables.get(mode_name),
                gt_mat,
                preds["real"],
                real_hc_var_indices,
                real_hc_var_set,
                common_genes,
            )
        )
    overview_df = pd.DataFrame(overview_rows)
    overview_df.to_csv(os.path.join(args.output, "perturbation_overview_summary.csv"), index=False)
    _save_overview_plots(overview_df, args.output)

    # 4. Per-gene cue decomposition
    has_hist_match = "hist_match" in available_modes
    has_global_pixel = "global_pixel" in available_modes
    has_phase_random = "phase_random" in available_modes
    pred_modes = [(m, lbl) for m, lbl in PERTURBATION_ORDER if m in preds]

    gene_rows = []
    for g in real_hc_var_genes:
        j = common_idx[g]
        y = gt_mat[:, j]
        xr = preds["real"][:, j]
        r_real_gt = _safe_pearson(xr, y)

        row: dict = {
            "Gene": g,
            "Real_BH_Q": float(real_hc.loc[g, "BH_Q_Value"]),
            "GT_Mean": float(np.mean(y)),
            "GT_Std": float(np.std(y)),
        }
        surv_by_mode: dict[str, bool] = {}

        for m, _ in PERTURBATION_ORDER:
            if m == "permute_image" or m not in available_modes:
                continue
            hc_m = hc_tables.get(m)
            has_p = m in preds
            if has_p:
                xp = preds[m][:, j]
                r_gt = _safe_pearson(xp, y)
                sp_gt = _safe_spearman(xp, y)
                r2_gt = _signed_r2(r_gt)
                r_with_real = _safe_pearson(xp, xr)
                row[f"{m}_Pearson_r_GT"] = r_gt
                row[f"{m}_Spearman_rho_GT"] = sp_gt
                row[f"{m}_Signed_R2"] = r2_gt
                if m != "real":
                    row[f"{m}_Pearson_r_With_Real"] = r_with_real
            else:
                r_gt, r_with_real = np.nan, np.nan

            if hc_m is not None and g in hc_m.index:
                row[f"{m}_Is_HC_Varying"] = bool(hc_m.loc[g, "Is_High_Confidence"]) and bool(hc_m.loc[g, "Is_Varying"])
                row[f"{m}_BH_Q"] = float(hc_m.loc[g, "BH_Q_Value"])

            if m != "real":
                surv_by_mode[m] = _cue_survives(
                    g,
                    r_gt if np.isfinite(r_gt) else 0.0,
                    r_with_real if np.isfinite(r_with_real) else 0.0,
                    hc_m,
                    has_p,
                    args.classification_mode,
                    args.min_corr_retain,
                )

        # Partial correlations
        if primary_int_probe in preds:
            row["Partial_r_Real_Given_Intensity"] = _partial_pearson(y, xr, preds[primary_int_probe][:, j])
        else:
            row["Partial_r_Real_Given_Intensity"] = np.nan
        if "hist_match" in preds:
            row["Partial_r_Real_Given_Morphology"] = _partial_pearson(y, xr, preds["hist_match"][:, j])
        else:
            row["Partial_r_Real_Given_Morphology"] = np.nan

        int_survives = any(surv_by_mode[p] for p in int_probes)
        if has_hist_match:
            morph_survives = surv_by_mode["hist_match"]
        else:
            # Explicit fallback when hist_match perturbation was not supplied
            r_int = row.get(f"{primary_int_probe}_Pearson_r_GT", 0.0)
            morph_survives = (not int_survives) or ((r_real_gt - r_int) >= 0.25)

        if morph_survives and not int_survives:
            cue_cat, cue_subcat = "morphology_only", "morphology_only"
        elif (not morph_survives) and int_survives:
            cue_cat, cue_subcat = "intensity_only", "intensity_only"
        elif morph_survives and int_survives:
            cue_cat, cue_subcat = "both", "both_redundant"
        else:
            cue_cat, cue_subcat = "both", "both_synergistic"

        row["Intensity_Probe_Used"] = "+".join(int_probes)
        row["Morphology_Used_HistMatch"] = has_hist_match
        row["Intensity_Survives"] = bool(int_survives)
        row["Morphology_Survives"] = bool(morph_survives)
        row["Cue_Category"] = cue_cat
        row["Cue_Subcategory"] = cue_subcat
        row["Passes_Global_Null_Check"] = (not surv_by_mode["global_pixel"]) if has_global_pixel else np.nan
        row["Survives_Phase_Random"] = bool(surv_by_mode["phase_random"]) if has_phase_random else np.nan
        gene_rows.append(row)

    gene_df = pd.DataFrame(gene_rows)
    if not gene_df.empty:
        gene_df = gene_df.sort_values(["Cue_Subcategory", "real_Pearson_r_GT"], ascending=[True, False])
    gene_df.to_csv(os.path.join(args.output, "gene_cue_classification.csv"), index=False)

    # Save per-category gene lists
    list_specs = {
        "morphology_only": gene_df[gene_df["Cue_Subcategory"] == "morphology_only"]["Gene"].tolist(),
        "intensity_only": gene_df[gene_df["Cue_Subcategory"] == "intensity_only"]["Gene"].tolist(),
        "both": gene_df[gene_df["Cue_Category"] == "both"]["Gene"].tolist(),
        "both_redundant": gene_df[gene_df["Cue_Subcategory"] == "both_redundant"]["Gene"].tolist(),
        "both_synergistic": gene_df[gene_df["Cue_Subcategory"] == "both_synergistic"]["Gene"].tolist(),
    }
    for name, glist in list_specs.items():
        with open(os.path.join(gene_lists_dir, f"{name}.txt"), "w") as f:
            for g in glist:
                f.write(f"{g}\n")

    # 5. Visualizations
    if not gene_df.empty:
        _save_scatter_plots(gene_df, primary_int_probe, has_hist_match, args.min_corr_retain, args.output)
        _save_category_summary_and_heatmap(gene_df, pred_modes, args.output)

    # 6. EnrichR across categories & subcategories
    enrichr_msgs: list[str] = []
    if not args.skip_enrichr:
        enrichr_dir = os.path.join(args.output, "enrichr_by_category")
        os.makedirs(enrichr_dir, exist_ok=True)
        gs_arg = [s.strip() for s in args.enrichr_gene_sets.split(",") if s.strip()]
        gene_sets_val: str | list[str] = gs_arg[0] if len(gs_arg) == 1 else gs_arg
        all_enr_res: dict[str, pd.DataFrame] = {}
        sig_enr_res: dict[str, pd.DataFrame] = {}

        for grp_name in ("morphology_only", "intensity_only", "both", "both_redundant", "both_synergistic"):
            res_df, sig_df, msg = _run_enrichr_group(
                grp_name,
                list_specs[grp_name],
                enrichr_dir,
                gene_sets_val,
                args.enrichr_cutoff,
                args.top_n,
            )
            all_enr_res[grp_name] = res_df
            sig_enr_res[grp_name] = sig_df
            enrichr_msgs.append(msg)

        _save_cross_category_pathway_dotplot(all_enr_res, sig_enr_res, enrichr_dir, args.enrichr_cutoff)
    else:
        sig_enr_res = {}
        enrichr_msgs.append("EnrichR skipped (--skip_enrichr).")

    # 7. Summary text report
    n_tot = max(len(gene_df), 1)
    lines = [
        "========================== PERTURBATION INTERPRETABILITY SUMMARY ==========================",
        f"Aligned samples = {gt_mat.shape[0]}, common genes = {gt_mat.shape[1]}",
        f"Real high-confidence genes: {len(real_hc_var_genes)} varying, {real_nonvar_hc_count} non-varying",
        f"Classification mode = {args.classification_mode}, min_corr_retain = {args.min_corr_retain:.2f}, alpha = {args.alpha:.3f}",
        f"Intensity probe(s) = {int_probes} (primary={primary_int_probe}), hist_match provided = {has_hist_match}",
    ]
    if not has_hist_match:
        lines.append(
            "NOTE: --hist_match_pred/--hist_match_hc_csv not supplied; Morphology_Survives used fallback rule "
            "`(not Intensity_Survives) or (Real_Pearson_r - Int_Pearson_r >= 0.25)`."
        )

    lines.append("\n--- Perturbation Overview ---")
    for row in overview_df.itertuples(index=False):
        lines.append(
            f"  [{row.Label}] varying_HC={row.N_HC_Varying}, overlap_with_real={row.Overlap_With_Real_Varying_HC} "
            f"({row.Overlap_With_Real_Varying_HC_Pct if np.isfinite(row.Overlap_With_Real_Varying_HC_Pct) else np.nan:.1f}%), "
            f"RealHC_med_r={row.RealHC_Median_Pearson_r:.3f}, RealHC_med_R2={row.RealHC_Median_Signed_R2:.3f}, "
            f"PerSample_Sp={row.RealHC_PerSample_Spearman_Median:.3f}, AUROC(>1)={row.RealHC_AUROC_GT_gt_1:.3f}"
        )

    lines.append("\n--- Cue Category Counts (among Real Varying High-Confidence Genes) ---")
    for name in ("morphology_only", "intensity_only", "both", "both_redundant", "both_synergistic"):
        cnt = len(list_specs[name])
        ex = ", ".join(list_specs[name][:10]) if cnt > 0 else "None"
        lines.append(f"  {name:17s}: {cnt:4d} ({100.0 * cnt / n_tot:5.1f}%) | top examples: {ex}")

    if has_global_pixel and not gene_df.empty:
        n_pass_null = int(gene_df["Passes_Global_Null_Check"].sum())
        lines.append(
            f"\nGlobal-pixel null check passed: {n_pass_null} / {len(gene_df)} "
            f"({100.0 * n_pass_null / n_tot:.1f}%)"
        )

    lines.append("\n--- EnrichR Summary ---")
    lines.extend(f"  {m}" for m in enrichr_msgs)
    for grp_name in ("morphology_only", "intensity_only", "both"):
        sig_df = sig_enr_res.get(grp_name, pd.DataFrame())
        if not sig_df.empty:
            lines.append(f"  Top terms [{grp_name}]:")
            for _, t in sig_df.head(10).iterrows():
                lines.append(
                    f"    - {t['Term']} (adj_p={t['Adjusted P-value']:.2e}, "
                    f"score={t['Combined Score']:.1f}, overlap={t['Overlap']})"
                )

    summary_txt = "\n".join(lines)
    with open(os.path.join(args.output, "summary.txt"), "w") as f:
        f.write(summary_txt + "\n")
    print(summary_txt)


if __name__ == "__main__":
    main()
