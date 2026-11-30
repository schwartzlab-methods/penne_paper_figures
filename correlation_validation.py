'''
Validate the gene expression correlation between the microscopy images and the gene expression data.
'''

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import QuantileTransformer
from scipy.stats import spearmanr, false_discovery_control, rankdata, mannwhitneyu, fisher_exact, wilcoxon
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import argparse
import altair as alt
## plotting settings
if True:  # In order to bypass isort when saving
    from altairThemes import altairThemes
alt.themes.register("publishTheme", altairThemes.publishTheme)

def parse_gt_files(files:list[str]) -> pd.DataFrame:
    '''Parse ground truth files and return a DataFrame.

    Args:
        files (list[str]): List of paths to the ground truth files.

    Returns:
        pd.DataFrame: DataFrame containing the ground truth data.
    '''
    gt_data = []
    for f in files:
        exp_name = str(os.path.basename(f)).replace('_gene_counts_gene_symbols.txt', '')
        df = pd.read_csv(f, sep='\t', header=0, names=[exp_name,"gene_symbol"])
        # make it such that one row is one sample, and one column is one gene, and the value is the expression level
        df = df.set_index("gene_symbol").T
        # normalize to 1e6 then log2 + 1
        df = np.log2((df / df.sum(axis=1).values[0]) * 1e6 + 1)
        gt_data.append(df)
    return pd.concat(gt_data)

def compute_stats_gt(gt_df: pd.DataFrame, pred_df: np.array, save: str) -> None:
    '''Compute statistics for the ground truth DataFrame.

    Args:
        df (pd.DataFrame): Ground truth DataFrame.
        save (str): Path to save the statistics.
    '''
    # plot violin plots of the number of features expressed per sample for both gt and pred
    num_features_per_sample_gt = (gt_df > 0).sum(axis=1)
    num_features_per_sample_pred = (pred_df > 0).sum(axis=1)
    df = pd.DataFrame({
        "Ground Truth": num_features_per_sample_gt,
        "Predicted": num_features_per_sample_pred
    })
    df.to_csv(os.path.join(save, "gt_num_features_per_sample.csv"), index=False)
    # plot side by size violin
    plt.figure(figsize=(12, 12))
    sns.violinplot(data=df, orient="v")
    plt.title("Number of Features Expressed per Sample")
    plt.ylabel("Number of Features")
    plt.savefig(os.path.join(save, "gt_num_features_violin.png"))
    plt.close()
    # altair boxplot
    altair_df = pd.DataFrame({
        "Type": ["Ground Truth"] * len(num_features_per_sample_gt) + ["Predicted"] * len(num_features_per_sample_pred),
        "Number of Features": num_features_per_sample_gt.tolist() + num_features_per_sample_pred.tolist()
    })
    chart = alt.Chart(altair_df).mark_boxplot().encode(
        x="Type:N",
        y="Number of Features:Q"
    ).interactive()
    chart.save(os.path.join(save, "gt_num_features_boxplot.html"))

    # plot the distribution of mean expression of genes per sample for both gt and pred
    mean_expression_per_sample_gt = gt_df.mean(axis=1)
    mean_expression_per_sample_pred = pred_df.mean(axis=1)
    df = pd.DataFrame({
        "Ground Truth": mean_expression_per_sample_gt,
        "Predicted": mean_expression_per_sample_pred
    })
    plt.figure(figsize=(12, 12))
    sns.violinplot(data=df, orient="v")
    plt.title("Mean Gene Expression per Sample")
    plt.ylabel("Mean Expression")
    plt.savefig(os.path.join(save, "gt_mean_expression_violin.png"))
    plt.close()
    # plot boxplot with altair
    altair_df = pd.DataFrame({
        "Type": ["Ground Truth"] * len(mean_expression_per_sample_gt) + ["Predicted"] * len(mean_expression_per_sample_pred),
        "Mean Expression": mean_expression_per_sample_gt.tolist() + mean_expression_per_sample_pred.tolist()
    })
    chart = alt.Chart(altair_df).mark_boxplot().encode(
        x="Type:N",
        y="Mean Expression:Q"
    ).properties(
        title="Mean Gene Expression per Sample"
    ).interactive()
    chart.save(os.path.join(save, "gt_mean_expression_boxplot.html"))

    # plot the distribution of gene with highest std in gt
    std_across_genes = gt_df.std(axis=0)
    idx_to_plot = std_across_genes.argsort()[-10:]
    df = pd.DataFrame({
        "truth": gt_df.to_numpy().flatten()[idx_to_plot],
        "pred": pred_df.flatten()[idx_to_plot],
        "feature": gt_df.columns.values[idx_to_plot]
    })
    df.to_csv(os.path.join(save, "gt_gene_distribution.csv"), index=False)

    plt.figure(figsize=(12,12))
    melted = pd.melt(df, id_vars="feature", value_vars=["truth", "pred"], var_name="type")
    sns.violinplot(x="feature", y="value", hue="type", data=melted)
    plt.title("Distribution per gene: predictions vs truth of top genes with highest std")
    plt.xlabel("Gene")
    plt.ylabel("Value")
    plt.savefig(os.path.join(save, "gt_gene_distribution_violin.png"))
    plt.close()
    # altair
    altair_df = pd.DataFrame({
        "Feature": df["feature"].tolist() * 2,
        "Value": df["truth"].tolist() + df["pred"].tolist(),
        "Type": ["Ground Truth"] * len(df) + ["Predicted"] * len(df)
    })
    chart = alt.Chart(altair_df).mark_boxplot().encode(
        x="Feature:N",
        y="Value:Q",
        color="Type:N"
    ).interactive()
    chart.save(os.path.join(save, "gt_gene_distribution_boxplot.html"))

    highest_pred_genes = pd.DataFrame(pred_df).std(axis=0).nlargest(10).index
    df = pd.DataFrame({
        "truth": gt_df.to_numpy().flatten()[highest_pred_genes],
        "pred": pred_df.flatten()[highest_pred_genes],
        "feature": gt_df.columns.values[highest_pred_genes]
    })
    plt.figure(figsize=(12,12))
    sns.violinplot(x="feature", y="value", hue="type",
                data=pd.melt(df, id_vars="feature", value_vars=["truth", "pred"], var_name="type"))
    plt.title("Distribution per gene: predictions vs truth of top genes with highest std")
    plt.xlabel("Gene")
    plt.ylabel("Value")
    plt.savefig(os.path.join(save, "gt_gene_distribution_violin_largest_in_pred.png"))
    plt.close()
    # altair
    altair_df = pd.DataFrame({
        "Feature": df["feature"].tolist() * 2,
        "Value": df["truth"].tolist() + df["pred"].tolist(),
        "Type": ["Ground Truth"] * len(df) + ["Predicted"] * len(df)
    })
    chart = alt.Chart(altair_df).mark_boxplot().encode(
        x="Feature:N",
        y="Value:Q",
        color="Type:N"
    ).interactive()
    chart.save(os.path.join(save, "gt_gene_distribution_boxplot_largest_in_pred.html"))

    # plot variance per sample vs per gene
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=pd.DataFrame({
        "truth": gt_df.var(axis=1),
        "pred": pred_df.var(axis=1)
    }))
    plt.title("Variance per Sample: Predictions vs Truth")
    plt.ylabel("Variance")
    plt.savefig(os.path.join(save, "gt_variance_per_sample.png"))
    plt.close()
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=pd.DataFrame({
        "truth": gt_df.var(axis=0),
        "pred": pred_df.var(axis=0)
    }))
    plt.title("Variance per Gene: Predictions vs Truth")
    plt.ylabel("Variance")
    plt.savefig(os.path.join(save, "gt_variance_per_gene.png"))
    plt.close()
    # altair variance per sample
    altair_df = pd.DataFrame({
        "Type": ["Ground Truth"] * gt_df.shape[0] + ["Predicted"] * pred_df.shape[0],
        "Variance": gt_df.var(axis=1).tolist() + np.var(pred_df, axis=1).tolist()
    })
    chart = alt.Chart(altair_df).mark_boxplot().encode(
        x="Type:N",
        y="Variance:Q"
    ).properties(
        title="Variance per Sample: Predictions vs Truth"
    ).interactive()
    chart.save(os.path.join(save, "gt_variance_per_sample_boxplot.html"))

def _plot_pvalue_distribution(df_perm: pd.DataFrame, mode: str, output_dir: str) -> None:
    """Plot and save p-value histograms (PNG and pre-binned Altair HTML) for a permutation mode."""
    mode_label = mode.replace("_", " ").title()
    subsets = [
        ("All Genes", df_perm, "Adjusted_P_Value_BH"),
        ("Varying Genes (Non-Zero Std in GT & Pred)", df_perm[df_perm["Is_Varying_Both"]], "Adjusted_P_Value_BH_Varying"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bin_rows = []
    edges = np.linspace(0.0, 1.0, 51)

    for ax, (title, sub_df, bh_col) in zip(axes, subsets):
        p_vals = sub_df["P_Value"].to_numpy()
        n_total = len(p_vals)
        n_p05 = int(np.sum(p_vals < 0.05))
        n_bh05 = int(np.sum(sub_df[bh_col].to_numpy() < 0.05)) if n_total > 0 else 0
        pct_p05 = (100.0 * n_p05 / n_total) if n_total > 0 else 0.0
        pct_bh05 = (100.0 * n_bh05 / n_total) if n_total > 0 else 0.0

        counts, _ = np.histogram(p_vals, bins=edges)
        ax.hist(p_vals, bins=edges, color="steelblue", edgecolor="white", linewidth=0.5)
        ax.axvline(x=0.05, color="crimson", linestyle="--", linewidth=1.5, label="p = 0.05")
        if n_total > 0:
            ax.axhline(y=n_total / 50.0, color="gray", linestyle="--", linewidth=1.2, label="Uniform expectation")
        ax.set_title(f"{mode_label}: {title}")
        ax.set_xlabel("Permutation P-Value")
        ax.set_ylabel("Number of Genes")
        ax.set_xlim(0.0, 1.0)
        ax.legend(loc="upper left")
        ax.text(
            0.97, 0.95,
            f"n = {n_total}\np < 0.05: {n_p05} ({pct_p05:.1f}%)",#\nBH q < 0.05: {n_bh05} ({pct_bh05:.1f}%)",
            transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"),
            fontsize=9,
        )

        for b_idx in range(len(counts)):
            bin_rows.append({
                "Subset": title,
                "BinStart": float(edges[b_idx]),
                "BinEnd": float(edges[b_idx + 1]),
                "BinRange": f"[{edges[b_idx]:.2f}, {edges[b_idx + 1]:.2f})",
                "Count": int(counts[b_idx]),
            })

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"mae_permutation_pvalue_dist_{mode}.png"), dpi=150)
    plt.close(fig)

    bin_df = pd.DataFrame(bin_rows)
    bars = alt.Chart(bin_df).mark_bar().encode(
        x=alt.X("BinStart:Q", bin="binned", title="Permutation P-Value", scale=alt.Scale(domain=[0, 1])),
        x2="BinEnd:Q",
        y=alt.Y("Count:Q", title="Number of Genes"),
        tooltip=["Subset:N", "BinRange:N", "Count:Q"],
    )
    rule = alt.Chart(pd.DataFrame({"x": [0.05]})).mark_rule(color="crimson", strokeDash=[5, 5]).encode(x="x:Q")
    chart = alt.layer(bars, rule, data=bin_df).facet(
        column=alt.Column("Subset:N", title=None)
    ).properties(
        title=f"MAE Permutation P-Value Distribution ({mode_label})"
    ).resolve_scale(y="independent")
    chart.save(os.path.join(output_dir, f"mae_permutation_pvalue_dist_{mode}.html"))


def _plot_mae_comparison(
    df_perm: pd.DataFrame,
    mode: str,
    global_p_all: float,
    global_p_varying: float,
    output_dir: str,
) -> None:
    """Plot observed vs permuted MAE violin comparison and scatter plot."""
    mode_label = mode.replace("_", " ").title()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: Violin comparison of Observed MAE vs Permuted Mean MAE
    all_df = pd.DataFrame({
        "Group": (
            ["All: Observed"] * len(df_perm)
            + ["All: Permuted Mean"] * len(df_perm)
        ),
        "MAE": np.concatenate([df_perm["Observed_MAE"].to_numpy(), df_perm["Permuted_MAE_Mean"].to_numpy()]),
    })
    var_df = df_perm[df_perm["Is_Varying_Both"]]
    if len(var_df) > 0:
        var_long = pd.DataFrame({
            "Group": (
                ["Varying: Observed"] * len(var_df)
                + ["Varying: Permuted Mean"] * len(var_df)
            ),
            "MAE": np.concatenate([var_df["Observed_MAE"].to_numpy(), var_df["Permuted_MAE_Mean"].to_numpy()]),
        })
        violin_df = pd.concat([all_df, var_long], ignore_index=True)
    else:
        violin_df = all_df

    sns.violinplot(data=violin_df, x="Group", y="MAE", ax=axes[0], inner="box")
    axes[0].set_title(f"{mode_label}: Observed vs Permuted Mean MAE")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("MAE")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].text(
        0.97, 0.95,
        (
            f"All mean Obs={df_perm['Observed_MAE'].mean():.4f} vs Perm={df_perm['Permuted_MAE_Mean'].mean():.4f} (p={global_p_all:.4g})\n"
            f"Varying mean Obs={var_df['Observed_MAE'].mean():.4f} vs Perm={var_df['Permuted_MAE_Mean'].mean():.4f} (p={global_p_varying:.4g})"
            if len(var_df) > 0 else
            f"All mean Obs={df_perm['Observed_MAE'].mean():.4f} vs Perm={df_perm['Permuted_MAE_Mean'].mean():.4f} (p={global_p_all:.4g})"
        ),
        transform=axes[0].transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"),
        fontsize=8.5,
    )

    # Panel 2: Scatter of Observed MAE vs Permuted Mean MAE
    sig_mask = df_perm["Significant_P05"].to_numpy()
    non_sig = df_perm[~sig_mask]
    sig = df_perm[sig_mask]
    axes[1].scatter(non_sig["Observed_MAE"], non_sig["Permuted_MAE_Mean"], alpha=0.25, s=6, color="slategray", label=f"p >= 0.05 (n={len(non_sig)})")
    axes[1].scatter(sig["Observed_MAE"], sig["Permuted_MAE_Mean"], alpha=0.55, s=9, color="crimson", label=f"p < 0.05 (n={len(sig)})")
    max_val = float(max(df_perm["Observed_MAE"].max(), df_perm["Permuted_MAE_Mean"].max()))
    axes[1].plot([0, max_val], [0, max_val], color="black", linestyle="--", linewidth=1.2, label="y = x")
    n_lower = int(df_perm["Lower_Than_Permuted_Mean"].sum())
    axes[1].set_title(f"{mode_label}: Per-Gene Observed vs Permuted MAE\n(Observed < Permuted Mean: {n_lower}/{len(df_perm)})")
    axes[1].set_xlabel("Observed MAE")
    axes[1].set_ylabel("Permuted MAE (Mean)")
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"mae_observed_vs_permuted_{mode}.png"), dpi=150)
    plt.close(fig)


def _format_mode_summary(
    df_perm: pd.DataFrame,
    mode: str,
    global_p_all: float,
    global_p_varying: float,
) -> list[str]:
    """Format summary statistics lines for one permutation mode."""
    lines = [f"--- Mode: {mode} ---"]
    subsets = [
        ("All Genes", df_perm, "Significant_BH05", global_p_all),
        ("Varying Genes (non-zero std in GT & pred)", df_perm[df_perm["Is_Varying_Both"]], "Significant_BH05_Varying", global_p_varying),
    ]
    for label, sub, bh_sig_col, global_p in subsets:
        n_sub = len(sub)
        if n_sub == 0:
            lines.append(f"  [{label}] n=0")
            continue
        obs_vals = sub["Observed_MAE"].to_numpy()
        perm_vals = sub["Permuted_MAE_Mean"].to_numpy()
        p_vals = sub["P_Value"].to_numpy()
        n_lower = int(sub["Lower_Than_Permuted_Mean"].sum())
        n_p05 = int(sub["Significant_P05"].sum())
        n_p01 = int(sub["Significant_P01"].sum())
        n_bh05 = int(sub[bh_sig_col].sum())
        pcts = np.percentile(p_vals, [0, 5, 25, 50, 75, 95, 100])
        lines.extend([
            f"  [{label}] n = {n_sub}",
            f"    Observed MAE:      mean = {np.mean(obs_vals):.6f}, median = {np.median(obs_vals):.6f}",
            f"    Permuted Mean MAE: mean = {np.mean(perm_vals):.6f}, median = {np.median(perm_vals):.6f}",
            f"    Global mean-MAE permutation p-value: {global_p:.6g}",
            f"    Genes with Observed MAE < Permuted Mean MAE: {n_lower} / {n_sub} ({100.0 * n_lower / n_sub:.2f}%)",
            f"    Genes with p < 0.05:                         {n_p05} / {n_sub} ({100.0 * n_p05 / n_sub:.2f}%)",
            f"    Genes with p < 0.01:                         {n_p01} / {n_sub} ({100.0 * n_p01 / n_sub:.2f}%)",
            f"    Genes with BH-adjusted q < 0.05:             {n_bh05} / {n_sub} ({100.0 * n_bh05 / n_sub:.2f}%)",
            (
                "    P-value percentiles (min, p5, p25, p50, p75, p95, max): "
                f"{pcts[0]:.6g}, {pcts[1]:.6g}, {pcts[2]:.6g}, {pcts[3]:.6g}, {pcts[4]:.6g}, {pcts[5]:.6g}, {pcts[6]:.6g}"
            ),
        ])
    return lines


def run_mae_permutation_test(
    gt_df: pd.DataFrame,
    pred: np.ndarray,
    gene_names: list[str],
    output_dir: str,
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Run sample-shuffled and gene-shuffled MAE permutation tests across all genes.

    Args:
        gt_df (pd.DataFrame): Aligned ground truth expression matrix (samples x genes).
        pred (np.ndarray): Aligned predicted expression matrix (samples x genes).
        gene_names (list[str]): Ordered gene symbols matching columns of gt_df and pred.
        output_dir (str): Directory to save permutation test CSVs, plots, and summary.
        n_permutations (int): Number of random permutations per test mode.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Mapping from permutation mode name to its results DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)
    # Cast to contiguous float64 so constant-gene arithmetic is free of float32/SIMD ULP jitter
    gt_arr = np.ascontiguousarray(gt_df.to_numpy(dtype=np.float64))
    pred_arr = np.ascontiguousarray(pred, dtype=np.float64)
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch between ground truth {gt_arr.shape} and predictions {pred_arr.shape}")
    n_samples, n_genes = gt_arr.shape
    if len(gene_names) != n_genes:
        raise ValueError(f"Gene count mismatch: len(gene_names)={len(gene_names)} vs n_genes={n_genes}")

    obs_mae = np.mean(np.abs(gt_arr - pred_arr), axis=0)
    is_varying_both = (np.std(gt_arr, axis=0) > 1e-12) & (np.std(pred_arr, axis=0) > 1e-12)
    tol = 1e-12

    summary_lines = [
        "======================================== MAE PERMUTATION TEST ========================================",
        f"n_samples = {n_samples}, n_genes = {n_genes}, n_varying_both = {int(np.sum(is_varying_both))}",
        f"n_permutations = {n_permutations}, seed = {seed}",
    ]
    results = {}

    for mode in ("sample_shuffled", "gene_shuffled"):
        rng = np.random.default_rng(seed)
        count_le = np.zeros(n_genes, dtype=np.int64)
        sum_diff = np.zeros(n_genes, dtype=np.float64)
        sum_sq_diff = np.zeros(n_genes, dtype=np.float64)
        global_perm_mean_all = np.empty(n_permutations, dtype=np.float64)
        global_perm_mean_varying = np.empty(n_permutations, dtype=np.float64)

        has_varying = bool(np.any(is_varying_both))
        for b in range(n_permutations):
            if mode == "sample_shuffled":
                perm = rng.permutation(n_samples)
                perm_mae = np.mean(np.abs(gt_arr - pred_arr[perm, :]), axis=0)
            else:
                perm = rng.permutation(n_genes)
                perm_mae = np.mean(np.abs(gt_arr - pred_arr[:, perm]), axis=0)

            diff = perm_mae - obs_mae
            count_le += (diff <= tol)
            diff_clean = np.where(np.abs(diff) <= tol, 0.0, diff)
            sum_diff += diff_clean
            sum_sq_diff += diff_clean * diff_clean
            global_perm_mean_all[b] = np.mean(perm_mae)
            global_perm_mean_varying[b] = np.mean(perm_mae[is_varying_both]) if has_varying else np.nan

        mae_diff = sum_diff / n_permutations
        perm_mae_mean = obs_mae + mae_diff
        perm_mae_std = np.sqrt(np.maximum(sum_sq_diff / n_permutations - mae_diff ** 2, 0.0))
        p_values = (count_le + 1) / (n_permutations + 1)
        adj_p_all = false_discovery_control(p_values, method="bh")
        adj_p_varying = np.full(n_genes, np.nan, dtype=np.float64)
        if has_varying:
            adj_p_varying[is_varying_both] = false_discovery_control(p_values[is_varying_both], method="bh")

        lower_than_perm_mean = mae_diff > tol
        global_p_all = float((np.sum(global_perm_mean_all <= np.mean(obs_mae) + tol) + 1) / (n_permutations + 1))
        global_p_varying = (
            float((np.sum(global_perm_mean_varying <= np.mean(obs_mae[is_varying_both]) + tol) + 1) / (n_permutations + 1))
            if has_varying else np.nan
        )

        df_perm = pd.DataFrame({
            "Gene": [str(g) for g in gene_names],
            "Observed_MAE": obs_mae,
            "Permuted_MAE_Mean": perm_mae_mean,
            "Permuted_MAE_Std": perm_mae_std,
            "MAE_Diff": mae_diff,
            "P_Value": p_values,
            "Adjusted_P_Value_BH": adj_p_all,
            "Adjusted_P_Value_BH_Varying": adj_p_varying,
            "Is_Varying_Both": is_varying_both,
            "Lower_Than_Permuted_Mean": lower_than_perm_mean,
            "Significant_P05": p_values < 0.05,
            "Significant_P01": p_values < 0.01,
            "Significant_BH05": adj_p_all < 0.05,
            "Significant_BH05_Varying": np.where(is_varying_both, adj_p_varying < 0.05, False),
        })

        df_perm.to_csv(os.path.join(output_dir, f"mae_permutation_test_{mode}.csv"), index=False)

        sig_genes = df_perm[df_perm["Significant_P05"]].sort_values(
            by=["P_Value", "MAE_Diff"], ascending=[True, False]
        )["Gene"].tolist()
        with open(os.path.join(output_dir, f"mae_permutation_significant_genes_{mode}_p0.05.txt"), "w") as f:
            f.write("\n".join(sig_genes))

        _plot_pvalue_distribution(df_perm, mode, output_dir)
        _plot_mae_comparison(df_perm, mode, global_p_all, global_p_varying, output_dir)

        summary_lines.extend(_format_mode_summary(df_perm, mode, global_p_all, global_p_varying))
        results[mode] = df_perm

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(output_dir, "mae_permutation_summary.txt"), "w") as f:
        f.write(summary_text + "\n")
    print(summary_text)
    return results


_SCALE_INVARIANT_METRICS = (
    ("centered_mae", "Mean-Centered MAE", False),
    ("zscored_mae", "Z-Scored MAE", False),
    ("spearman", "Spearman Correlation", True),
)


def _draw_dist_panel(
    ax: plt.Axes,
    values: np.ndarray,
    edges: np.ndarray,
    title: str,
    xlabel: str,
    thresh_label: str,
    annot_text: str,
    show_uniform: bool = False,
) -> np.ndarray:
    """Draw a single histogram panel with 0.05 cutoff and return bin counts."""
    counts, _ = np.histogram(values, bins=edges)
    ax.hist(values, bins=edges, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.axvline(x=0.05, color="crimson", linestyle="--", linewidth=1.5, label=thresh_label)
    if show_uniform and len(values) > 0:
        ax.axhline(y=len(values) / (len(edges) - 1), color="gray", linestyle="--", linewidth=1.2, label="Uniform expectation")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of Genes")
    ax.set_xlim(0.0, 1.0)
    ax.legend(loc="upper right")
    ax.text(
        0.97, 0.78 if show_uniform else 0.85,
        annot_text,
        transform=ax.transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"),
        fontsize=8.5,
    )
    return counts


def _build_binned_altair_hist(bin_df: pd.DataFrame, x_title: str, chart_title: str) -> alt.Chart:
    """Build a 3-panel faceted pre-binned Altair histogram with a 0.05 threshold rule."""
    bars = alt.Chart(bin_df).mark_bar().encode(
        x=alt.X("BinStart:Q", bin="binned", title=x_title, scale=alt.Scale(domain=[0, 1])),
        x2="BinEnd:Q",
        y=alt.Y("Count:Q", title="Number of Genes"),
        tooltip=["Metric:N", "BinRange:N", "Count:Q"],
    ).properties(width=280, height=220)
    rule = alt.Chart(pd.DataFrame({"x": [0.05]})).mark_rule(color="crimson", strokeDash=[5, 5]).encode(x="x:Q")
    return alt.layer(bars, rule, data=bin_df).facet(
        column=alt.Column("Metric:N", title=None, sort=[m[1] for m in _SCALE_INVARIANT_METRICS])
    ).properties(title=chart_title).resolve_scale(y="independent")


def _plot_scale_invariant_pvalues(results: dict, pi1_map: dict, output_dir: str) -> None:
    """Plot 3-panel p-value, BH q-value, and combined 2x3 histograms (PNG and Altair HTML)."""
    edges = np.linspace(0.0, 1.0, 51)
    fig_p, axes_p = plt.subplots(1, 3, figsize=(18, 5))
    fig_q, axes_q = plt.subplots(1, 3, figsize=(18, 5))
    fig_both, axes_both = plt.subplots(2, 3, figsize=(18, 9.5))
    p_bin_rows = []
    q_bin_rows = []

    for col_idx, (metric_key, label, _) in enumerate(_SCALE_INVARIANT_METRICS):
        var_df = results[metric_key]
        var_df = var_df[var_df["Is_Varying_Both"]]
        p_vals = var_df["P_Value"].to_numpy()
        q_vals = var_df["Adjusted_P_Value_BH_Varying"].to_numpy()
        n_total = len(p_vals)

        n_p05 = int(var_df["Significant_P05"].sum())
        n_p01 = int(var_df["Significant_P01"].sum())
        n_bh05 = int(var_df["Significant_BH05_Varying"].sum())
        p_annot = (
            f"n = {n_total}\n"
            f"p < 0.05: {n_p05} ({100.0 * n_p05 / n_total:.1f}%)\n"
            f"p < 0.01: {n_p01} ({100.0 * n_p01 / n_total:.1f}%)\n"
            f"BH q < 0.05: {n_bh05} ({100.0 * n_bh05 / n_total:.1f}%)\n"
            f"Storey pi1: {pi1_map[metric_key]:.3f}"
        )

        n_q01 = int(np.sum(q_vals < 0.01))
        n_q10 = int(np.sum(q_vals < 0.10))
        q_annot = (
            f"n = {n_total}\n"
            f"BH q < 0.05: {n_bh05} ({100.0 * n_bh05 / n_total:.1f}%)\n"
            f"BH q < 0.01: {n_q01} ({100.0 * n_q01 / n_total:.1f}%)\n"
            f"BH q < 0.10: {n_q10} ({100.0 * n_q10 / n_total:.1f}%)\n"
            f"Median q: {np.median(q_vals):.3f}"
        )

        p_counts = _draw_dist_panel(
            axes_p[col_idx], p_vals, edges, f"{label} (Varying Genes)",
            "Permutation P-Value", "p = 0.05", p_annot, show_uniform=True,
        )
        q_counts = _draw_dist_panel(
            axes_q[col_idx], q_vals, edges, f"{label}: BH Q-Value (Varying Genes)",
            "BH-Adjusted Q-Value", "q = 0.05", q_annot, show_uniform=False,
        )
        _draw_dist_panel(
            axes_both[0, col_idx], p_vals, edges, f"{label}: Permutation P-Value",
            "Permutation P-Value", "p = 0.05", p_annot, show_uniform=True,
        )
        _draw_dist_panel(
            axes_both[1, col_idx], q_vals, edges, f"{label}: BH-Adjusted Q-Value",
            "BH-Adjusted Q-Value", "q = 0.05", q_annot, show_uniform=False,
        )

        for b_idx in range(len(p_counts)):
            bin_range = f"[{edges[b_idx]:.2f}, {edges[b_idx + 1]:.2f})"
            p_bin_rows.append({
                "Metric": label,
                "BinStart": float(edges[b_idx]),
                "BinEnd": float(edges[b_idx + 1]),
                "BinRange": bin_range,
                "Count": int(p_counts[b_idx]),
            })
            q_bin_rows.append({
                "Metric": label,
                "BinStart": float(edges[b_idx]),
                "BinEnd": float(edges[b_idx + 1]),
                "BinRange": bin_range,
                "Count": int(q_counts[b_idx]),
            })

    fig_p.tight_layout()
    fig_p.savefig(os.path.join(output_dir, "sample_permutation_scale_invariant_pvalue_dist.png"), dpi=150)
    plt.close(fig_p)

    fig_q.tight_layout()
    fig_q.savefig(os.path.join(output_dir, "sample_permutation_scale_invariant_qvalue_dist.png"), dpi=150)
    plt.close(fig_q)

    fig_both.tight_layout()
    fig_both.savefig(os.path.join(output_dir, "sample_permutation_scale_invariant_pvalue_and_qvalue_dist.png"), dpi=150)
    plt.close(fig_both)

    p_bin_df = pd.DataFrame(p_bin_rows)
    q_bin_df = pd.DataFrame(q_bin_rows)
    with alt.themes.enable("publishTheme"):
        p_chart = _build_binned_altair_hist(
            p_bin_df, "Permutation P-Value",
            "Sample-Shuffled Scale-Invariant Permutation P-Value Distributions (Varying Genes)",
        )
        p_chart.save(os.path.join(output_dir, "sample_permutation_scale_invariant_pvalue_dist.html"))

        q_chart = _build_binned_altair_hist(
            q_bin_df, "BH-Adjusted Q-Value",
            "Sample-Shuffled Scale-Invariant BH Q-Value Distributions (Varying Genes)",
        )
        q_chart.save(os.path.join(output_dir, "sample_permutation_scale_invariant_qvalue_dist.html"))

        both_chart = alt.vconcat(p_chart, q_chart).resolve_scale(y="independent")
        both_chart.save(os.path.join(output_dir, "sample_permutation_scale_invariant_pvalue_and_qvalue_dist.html"))


def _plot_scale_invariant_scatter(results: dict, output_dir: str) -> None:
    """Plot 3-panel scatter of Observed vs Permuted Mean across varying genes (PNG and Altair HTML)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for ax, (metric_key, label, higher_is_better) in zip(axes, _SCALE_INVARIANT_METRICS):
        var_df = results[metric_key]
        var_df = var_df[var_df["Is_Varying_Both"]]
        bh_mask = var_df["Significant_BH05_Varying"].to_numpy()
        p05_only_mask = var_df["Significant_P05"].to_numpy() & (~bh_mask)
        ns_mask = ~var_df["Significant_P05"].to_numpy()

        tiers = [
            (ns_mask, "slategray", 0.22, 6, f"p >= 0.05 (n={int(np.sum(ns_mask))})"),
            (p05_only_mask, "darkorange", 0.45, 8, f"p < 0.05 only (n={int(np.sum(p05_only_mask))})"),
            (bh_mask, "crimson", 0.70, 11, f"BH q < 0.05 (n={int(np.sum(bh_mask))})"),
        ]
        for mask, color, alpha, size, tier_label in tiers:
            sub = var_df[mask]
            ax.scatter(sub["Observed"], sub["Permuted_Mean"], color=color, alpha=alpha, s=size, label=tier_label)

        min_val = float(min(var_df["Observed"].min(), var_df["Permuted_Mean"].min()))
        max_val = float(max(var_df["Observed"].max(), var_df["Permuted_Mean"].max()))
        ax.plot([min_val, max_val], [min_val, max_val], color="black", linestyle="--", linewidth=1.2, label="y = x")
        better_note = "lower is better" if not higher_is_better else "higher is better"
        n_better = int(var_df["Better_Than_Permuted_Mean"].sum())
        ax.set_title(f"{label} ({better_note})\nBetter than permuted mean: {n_better}/{len(var_df)}")
        ax.set_xlabel(f"Observed {label}")
        ax.set_ylabel(f"Permuted Mean {label}")
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sample_permutation_scale_invariant_obs_vs_perm.png"), dpi=150)
    plt.close(fig)

    sig_domain = ["p >= 0.05", "p < 0.05 only", "BH q < 0.05"]
    sig_colors = ["slategray", "darkorange", "crimson"]
    panels = []
    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        for metric_key, label, higher_is_better in _SCALE_INVARIANT_METRICS:
            var_df = results[metric_key]
            var_df = var_df[var_df["Is_Varying_Both"]]
            bh_mask = var_df["Significant_BH05_Varying"].to_numpy()
            p05_mask = var_df["Significant_P05"].to_numpy()

            sig_tier = np.where(bh_mask, "BH q < 0.05", np.where(p05_mask, "p < 0.05 only", "p >= 0.05"))
            draw_order = np.where(bh_mask, 2, np.where(p05_mask, 1, 0))
            plot_df = pd.DataFrame({
                "Gene": var_df["Gene"].astype(str).to_numpy(),
                "Observed": np.round(var_df["Observed"].to_numpy(), 5),
                "Permuted_Mean": np.round(var_df["Permuted_Mean"].to_numpy(), 5),
                "P_Value": var_df["P_Value"].to_numpy(),
                "BH_q": var_df["Adjusted_P_Value_BH_Varying"].to_numpy(),
                "Significance": sig_tier,
                "DrawOrder": draw_order,
            })

            min_val = float(min(plot_df["Observed"].min(), plot_df["Permuted_Mean"].min()))
            max_val = float(max(plot_df["Observed"].max(), plot_df["Permuted_Mean"].max()))
            better_note = "lower is better" if not higher_is_better else "higher is better"
            n_better = int(var_df["Better_Than_Permuted_Mean"].sum())
            n_p05 = int(np.sum(p05_mask))
            n_bh05 = int(np.sum(bh_mask))

            scatter = alt.Chart(plot_df).mark_circle().encode(
                x=alt.X("Observed:Q", title=f"Observed {label}"),
                y=alt.Y("Permuted_Mean:Q", title=f"Permuted Mean {label}"),
                color=alt.Color(
                    "Significance:N",
                    scale=alt.Scale(domain=sig_domain, range=sig_colors),
                    legend=alt.Legend(title="Significance"),
                ),
                opacity=alt.Opacity(
                    "Significance:N",
                    scale=alt.Scale(domain=sig_domain, range=[0.25, 0.55, 0.78]),
                    legend=None,
                ),
                size=alt.Size(
                    "Significance:N",
                    scale=alt.Scale(domain=sig_domain, range=[16, 24, 34]),
                    legend=None,
                ),
                order=alt.Order("DrawOrder:Q", sort="ascending"),
                tooltip=[
                    alt.Tooltip("Gene:N", title="Gene"),
                    alt.Tooltip("Observed:Q", title="Observed", format=".4f"),
                    alt.Tooltip("Permuted_Mean:Q", title="Permuted Mean", format=".4f"),
                    alt.Tooltip("P_Value:Q", title="P-Value", format=".4g"),
                    alt.Tooltip("BH_q:Q", title="BH q-value", format=".4g"),
                    alt.Tooltip("Significance:N", title="Tier"),
                ],
            ).interactive()

            diag_df = pd.DataFrame({"x": [min_val, max_val], "y": [min_val, max_val]})
            diag = alt.Chart(diag_df).mark_line(
                color="black", strokeDash=[5, 5], strokeWidth=1.2
            ).encode(x="x:Q", y="y:Q")

            panel = alt.layer(scatter, diag).properties(
                width=340,
                height=320,
                title=alt.TitleParams(
                    text=f"{label} ({better_note})",
                    subtitle=f"Better than permuted mean: {n_better}/{len(var_df)} | p<0.05: {n_p05} | BH q<0.05: {n_bh05}",
                ),
            )
            panel.save(os.path.join(output_dir, f"sample_permutation_{metric_key}_obs_vs_perm.html"))
            panels.append(panel)

        combined = alt.hconcat(*panels).resolve_scale(x="independent", y="independent")
        combined.save(os.path.join(output_dir, "sample_permutation_scale_invariant_obs_vs_perm.html"))


def run_scale_invariant_sample_permutation_test(
    gt_df: pd.DataFrame,
    pred: np.ndarray,
    gene_names: list[str],
    output_dir: str,
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Run sample-shuffled permutation tests on Mean-Centered MAE, Z-Scored MAE, and Spearman.

    Args:
        gt_df (pd.DataFrame): Aligned ground truth expression matrix (samples x genes).
        pred (np.ndarray): Aligned predicted expression matrix (samples x genes).
        gene_names (list[str]): Ordered gene symbols matching columns of gt_df and pred.
        output_dir (str): Directory to save CSVs, gene lists, plots, and summary text.
        n_permutations (int): Number of random sample permutations.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Mapping from metric key to its full results DataFrame.
    """
    os.makedirs(output_dir, exist_ok=True)
    gt_arr = np.ascontiguousarray(gt_df.to_numpy(dtype=np.float64))
    pred_arr = np.ascontiguousarray(pred, dtype=np.float64)
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch between ground truth {gt_arr.shape} and predictions {pred_arr.shape}")
    n_samples, n_genes = gt_arr.shape
    if len(gene_names) != n_genes:
        raise ValueError(f"Gene count mismatch: len(gene_names)={len(gene_names)} vs n_genes={n_genes}")

    gt_std = np.std(gt_arr, axis=0)
    pred_std = np.std(pred_arr, axis=0)
    is_varying_both = (gt_std > 1e-12) & (pred_std > 1e-12)
    n_varying = int(np.sum(is_varying_both))
    if n_varying == 0:
        raise ValueError("No genes have non-zero variance in both ground truth and predictions.")

    gt_v = gt_arr[:, is_varying_both]
    pred_v = pred_arr[:, is_varying_both]

    gt_c = gt_v - np.mean(gt_v, axis=0, keepdims=True)
    pred_c = pred_v - np.mean(pred_v, axis=0, keepdims=True)
    obs_c_mae = np.mean(np.abs(gt_c - pred_c), axis=0)

    gt_z = gt_c / np.std(gt_v, axis=0, keepdims=True)
    pred_z = pred_c / np.std(pred_v, axis=0, keepdims=True)
    obs_z_mae = np.mean(np.abs(gt_z - pred_z), axis=0)

    gt_r = rankdata(gt_v, axis=0)
    pred_r = rankdata(pred_v, axis=0)
    gt_rn = gt_r - np.mean(gt_r, axis=0, keepdims=True)
    gt_rn /= np.linalg.norm(gt_rn, axis=0, keepdims=True)
    pred_rn = pred_r - np.mean(pred_r, axis=0, keepdims=True)
    pred_rn /= np.linalg.norm(pred_rn, axis=0, keepdims=True)
    obs_rho = np.sum(gt_rn * pred_rn, axis=0)

    obs_map = {
        "centered_mae": obs_c_mae,
        "zscored_mae": obs_z_mae,
        "spearman": obs_rho,
    }

    accum = {
        key: {
            "count_extreme": np.zeros(n_varying, dtype=np.int64),
            "sum_imp": np.zeros(n_varying, dtype=np.float64),
            "sum_sq_imp": np.zeros(n_varying, dtype=np.float64),
            "global_perm": np.empty(n_permutations, dtype=np.float64),
        }
        for key, _, _ in _SCALE_INVARIANT_METRICS
    }

    rng = np.random.default_rng(seed)
    tol = 1e-12
    for b in range(n_permutations):
        perm = rng.permutation(n_samples)
        perm_vals = {
            "centered_mae": np.mean(np.abs(gt_c - pred_c[perm, :]), axis=0),
            "zscored_mae": np.mean(np.abs(gt_z - pred_z[perm, :]), axis=0),
            "spearman": np.sum(gt_rn * pred_rn[perm, :], axis=0),
        }
        for key, _, higher_is_better in _SCALE_INVARIANT_METRICS:
            p_val = perm_vals[key]
            o_val = obs_map[key]
            imp = (o_val - p_val) if higher_is_better else (p_val - o_val)
            accum[key]["count_extreme"] += (imp <= tol)
            imp_clean = np.where(np.abs(imp) <= tol, 0.0, imp)
            accum[key]["sum_imp"] += imp_clean
            accum[key]["sum_sq_imp"] += imp_clean * imp_clean
            accum[key]["global_perm"][b] = float(np.mean(p_val))

    centered_full_obs = np.mean(
        np.abs((gt_arr - np.mean(gt_arr, axis=0, keepdims=True)) - (pred_arr - np.mean(pred_arr, axis=0, keepdims=True))),
        axis=0,
    )

    results = {}
    pi1_map = {}
    summary_lines = [
        "======================================== SCALE-INVARIANT SAMPLE PERMUTATION TEST ========================================",
        f"n_samples = {n_samples}, n_genes = {n_genes}, n_varying_both = {n_varying}",
        f"n_permutations = {n_permutations}, seed = {seed}",
    ]

    gene_str = [str(g) for g in gene_names]
    combined_data = {"Gene": gene_str, "Is_Varying_Both": is_varying_both}

    for key, label, higher_is_better in _SCALE_INVARIANT_METRICS:
        acc = accum[key]
        obs_v = obs_map[key]
        p_vals_v = (acc["count_extreme"] + 1) / (n_permutations + 1)
        adj_p_v = false_discovery_control(p_vals_v, method="bh")
        mean_imp_v = acc["sum_imp"] / n_permutations
        perm_mean_v = (obs_v - mean_imp_v) if higher_is_better else (obs_v + mean_imp_v)
        perm_std_v = np.sqrt(np.maximum(acc["sum_sq_imp"] / n_permutations - mean_imp_v ** 2, 0.0))
        better_v = mean_imp_v > tol

        pi0_hat = min(1.0, float(np.mean(p_vals_v > 0.5)) / 0.5)
        pi1_hat = max(0.0, 1.0 - pi0_hat)
        pi1_map[key] = pi1_hat

        obs_global = float(np.mean(obs_v))
        if higher_is_better:
            global_p = float((np.sum(acc["global_perm"] >= obs_global - tol) + 1) / (n_permutations + 1))
        else:
            global_p = float((np.sum(acc["global_perm"] <= obs_global + tol) + 1) / (n_permutations + 1))

        if key == "centered_mae":
            obs_full = centered_full_obs.copy()
            perm_mean_full = centered_full_obs.copy()
            perm_std_full = np.zeros(n_genes, dtype=np.float64)
            imp_full = np.zeros(n_genes, dtype=np.float64)
        else:
            obs_full = np.full(n_genes, np.nan, dtype=np.float64)
            perm_mean_full = np.full(n_genes, np.nan, dtype=np.float64)
            perm_std_full = np.full(n_genes, np.nan, dtype=np.float64)
            imp_full = np.full(n_genes, np.nan, dtype=np.float64)

        obs_full[is_varying_both] = obs_v
        perm_mean_full[is_varying_both] = perm_mean_v
        perm_std_full[is_varying_both] = perm_std_v
        imp_full[is_varying_both] = mean_imp_v

        p_full = np.ones(n_genes, dtype=np.float64)
        p_full[is_varying_both] = p_vals_v
        adj_p_all = false_discovery_control(p_full, method="bh")
        adj_p_var_full = np.full(n_genes, np.nan, dtype=np.float64)
        adj_p_var_full[is_varying_both] = adj_p_v

        better_full = np.zeros(n_genes, dtype=bool)
        better_full[is_varying_both] = better_v
        sig_p05_full = p_full < 0.05
        sig_p01_full = p_full < 0.01
        sig_bh_all_full = adj_p_all < 0.05
        sig_bh_var_full = np.zeros(n_genes, dtype=bool)
        sig_bh_var_full[is_varying_both] = adj_p_v < 0.05

        df_metric = pd.DataFrame({
            "Gene": gene_str,
            "Observed": obs_full,
            "Permuted_Mean": perm_mean_full,
            "Permuted_Std": perm_std_full,
            "Improvement": imp_full,
            "P_Value": p_full,
            "Adjusted_P_Value_BH_All": adj_p_all,
            "Adjusted_P_Value_BH_Varying": adj_p_var_full,
            "Is_Varying_Both": is_varying_both,
            "Better_Than_Permuted_Mean": better_full,
            "Significant_P05": sig_p05_full,
            "Significant_P01": sig_p01_full,
            "Significant_BH05_All": sig_bh_all_full,
            "Significant_BH05_Varying": sig_bh_var_full,
        })
        df_metric.to_csv(os.path.join(output_dir, f"sample_permutation_{key}.csv"), index=False)

        var_only = df_metric[df_metric["Is_Varying_Both"]]
        sig_bh_genes = var_only[var_only["Significant_BH05_Varying"]].sort_values(
            by=["P_Value", "Improvement"], ascending=[True, False]
        )["Gene"].tolist()
        with open(os.path.join(output_dir, f"sample_permutation_{key}_sig_bh0.05.txt"), "w") as f:
            f.write("\n".join(sig_bh_genes))

        sig_p05_genes = var_only[var_only["Significant_P05"]].sort_values(
            by=["P_Value", "Improvement"], ascending=[True, False]
        )["Gene"].tolist()
        with open(os.path.join(output_dir, f"sample_permutation_{key}_sig_p0.05.txt"), "w") as f:
            f.write("\n".join(sig_p05_genes))

        results[key] = df_metric
        combined_data[f"{key}_Observed"] = obs_full
        combined_data[f"{key}_Permuted_Mean"] = perm_mean_full
        combined_data[f"{key}_P_Value"] = p_full
        combined_data[f"{key}_Adjusted_P_Value_BH_Varying"] = adj_p_var_full

        n_testable = int(np.sum(perm_std_v > tol))
        n_better = int(np.sum(better_v))
        n_p05 = int(np.sum(p_vals_v < 0.05))
        n_p01 = int(np.sum(p_vals_v < 0.01))
        n_bh_var = int(np.sum(adj_p_v < 0.05))
        n_bh_all = int(np.sum(sig_bh_all_full))
        pcts = np.percentile(p_vals_v, [0, 5, 25, 50, 75, 95, 100])
        top_df = var_only.sort_values(by=["P_Value", "Improvement"], ascending=[True, False]).head(15)
        top_str = ", ".join(
            f"{row.Gene} (obs={row.Observed:.3f}, p={row.P_Value:.4g}, q={row.Adjusted_P_Value_BH_Varying:.4g})"
            for row in top_df.itertuples(index=False)
        )
        summary_lines.extend([
            f"--- Metric: {label} ({key}) ---",
            f"  Varying genes: n = {n_varying}, testable (Permuted_Std > 1e-12) = {n_testable}",
            f"  Observed:      mean = {np.mean(obs_v):.6f}, median = {np.median(obs_v):.6f}",
            f"  Permuted Mean: mean = {np.mean(perm_mean_v):.6f}, median = {np.median(perm_mean_v):.6f}",
            f"  Global mean permutation p-value (varying): {global_p:.6g}",
            f"  Better than permuted mean: {n_better} / {n_varying} ({100.0 * n_better / n_varying:.2f}%)",
            f"  p < 0.05:                  {n_p05} / {n_varying} ({100.0 * n_p05 / n_varying:.2f}%)",
            f"  p < 0.01:                  {n_p01} / {n_varying} ({100.0 * n_p01 / n_varying:.2f}%)",
            f"  BH q < 0.05 (varying):     {n_bh_var} / {n_varying} ({100.0 * n_bh_var / n_varying:.2f}%)",
            f"  BH q < 0.05 (all {n_genes}): {n_bh_all} / {n_genes} ({100.0 * n_bh_all / n_genes:.2f}%)",
            f"  Storey pi1 (lambda=0.5):   {pi1_hat:.4f} (~{int(round(pi1_hat * n_varying))} estimated non-null genes)",
            (
                "  P-value percentiles (min, p5, p25, p50, p75, p95, max): "
                f"{pcts[0]:.6g}, {pcts[1]:.6g}, {pcts[2]:.6g}, {pcts[3]:.6g}, {pcts[4]:.6g}, {pcts[5]:.6g}, {pcts[6]:.6g}"
            ),
            f"  Top 15 genes: {top_str}",
        ])

    p05_sets = {k: set(results[k].loc[results[k]["Significant_P05"], "Gene"]) for k, _, _ in _SCALE_INVARIANT_METRICS}
    bh_sets = {k: set(results[k].loc[results[k]["Significant_BH05_Varying"], "Gene"]) for k, _, _ in _SCALE_INVARIANT_METRICS}
    all3_p05 = p05_sets["centered_mae"] & p05_sets["zscored_mae"] & p05_sets["spearman"]
    all3_bh05 = bh_sets["centered_mae"] & bh_sets["zscored_mae"] & bh_sets["spearman"]
    combined_data["Significant_All3_P05"] = [g in all3_p05 for g in gene_str]
    combined_data["Significant_All3_BH05_Varying"] = [g in all3_bh05 for g in gene_str]
    pd.DataFrame(combined_data).to_csv(
        os.path.join(output_dir, "sample_permutation_scale_invariant_combined.csv"), index=False
    )

    summary_lines.extend([
        "--- Overlaps Across Metrics (Varying Genes) ---",
        f"  p < 0.05:    centered & zscored = {len(p05_sets['centered_mae'] & p05_sets['zscored_mae'])}, "
        f"centered & spearman = {len(p05_sets['centered_mae'] & p05_sets['spearman'])}, "
        f"zscored & spearman = {len(p05_sets['zscored_mae'] & p05_sets['spearman'])}, "
        f"all 3 = {len(all3_p05)}",
        f"  BH q < 0.05: centered & zscored = {len(bh_sets['centered_mae'] & bh_sets['zscored_mae'])}, "
        f"centered & spearman = {len(bh_sets['centered_mae'] & bh_sets['spearman'])}, "
        f"zscored & spearman = {len(bh_sets['zscored_mae'] & bh_sets['spearman'])}, "
        f"all 3 = {len(all3_bh05)}",
    ])

    _plot_scale_invariant_pvalues(results, pi1_map, output_dir)
    _plot_scale_invariant_scatter(results, output_dir)

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(output_dir, "sample_permutation_scale_invariant_summary.txt"), "w") as f:
        f.write(summary_text + "\n")
    print(summary_text)
    return results


def _exact_expected_random_gene_abs_error(gt_arr: np.ndarray, pred_arr: np.ndarray) -> np.ndarray:
    """Compute exact leave-one-out expected random-gene MAE per (sample, gene) in O(N*M*log M)."""
    n_samples, n_genes = gt_arr.shape
    expected = np.empty((n_samples, n_genes), dtype=np.float64)
    for i in range(n_samples):
        p_sorted = np.sort(pred_arr[i])
        prefix = np.concatenate(([0.0], np.cumsum(p_sorted)))
        total = prefix[-1]
        g = gt_arr[i]
        r = np.searchsorted(p_sorted, g, side="right")
        sum_all = (r * g - prefix[r]) + ((total - prefix[r]) - (n_genes - r) * g)
        expected[i] = (sum_all - np.abs(g - pred_arr[i])) / (n_genes - 1)
    return expected


def _paired_wilcoxon_greater_per_gene(diffs: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Run one-sided paired Wilcoxon signed-rank test (diff > 0) per gene column."""
    n_genes = diffs.shape[1]
    p_vals = np.ones(n_genes, dtype=np.float64)
    for j in range(n_genes):
        d = np.where(np.abs(diffs[:, j]) <= tol, 0.0, diffs[:, j])
        if np.any(d != 0.0):
            p_vals[j] = float(wilcoxon(d, alternative="greater").pvalue)
    return p_vals


def _vectorized_per_gene_spearman(gt_arr: np.ndarray, pred_arr: np.ndarray) -> np.ndarray:
    """Compute per-gene Spearman correlation across samples, returning NaN for constant genes."""
    n_genes = gt_arr.shape[1]
    valid = (np.std(gt_arr, axis=0) > 1e-12) & (np.std(pred_arr, axis=0) > 1e-12)
    rho = np.full(n_genes, np.nan, dtype=np.float64)
    if not np.any(valid):
        return rho
    gt_r = rankdata(gt_arr[:, valid], axis=0)
    pred_r = rankdata(pred_arr[:, valid], axis=0)
    gt_rn = gt_r - np.mean(gt_r, axis=0, keepdims=True)
    gt_rn /= np.linalg.norm(gt_rn, axis=0, keepdims=True)
    pred_rn = pred_r - np.mean(pred_r, axis=0, keepdims=True)
    pred_rn /= np.linalg.norm(pred_rn, axis=0, keepdims=True)
    rho[valid] = np.sum(gt_rn * pred_rn, axis=0)
    return rho


def _save_low_varying_altair(
    df_gene: pd.DataFrame,
    gt_mean: np.ndarray,
    pred_mean: np.ndarray,
    zero_pred: np.ndarray,
    mwu_p: float,
    output_dir: str,
) -> None:
    """Save individual and combined 2x2 interactive Altair HTML charts for low-varying & detection results."""
    low_df = df_gene[df_gene["Variance_Group"] == "Low_Var_Expressed"]
    high_df = df_gene[df_gene["Variance_Group"] == "High_Var_Expressed"]
    r_low, _ = spearmanr(low_df["GT_Mean"], low_df["Pred_Mean"])
    r_high, _ = spearmanr(high_df["GT_Mean"], high_df["Pred_Mean"])

    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        # Panel 1: Boxplot of GT_Mean for Pred > 0 vs Pred == 0
        det_alt_df = pd.DataFrame({
            "Prediction": np.where(zero_pred, "Pred == 0", "Pred > 0"),
            "GT_Mean": np.round(gt_mean, 4),
        })
        p1 = alt.Chart(det_alt_df).mark_boxplot(size=55).encode(
            x=alt.X("Prediction:N", sort=["Pred > 0", "Pred == 0"], title=None),
            y=alt.Y("GT_Mean:Q", title="Mean GT log2(CPM+1)"),
            color=alt.Color(
                "Prediction:N",
                scale=alt.Scale(domain=["Pred > 0", "Pred == 0"], range=["steelblue", "slategray"]),
                legend=None,
            ),
        ).properties(
            width=360,
            height=290,
            title=alt.TitleParams(
                text="Ground-Truth Expression by Predicted Zero vs Non-Zero",
                subtitle=(
                    f"Pred==0 (n={int(np.sum(zero_pred))}, med={np.median(gt_mean[zero_pred]):.2f}) | "
                    f"Pred>0 (n={int(np.sum(~zero_pred))}, med={np.median(gt_mean[~zero_pred]):.2f}) | "
                    f"MWU p={mwu_p:.2e}"
                ),
            ),
        )
        p1.save(os.path.join(output_dir, "low_varying_gt_by_pred_zero.html"))

        # Panel 2: ROC curves across GT expression thresholds
        roc_rows = []
        roc_labels = []
        roc_palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for thresh in (0.0, 1.0, 2.0, 4.0):
            y_true = (gt_mean > thresh).astype(int)
            fpr, tpr, _ = roc_curve(y_true, pred_mean)
            auc_val = float(roc_auc_score(y_true, pred_mean))
            if len(fpr) > 300:
                idx = np.unique(np.round(np.linspace(0, len(fpr) - 1, 300)).astype(int))
                fpr, tpr = fpr[idx], tpr[idx]
            curve_label = f"GT_Mean > {thresh:.1f} (AUROC={auc_val:.3f})"
            roc_labels.append(curve_label)
            for f_val, t_val in zip(fpr, tpr):
                roc_rows.append({
                    "Curve": curve_label,
                    "FPR": round(float(f_val), 5),
                    "TPR": round(float(t_val), 5),
                    "AUROC": round(auc_val, 4),
                })
        roc_df = pd.DataFrame(roc_rows)
        roc_lines = alt.Chart(roc_df).mark_line(strokeWidth=2).encode(
            x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("TPR:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Curve:N", scale=alt.Scale(domain=roc_labels, range=roc_palette), legend=alt.Legend(title="Threshold")),
            tooltip=[
                alt.Tooltip("Curve:N", title="Curve"),
                alt.Tooltip("FPR:Q", title="FPR", format=".4f"),
                alt.Tooltip("TPR:Q", title="TPR", format=".4f"),
                alt.Tooltip("AUROC:Q", title="AUROC", format=".4f"),
            ],
        ).interactive()
        diag_roc = alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})).mark_line(
            color="black", strokeDash=[5, 5], strokeWidth=1.0
        ).encode(x="x:Q", y="y:Q")
        p2 = alt.layer(roc_lines, diag_roc).properties(
            width=360,
            height=290,
            title=alt.TitleParams(
                text="Binary Expression Detection ROC Curves (Pred_Mean)",
                subtitle="Dashed diagonal = Random baseline (AUROC=0.500)",
            ),
        )
        p2.save(os.path.join(output_dir, "low_varying_binary_roc.html"))

        # Panel 3: Scatter GT_Mean vs Pred_Mean for Low-Var vs High-Var Expressed
        low_label = f"Low-Var Expr (n={len(low_df)}, rho={r_low:.3f})"
        high_label = f"High-Var Expr (n={len(high_df)}, rho={r_high:.3f})"
        expr_df = pd.concat([
            low_df.assign(Group=low_label),
            high_df.assign(Group=high_label),
        ], ignore_index=True)
        scatter_df = pd.DataFrame({
            "Gene": expr_df["Gene"].astype(str).to_numpy(),
            "Group": expr_df["Group"].to_numpy(),
            "GT_Mean": np.round(expr_df["GT_Mean"].to_numpy(), 4),
            "Pred_Mean": np.round(expr_df["Pred_Mean"].to_numpy(), 4),
            "GT_Std": np.round(expr_df["GT_Std"].to_numpy(), 4),
            "Observed_MAE": np.round(expr_df["Observed_MAE"].to_numpy(), 4),
            "Expected_Null_MAE": np.round(expr_df["Expected_Null_MAE"].to_numpy(), 4),
            "Paired_Wilcoxon_P": expr_df["Paired_Wilcoxon_P"].to_numpy(),
            "BH_q_Group": expr_df["Paired_Wilcoxon_BH_Group"].to_numpy(),
        })
        max_val = float(max(df_gene["GT_Mean"].max(), df_gene["Pred_Mean"].max()))
        scatter_expr = alt.Chart(scatter_df).mark_circle(opacity=0.3, size=16).encode(
            x=alt.X("GT_Mean:Q", title="Mean GT Expression"),
            y=alt.Y("Pred_Mean:Q", title="Mean Predicted Expression"),
            color=alt.Color(
                "Group:N",
                scale=alt.Scale(domain=[low_label, high_label], range=["steelblue", "darkorange"]),
                legend=alt.Legend(title="Variance Group"),
            ),
            tooltip=[
                alt.Tooltip("Gene:N", title="Gene"),
                alt.Tooltip("Group:N", title="Group"),
                alt.Tooltip("GT_Mean:Q", title="GT Mean", format=".4f"),
                alt.Tooltip("Pred_Mean:Q", title="Pred Mean", format=".4f"),
                alt.Tooltip("GT_Std:Q", title="GT Std", format=".4f"),
                alt.Tooltip("Observed_MAE:Q", title="Observed MAE", format=".4f"),
                alt.Tooltip("Expected_Null_MAE:Q", title="Expected Null MAE", format=".4f"),
                alt.Tooltip("Paired_Wilcoxon_P:Q", title="Wilcoxon P", format=".4g"),
                alt.Tooltip("BH_q_Group:Q", title="BH q (Group)", format=".4g"),
            ],
        ).interactive()
        diag_expr = alt.Chart(pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})).mark_line(
            color="black", strokeDash=[5, 5], strokeWidth=1.0
        ).encode(x="x:Q", y="y:Q")
        p3 = alt.layer(scatter_expr, diag_expr).properties(
            width=360,
            height=290,
            title="Mean Expression: GT vs Predicted (Expressed Genes GT_Mean > 1)",
        )
        p3.save(os.path.join(output_dir, "low_varying_gt_vs_pred_scatter.html"))

        # Panel 4: Overlaid pre-binned Paired Wilcoxon P-Value histogram
        edges = np.linspace(0.0, 1.0, 41)
        low_hist_label = f"Low-Var Expr (BH<0.05: {int(low_df['Significant_BH05_Group'].sum())}/{len(low_df)})"
        high_hist_label = f"High-Var Expr (BH<0.05: {int(high_df['Significant_BH05_Group'].sum())}/{len(high_df)})"
        hist_rows = []
        for grp_label, vals in (
            (low_hist_label, low_df["Paired_Wilcoxon_P"].to_numpy()),
            (high_hist_label, high_df["Paired_Wilcoxon_P"].to_numpy()),
        ):
            counts, _ = np.histogram(vals, bins=edges)
            for b_idx in range(len(counts)):
                hist_rows.append({
                    "Group": grp_label,
                    "BinStart": float(edges[b_idx]),
                    "BinEnd": float(edges[b_idx + 1]),
                    "BinRange": f"[{edges[b_idx]:.3f}, {edges[b_idx + 1]:.3f})",
                    "Count": int(counts[b_idx]),
                })
        hist_df = pd.DataFrame(hist_rows)
        hist_bars = alt.Chart(hist_df).mark_bar(opacity=0.55).encode(
            x=alt.X("BinStart:Q", bin="binned", title="Paired Wilcoxon P-Value", scale=alt.Scale(domain=[0, 1])),
            x2="BinEnd:Q",
            y=alt.Y("Count:Q", stack=None, title="Number of Genes"),
            color=alt.Color(
                "Group:N",
                scale=alt.Scale(domain=[low_hist_label, high_hist_label], range=["steelblue", "darkorange"]),
                legend=alt.Legend(title="Variance Group"),
            ),
            tooltip=["Group:N", "BinRange:N", "Count:Q"],
        )
        rule_p05 = alt.Chart(pd.DataFrame({"x": [0.05]})).mark_rule(
            color="crimson", strokeDash=[5, 5], strokeWidth=1.4
        ).encode(x="x:Q")
        p4 = alt.layer(hist_bars, rule_p05).properties(
            width=360,
            height=290,
            title=alt.TitleParams(
                text="Paired Wilcoxon P-Values (Observed < Expected Random-Gene Error)",
                subtitle="Red dashed line = p = 0.05",
            ),
        )
        p4.save(os.path.join(output_dir, "low_varying_wilcoxon_pvalues.html"))

        row1 = alt.hconcat(p1, p2).resolve_scale(color="independent", x="independent", y="independent")
        row2 = alt.hconcat(p3, p4).resolve_scale(color="independent", x="independent", y="independent")
        combined = alt.vconcat(row1, row2).resolve_scale(color="independent", x="independent", y="independent")
        combined.save(os.path.join(output_dir, "low_varying_and_binary_detection.html"))


def _plot_low_varying_and_detection(
    df_gene: pd.DataFrame,
    gt_mean: np.ndarray,
    pred_mean: np.ndarray,
    zero_pred: np.ndarray,
    mwu_p: float,
    output_dir: str,
) -> None:
    """Plot 2x2 summary of binary expression detection and low-varying gene accuracy (PNG and Altair HTML)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # (0, 0) Violin/box of GT_Mean for Pred=0 vs Pred>0
    det_df = pd.DataFrame({
        "Prediction": np.where(zero_pred, "Pred == 0", "Pred > 0"),
        "GT_Mean": gt_mean,
    })
    sns.violinplot(data=det_df, x="Prediction", y="GT_Mean", ax=axes[0, 0], inner="box")
    axes[0, 0].set_title("Ground-Truth Expression by Predicted Zero vs Non-Zero")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Mean GT log2(CPM+1)")
    axes[0, 0].text(
        0.97, 0.95,
        (
            f"Pred==0 (n={int(np.sum(zero_pred))}): med={np.median(gt_mean[zero_pred]):.2f}\n"
            f"Pred>0  (n={int(np.sum(~zero_pred))}): med={np.median(gt_mean[~zero_pred]):.2f}\n"
            f"MWU p = {mwu_p:.2e}"
        ),
        transform=axes[0, 0].transAxes,
        ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"),
        fontsize=9,
    )

    # (0, 1) ROC curves across GT expression thresholds
    for thresh in (0.0, 1.0, 2.0, 4.0):
        y_true = (gt_mean > thresh).astype(int)
        fpr, tpr, _ = roc_curve(y_true, pred_mean)
        auc_val = roc_auc_score(y_true, pred_mean)
        axes[0, 1].plot(fpr, tpr, linewidth=1.8, label=f"GT_Mean > {thresh:.1f} (AUROC={auc_val:.3f})")
    axes[0, 1].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="Random (0.500)")
    axes[0, 1].set_title("Binary Expression Detection ROC Curves (Pred_Mean)")
    axes[0, 1].set_xlabel("False Positive Rate")
    axes[0, 1].set_ylabel("True Positive Rate")
    axes[0, 1].legend(loc="lower right", fontsize=8.5)

    # (1, 0) Scatter GT_Mean vs Pred_Mean for Low-Var vs High-Var Expressed
    low_df = df_gene[df_gene["Variance_Group"] == "Low_Var_Expressed"]
    high_df = df_gene[df_gene["Variance_Group"] == "High_Var_Expressed"]
    r_low, p_low = spearmanr(low_df["GT_Mean"], low_df["Pred_Mean"])
    r_high, p_high = spearmanr(high_df["GT_Mean"], high_df["Pred_Mean"])
    axes[1, 0].scatter(low_df["GT_Mean"], low_df["Pred_Mean"], alpha=0.25, s=7, color="steelblue", label=f"Low-Var Expr (n={len(low_df)}, rho={r_low:.3f})")
    axes[1, 0].scatter(high_df["GT_Mean"], high_df["Pred_Mean"], alpha=0.25, s=7, color="darkorange", label=f"High-Var Expr (n={len(high_df)}, rho={r_high:.3f})")
    max_val = float(max(df_gene["GT_Mean"].max(), df_gene["Pred_Mean"].max()))
    axes[1, 0].plot([0, max_val], [0, max_val], color="black", linestyle="--", linewidth=1.0)
    axes[1, 0].set_title("Mean Expression: GT vs Predicted (Expressed Genes GT_Mean > 1)")
    axes[1, 0].set_xlabel("Mean GT Expression")
    axes[1, 0].set_ylabel("Mean Predicted Expression")
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    # (1, 1) Paired Wilcoxon p-value histogram vs exact expected null MAE
    edges = np.linspace(0.0, 1.0, 41)
    axes[1, 1].hist(low_df["Paired_Wilcoxon_P"], bins=edges, alpha=0.6, color="steelblue", label=f"Low-Var Expr (BH<0.05: {int(low_df['Significant_BH05_Group'].sum())}/{len(low_df)})")
    axes[1, 1].hist(high_df["Paired_Wilcoxon_P"], bins=edges, alpha=0.5, color="darkorange", label=f"High-Var Expr (BH<0.05: {int(high_df['Significant_BH05_Group'].sum())}/{len(high_df)})")
    axes[1, 1].axvline(x=0.05, color="crimson", linestyle="--", linewidth=1.4, label="p = 0.05")
    axes[1, 1].set_title("Paired Wilcoxon P-Values (Observed < Expected Random-Gene Error)")
    axes[1, 1].set_xlabel("Paired Wilcoxon P-Value")
    axes[1, 1].set_ylabel("Number of Genes")
    axes[1, 1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "low_varying_and_binary_detection.png"), dpi=150)
    plt.close(fig)

    _save_low_varying_altair(df_gene, gt_mean, pred_mean, zero_pred, mwu_p, output_dir)


def run_low_varying_and_detection_evaluation(
    gt_df: pd.DataFrame,
    pred: np.ndarray,
    gene_names: list[str],
    output_dir: str,
    n_permutations: int = 10000,
    seed: int = 42,
) -> tuple[dict, list[str]]:
    """Evaluate binary expression detection and level accuracy of low-varying genes.

    Args:
        gt_df (pd.DataFrame): Aligned ground truth expression matrix (samples x genes).
        pred (np.ndarray): Aligned predicted expression matrix (samples x genes).
        gene_names (list[str]): Ordered gene symbols matching columns of gt_df and pred.
        output_dir (str): Directory to save CSVs, gene lists, and plots.
        n_permutations (int): Permutations for within-subset gene-shuffled MAE test.
        seed (int): Random seed for within-subset permutation tests.

    Returns:
        tuple[dict, list[str]]: Result DataFrames dictionary and formatted summary lines.
    """
    os.makedirs(output_dir, exist_ok=True)
    gt_arr = np.ascontiguousarray(gt_df.to_numpy(dtype=np.float64))
    pred_arr = np.ascontiguousarray(pred, dtype=np.float64)
    if gt_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch between ground truth {gt_arr.shape} and predictions {pred_arr.shape}")
    n_samples, n_genes = gt_arr.shape

    gt_mean = np.mean(gt_arr, axis=0)
    gt_std = np.std(gt_arr, axis=0)
    pred_mean = np.mean(pred_arr, axis=0)
    pred_std = np.std(pred_arr, axis=0)

    zero_pred = (np.sum(np.abs(pred_arr), axis=0) <= 1e-12) | (pred_std <= 1e-12)
    zero_gt = gt_std <= 1e-12
    det_category = np.where(
        zero_pred & zero_gt, "Both_Zero",
        np.where(
            zero_pred & (~zero_gt), "Pred_Zero_GT_Pos",
            np.where((~zero_pred) & zero_gt, "Pred_Pos_GT_Zero", "Both_Varying"),
        ),
    )

    _, mwu_p = mannwhitneyu(gt_mean[~zero_pred], gt_mean[zero_pred], alternative="greater")
    bin_rows = []
    for thresh in (0.0, 0.5, 1.0, 2.0, 4.0):
        y_true = (gt_mean > thresh).astype(int)
        y_pred = (~zero_pred).astype(int)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        bal_acc = 0.5 * (rec + spec)
        odds, fisher_p = fisher_exact([[tp, fn], [fp, tn]])
        auroc = float(roc_auc_score(y_true, pred_mean))
        auprc = float(average_precision_score(y_true, pred_mean))
        bin_rows.append({
            "GT_Mean_Threshold": thresh,
            "Positives": tp + fn,
            "Negatives": fp + tn,
            "TP": tp,
            "FN": fn,
            "FP": fp,
            "TN": tn,
            "Precision": prec,
            "Recall": rec,
            "Specificity": spec,
            "F1": f1,
            "Balanced_Accuracy": bal_acc,
            "Odds_Ratio": float(odds),
            "Fisher_Exact_P": float(fisher_p),
            "AUROC": auroc,
            "AUPRC": auprc,
        })
    df_bin = pd.DataFrame(bin_rows)
    df_bin.to_csv(os.path.join(output_dir, "binary_expression_detection_metrics.csv"), index=False)

    expr_mask = gt_mean > 1.0
    gt_std_med = float(np.median(gt_std[expr_mask]))
    low_var_expr = expr_mask & (gt_std <= gt_std_med)
    high_var_expr = expr_mask & (gt_std > gt_std_med)
    var_group = np.where(low_var_expr, "Low_Var_Expressed", np.where(high_var_expr, "High_Var_Expressed", "Unexpressed_or_Low"))

    abs_err = np.abs(gt_arr - pred_arr)
    exp_null_err = _exact_expected_random_gene_abs_error(gt_arr, pred_arr)
    obs_mae = np.mean(abs_err, axis=0)
    exp_null_mae = np.mean(exp_null_err, axis=0)
    mae_imp = exp_null_mae - obs_mae
    wilcox_p = _paired_wilcoxon_greater_per_gene(exp_null_err - abs_err)
    wilcox_bh_all = false_discovery_control(wilcox_p, method="bh")
    wilcox_bh_group = np.ones(n_genes, dtype=np.float64)
    for grp_name in ("Low_Var_Expressed", "High_Var_Expressed", "Unexpressed_or_Low"):
        g_mask = var_group == grp_name
        if np.any(g_mask):
            wilcox_bh_group[g_mask] = false_discovery_control(wilcox_p[g_mask], method="bh")

    df_gene = pd.DataFrame({
        "Gene": [str(g) for g in gene_names],
        "GT_Mean": gt_mean,
        "GT_Std": gt_std,
        "Pred_Mean": pred_mean,
        "Pred_Std": pred_std,
        "Variance_Group": var_group,
        "Detection_Category": det_category,
        "Observed_MAE": obs_mae,
        "Expected_Null_MAE": exp_null_mae,
        "MAE_Improvement": mae_imp,
        "Paired_Wilcoxon_P": wilcox_p,
        "Paired_Wilcoxon_BH_All": wilcox_bh_all,
        "Paired_Wilcoxon_BH_Group": wilcox_bh_group,
        "Significant_BH05_All": wilcox_bh_all < 0.05,
        "Significant_BH05_Group": wilcox_bh_group < 0.05,
    })
    df_gene.to_csv(os.path.join(output_dir, "low_varying_gene_level_accuracy.csv"), index=False)

    low_sig = df_gene[(df_gene["Variance_Group"] == "Low_Var_Expressed") & df_gene["Significant_BH05_Group"]].sort_values(
        by=["Paired_Wilcoxon_P", "MAE_Improvement"], ascending=[True, False]
    )
    with open(os.path.join(output_dir, "low_varying_expressed_sig_vs_null_bh0.05.txt"), "w") as f:
        f.write("\n".join(low_sig["Gene"].tolist()))

    _plot_low_varying_and_detection(df_gene, gt_mean, pred_mean, zero_pred, float(mwu_p), output_dir)

    summary_lines = [
        "======================================== LOW-VARYING & BINARY DETECTION EVALUATION ========================================",
        f"n_samples = {n_samples}, n_genes = {n_genes}",
        (
            "Detection categories: "
            f"Both_Zero={int(np.sum(det_category == 'Both_Zero'))}, "
            f"Pred_Zero_GT_Pos={int(np.sum(det_category == 'Pred_Zero_GT_Pos'))}, "
            f"Pred_Pos_GT_Zero={int(np.sum(det_category == 'Pred_Pos_GT_Zero'))}, "
            f"Both_Varying={int(np.sum(det_category == 'Both_Varying'))}"
        ),
        (
            f"GT_Mean when Pred==0 (n={int(np.sum(zero_pred))}): median={np.median(gt_mean[zero_pred]):.4f}, mean={np.mean(gt_mean[zero_pred]):.4f} | "
            f"when Pred>0 (n={int(np.sum(~zero_pred))}): median={np.median(gt_mean[~zero_pred]):.4f}, mean={np.mean(gt_mean[~zero_pred]):.4f} | "
            f"MWU p={mwu_p:.4e}"
        ),
        "--- Binary Expression Detection (Pred > 0 vs GT_Mean > threshold) ---",
    ]
    for row in df_bin.itertuples(index=False):
        summary_lines.append(
            f"  GT_Mean > {row.GT_Mean_Threshold:.1f}: TP={row.TP}, FN={row.FN}, FP={row.FP}, TN={row.TN}, "
            f"Prec={row.Precision:.3f}, Rec={row.Recall:.3f}, OR={row.Odds_Ratio:.2f}, "
            f"Fisher_p={row.Fisher_Exact_P:.3e}, AUROC={row.AUROC:.4f}, AUPRC={row.AUPRC:.4f}"
        )

    var_cal_all_r, var_cal_all_p = spearmanr(gt_std, pred_std)
    var_cal_expr_r, var_cal_expr_p = spearmanr(gt_std[expr_mask], pred_std[expr_mask])
    summary_lines.extend([
        f"--- Expressed Genes Split at Median GT_Std = {gt_std_med:.4f} (GT_Mean > 1.0, n={int(np.sum(expr_mask))}) ---",
        f"  Variance calibration Spearman(gt_std, pred_std): all={var_cal_all_r:.4f} (p={var_cal_all_p:.3e}), expressed={var_cal_expr_r:.4f} (p={var_cal_expr_p:.3e})",
    ])

    for grp_label, mask in (("Low_Var_Expressed", low_var_expr), ("High_Var_Expressed", high_var_expr)):
        sub_gt = gt_arr[:, mask]
        sub_pred = pred_arr[:, mask]
        sub_n = int(np.sum(mask))
        r_mean, p_mean = spearmanr(gt_mean[mask], pred_mean[mask])
        obs_sub_mae = float(np.mean(np.abs(sub_gt - sub_pred)))
        rng = np.random.default_rng(seed)
        perm_sub_maes = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            perm_idx = rng.permutation(sub_n)
            perm_sub_maes[b] = float(np.mean(np.abs(sub_gt - sub_pred[:, perm_idx])))
        perm_sub_mean = float(np.mean(perm_sub_maes))
        perm_sub_p = float((np.sum(perm_sub_maes <= obs_sub_mae + 1e-12) + 1) / (n_permutations + 1))

        grp_df = df_gene[df_gene["Variance_Group"] == grp_label]
        n_imp = int((grp_df["MAE_Improvement"] > 1e-12).sum())
        n_wp05 = int((grp_df["Paired_Wilcoxon_P"] < 0.05).sum())
        n_wbh_grp = int(grp_df["Significant_BH05_Group"].sum())
        n_wbh_all = int(grp_df["Significant_BH05_All"].sum())
        summary_lines.extend([
            f"  [{grp_label}] n={sub_n}:",
            f"    Cross-gene Spearman(gt_mean, pred_mean) = {r_mean:.4f} (p={p_mean:.3e})",
            f"    Within-subset gene-shuffled MAE: obs={obs_sub_mae:.4f} vs perm={perm_sub_mean:.4f} (p={perm_sub_p:.4g})",
            f"    Paired Wilcoxon vs exact null MAE: improved={n_imp}/{sub_n} ({100.0 * n_imp / sub_n:.1f}%), "
            f"p<0.05={n_wp05} ({100.0 * n_wp05 / sub_n:.1f}%), BH_group<0.05={n_wbh_grp} ({100.0 * n_wbh_grp / sub_n:.1f}%), "
            f"BH_all<0.05={n_wbh_all} ({100.0 * n_wbh_all / sub_n:.1f}%)",
        ])

    return {"binary_detection": df_bin, "gene_level": df_gene}, summary_lines


def _plot_real_vs_scrambled(
    df_gene: pd.DataFrame,
    df_sub: pd.DataFrame,
    sample_real_all: np.ndarray,
    sample_scram_all: np.ndarray,
    sample_p_all: float,
    output_dir: str,
) -> None:
    """Plot 2x2 PNG and Altair HTML summary for Real vs Scrambled image predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # (0, 0) Grouped bar chart across core subgroups
    core_names = ["All_Genes", "Both_Varying_Real", "Low_Var_Expressed", "High_Var_Expressed"]
    core_sub = df_sub.set_index("Subgroup").loc[core_names]
    x = np.arange(len(core_names))
    w = 0.2
    axes[0, 0].bar(x - 1.5 * w, core_sub["Real_Mean_MAE"], width=w, color="steelblue", label="Real Raw MAE")
    axes[0, 0].bar(x - 0.5 * w, core_sub["Scram_Mean_MAE"], width=w, color="lightsteelblue", label="Scrambled Raw MAE")
    axes[0, 0].bar(x + 0.5 * w, core_sub["Real_Mean_Centered_MAE"], width=w, color="darkorange", label="Real Centered MAE")
    axes[0, 0].bar(x + 1.5 * w, core_sub["Scram_Mean_Centered_MAE"], width=w, color="navajowhite", label="Scrambled Centered MAE")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(["All", "Varying", "Low-Var Expr", "High-Var Expr"], rotation=12)
    axes[0, 0].set_ylabel("Mean MAE")
    axes[0, 0].set_title("Mean Raw & Centered MAE: Real vs Scrambled Images")
    axes[0, 0].legend(loc="upper left", fontsize=8)

    # (0, 1) Per-sample Spearman paired comparison
    for i in range(len(sample_real_all)):
        axes[0, 1].plot([0, 1], [sample_scram_all[i], sample_real_all[i]], color="gray", alpha=0.45, linewidth=1.0)
    axes[0, 1].scatter(np.zeros(len(sample_scram_all)), sample_scram_all, color="slategray", s=35, zorder=3, label=f"Scrambled (mean={np.mean(sample_scram_all):.3f})")
    axes[0, 1].scatter(np.ones(len(sample_real_all)), sample_real_all, color="crimson", s=35, zorder=3, label=f"Real (mean={np.mean(sample_real_all):.3f})")
    axes[0, 1].set_xticks([0, 1])
    axes[0, 1].set_xticklabels(["Scrambled Images", "Real Images"])
    axes[0, 1].set_ylabel("Within-Sample Spearman Correlation (All Genes)")
    axes[0, 1].set_title(f"Per-Sample Transcriptome Correlation (Paired Wilcoxon p={sample_p_all:.3e})")
    axes[0, 1].legend(loc="lower right", fontsize=8.5)

    # (1, 0) Paired Wilcoxon p-values on Differs_From_Scrambled genes
    diff_df = df_gene[df_gene["Differs_From_Scrambled"]]
    edges = np.linspace(0.0, 1.0, 41)
    axes[1, 0].hist(diff_df["Raw_Wilcoxon_P"], bins=edges, alpha=0.55, color="steelblue", label=f"Raw MAE (BH<0.05: {int((diff_df['Raw_Wilcoxon_BH_All'] < 0.05).sum())})")
    axes[1, 0].hist(diff_df["Centered_Wilcoxon_P"], bins=edges, alpha=0.55, color="darkorange", label=f"Centered MAE (BH<0.05: {int((diff_df['Centered_Wilcoxon_BH_All'] < 0.05).sum())})")
    axes[1, 0].axvline(x=0.05, color="crimson", linestyle="--", linewidth=1.4, label="p = 0.05")
    axes[1, 0].set_title(f"Real < Scrambled Paired Wilcoxon P-Values (n={len(diff_df)} differing genes)")
    axes[1, 0].set_xlabel("Paired Wilcoxon P-Value (Real Better)")
    axes[1, 0].set_ylabel("Number of Genes")
    axes[1, 0].legend(loc="upper center", fontsize=8)

    # (1, 1) Scatter Real_MAE vs Scram_MAE
    better_bh = df_gene["Raw_Wilcoxon_BH_All"] < 0.05
    worse_p05 = (~better_bh) & (df_gene["Raw_Scram_Better_P"] < 0.05)
    ns_mask = (~better_bh) & (~worse_p05)
    axes[1, 1].scatter(df_gene.loc[ns_mask, "Real_MAE"], df_gene.loc[ns_mask, "Scram_MAE"], alpha=0.20, s=6, color="slategray", label=f"Other (n={int(ns_mask.sum())})")
    axes[1, 1].scatter(df_gene.loc[worse_p05, "Real_MAE"], df_gene.loc[worse_p05, "Scram_MAE"], alpha=0.45, s=8, color="royalblue", label=f"Scrambled < Real p<0.05 (n={int(worse_p05.sum())})")
    axes[1, 1].scatter(df_gene.loc[better_bh, "Real_MAE"], df_gene.loc[better_bh, "Scram_MAE"], alpha=0.55, s=9, color="crimson", label=f"Real < Scrambled BH q<0.05 (n={int(better_bh.sum())})")
    max_val = float(max(df_gene["Real_MAE"].max(), df_gene["Scram_MAE"].max()))
    axes[1, 1].plot([0, max_val], [0, max_val], color="black", linestyle="--", linewidth=1.1, label="y = x")
    axes[1, 1].set_title("Per-Gene MAE: Real vs Scrambled Images")
    axes[1, 1].set_xlabel("Real Image MAE")
    axes[1, 1].set_ylabel("Scrambled Image MAE")
    axes[1, 1].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "real_vs_scrambled_evaluation.png"), dpi=150)
    plt.close(fig)

    # Pre-binned Altair HTML histogram for Real < Scrambled Wilcoxon p-values
    bin_rows = []
    edges50 = np.linspace(0.0, 1.0, 51)
    for col, label in (("Raw_Wilcoxon_P", "Raw MAE (Real < Scrambled)"), ("Centered_Wilcoxon_P", "Mean-Centered MAE (Real < Scrambled)")):
        counts, _ = np.histogram(diff_df[col].to_numpy(), bins=edges50)
        for b_idx in range(len(counts)):
            bin_rows.append({
                "Metric": label,
                "BinStart": float(edges50[b_idx]),
                "BinEnd": float(edges50[b_idx + 1]),
                "BinRange": f"[{edges50[b_idx]:.2f}, {edges50[b_idx + 1]:.2f})",
                "Count": int(counts[b_idx]),
            })
    bin_df = pd.DataFrame(bin_rows)
    bars = alt.Chart(bin_df).mark_bar().encode(
        x=alt.X("BinStart:Q", bin="binned", title="Paired Wilcoxon P-Value", scale=alt.Scale(domain=[0, 1])),
        x2="BinEnd:Q",
        y=alt.Y("Count:Q", title="Number of Genes"),
        tooltip=["Metric:N", "BinRange:N", "Count:Q"],
    )
    rule = alt.Chart(pd.DataFrame({"x": [0.05]})).mark_rule(color="crimson", strokeDash=[5, 5]).encode(x="x:Q")
    chart = alt.layer(bars, rule, data=bin_df).facet(
        column=alt.Column("Metric:N", title=None)
    ).properties(
        title=f"Real vs Scrambled Image Paired Wilcoxon P-Values (n={len(diff_df)} differing genes)"
    ).resolve_scale(y="independent")
    chart.save(os.path.join(output_dir, "real_vs_scrambled_evaluation.html"))


def run_real_vs_scrambled_evaluation(
    gt_df: pd.DataFrame,
    pred_real: np.ndarray,
    pred_scram: np.ndarray,
    gene_names: list[str],
    low_var_df: pd.DataFrame,
    output_dir: str,
) -> tuple[dict, list[str]]:
    """Compare real-image predictions against scrambled-image baseline predictions.

    Args:
        gt_df (pd.DataFrame): Aligned ground truth expression matrix (samples x genes).
        pred_real (np.ndarray): Aligned real-image predictions (samples x genes).
        pred_scram (np.ndarray): Aligned scrambled-image predictions (samples x genes).
        gene_names (list[str]): Ordered gene symbols matching columns.
        low_var_df (pd.DataFrame): Per-gene output from run_low_varying_and_detection_evaluation.
        output_dir (str): Directory to save CSVs, gene lists, and plots.

    Returns:
        tuple[dict, list[str]]: Result DataFrames dictionary and formatted summary lines.
    """
    os.makedirs(output_dir, exist_ok=True)
    gt_arr = np.ascontiguousarray(gt_df.to_numpy(dtype=np.float64))
    real_arr = np.ascontiguousarray(pred_real, dtype=np.float64)
    scram_arr = np.ascontiguousarray(pred_scram, dtype=np.float64)
    if not (gt_arr.shape == real_arr.shape == scram_arr.shape):
        raise ValueError(f"Shape mismatch: gt={gt_arr.shape}, real={real_arr.shape}, scram={scram_arr.shape}")
    n_samples, n_genes = gt_arr.shape

    err_real = np.abs(gt_arr - real_arr)
    err_scram = np.abs(gt_arr - scram_arr)
    gt_c = gt_arr - np.mean(gt_arr, axis=0, keepdims=True)
    real_c = real_arr - np.mean(real_arr, axis=0, keepdims=True)
    scram_c = scram_arr - np.mean(scram_arr, axis=0, keepdims=True)
    cerr_real = np.abs(gt_c - real_c)
    cerr_scram = np.abs(gt_c - scram_c)

    differs_mask = np.max(np.abs(real_arr - scram_arr), axis=0) > 1e-12
    p_raw_better = _paired_wilcoxon_greater_per_gene(err_scram - err_real)
    p_raw_worse = _paired_wilcoxon_greater_per_gene(err_real - err_scram)
    p_cent_better = _paired_wilcoxon_greater_per_gene(cerr_scram - cerr_real)

    bh_raw_all = false_discovery_control(p_raw_better, method="bh")
    bh_cent_all = false_discovery_control(p_cent_better, method="bh")
    bh_raw_diff = np.ones(n_genes, dtype=np.float64)
    bh_cent_diff = np.ones(n_genes, dtype=np.float64)
    if np.any(differs_mask):
        bh_raw_diff[differs_mask] = false_discovery_control(p_raw_better[differs_mask], method="bh")
        bh_cent_diff[differs_mask] = false_discovery_control(p_cent_better[differs_mask], method="bh")

    real_mae = np.mean(err_real, axis=0)
    scram_mae = np.mean(err_scram, axis=0)
    real_cmae = np.mean(cerr_real, axis=0)
    scram_cmae = np.mean(cerr_scram, axis=0)
    real_sp = _vectorized_per_gene_spearman(gt_arr, real_arr)
    scram_sp = _vectorized_per_gene_spearman(gt_arr, scram_arr)

    df_gene = pd.DataFrame({
        "Gene": [str(g) for g in gene_names],
        "Variance_Group": low_var_df["Variance_Group"].values,
        "Detection_Category": low_var_df["Detection_Category"].values,
        "Differs_From_Scrambled": differs_mask,
        "Real_Pred_Mean": np.mean(real_arr, axis=0),
        "Scram_Pred_Mean": np.mean(scram_arr, axis=0),
        "Real_MAE": real_mae,
        "Scram_MAE": scram_mae,
        "Raw_MAE_Gain": scram_mae - real_mae,
        "Raw_Wilcoxon_P": p_raw_better,
        "Raw_Wilcoxon_BH_All": bh_raw_all,
        "Raw_Wilcoxon_BH_Diff": bh_raw_diff,
        "Raw_Scram_Better_P": p_raw_worse,
        "Real_Centered_MAE": real_cmae,
        "Scram_Centered_MAE": scram_cmae,
        "Centered_MAE_Gain": scram_cmae - real_cmae,
        "Centered_Wilcoxon_P": p_cent_better,
        "Centered_Wilcoxon_BH_All": bh_cent_all,
        "Centered_Wilcoxon_BH_Diff": bh_cent_diff,
        "Real_Spearman": real_sp,
        "Scram_Spearman": scram_sp,
    })
    df_gene.to_csv(os.path.join(output_dir, "real_vs_scrambled_per_gene.csv"), index=False)

    sig_raw = df_gene[df_gene["Raw_Wilcoxon_BH_All"] < 0.05].sort_values(
        by=["Raw_Wilcoxon_P", "Raw_MAE_Gain"], ascending=[True, False]
    )
    with open(os.path.join(output_dir, "real_vs_scrambled_raw_mae_sig_bh0.05.txt"), "w") as f:
        f.write("\n".join(sig_raw["Gene"].tolist()))

    sig_cent = df_gene[df_gene["Centered_Wilcoxon_BH_All"] < 0.05].sort_values(
        by=["Centered_Wilcoxon_P", "Centered_MAE_Gain"], ascending=[True, False]
    )
    with open(os.path.join(output_dir, "real_vs_scrambled_centered_mae_sig_bh0.05.txt"), "w") as f:
        f.write("\n".join(sig_cent["Gene"].tolist()))

    gt_mean = np.mean(gt_arr, axis=0)
    real_mean = np.mean(real_arr, axis=0)
    scram_mean = np.mean(scram_arr, axis=0)
    subgroups = [
        ("All_Genes", np.ones(n_genes, dtype=bool)),
        ("Both_Varying_Real", (df_gene["Detection_Category"] == "Both_Varying").to_numpy()),
        ("Low_Var_Expressed", (df_gene["Variance_Group"] == "Low_Var_Expressed").to_numpy()),
        ("High_Var_Expressed", (df_gene["Variance_Group"] == "High_Var_Expressed").to_numpy()),
        ("Pred_Zero_Real", np.isin(df_gene["Detection_Category"].to_numpy(), ["Both_Zero", "Pred_Zero_GT_Pos"])),
    ]
    hc_path = os.path.join(output_dir, "gene_correlation_metrics_filtered_ev0.5_spearman0.3.txt")
    if os.path.exists(hc_path):
        with open(hc_path) as f:
            hc_genes = {line.strip() for line in f if line.strip()}
        if hc_genes:
            subgroups.append(("High_Confidence_EV0.5_Sp0.3", df_gene["Gene"].isin(hc_genes).to_numpy()))

    sub_rows = []
    for name, mask in subgroups:
        sub = df_gene[mask]
        if len(sub) == 0:
            continue
        r_base = float(spearmanr(gt_mean[mask], real_mean[mask]).correlation) if len(sub) > 1 else np.nan
        s_base = float(spearmanr(gt_mean[mask], scram_mean[mask]).correlation) if len(sub) > 1 else np.nan
        sub_rows.append({
            "Subgroup": name,
            "n_genes": int(len(sub)),
            "n_differs_from_scram": int(sub["Differs_From_Scrambled"].sum()),
            "Real_Mean_MAE": float(sub["Real_MAE"].mean()),
            "Scram_Mean_MAE": float(sub["Scram_MAE"].mean()),
            "Real_Mean_Centered_MAE": float(sub["Real_Centered_MAE"].mean()),
            "Scram_Mean_Centered_MAE": float(sub["Scram_Centered_MAE"].mean()),
            "Real_Mean_Spearman": float(np.nanmean(sub["Real_Spearman"])) if np.any(~np.isnan(sub["Real_Spearman"])) else np.nan,
            "Scram_Mean_Spearman": float(np.nanmean(sub["Scram_Spearman"])) if np.any(~np.isnan(sub["Scram_Spearman"])) else np.nan,
            "N_Real_Lower_Raw_MAE": int((sub["Raw_MAE_Gain"] > 1e-12).sum()),
            "N_Raw_P05": int((sub["Raw_Wilcoxon_P"] < 0.05).sum()),
            "N_Raw_BH05_All": int((sub["Raw_Wilcoxon_BH_All"] < 0.05).sum()),
            "N_Real_Lower_Centered_MAE": int((sub["Centered_MAE_Gain"] > 1e-12).sum()),
            "N_Centered_P05": int((sub["Centered_Wilcoxon_P"] < 0.05).sum()),
            "N_Centered_BH05_All": int((sub["Centered_Wilcoxon_BH_All"] < 0.05).sum()),
            "N_Scram_Lower_Raw_P05": int((sub["Raw_Scram_Better_P"] < 0.05).sum()),
            "Real_Baseline_Spearman": r_base,
            "Scram_Baseline_Spearman": s_base,
        })
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(os.path.join(output_dir, "real_vs_scrambled_subgroup_summary.csv"), index=False)

    varying_mask = (df_gene["Detection_Category"] == "Both_Varying").to_numpy()
    sample_real_all = np.array([spearmanr(gt_arr[i], real_arr[i]).correlation for i in range(n_samples)], dtype=np.float64)
    sample_scram_all = np.array([spearmanr(gt_arr[i], scram_arr[i]).correlation for i in range(n_samples)], dtype=np.float64)
    sample_p_all = float(wilcoxon(sample_real_all - sample_scram_all, alternative="greater").pvalue)

    sample_real_var = np.array([spearmanr(gt_arr[i, varying_mask], real_arr[i, varying_mask]).correlation for i in range(n_samples)], dtype=np.float64)
    sample_scram_var = np.array([spearmanr(gt_arr[i, varying_mask], scram_arr[i, varying_mask]).correlation for i in range(n_samples)], dtype=np.float64)
    sample_p_var = float(wilcoxon(sample_real_var - sample_scram_var, alternative="greater").pvalue)

    _plot_real_vs_scrambled(df_gene, df_sub, sample_real_all, sample_scram_all, sample_p_all, output_dir)

    summary_lines = [
        "======================================== REAL VS SCRAMBLED IMAGE EVALUATION ========================================",
        f"n_samples = {n_samples}, n_genes = {n_genes}, differing_from_scrambled = {int(np.sum(differs_mask))}",
        (
            f"Per-sample Spearman (all {n_genes} genes): Real={np.mean(sample_real_all):.4f} +/- {np.std(sample_real_all):.4f} "
            f"vs Scrambled={np.mean(sample_scram_all):.4f} +/- {np.std(sample_scram_all):.4f} (paired Wilcoxon p={sample_p_all:.3e})"
        ),
        (
            f"Per-sample Spearman (varying {int(np.sum(varying_mask))} genes): Real={np.mean(sample_real_var):.4f} +/- {np.std(sample_real_var):.4f} "
            f"vs Scrambled={np.mean(sample_scram_var):.4f} +/- {np.std(sample_scram_var):.4f} (paired Wilcoxon p={sample_p_var:.3e})"
        ),
        "--- Binary Detection AUROC (Real vs Scrambled Pred_Mean) ---",
    ]
    for thresh in (0.0, 1.0, 2.0):
        y_true = (gt_mean > thresh).astype(int)
        summary_lines.append(
            f"  GT_Mean > {thresh:.1f}: Real AUROC={roc_auc_score(y_true, real_mean):.4f} vs Scrambled AUROC={roc_auc_score(y_true, scram_mean):.4f}"
        )
    summary_lines.append("--- Subgroup Summary (Real vs Scrambled) ---")
    for row in df_sub.itertuples(index=False):
        summary_lines.append(
            f"  [{row.Subgroup}] n={row.n_genes} (diff={row.n_differs_from_scram}): "
            f"RawMAE Real={row.Real_Mean_MAE:.4f} vs Scram={row.Scram_Mean_MAE:.4f} "
            f"(Real<Scram p<0.05: {row.N_Raw_P05}, BH<0.05: {row.N_Raw_BH05_All}; Scram<Real p<0.05: {row.N_Scram_Lower_Raw_P05}) | "
            f"CentMAE Real={row.Real_Mean_Centered_MAE:.4f} vs Scram={row.Scram_Mean_Centered_MAE:.4f} "
            f"(Real<Scram p<0.05: {row.N_Centered_P05}, BH<0.05: {row.N_Centered_BH05_All}) | "
            f"MeanSp Real={row.Real_Mean_Spearman:.4f} vs Scram={row.Scram_Mean_Spearman:.4f} | "
            f"BaseSp Real={row.Real_Baseline_Spearman:.4f} vs Scram={row.Scram_Baseline_Spearman:.4f}"
        )

    return {"per_gene": df_gene, "subgroups": df_sub}, summary_lines


def _run_low_var_and_scrambled_pipeline(
    gt_data_df: pd.DataFrame,
    pred: np.ndarray,
    pred_scram: np.ndarray | None,
    common_genes_ordered: list[str],
    output_dir: str,
    n_permutations: int,
    seed: int,
) -> None:
    """Run low-varying/binary detection evaluation and optional real-vs-scrambled control."""
    low_res, summary_lines = run_low_varying_and_detection_evaluation(
        gt_data_df,
        pred,
        common_genes_ordered,
        output_dir,
        n_permutations=n_permutations,
        seed=seed,
    )
    if pred_scram is not None:
        _, scram_lines = run_real_vs_scrambled_evaluation(
            gt_data_df,
            pred,
            pred_scram,
            common_genes_ordered,
            low_res["gene_level"],
            output_dir,
        )
        summary_lines.extend(scram_lines)

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(output_dir, "low_varying_detection_and_scrambled_summary.txt"), "w") as f:
        f.write(summary_text + "\n")
    print(summary_text)


def main():
    print("Starting correlation validation...")
    parser = argparse.ArgumentParser(description="Validate gene expression correlation")
    parser.add_argument('--pred_npy', type=str, required=True, help='Path to the predicted npy file')
    parser.add_argument('--exp_label', type=str, required=True, help='Path to the expression label npy file')
    parser.add_argument('--gene_list', type=str, required=True, help='Path to the gene symbol list npy')
    parser.add_argument('--ground_truth', type=str, required=True, help='Path to the ground truth directory')
    parser.add_argument('--output', type=str, required=True, help='Output file path for correlation results')
    parser.add_argument('--n_permutations', type=int, default=10000, help='Number of permutations for MAE permutation test')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for permutation test')
    parser.add_argument('--skip_enrichr', action='store_true', help='Skip Enrichr web API query')
    parser.add_argument('--permutation_only', action='store_true', help='Run only the MAE permutation test')
    parser.add_argument('--scrambled_pred_npy', type=str, default=None, help='Path to scrambled-image predicted npy file')
    parser.add_argument('--scrambled_exp_label', type=str, default=None, help='Optional experiment label npy for scrambled predictions')
    parser.add_argument('--low_var_eval_only', action='store_true', help='Run only low-varying/binary-detection and real-vs-scrambled evaluations')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    gt_files = [os.path.join(args.ground_truth, f) 
                for f in os.listdir(args.ground_truth) if f.endswith('_gene_symbols.txt')]
    
    gene_symbols_list = np.load(args.gene_list, allow_pickle=True).reshape(-1)
    pred_raw = np.load(args.pred_npy) # shape (samples, num_genes), order of genes is in the gene_symbols_list
    raw_pred_shape = pred_raw.shape
    exp_label = np.load(args.exp_label, allow_pickle=True).reshape(-1) # shape (samples,)
    # average over the pred with the same experiment label
    pred = pd.DataFrame(pred_raw, columns=gene_symbols_list, index=exp_label).groupby(exp_label).mean()
    labels = pred.index.values
    pred = pred.values
    gt_data_df = parse_gt_files(gt_files) # row: samples, columns: genes

    # reorder such that the experiment orders are the same on rows as exp_label
    gt_data_df = gt_data_df.reindex(labels)

    common_genes = gt_data_df.columns.intersection(gene_symbols_list)
    print("Number of common genes: ", common_genes.shape[0])

    # get common genes only
    common_mask = np.isin(gene_symbols_list, common_genes)
    gt_data_df = gt_data_df.loc[:, common_genes]
    pred = pred[:, common_mask]

    pred_scram = None
    if args.scrambled_pred_npy is not None:
        scram_raw = np.load(args.scrambled_pred_npy)
        if args.scrambled_exp_label is not None:
            scram_exp_label = np.load(args.scrambled_exp_label, allow_pickle=True).reshape(-1)
        else:
            if scram_raw.shape != raw_pred_shape:
                raise ValueError(
                    f"Scrambled predictions shape {scram_raw.shape} != real predictions shape {raw_pred_shape}; "
                    "provide --scrambled_exp_label."
                )
            scram_exp_label = exp_label
        scram_df = pd.DataFrame(scram_raw, columns=gene_symbols_list, index=scram_exp_label).groupby(scram_exp_label).mean()
        scram_df = scram_df.reindex(labels)
        if scram_df.isna().any().any():
            raise ValueError("Scrambled predictions are missing experiment labels present in real predictions.")
        pred_scram = scram_df.values[:, common_mask]

    # reorder such that the columns are in the same order
    common_genes_ordered = [gene for gene in gene_symbols_list if gene in common_genes]
    gt_data_df = gt_data_df.reindex(columns=common_genes_ordered)
    print(gt_data_df.head(10))

    if args.low_var_eval_only:
        _run_low_var_and_scrambled_pipeline(
            gt_data_df,
            pred,
            pred_scram,
            common_genes_ordered,
            args.output,
            args.n_permutations,
            args.seed,
        )
        return

    if args.permutation_only:
        run_mae_permutation_test(
            gt_data_df,
            pred,
            common_genes_ordered,
            args.output,
            n_permutations=args.n_permutations,
            seed=args.seed,
        )
        run_scale_invariant_sample_permutation_test(
            gt_data_df,
            pred,
            common_genes_ordered,
            args.output,
            n_permutations=args.n_permutations,
            seed=args.seed,
        )
        return

    # dimension reduction on shane's data
    print("Performing PCA on ground truth data...")
    pca = PCA()
    gt_data_reduced = pca.fit_transform(gt_data_df.fillna(0).to_numpy())
    # plot, where label is the sample (row name)
    # get colors for each unique label
    unique_labels = np.unique(gt_data_df.index)
    label_to_color = {label: color for label, color in zip(unique_labels, sns.color_palette("hsv", len(unique_labels)))}
    colors = [label_to_color[label] for label in gt_data_df.index]

    plt.figure(figsize=(8, 8))
    plt.scatter(gt_data_reduced[:, 0], gt_data_reduced[:, 1], c=colors, s=50)
    plt.legend(handles=[plt.Line2D([0], [0], marker='o', color='w', label=label,
                          markerfacecolor=color, markersize=10) for label, color in label_to_color.items()])
    plt.title("PCA of Ground Truth Gene Expression Data")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
    plt.savefig(os.path.join(args.output, "gt_pca.png"))
    plt.close()

    print("Generating per-gene stats about prediction and ground truth...")
    compute_stats_gt(gt_data_df, pred, args.output)
    metrics = []
    for j in range(gt_data_df.shape[1]):
        mae = np.mean(np.abs(gt_data_df.iloc[:, j] - pred[:, j]))
        rmse = np.sqrt(np.mean((gt_data_df.iloc[:, j] - pred[:, j])**2))
        if np.sum(gt_data_df.iloc[:, j]) > 1e-8 and np.sum(pred[:, j]) > 1e-8: #more than only zero
            spearman = spearmanr(gt_data_df.iloc[:, j], pred[:, j]).correlation
            var_ratio = np.var(pred[:, j]) / (np.var(gt_data_df.iloc[:, j]) + 1e-8)
            nrmse = rmse / (np.std(gt_data_df.iloc[:, j]) + 1e-8)
            ev = 1 - np.var(gt_data_df.iloc[:, j] - pred[:, j]) / (np.var(gt_data_df.iloc[:, j]) + 1e-8)
        elif np.sum(pred[:, j]) > 1e-8 and np.sum(gt_data_df.iloc[:, j]) < 1e-8: # all zero in gt but not in pred
            spearman = 0.0
            var_ratio = np.nan
            ev = 0.0
            nrmse = np.nan
        elif np.sum(pred[:, j]) < 1e-8 and np.sum(gt_data_df.iloc[:, j]) > 1e-8: # all zero in pred but not in gt
            spearman = 0.0
            var_ratio = 0.0
            ev = 0.0
            nrmse = np.nan
        else: # all zero in both
            continue
        metrics.append([common_genes_ordered[j], mae, rmse, nrmse, ev, spearman, var_ratio])

    df_metrics = pd.DataFrame(metrics, columns=["Gene", "MAE", "RMSE", "NRMSE", "Explained Variance", "Spearman", "VarRatio"])
    df_metrics.to_csv(os.path.join(args.output, "gene_correlation_metrics_nonezero.csv"), index=False)
    # plot each sns.violinplot on its on subfigure and save a one big figure
    plt.figure(figsize=(12, 6))
    for i, col in enumerate(["MAE", "RMSE", "NRMSE", "Explained Variance", "Spearman", "VarRatio"]):
        plt.subplot(2, 3, i + 1)
        sns.violinplot(data=df_metrics[col])
        plt.title(col)
    plt.savefig(os.path.join(args.output, "gene_correlation_metrics_nonezero.png"))
    plt.close()

    # write that filter by Explain variance >= 0.5 and Spearman >= 0.3
    filtered_genes = df_metrics[(df_metrics["Explained Variance"] >= 0.5) & (df_metrics["Spearman"] >= 0.3)]["Gene"].tolist()
    with open(os.path.join(args.output, "gene_correlation_metrics_filtered_ev0.5_spearman0.3.txt"), "w") as f:
        f.write("\n".join(filtered_genes))

    # run EnrichR to see if the filtered genes are enriched in any cellular processes, and save the results
    if not args.skip_enrichr:
        from gseapy import enrichr
        enr_res = enrichr(
            gene_list=filtered_genes,
            gene_sets="GO_Biological_Process_2025",
            outdir=args.output,
            cutoff=0.25,  # Only consider terms with adj p-value < 0.25
            verbose=True
        )

        # Sort by combined score and select top 10 UP enriched
        top_terms_sorted = enr_res.results.sort_values("Combined Score", ascending=False)
        top_terms_sorted = top_terms_sorted[top_terms_sorted["Adjusted P-value"] < 0.25]
        top_terms_sorted = top_terms_sorted[top_terms_sorted["Combined Score"] > 0]

        # plot with Altair
        altair_df = pd.DataFrame({
            "Term": top_terms_sorted["Term"],
            "Combined Score": top_terms_sorted["Combined Score"],
        })
        chart = alt.Chart(altair_df).mark_bar().encode(
            x=alt.X('Combined Score:Q', title='Combined Score'),
            y=alt.Y('Term:N', sort='-x', title='Gene Set'),
            color=alt.value('indianred')  # Color for bars
        ).properties(
            title="Top Positively Enriched Gene Sets from GO Biological Process (Enrichr)",
        ).interactive()
        chart.save(os.path.join(args.output, 'enrichr_GOprocess_filter_results_top_altair.html'))

    #* plot explained variance vs spearman
    df_metrics = df_metrics.dropna(subset=["Explained Variance", "Spearman"])
    # drop very negative explained variance
    df_metrics = df_metrics[df_metrics["Explained Variance"] >= -1]
    plt.figure(figsize=(8, 8))
    plt.scatter(df_metrics["Explained Variance"], df_metrics["Spearman"], alpha=0.5)
    plt.xlabel("Explained Variance")
    plt.ylabel("Spearman Correlation")
    plt.title("Explained Variance vs Spearman Correlation")
    plt.axvline(x=0.5, color='r', linestyle='--')
    plt.axhline(y=0.3, color='r', linestyle='--')
    plt.savefig(os.path.join(args.output, "gene_correlation_ev_vs_spearman.png"))
    plt.close()
    # plot with altair
    chart = alt.Chart(df_metrics).mark_circle(opacity=0.5).encode(
        x=alt.X("Explained Variance:Q", title="Explained Variance"),
        y=alt.Y("Spearman:Q", title="Spearman Correlation"),
        tooltip=["Gene:N", "Explained Variance:Q", "Spearman:Q"]
    ).interactive()
    v_line = alt.Chart(df_metrics).mark_rule(color='red', strokeDash=[5,5]).encode(
       x=alt.datum(0.5)
    )
    h_line = alt.Chart(df_metrics).mark_rule(color='red', strokeDash=[5,5]).encode(
        y=alt.datum(0.3)
    )   
    chart = chart + v_line + h_line
    chart.save(os.path.join(args.output, "gene_correlation_ev_vs_spearman.html"))

    # plot explained variance vs variance of GT
    genes = df_metrics["Gene"].values
    pred_mean_per_gene = pred[:, np.isin(common_genes_ordered, genes)].mean(axis=0) # shape (num_genes,)
    var_explained_all = df_metrics["Explained Variance"].values
    plt.figure(figsize=(8, 8))
    plt.scatter(pred_mean_per_gene, var_explained_all, alpha=0.5)
    plt.xlabel("Mean of Predictions per Gene")
    plt.ylabel("Explained Variance")
    plt.title("Mean of Predictions vs Explained Variance")
    plt.savefig(os.path.join(args.output, "gene_correlation_pred_mean_vs_ev.png"))
    plt.close()

    #! All genes
    print("======================================== ALL GENES ========================================")
    print("Calculating statistics on GENE correlation with ALL genes...")
    corr_genes = []
    corr_val_genes = []
    non_zero_pred_genes = []
    non_zero_corr = []
    for i, gene in enumerate(common_genes_ordered):
        # Compute correlation
        pred_values = pred[:, i].flatten()
        exp_values = gt_data_df[gene].values.flatten()
        if np.sum(pred_values) < 1e-8 and np.sum(exp_values) < 1e-8: # both are all zero
            correlation = 1.0
        elif np.sum(exp_values) < 1e-8 or np.sum(pred_values) < 1e-8: # one array is constant but the other is not
            correlation = 0.0
        else: # at least one is non-zero
            correlation = spearmanr(exp_values, pred_values).correlation
            non_zero_pred_genes.append(gene)
            non_zero_corr.append(correlation)
        corr_genes.append(str(gene))
        corr_val_genes.append(correlation)
    df_non_zero_pred = pd.DataFrame({"Gene": non_zero_pred_genes, "Correlation": non_zero_corr})
    df_non_zero_pred.to_csv(os.path.join(args.output, "all_gene_correlation_non_zero.csv"), index=False)
    print("Mean of non-zero correlations:", df_non_zero_pred["Correlation"].mean())

    print("Calculating statistics on SAMPLE correlation using ALL GENES...")
    samples = []
    corr_val_samples = []
    for i, sample in enumerate(gt_data_df.index):
        pred_values = pred[i, :].flatten()
        exp_values = gt_data_df.iloc[i, :].values.flatten()
        correlation = spearmanr(exp_values, pred_values).correlation
        corr_val_samples.append(correlation)
        samples.append(sample)
    print("Mean sample correlation all genes:", np.mean(corr_val_samples))
    print("Std sample correlation all genes:", np.std(corr_val_samples))
    corr_val_samples_non_zero = []
    for i, sample in enumerate(gt_data_df.index):
        pred_values = pred[i, np.isin(common_genes_ordered, non_zero_pred_genes)].flatten()
        exp_values = gt_data_df.loc[sample, non_zero_pred_genes].values.flatten()
        correlation = spearmanr(exp_values, pred_values).correlation
        corr_val_samples_non_zero.append(correlation)
    print("Mean sample correlation non-zero genes:", np.mean(corr_val_samples_non_zero))
    print("Std sample correlation non-zero genes:", np.std(corr_val_samples_non_zero))
    # plot correlation violin plots for both
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=[corr_val_genes, corr_val_samples, corr_val_samples_non_zero])
    plt.xticks([0, 1, 2], ['Gene Correlations', 'Sample All Gene Correlations', 'Sample All Non-Zero Gene Correlations'])
    plt.title('Violin Plot of Correlation Coefficients')
    plt.ylabel('Correlation Coefficient')
    plt.savefig(os.path.join(args.output, "correlation_violin_plot_all_genes.png"))
    plt.close()
    # plot with altair box plot for gene correlations, sample correlations, sample non-zero gene correlations
    df_melt = pd.DataFrame({
        "Type": ["All Gene Correlations"] * len(corr_val_genes) + ["Sample All Gene Correlations"] * len(corr_val_samples) + ["Sample All Non-Zero Gene Correlations"] * len(corr_val_samples_non_zero),
        "Correlation": corr_val_genes + corr_val_samples + corr_val_samples_non_zero
    })
    chart = alt.Chart(df_melt).mark_boxplot().encode(
        x="Type:N",
        y="Correlation:Q"
    ).interactive()
    chart.save(os.path.join(args.output, "correlation_boxplot_all_genes.html"))


    #! High correlation genes
    print("======================================== HIGH CORRELATION GENES ========================================")
    print("Calculating statistics on GENE correlation using HIGH correlation genes...")
    corr_genes = []
    corr_val_genes = []
    non_zero_pred_genes = []
    non_zero_corr = []
    for i, gene in enumerate(common_genes_ordered):
        if gene in filtered_genes:
            # Compute correlation
            pred_values = pred[:, i].flatten()
            exp_values = gt_data_df[gene].values.flatten()
            if np.sum(pred_values) < 1e-8 and np.sum(exp_values) < 1e-8: # both are all zero
                correlation = 1.0
            elif np.sum(exp_values) < 1e-8 or np.sum(pred_values) < 1e-8: # one array is constant but the other is not
                correlation = 0.0
            else: # at least one is non-zero
                correlation = spearmanr(exp_values, pred_values).correlation
                non_zero_pred_genes.append(gene)
                non_zero_corr.append(correlation)
            corr_genes.append(str(gene))
            corr_val_genes.append(correlation)
    df_non_zero_pred = pd.DataFrame({"Gene": non_zero_pred_genes, "Correlation": non_zero_corr})
    df_non_zero_pred.to_csv(os.path.join(args.output, "filtered_gene_correlation_non_zero.csv"), index=False)
    print("Mean of non-zero correlations:", df_non_zero_pred["Correlation"].mean())

    print("Calculating statistics on SAMPLE using HIGH correlation genes...")
    samples = []
    corr_val_samples = []
    # filter such that both pred and exp only contains corr_genes
    pred_filtered = pred[:, np.isin(common_genes_ordered, corr_genes)]
    gt_data_df_filtered = gt_data_df.loc[:, corr_genes].reindex(columns=corr_genes)
    for i, sample in enumerate(gt_data_df_filtered.index):
        pred_values = pred_filtered[i, :].flatten()
        exp_values = gt_data_df_filtered.iloc[i, :].values.flatten()
        correlation = spearmanr(exp_values, pred_values).correlation
        corr_val_samples.append(correlation)
        samples.append(sample)

    corr_val_samples_non_zero = []
    pred_filtered_non_zero = pred[:, np.isin(common_genes_ordered, non_zero_pred_genes)]
    gt_data_df_filtered_non_zero = gt_data_df.loc[:, non_zero_pred_genes].reindex(columns=non_zero_pred_genes)
    for i, sample in enumerate(gt_data_df_filtered_non_zero.index):
        pred_values = pred_filtered_non_zero[i, :].flatten()
        exp_values = gt_data_df_filtered_non_zero.iloc[i, :].values.flatten()
        correlation = spearmanr(exp_values, pred_values).correlation
        corr_val_samples_non_zero.append(correlation)
    
    print("Mean sample correlation high confident genes:", np.mean(corr_val_samples))
    print("Std sample correlation high confident genes:", np.std(corr_val_samples))
    print("Mean sample correlation high confident non-zero genes:", np.mean(corr_val_samples_non_zero))
    print("Std sample correlation high confident non-zero genes:", np.std(corr_val_samples_non_zero))

    # plot correlation violin plots for both
    plt.figure(figsize=(12, 6))
    sns.violinplot(data=[corr_val_genes, corr_val_samples, corr_val_samples_non_zero])
    plt.xticks([0, 1, 2], ['Gene Correlations', 'Sample Filtered Gene Correlations', 'Sample Filtered Non-Zero Gene Correlations'])
    plt.title('Violin Plot of Correlation Coefficients')
    plt.ylabel('Correlation Coefficient')
    plt.savefig(os.path.join(args.output, "correlation_violin_plot_filtered_genes.png"))
    plt.close()
    # plot with altair box plot for gene correlations, sample correlations, sample non-zero gene correlations
    df_melted = pd.DataFrame({
        "Type": ["Filtered Gene Correlations"] * len(corr_val_genes) + ["Sample Filtered Gene Correlations"] * len(corr_val_samples) + ["Sample Filtered Non-Zero Gene Correlations"] * len(corr_val_samples_non_zero),
        "Correlation": corr_val_genes + corr_val_samples + corr_val_samples_non_zero
    })
    chart = alt.Chart(df_melted).mark_boxplot().encode(
        x="Type:N",
        y="Correlation:Q"
    ).interactive()
    chart.save(os.path.join(args.output, "correlation_boxplot_filtered_genes.html"))

    # Save correlation results
    df_gene_cor = pd.DataFrame({"Gene": corr_genes, "Correlation": corr_val_genes})
    df_gene_cor.to_csv(os.path.join(args.output, "filtered_gene_correlation_results.csv"), index=False)

    # write gene correlation > 0.3 to a txt
    with open(os.path.join(args.output, "gene_correlation_greater_0.3.txt"), "w") as f:
        for gene, corr in zip(corr_genes, corr_val_genes):
            if corr > 0.3:
                f.write(f"{gene}\n")
    
    # write the top 200 genes to a txt
    df_gene_cor = df_gene_cor.sort_values(by="Correlation", ascending=False).head(200)
    with open(os.path.join(args.output, "gene_correlation_top_200.txt"), "w") as f:
        for gene in df_gene_cor["Gene"]:
            f.write(f"{gene}\n")

    df_sample_cor = pd.DataFrame({"Sample": samples, 
                                 "Correlation all genes": corr_val_samples,
                                 "Correlation non-zero genes": corr_val_samples_non_zero})
    df_sample_cor.to_csv(os.path.join(args.output, "sample_correlation_results.csv"), index=False)

    run_mae_permutation_test(
        gt_data_df,
        pred,
        common_genes_ordered,
        args.output,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )
    run_scale_invariant_sample_permutation_test(
        gt_data_df,
        pred,
        common_genes_ordered,
        args.output,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )
    _run_low_var_and_scrambled_pipeline(
        gt_data_df,
        pred,
        pred_scram,
        common_genes_ordered,
        args.output,
        args.n_permutations,
        args.seed,
    )

    # print("Calculating statistics on gene correlation with ALL genes...")

    # # Quantile normalization between pred and actual
    # qt = QuantileTransformer(random_state=0)
    # pred = qt.fit_transform(pred.T).T
    # gt_data_df = pd.DataFrame(qt.fit_transform(gt_data_df.T).T, columns=gt_data_df.columns, index=gt_data_df.index)
    # gt_data_df = (gt_data_df - np.mean(gt_data_df, axis=0)) / np.std(gt_data_df, axis=0) if np.std(gt_data_df, axis=0).all() > 0 else gt_data_df
    # Validate the gene expression correlation
    # corr_genes = []
    # corr_val_genes = []
    # non_zero_pred_genes = []
    # non_zero_corr = []
    # for gene in gene_symbols_list:
    #     if (gene in gt_data_df.columns) and (gene in common_genes):
    #         # Compute correlation
    #         pred_values = pred[:, gene_symbols_list == gene].flatten()
    #         exp_values = gt_data_df[gene].values.flatten()
    #         if np.sum(pred_values) < 1e-8 and np.sum(exp_values) < 1e-8: # both are all zero
    #             correlation = 1.0
    #         elif np.sum(exp_values) < 1e-8 or np.sum(pred_values) < 1e-8: # one array is constant but the other is not
    #             correlation = 0.0
    #         else: # at least one is non-zero
    #             correlation = spearmanr(exp_values, pred_values).correlation
    #             non_zero_pred_genes.append(gene)
    #             non_zero_corr.append(correlation)
    #         corr_genes.append(str(gene))
    #         corr_val_genes.append(correlation)
    # df_non_zero_pred = pd.DataFrame({"Gene": non_zero_pred_genes, "Correlation": non_zero_corr})
    # df_non_zero_pred.to_csv(os.path.join(args.output, "gene_correlation_non_zero.csv"), index=False)
    # print("Mean of non-zero correlations:", df_non_zero_pred["Correlation"].mean())
    
    # # Validate sample correlation
    # print("Calculating statistics on sample using high correlation genes...")
    # samples = []
    # corr_val_samples = []
    # # filter such that both pred and exp only contains corr_genes
    # pred_filtered = pred[:, np.isin(gene_symbols_list, corr_genes)]
    # gt_data_df_filtered = gt_data_df.loc[:, corr_genes].reindex(columns=corr_genes)
    # for i, sample in enumerate(gt_data_df_filtered.index):
    #     pred_values = pred_filtered[i, :].flatten()
    #     exp_values = gt_data_df_filtered.iloc[i, :].values.flatten()
    #     correlation = spearmanr(exp_values, pred_values).correlation
    #     corr_val_samples.append(correlation)
    #     samples.append(sample)

    # corr_val_samples_non_zero = []
    # pred_filtered_non_zero = pred[:, np.isin(gene_symbols_list, non_zero_pred_genes)]
    # gt_data_df_filtered_non_zero = gt_data_df.loc[:, non_zero_pred_genes].reindex(columns=non_zero_pred_genes)
    # for i, sample in enumerate(gt_data_df_filtered_non_zero.index):
    #     pred_values = pred_filtered_non_zero[i, :].flatten()
    #     exp_values = gt_data_df_filtered_non_zero.iloc[i, :].values.flatten()
    #     correlation = spearmanr(exp_values, pred_values).correlation
    #     corr_val_samples_non_zero.append(correlation)
    
    # print("Mean sample correlation all genes:", np.mean(corr_val_samples))
    # print("Std sample correlation all genes:", np.std(corr_val_samples))
    # print("Mean sample correlation non-zero genes:", np.mean(corr_val_samples_non_zero))
    # print("Std sample correlation non-zero genes:", np.std(corr_val_samples_non_zero))

if __name__ == "__main__":
    main()