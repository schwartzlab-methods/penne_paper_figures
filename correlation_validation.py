"""
Validate gene expression predictions against ground-truth RNA-seq data.

High-confidence genes are selected with a two-part criterion:
1. Varying genes (std > 0 in both GT and predictions): sample-shuffled Mean-Centered
   MAE permutation test (BH FDR < alpha).
2. Non-varying genes (std == 0 in GT or predictions): exact leave-one-out expected
   random-gene error paired Wilcoxon test across samples (BH FDR < alpha).
"""

import argparse
import os
import re
from collections import OrderedDict

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import false_discovery_control, mannwhitneyu, rankdata, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, roc_curve

if True:  # In order to bypass isort when saving
    from altairThemes import altairThemes
alt.themes.register("publishTheme", altairThemes.publishTheme)


def parse_gt_files(files: list[str]) -> pd.DataFrame:
    '''Parse ground truth files and return a DataFrame.

    Args:
        files (list[str]): List of paths to the ground truth files.

    Returns:
        pd.DataFrame: DataFrame containing the ground truth data.
    '''
    gt_data = []
    for f in files:
        exp_name = str(os.path.basename(f)).replace('_gene_counts_gene_symbols.txt', '')
        df = pd.read_csv(f, sep='\t', header=0, names=[exp_name, "gene_symbol"])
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

    plt.figure(figsize=(12, 12))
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
    plt.figure(figsize=(12, 12))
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


def _infer_experiment_groups(sample_labels: np.ndarray) -> OrderedDict[str, np.ndarray]:
    """Group replicate sample labels by stripping trailing _<digits> suffixes."""
    groups: OrderedDict[str, list[int]] = OrderedDict()
    for idx, label in enumerate(sample_labels):
        exp_name = re.sub(r"_\d+$", "", str(label))
        groups.setdefault(exp_name, []).append(idx)
    return OrderedDict((k, np.asarray(v, dtype=np.int64)) for k, v in groups.items())


def _plot_varying_diagnostics(df_var: pd.DataFrame, output_dir: str, alpha: float) -> None:
    """Save p-value/q-value distributions and observed vs permuted Mean-Centered MAE plots."""
    edges = np.linspace(0.0, 1.0, 51)
    p_vals = df_var["P_Value"].to_numpy()
    q_vals = df_var["BH_Q_Value"].to_numpy()
    n_var = len(df_var)

    # 1. P-value & BH Q-value histograms (PNG + Altair HTML)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    specs = (
        (axes[0], p_vals, "Permutation P-Value", "Permutation P-Value", f"p = {alpha}", True),
        (axes[1], q_vals, "BH-Adjusted Q-Value", "BH-Adjusted Q-Value", f"q = {alpha}", False),
    )
    bin_rows = []
    for ax, vals, title, xlabel, cutoff_label, show_unif in specs:
        counts, _ = np.histogram(vals, bins=edges)
        ax.hist(vals, bins=edges, color="steelblue", edgecolor="white", linewidth=0.5)
        ax.axvline(x=alpha, color="crimson", linestyle="--", linewidth=1.5, label=cutoff_label)
        if show_unif and n_var > 0:
            ax.axhline(y=n_var / 50.0, color="gray", linestyle="--", linewidth=1.2, label="Uniform expectation")
        n_sig = int(np.sum(vals < alpha))
        ax.set_title(f"Varying Genes Mean-Centered MAE: {title}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of Genes")
        ax.set_xlim(0.0, 1.0)
        ax.legend(loc="upper right")
        ax.text(
            0.97, 0.78 if show_unif else 0.85,
            f"n = {n_var}\n< {alpha}: {n_sig} ({100.0 * n_sig / max(n_var, 1):.1f}%)",
            transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"),
            fontsize=9,
        )
        for b_idx, cnt in enumerate(counts):
            bin_rows.append({
                "Distribution": title,
                "BinStart": float(edges[b_idx]),
                "BinEnd": float(edges[b_idx + 1]),
                "BinRange": f"[{edges[b_idx]:.2f}, {edges[b_idx + 1]:.2f})",
                "Count": int(cnt),
            })

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "varying_centered_mae_pvalue_and_qvalue_dist.png"), dpi=150)
    plt.close(fig)

    with alt.themes.enable("publishTheme"):
        bin_df = pd.DataFrame(bin_rows)
        bars = alt.Chart(bin_df).mark_bar().encode(
            x=alt.X("BinStart:Q", bin="binned", title="Value", scale=alt.Scale(domain=[0, 1])),
            x2="BinEnd:Q",
            y=alt.Y("Count:Q", title="Number of Genes"),
            tooltip=["Distribution:N", "BinRange:N", "Count:Q"],
        ).properties(width=320, height=260)
        rule = alt.Chart(pd.DataFrame({"x": [alpha]})).mark_rule(color="crimson", strokeDash=[5, 5]).encode(x="x:Q")
        dist_chart = alt.layer(bars, rule, data=bin_df).facet(
            column=alt.Column("Distribution:N", title=None, sort=["Permutation P-Value", "BH-Adjusted Q-Value"])
        ).properties(title="Varying Genes Mean-Centered MAE P-Value & BH Q-Value Distributions").resolve_scale(y="independent")
        dist_chart.save(os.path.join(output_dir, "varying_centered_mae_pvalue_and_qvalue_dist.html"))

    # 2. Observed vs Permuted Mean-Centered MAE scatter (PNG + Altair HTML)
    bh_mask = df_var["Is_High_Confidence"].to_numpy()
    p_mask = (p_vals < alpha) & (~bh_mask)
    ns_mask = p_vals >= alpha

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for mask, color, alpha_pt, size, lbl in (
        (ns_mask, "slategray", 0.22, 7, f"p >= {alpha} (n={int(np.sum(ns_mask))})"),
        (p_mask, "darkorange", 0.45, 9, f"p < {alpha} only (n={int(np.sum(p_mask))})"),
        (bh_mask, "crimson", 0.70, 11, f"BH q < {alpha} (n={int(np.sum(bh_mask))})"),
    ):
        sub = df_var[mask]
        ax.scatter(sub["Observed_Error"], sub["Null_Mean_Error"], color=color, alpha=alpha_pt, s=size, label=lbl)
    max_val = float(max(df_var["Observed_Error"].max(), df_var["Null_Mean_Error"].max()))
    ax.plot([0.0, max_val], [0.0, max_val], color="black", linestyle="--", linewidth=1.2, label="y = x")
    ax.set_title("Varying Genes: Observed vs Permuted Mean-Centered MAE")
    ax.set_xlabel("Observed Mean-Centered MAE")
    ax.set_ylabel("Permuted Mean Mean-Centered MAE")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "varying_centered_mae_obs_vs_perm.png"), dpi=150)
    plt.close(fig)

    sig_domain = [f"p >= {alpha}", f"p < {alpha} only", f"BH q < {alpha}"]
    sig_tier = np.where(bh_mask, f"BH q < {alpha}", np.where(p_vals < alpha, f"p < {alpha} only", f"p >= {alpha}"))
    plot_df = pd.DataFrame({
        "Gene": df_var["Gene"].astype(str).to_numpy(),
        "Observed": np.round(df_var["Observed_Error"].to_numpy(), 5),
        "Permuted_Mean": np.round(df_var["Null_Mean_Error"].to_numpy(), 5),
        "P_Value": p_vals,
        "BH_q": q_vals,
        "Significance": sig_tier,
        "DrawOrder": np.where(bh_mask, 2, np.where(p_vals < alpha, 1, 0)),
    })
    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        scatter = alt.Chart(plot_df).mark_circle().encode(
            x=alt.X("Observed:Q", title="Observed Mean-Centered MAE"),
            y=alt.Y("Permuted_Mean:Q", title="Permuted Mean Mean-Centered MAE"),
            color=alt.Color("Significance:N", scale=alt.Scale(domain=sig_domain, range=["slategray", "darkorange", "crimson"])),
            opacity=alt.Opacity("Significance:N", scale=alt.Scale(domain=sig_domain, range=[0.25, 0.55, 0.78]), legend=None),
            size=alt.Size("Significance:N", scale=alt.Scale(domain=sig_domain, range=[16, 24, 34]), legend=None),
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
        diag = alt.Chart(pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})).mark_line(
            color="black", strokeDash=[5, 5], strokeWidth=1.2
        ).encode(x="x:Q", y="y:Q")
        alt.layer(scatter, diag).properties(
            width=420, height=360,
            title="Varying Genes: Observed vs Permuted Mean-Centered MAE",
        ).save(os.path.join(output_dir, "varying_centered_mae_obs_vs_perm.html"))


def identify_high_confidence_genes(
    gt_arr: np.ndarray,
    pred_arr: np.ndarray,
    gene_names: list[str],
    output_dir: str,
    n_permutations: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Identify high-confidence genes using Mean-Centered MAE permutation (varying) and expected random-gene error (non-varying)."""
    os.makedirs(output_dir, exist_ok=True)
    gt_arr = np.ascontiguousarray(gt_arr, dtype=np.float64)
    pred_arr = np.ascontiguousarray(pred_arr, dtype=np.float64)
    n_samples, n_genes = gt_arr.shape
    tol = 1e-12

    gt_mean = np.mean(gt_arr, axis=0)
    gt_std = np.std(gt_arr, axis=0)
    pred_mean = np.mean(pred_arr, axis=0)
    pred_std = np.std(pred_arr, axis=0)

    zero_gt = gt_std <= tol
    zero_pred = (np.sum(np.abs(pred_arr), axis=0) <= tol) | (pred_std <= tol)
    is_varying = (~zero_gt) & (~zero_pred)
    det_category = np.where(
        zero_pred & zero_gt, "Both_Zero",
        np.where(
            zero_pred & (~zero_gt), "Pred_Zero_GT_Pos",
            np.where((~zero_pred) & zero_gt, "Pred_Pos_GT_Zero", "Both_Varying"),
        ),
    )

    obs_error = np.empty(n_genes, dtype=np.float64)
    null_mean_error = np.empty(n_genes, dtype=np.float64)
    p_values = np.ones(n_genes, dtype=np.float64)
    q_values = np.ones(n_genes, dtype=np.float64)

    # 1. Varying genes: sample-shuffled Mean-Centered MAE permutation test
    n_var = int(np.sum(is_varying))
    if n_var > 0:
        gt_c = gt_arr[:, is_varying] - np.mean(gt_arr[:, is_varying], axis=0, keepdims=True)
        pred_c = pred_arr[:, is_varying] - np.mean(pred_arr[:, is_varying], axis=0, keepdims=True)
        obs_cmae = np.mean(np.abs(gt_c - pred_c), axis=0)

        count_le = np.zeros(n_var, dtype=np.int64)
        sum_imp = np.zeros(n_var, dtype=np.float64)
        rng = np.random.default_rng(seed)
        for _ in range(n_permutations):
            perm = rng.permutation(n_samples)
            perm_cmae = np.mean(np.abs(gt_c - pred_c[perm, :]), axis=0)
            imp = perm_cmae - obs_cmae
            count_le += (imp <= tol)
            sum_imp += np.where(np.abs(imp) <= tol, 0.0, imp)

        p_var = (count_le + 1) / (n_permutations + 1)
        q_var = false_discovery_control(p_var, method="bh")
        obs_error[is_varying] = obs_cmae
        null_mean_error[is_varying] = obs_cmae + (sum_imp / n_permutations)
        p_values[is_varying] = p_var
        q_values[is_varying] = q_var

    # 2. Non-varying genes: exact leave-one-out expected random-gene error + paired Wilcoxon
    nonvar_mask = ~is_varying
    if np.any(nonvar_mask):
        abs_err = np.abs(gt_arr - pred_arr)
        exp_null_err = _exact_expected_random_gene_abs_error(gt_arr, pred_arr)
        obs_nonvar = np.mean(abs_err[:, nonvar_mask], axis=0)
        null_nonvar = np.mean(exp_null_err[:, nonvar_mask], axis=0)
        p_nonvar = _paired_wilcoxon_greater_per_gene(exp_null_err[:, nonvar_mask] - abs_err[:, nonvar_mask], tol=tol)
        q_nonvar = false_discovery_control(p_nonvar, method="bh")

        obs_error[nonvar_mask] = obs_nonvar
        null_mean_error[nonvar_mask] = null_nonvar
        p_values[nonvar_mask] = p_nonvar
        q_values[nonvar_mask] = q_nonvar

    is_hc = q_values < alpha
    df_hc = pd.DataFrame({
        "Gene": [str(g) for g in gene_names],
        "Is_Varying": is_varying,
        "Detection_Category": det_category,
        "Test_Method": np.where(is_varying, "Mean_Centered_MAE_Permutation", "Expected_Random_Gene_Error_Wilcoxon"),
        "GT_Mean": gt_mean,
        "GT_Std": gt_std,
        "Pred_Mean": pred_mean,
        "Pred_Std": pred_std,
        "Observed_Error": obs_error,
        "Null_Mean_Error": null_mean_error,
        "Error_Improvement": null_mean_error - obs_error,
        "P_Value": p_values,
        "BH_Q_Value": q_values,
        "Is_High_Confidence": is_hc,
    })
    df_hc.to_csv(os.path.join(output_dir, "high_confidence_gene_evaluation.csv"), index=False)

    hc_sorted = df_hc[df_hc["Is_High_Confidence"]].sort_values(
        by=["Is_Varying", "BH_Q_Value", "Error_Improvement"], ascending=[False, True, False]
    )
    txt_exports = (
        ("high_confidence_genes.txt", hc_sorted),
        ("high_confidence_genes_varying.txt", hc_sorted[hc_sorted["Is_Varying"]]),
        ("high_confidence_genes_non_varying.txt", hc_sorted[~hc_sorted["Is_Varying"]]),
    )
    for fname, sub in txt_exports:
        with open(os.path.join(output_dir, fname), "w") as f:
            f.write("\n".join(sub["Gene"].tolist()))

    if n_var > 0:
        _plot_varying_diagnostics(df_hc[df_hc["Is_Varying"]], output_dir, alpha)

    return df_hc


def _compute_scope_statistics(
    gt_sub: np.ndarray,
    pred_sub: np.ndarray,
    sample_names: list[str],
    gene_names: list[str],
    is_varying: np.ndarray,
) -> dict:
    """Compute data and summary metrics needed for the 4-panel scope evaluation."""
    gt_mean = np.mean(gt_sub, axis=0)
    pred_mean = np.mean(pred_sub, axis=0)
    zero_pred = pred_mean <= 1e-12

    if np.any(zero_pred) and np.any(~zero_pred):
        _, mwu_p = mannwhitneyu(gt_mean[~zero_pred], gt_mean[zero_pred], alternative="greater")
        mwu_p = float(mwu_p)
    else:
        mwu_p = float("nan")

    roc_curves = []
    auroc_by_thresh = {}
    for thresh in (0.0, 1.0, 2.0, 4.0):
        y_true = (gt_mean > thresh).astype(int)
        if np.sum(y_true) == 0 or np.sum(y_true) == len(y_true):
            auroc_by_thresh[thresh] = float("nan")
            continue
        fpr, tpr, _ = roc_curve(y_true, pred_mean)
        auc_val = float(roc_auc_score(y_true, pred_mean))
        auroc_by_thresh[thresh] = auc_val
        roc_curves.append((thresh, fpr, tpr, auc_val))

    if len(gt_mean) > 1 and np.std(gt_mean) > 1e-12 and np.std(pred_mean) > 1e-12:
        mean_sp_res = spearmanr(gt_mean, pred_mean)
        mean_sp_rho, mean_sp_p = float(mean_sp_res.correlation), float(mean_sp_res.pvalue)
    else:
        mean_sp_rho, mean_sp_p = float("nan"), float("nan")
    mean_expr_mae = float(np.mean(np.abs(gt_mean - pred_mean)))

    per_gene_sp_all = _vectorized_per_gene_spearman(gt_sub, pred_sub)
    per_gene_sp = per_gene_sp_all[np.isfinite(per_gene_sp_all)]

    per_sample_sp_list = []
    per_sample_names = []
    for i, s_name in enumerate(sample_names):
        if np.std(gt_sub[i]) > 1e-12 and np.std(pred_sub[i]) > 1e-12:
            val = float(spearmanr(gt_sub[i], pred_sub[i]).correlation)
            if np.isfinite(val):
                per_sample_sp_list.append(val)
                per_sample_names.append(str(s_name))
    per_sample_sp = np.asarray(per_sample_sp_list, dtype=np.float64)

    return {
        "gt_mean": gt_mean,
        "pred_mean": pred_mean,
        "zero_pred": zero_pred,
        "mwu_p": mwu_p,
        "roc_curves": roc_curves,
        "auroc_by_thresh": auroc_by_thresh,
        "mean_sp_rho": mean_sp_rho,
        "mean_sp_p": mean_sp_p,
        "mean_expr_mae": mean_expr_mae,
        "per_gene_sp": per_gene_sp,
        "per_sample_sp": per_sample_sp,
        "per_sample_names": per_sample_names,
        "gene_names": gene_names,
        "is_varying": is_varying,
    }


def _save_scope_png(stats: dict, scope_label: str, gene_set_label: str, out_path: str) -> None:
    """Save 2x2 matplotlib figure for a given scope and gene set."""
    gt_mean = stats["gt_mean"]
    pred_mean = stats["pred_mean"]
    zero_pred = stats["zero_pred"]
    is_var = stats["is_varying"]
    n_genes = len(gt_mean)
    n_samples = len(stats["per_sample_sp"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # (1) GT distribution for Pred == 0 vs Pred > 0
    det_df = pd.DataFrame({
        "Prediction": np.where(zero_pred, "Pred == 0", "Pred > 0"),
        "GT_Mean": gt_mean,
    })
    order = [lbl for lbl in ("Pred > 0", "Pred == 0") if lbl in det_df["Prediction"].values]
    sns.violinplot(data=det_df, x="Prediction", y="GT_Mean", order=order, ax=axes[0, 0], inner="box")
    axes[0, 0].set_title("(1) GT Expression by Predicted Zero vs Non-Zero")
    axes[0, 0].set_xlabel("")
    axes[0, 0].set_ylabel("Mean GT log2(CPM+1)")
    n_z, n_nz = int(np.sum(zero_pred)), int(np.sum(~zero_pred))
    med_z = f"{np.median(gt_mean[zero_pred]):.2f}" if n_z > 0 else "N/A"
    med_nz = f"{np.median(gt_mean[~zero_pred]):.2f}" if n_nz > 0 else "N/A"
    mwu_str = f"{stats['mwu_p']:.2e}" if np.isfinite(stats["mwu_p"]) else "N/A"
    axes[0, 0].text(
        0.97, 0.95,
        f"Pred==0 (n={n_z}): med={med_z}\nPred>0  (n={n_nz}): med={med_nz}\nMWU p = {mwu_str}",
        transform=axes[0, 0].transAxes, ha="right", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"), fontsize=9,
    )

    # (2) Binary expression ROC
    for thresh, fpr, tpr, auc_val in stats["roc_curves"]:
        axes[0, 1].plot(fpr, tpr, linewidth=1.8, label=f"GT_Mean > {thresh:.1f} (AUROC={auc_val:.3f})")
    axes[0, 1].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, label="Random (0.500)")
    axes[0, 1].set_title("(2) Binary Expression Detection ROC (Pred_Mean)")
    axes[0, 1].set_xlabel("False Positive Rate")
    axes[0, 1].set_ylabel("True Positive Rate")
    axes[0, 1].legend(loc="lower right", fontsize=8.5)

    # (3) Pred vs GT mean expression scatter (1 point per gene)
    for mask, color, lbl in (
        (~is_var, "darkorange", f"Non-Varying (n={int(np.sum(~is_var))})"),
        (is_var, "steelblue", f"Varying (n={int(np.sum(is_var))})"),
    ):
        if np.any(mask):
            axes[1, 0].scatter(gt_mean[mask], pred_mean[mask], alpha=0.30, s=8, color=color, label=lbl)
    max_val = float(max(np.max(gt_mean), np.max(pred_mean), 1e-6))
    axes[1, 0].plot([0.0, max_val], [0.0, max_val], color="black", linestyle="--", linewidth=1.1, label="y = x")
    axes[1, 0].set_title(
        f"(3) Mean GT vs Predicted Expression (1 pt/gene)\n"
        f"Spearman rho={stats['mean_sp_rho']:.3f} (p={stats['mean_sp_p']:.2e}), MAE={stats['mean_expr_mae']:.3f}"
    )
    axes[1, 0].set_xlabel("Mean GT Expression (across samples)")
    axes[1, 0].set_ylabel("Mean Predicted Expression (across samples)")
    axes[1, 0].legend(loc="upper left", fontsize=8.5)

    # (4) Per-gene and per-sample Spearman box plots
    pg_sp = stats["per_gene_sp"]
    ps_sp = stats["per_sample_sp"]
    box_vals = []
    box_labels = []
    if len(pg_sp) > 0:
        box_vals.append(pg_sp)
        box_labels.append(f"Per-Gene\n(n={len(pg_sp)})")
    if len(ps_sp) > 0:
        box_vals.append(ps_sp)
        box_labels.append(f"Per-Sample\n(n={len(ps_sp)})")
    if box_vals:
        bp = axes[1, 1].boxplot(box_vals, labels=box_labels, patch_artist=True, showfliers=False)
        colors = ["steelblue", "darkorange"][:len(box_vals)]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        if len(ps_sp) > 0:
            ps_x = len(box_vals)
            rng = np.random.default_rng(0)
            jitter = rng.uniform(-0.08, 0.08, size=len(ps_sp))
            axes[1, 1].scatter(np.full(len(ps_sp), ps_x) + jitter, ps_sp, color="black", s=18, alpha=0.75, zorder=3)
    axes[1, 1].axhline(y=0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1, 1].set_ylim(-1.05, 1.05)
    axes[1, 1].set_title("(4) Per-Gene & Per-Sample Spearman Correlation")
    axes[1, 1].set_ylabel("Spearman Correlation")
    pg_txt = f"Per-Gene:   med={np.median(pg_sp):.3f}, mean={np.mean(pg_sp):.3f}" if len(pg_sp) > 0 else "Per-Gene:   N/A"
    ps_txt = f"Per-Sample: med={np.median(ps_sp):.3f}, mean={np.mean(ps_sp):.3f}" if len(ps_sp) > 0 else "Per-Sample: N/A"
    axes[1, 1].text(
        0.03, 0.04, f"{pg_txt}\n{ps_txt}",
        transform=axes[1, 1].transAxes, ha="left", va="bottom",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="lightgray"), fontsize=8.5,
    )

    fig.suptitle(f"{scope_label} | {gene_set_label} (n_genes={n_genes}, n_samples={n_samples})", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_scope_altair(stats: dict, scope_label: str, gene_set_label: str, out_path: str) -> None:
    """Save 2x2 interactive Altair HTML figure for a given scope and gene set."""
    gt_mean = stats["gt_mean"]
    pred_mean = stats["pred_mean"]
    zero_pred = stats["zero_pred"]
    is_var = stats["is_varying"]

    with alt.data_transformers.enable("default", max_rows=None), alt.themes.enable("publishTheme"):
        # (1) Boxplot GT_Mean for Pred > 0 vs Pred == 0
        det_df = pd.DataFrame({
            "Prediction": np.where(zero_pred, "Pred == 0", "Pred > 0"),
            "GT_Mean": np.round(gt_mean, 4),
        })
        n_z, n_nz = int(np.sum(zero_pred)), int(np.sum(~zero_pred))
        med_z = f"{np.median(gt_mean[zero_pred]):.2f}" if n_z > 0 else "N/A"
        med_nz = f"{np.median(gt_mean[~zero_pred]):.2f}" if n_nz > 0 else "N/A"
        mwu_str = f"{stats['mwu_p']:.2e}" if np.isfinite(stats["mwu_p"]) else "N/A"
        p1 = alt.Chart(det_df).mark_boxplot(size=55).encode(
            x=alt.X("Prediction:N", sort=["Pred > 0", "Pred == 0"], title=None),
            y=alt.Y("GT_Mean:Q", title="Mean GT log2(CPM+1)"),
            color=alt.Color(
                "Prediction:N",
                scale=alt.Scale(domain=["Pred > 0", "Pred == 0"], range=["steelblue", "slategray"]),
                legend=None,
            ),
        ).properties(
            width=360, height=280,
            title=alt.TitleParams(
                text="(1) GT Expression by Predicted Zero vs Non-Zero",
                subtitle=f"Pred==0 (n={n_z}, med={med_z}) | Pred>0 (n={n_nz}, med={med_nz}) | MWU p={mwu_str}",
            ),
        )

        # (2) Binary ROC curves
        roc_rows = []
        roc_labels = []
        roc_palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        for thresh, fpr, tpr, auc_val in stats["roc_curves"]:
            if len(fpr) > 300:
                idx = np.unique(np.round(np.linspace(0, len(fpr) - 1, 300)).astype(int))
                fpr, tpr = fpr[idx], tpr[idx]
            curve_lbl = f"GT_Mean > {thresh:.1f} (AUROC={auc_val:.3f})"
            roc_labels.append(curve_lbl)
            for f_v, t_v in zip(fpr, tpr):
                roc_rows.append({"Curve": curve_lbl, "FPR": round(float(f_v), 5), "TPR": round(float(t_v), 5), "AUROC": round(auc_val, 4)})
        diag_roc = alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})).mark_line(
            color="black", strokeDash=[5, 5], strokeWidth=1.0
        ).encode(x="x:Q", y="y:Q")
        if roc_rows:
            roc_lines = alt.Chart(pd.DataFrame(roc_rows)).mark_line(strokeWidth=2).encode(
                x=alt.X("FPR:Q", title="False Positive Rate", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("TPR:Q", title="True Positive Rate", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Curve:N", scale=alt.Scale(domain=roc_labels, range=roc_palette[:len(roc_labels)]), legend=alt.Legend(title="Threshold")),
                tooltip=[alt.Tooltip("Curve:N"), alt.Tooltip("FPR:Q", format=".4f"), alt.Tooltip("TPR:Q", format=".4f"), alt.Tooltip("AUROC:Q", format=".4f")],
            ).interactive()
            p2 = alt.layer(roc_lines, diag_roc)
        else:
            p2 = diag_roc
        p2 = p2.properties(
            width=360, height=280,
            title=alt.TitleParams(text="(2) Binary Expression Detection ROC (Pred_Mean)", subtitle="Dashed = Random (0.500)"),
        )

        # (3) Pred vs GT mean expression scatter (1 point per gene)
        scatter_df = pd.DataFrame({
            "Gene": [str(g) for g in stats["gene_names"]],
            "Gene_Type": np.where(is_var, "Varying", "Non-Varying"),
            "GT_Mean": np.round(gt_mean, 4),
            "Pred_Mean": np.round(pred_mean, 4),
        })
        max_val = float(max(np.max(gt_mean), np.max(pred_mean), 1e-6))
        scatter_layer = alt.Chart(scatter_df).mark_circle(opacity=0.35, size=18).encode(
            x=alt.X("GT_Mean:Q", title="Mean GT Expression"),
            y=alt.Y("Pred_Mean:Q", title="Mean Predicted Expression"),
            color=alt.Color("Gene_Type:N", scale=alt.Scale(domain=["Varying", "Non-Varying"], range=["steelblue", "darkorange"])),
            tooltip=[alt.Tooltip("Gene:N"), alt.Tooltip("Gene_Type:N"), alt.Tooltip("GT_Mean:Q", format=".4f"), alt.Tooltip("Pred_Mean:Q", format=".4f")],
        ).interactive()
        diag_sc = alt.Chart(pd.DataFrame({"x": [0.0, max_val], "y": [0.0, max_val]})).mark_line(
            color="black", strokeDash=[5, 5], strokeWidth=1.0
        ).encode(x="x:Q", y="y:Q")
        p3 = alt.layer(scatter_layer, diag_sc).properties(
            width=360, height=280,
            title=alt.TitleParams(
                text="(3) Mean GT vs Predicted Expression (1 pt/gene)",
                subtitle=f"Spearman rho={stats['mean_sp_rho']:.3f} (p={stats['mean_sp_p']:.2e}) | MAE={stats['mean_expr_mae']:.3f}",
            ),
        )

        # (4) Per-Gene & Per-Sample Spearman box plots
        pg_sp = stats["per_gene_sp"]
        ps_sp = stats["per_sample_sp"]
        pg_label = f"Per-Gene (n={len(pg_sp)})"
        ps_label = f"Per-Sample (n={len(ps_sp)})"
        box_df = pd.DataFrame({
            "Type": [pg_label] * len(pg_sp) + [ps_label] * len(ps_sp),
            "Spearman": np.concatenate([pg_sp, ps_sp]) if (len(pg_sp) + len(ps_sp)) > 0 else np.array([], dtype=np.float64),
        })
        box_df["Spearman"] = np.round(box_df["Spearman"], 4)
        zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="gray", strokeDash=[4, 4]).encode(y="y:Q")
        layers = [zero_rule]
        if len(box_df) > 0:
            box_layer = alt.Chart(box_df).mark_boxplot(size=55).encode(
                x=alt.X("Type:N", sort=[pg_label, ps_label], title=None),
                y=alt.Y("Spearman:Q", title="Spearman Correlation", scale=alt.Scale(domain=[-1.05, 1.05])),
                color=alt.Color("Type:N", scale=alt.Scale(domain=[pg_label, ps_label], range=["steelblue", "darkorange"]), legend=None),
            )
            layers.append(box_layer)
        if len(ps_sp) > 0:
            ps_df = pd.DataFrame({
                "Type": [ps_label] * len(ps_sp),
                "Sample": stats["per_sample_names"],
                "Spearman": np.round(ps_sp, 4),
            })
            pts = alt.Chart(ps_df).mark_circle(color="black", size=45, opacity=0.8).encode(
                x=alt.X("Type:N", sort=[pg_label, ps_label]),
                y="Spearman:Q",
                tooltip=[alt.Tooltip("Sample:N"), alt.Tooltip("Spearman:Q", format=".4f")],
            )
            layers.append(pts)
        pg_med = f"{np.median(pg_sp):.3f}" if len(pg_sp) > 0 else "N/A"
        ps_med = f"{np.median(ps_sp):.3f}" if len(ps_sp) > 0 else "N/A"
        subtitle_p4 = (
            f"Per-Gene med={pg_med} | Per-Sample med={ps_med}"
            if len(box_df) > 0 else "No non-constant genes/samples to correlate"
        )
        p4 = alt.layer(*layers).properties(
            width=360, height=280,
            title=alt.TitleParams(
                text="(4) Per-Gene & Per-Sample Spearman Correlation",
                subtitle=subtitle_p4,
            ),
        )

        row1 = alt.hconcat(p1, p2).resolve_scale(color="independent", x="independent", y="independent")
        row2 = alt.hconcat(p3, p4).resolve_scale(color="independent", x="independent", y="independent")
        combined = alt.vconcat(row1, row2).properties(
            title=f"{scope_label} | {gene_set_label} (n_genes={len(gt_mean)}, n_samples={len(ps_sp)})"
        ).resolve_scale(color="independent", x="independent", y="independent")
        combined.save(out_path)


def evaluate_and_plot_scope(
    gt_sub: np.ndarray,
    pred_sub: np.ndarray,
    sample_names: list[str],
    gene_names: list[str],
    is_varying: np.ndarray,
    scope_label: str,
    gene_set_label: str,
    out_dir: str,
    file_prefix: str,
) -> dict:
    """Compute scope metrics and save 4-panel PNG and Altair HTML plots."""
    os.makedirs(out_dir, exist_ok=True)
    stats = _compute_scope_statistics(gt_sub, pred_sub, sample_names, gene_names, is_varying)
    _save_scope_png(stats, scope_label, gene_set_label, os.path.join(out_dir, f"{file_prefix}_4panel.png"))
    _save_scope_altair(stats, scope_label, gene_set_label, os.path.join(out_dir, f"{file_prefix}_4panel.html"))

    pg_sp = stats["per_gene_sp"]
    ps_sp = stats["per_sample_sp"]
    gt_mean = stats["gt_mean"]
    zero_pred = stats["zero_pred"]
    return {
        "Scope": scope_label,
        "Gene_Set": gene_set_label,
        "N_Samples": int(gt_sub.shape[0]),
        "N_Genes": int(gt_sub.shape[1]),
        "N_Pred_Zero": int(np.sum(zero_pred)),
        "N_Pred_Pos": int(np.sum(~zero_pred)),
        "GT_Mean_Median_PredZero": float(np.median(gt_mean[zero_pred])) if np.any(zero_pred) else float("nan"),
        "GT_Mean_Median_PredPos": float(np.median(gt_mean[~zero_pred])) if np.any(~zero_pred) else float("nan"),
        "MWU_P_PredPos_GT_Higher": stats["mwu_p"],
        "AUROC_GT_gt_0": stats["auroc_by_thresh"][0.0],
        "AUROC_GT_gt_1": stats["auroc_by_thresh"][1.0],
        "AUROC_GT_gt_2": stats["auroc_by_thresh"][2.0],
        "AUROC_GT_gt_4": stats["auroc_by_thresh"][4.0],
        "MeanExpr_Spearman": stats["mean_sp_rho"],
        "MeanExpr_Spearman_P": stats["mean_sp_p"],
        "MeanExpr_MAE": stats["mean_expr_mae"],
        "PerGene_Spearman_N": int(len(pg_sp)),
        "PerGene_Spearman_Median": float(np.median(pg_sp)) if len(pg_sp) > 0 else float("nan"),
        "PerGene_Spearman_Mean": float(np.mean(pg_sp)) if len(pg_sp) > 0 else float("nan"),
        "PerSample_Spearman_Median": float(np.median(ps_sp)) if len(ps_sp) > 0 else float("nan"),
        "PerSample_Spearman_Mean": float(np.mean(ps_sp)) if len(ps_sp) > 0 else float("nan"),
    }


def plot_by_experiment_comparison(df_summary: pd.DataFrame, output_dir: str) -> None:
    """Plot cross-experiment comparison of key metrics for All Genes vs High-Confidence Genes."""
    exp_df = df_summary[df_summary["Scope"] != "all_samples"].copy()
    if len(exp_df) == 0:
        return

    metrics = (
        ("AUROC_GT_gt_1", "Binary Detection AUROC (GT > 1.0)"),
        ("MeanExpr_Spearman", "Mean Pred vs GT Spearman"),
        ("PerSample_Spearman_Mean", "Mean Per-Sample Spearman"),
        ("PerGene_Spearman_Mean", "Mean Per-Gene Spearman"),
    )
    scopes = list(OrderedDict.fromkeys(exp_df["Scope"].tolist()))
    gene_sets = ["all_genes", "high_confidence_genes"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    x = np.arange(len(scopes))
    w = 0.36
    for ax, (col, title) in zip(axes.flat, metrics):
        for idx, (gs, color, label) in enumerate((
            ("all_genes", "steelblue", "All Genes"),
            ("high_confidence_genes", "crimson", "High-Confidence Genes"),
        )):
            sub = exp_df[exp_df["Gene_Set"] == gs].set_index("Scope").reindex(scopes)
            vals = sub[col].to_numpy(dtype=np.float64)
            offset = (-0.5 + idx) * w
            ax.bar(x + offset, vals, width=w, color=color, alpha=0.85, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels(scopes, rotation=20, ha="right")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.5)
    fig.suptitle("Per-Experiment Performance: All Genes vs High-Confidence Genes", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(os.path.join(output_dir, "by_experiment_comparison.png"), dpi=150)
    plt.close(fig)

    long_rows = []
    for col, title in metrics:
        for row in exp_df.itertuples(index=False):
            val = getattr(row, col)
            if np.isfinite(val):
                long_rows.append({
                    "Experiment": row.Scope,
                    "Gene_Set": row.Gene_Set,
                    "Metric": title,
                    "Value": round(float(val), 4),
                })
    if long_rows:
        with alt.themes.enable("publishTheme"):
            long_df = pd.DataFrame(long_rows)
            chart = alt.Chart(long_df).mark_bar().encode(
                x=alt.X("Experiment:N", sort=scopes, title=None),
                xOffset="Gene_Set:N",
                y=alt.Y("Value:Q", title="Score"),
                color=alt.Color("Gene_Set:N", scale=alt.Scale(domain=gene_sets, range=["steelblue", "crimson"])),
                tooltip=["Experiment:N", "Gene_Set:N", "Metric:N", alt.Tooltip("Value:Q", format=".4f")],
            ).properties(width=280, height=220).facet(
                facet=alt.Facet("Metric:N", title=None, sort=[m[1] for m in metrics]),
                columns=2,
            ).resolve_scale(y="independent").properties(
                title="Per-Experiment Performance: All Genes vs High-Confidence Genes"
            )
            chart.save(os.path.join(output_dir, "by_experiment_comparison.html"))


def run_enrichr_analysis(
    gene_list: list[str],
    output_dir: str,
    gene_sets: str = "GO_Biological_Process_2025",
    cutoff: float = 0.25,
    top_n: int = 20,
) -> pd.DataFrame:
    """Run EnrichR pathway enrichment on high-confidence varying genes and save plots/tables."""
    enrichr_dir = os.path.join(output_dir, "enrichr_varying_genes")
    os.makedirs(enrichr_dir, exist_ok=True)
    if len(gene_list) == 0:
        msg = "Skipping EnrichR: 0 high-confidence varying genes found."
        print(msg)
        with open(os.path.join(enrichr_dir, "enrichr_status.txt"), "w") as f:
            f.write(msg + "\n")
        return pd.DataFrame()

    from gseapy import enrichr

    enr_res = enrichr(
        gene_list=gene_list,
        gene_sets=gene_sets,
        outdir=enrichr_dir,
        cutoff=cutoff,
        verbose=True,
    )
    results_df = enr_res.results
    results_df.to_csv(os.path.join(enrichr_dir, "enrichr_varying_genes_results.csv"), index=False)

    top_terms = results_df.sort_values("Combined Score", ascending=False)
    top_terms = top_terms[(top_terms["Adjusted P-value"] < cutoff) & (top_terms["Combined Score"] > 0)]
    top_terms.to_csv(os.path.join(enrichr_dir, "enrichr_varying_genes_significant.csv"), index=False)

    status_msg = (
        f"EnrichR gene_sets={gene_sets}, input_genes={len(gene_list)}, cutoff={cutoff}, "
        f"total_terms={len(results_df)}, significant_positive_terms={len(top_terms)}"
    )
    print(status_msg)
    with open(os.path.join(enrichr_dir, "enrichr_status.txt"), "w") as f:
        f.write(status_msg + "\n")

    if len(top_terms) > 0:
        plot_terms = top_terms.head(top_n)
        fig, ax = plt.subplots(figsize=(10, max(4.0, 0.35 * len(plot_terms) + 1.5)))
        sns.barplot(x="Combined Score", y="Term", data=plot_terms, orient="h", color="indianred", ax=ax)
        ax.set_title(f"Top Enriched Gene Sets ({gene_sets}, adj p < {cutoff})")
        ax.set_xlabel("Combined Score")
        ax.set_ylabel("Gene Set")
        fig.tight_layout()
        fig.savefig(os.path.join(enrichr_dir, "enrichr_GOprocess_varying_top.png"), dpi=150)
        plt.close(fig)

        with alt.themes.enable("publishTheme"):
            altair_df = pd.DataFrame({
                "Term": plot_terms["Term"].astype(str),
                "Combined Score": np.round(plot_terms["Combined Score"].to_numpy(dtype=np.float64), 4),
                "Adjusted P-value": plot_terms["Adjusted P-value"].to_numpy(dtype=np.float64),
                "Overlap": plot_terms["Overlap"].astype(str),
                "Genes": plot_terms["Genes"].astype(str),
            })
            chart = alt.Chart(altair_df).mark_bar().encode(
                x=alt.X("Combined Score:Q", title="Combined Score"),
                y=alt.Y("Term:N", sort="-x", title="Gene Set"),
                color=alt.value("indianred"),
                tooltip=[
                    alt.Tooltip("Term:N"),
                    alt.Tooltip("Combined Score:Q", format=".2f"),
                    alt.Tooltip("Adjusted P-value:Q", format=".4g"),
                    alt.Tooltip("Overlap:N"),
                    alt.Tooltip("Genes:N"),
                ],
            ).properties(
                title=f"Top Positively Enriched Gene Sets ({gene_sets}, adj p < {cutoff})"
            ).interactive()
            chart.save(os.path.join(enrichr_dir, "enrichr_GOprocess_varying_top_altair.html"))

    return results_df


def main():
    print("Starting correlation validation...")
    parser = argparse.ArgumentParser(description="Validate gene expression predictions and select high-confidence genes")
    parser.add_argument('--pred_npy', type=str, required=True, help='Path to the predicted npy file')
    parser.add_argument('--exp_label', type=str, required=True, help='Path to the expression label npy file')
    parser.add_argument('--gene_list', type=str, required=True, help='Path to the gene symbol list npy')
    parser.add_argument('--ground_truth', type=str, required=True, help='Path to the ground truth directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory path')
    parser.add_argument('--n_permutations', type=int, default=10000, help='Number of sample permutations for varying genes')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for permutation test')
    parser.add_argument('--alpha', type=float, default=0.05, help='BH FDR significance threshold')
    parser.add_argument('--permute_image', action='store_true', help='Randomly permute image-level predictions before grouping as a baseline')
    parser.add_argument('--enrichr_gene_sets', type=str, default='GO_Biological_Process_2025', help='EnrichR gene set library for high-confidence varying genes')
    parser.add_argument('--enrichr_cutoff', type=float, default=0.25, help='EnrichR adjusted p-value cutoff')
    parser.add_argument('--skip_enrichr', action='store_true', help='Skip EnrichR pathway enrichment analysis')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    gt_files = [
        os.path.join(args.ground_truth, f)
        for f in os.listdir(args.ground_truth)
        if f.endswith('_gene_symbols.txt')
    ]

    gene_symbols_list = np.load(args.gene_list, allow_pickle=True).reshape(-1)
    pred_raw = np.load(args.pred_npy)
    exp_label = np.load(args.exp_label, allow_pickle=True).reshape(-1)
    if args.permute_image:
        rng_img = np.random.default_rng(args.seed + 1)
        pred_raw = pred_raw[rng_img.permutation(pred_raw.shape[0])]
        print(f"Permuted {pred_raw.shape[0]} image predictions with seed={args.seed + 1} (--permute_image).")

    pred_df = pd.DataFrame(pred_raw, columns=gene_symbols_list, index=exp_label).groupby(exp_label).mean()
    labels = pred_df.index.values
    gt_data_df = parse_gt_files(gt_files).reindex(labels)

    common_genes = gt_data_df.columns.intersection(gene_symbols_list)
    common_genes_ordered = [gene for gene in gene_symbols_list if gene in common_genes]
    gt_data_df = gt_data_df.reindex(columns=common_genes_ordered)
    pred_arr = np.ascontiguousarray(pred_df.values[:, np.isin(gene_symbols_list, common_genes)], dtype=np.float64)
    gt_arr = np.ascontiguousarray(gt_data_df.to_numpy(dtype=np.float64))
    print(f"Aligned shape: samples={gt_arr.shape[0]}, common_genes={gt_arr.shape[1]}")

    df_hc = identify_high_confidence_genes(
        gt_arr,
        pred_arr,
        common_genes_ordered,
        args.output,
        n_permutations=args.n_permutations,
        seed=args.seed,
        alpha=args.alpha,
    )
    is_var = df_hc["Is_Varying"].to_numpy()
    hc_mask = df_hc["Is_High_Confidence"].to_numpy()

    hc_varying_genes = df_hc[df_hc["Is_High_Confidence"] & df_hc["Is_Varying"]].sort_values(
        by=["BH_Q_Value", "Error_Improvement"], ascending=[True, False]
    )["Gene"].tolist()
    enrichr_summary = "skipped"
    if not args.skip_enrichr:
        enr_df = run_enrichr_analysis(
            hc_varying_genes,
            args.output,
            gene_sets=args.enrichr_gene_sets,
            cutoff=args.enrichr_cutoff,
        )
        if len(hc_varying_genes) == 0:
            enrichr_summary = "0 varying genes (skipped)"
        else:
            n_sig_terms = int(((enr_df["Adjusted P-value"] < args.enrichr_cutoff) & (enr_df["Combined Score"] > 0)).sum()) if len(enr_df) > 0 else 0
            enrichr_summary = f"{n_sig_terms} significant terms ({args.enrichr_gene_sets}, adj p < {args.enrichr_cutoff})"

    gene_sets = [
        ("all_genes", np.ones(len(common_genes_ordered), dtype=bool)),
        ("high_confidence_genes", hc_mask),
    ]
    sample_names = [str(s) for s in labels]
    summary_rows = []

    for gs_name, gs_mask in gene_sets:
        if not np.any(gs_mask):
            continue
        gs_genes = [g for g, keep in zip(common_genes_ordered, gs_mask) if keep]
        row = evaluate_and_plot_scope(
            gt_arr[:, gs_mask],
            pred_arr[:, gs_mask],
            sample_names,
            gs_genes,
            is_var[gs_mask],
            scope_label="all_samples",
            gene_set_label=gs_name,
            out_dir=args.output,
            file_prefix=f"all_{len(sample_names)}_samples_{gs_name}",
        )
        summary_rows.append(row)

    exp_groups = _infer_experiment_groups(labels)
    if 1 < len(exp_groups) < len(labels) and any(len(idx) >= 2 for idx in exp_groups.values()):
        exp_base_dir = os.path.join(args.output, "by_experiment")
        for exp_name, row_idx in exp_groups.items():
            exp_dir = os.path.join(exp_base_dir, exp_name)
            exp_samples = [sample_names[i] for i in row_idx]
            for gs_name, gs_mask in gene_sets:
                if not np.any(gs_mask):
                    continue
                gs_genes = [g for g, keep in zip(common_genes_ordered, gs_mask) if keep]
                row = evaluate_and_plot_scope(
                    gt_arr[np.ix_(row_idx, gs_mask)],
                    pred_arr[np.ix_(row_idx, gs_mask)],
                    exp_samples,
                    gs_genes,
                    is_var[gs_mask],
                    scope_label=exp_name,
                    gene_set_label=gs_name,
                    out_dir=exp_dir,
                    file_prefix=f"{exp_name}_{gs_name}",
                )
                summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(args.output, "evaluation_summary_by_scope.csv"), index=False)
    plot_by_experiment_comparison(df_summary, args.output)

    n_var = int(np.sum(is_var))
    n_nonvar = int(np.sum(~is_var))
    n_hc_var = int(np.sum(hc_mask & is_var))
    n_hc_nonvar = int(np.sum(hc_mask & (~is_var)))
    summary_lines = [
        "======================================== HIGH-CONFIDENCE GENE SUMMARY ========================================",
        f"Samples = {gt_arr.shape[0]}, Common genes = {gt_arr.shape[1]}, n_permutations = {args.n_permutations}, seed = {args.seed}, BH alpha = {args.alpha}, permute_image = {args.permute_image}",
        f"Varying genes (std > 0 in GT & pred):        {n_hc_var} / {n_var} ({100.0 * n_hc_var / max(n_var, 1):.2f}%) high-confidence (Mean-Centered MAE perm BH < {args.alpha})",
        f"Non-varying genes (std == 0 in GT or pred):  {n_hc_nonvar} / {n_nonvar} ({100.0 * n_hc_nonvar / max(n_nonvar, 1):.2f}%) high-confidence (Expected random-gene error Wilcoxon BH < {args.alpha})",
        f"Total high-confidence genes:                 {int(np.sum(hc_mask))} / {len(hc_mask)} ({100.0 * np.mean(hc_mask):.2f}%)",
        f"EnrichR (varying high-confidence genes):     {enrichr_summary}",
        "--- Evaluation Summary by Scope & Gene Set ---",
    ]
    for row in df_summary.itertuples(index=False):
        summary_lines.append(
            f"  [{row.Scope} | {row.Gene_Set}] n_samples={row.N_Samples}, n_genes={row.N_Genes}: "
            f"Pred==0={row.N_Pred_Zero} (GT_med={row.GT_Mean_Median_PredZero:.2f}), Pred>0={row.N_Pred_Pos} (GT_med={row.GT_Mean_Median_PredPos:.2f}), MWU p={row.MWU_P_PredPos_GT_Higher:.2e} | "
            f"AUROC(GT>1)={row.AUROC_GT_gt_1:.4f} | MeanExpr Sp={row.MeanExpr_Spearman:.4f} (MAE={row.MeanExpr_MAE:.4f}) | "
            f"PerGene Sp med={row.PerGene_Spearman_Median:.4f} (mean={row.PerGene_Spearman_Mean:.4f}, n={row.PerGene_Spearman_N}) | "
            f"PerSample Sp med={row.PerSample_Spearman_Median:.4f} (mean={row.PerSample_Spearman_Mean:.4f})"
        )

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(args.output, "summary.txt"), "w") as f:
        f.write(summary_text + "\n")
    print(summary_text)


if __name__ == "__main__":
    main()
