'''
Code to validate cell-cycle dynamics in time-lapse PCM + Geminin-Clover datasets.
Supports:
- approach1_sync (default): In silico synchronization using event-aligned native 224x224 PCM patches
  centered on tracked single cells across 0-72h around mitotic exit and G1/S entry, paired with
  clock-time- and density-matched controls, density regression, and cluster-robust inference.
- legacy_grid: Original whole-FOV 256x256 grid averaging workflow.
'''
from __future__ import annotations

import argparse
import os
from itertools import chain

import altair as alt
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from scipy import signal
from scipy.cluster.hierarchy import dendrogram, fcluster, leaves_list, linkage
from scipy.fft import rfft, rfftfreq
from scipy.stats import fisher_exact, pearsonr, spearmanr, zscore
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from toomanycells import TooManyCells as tmc
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel
import umap

from _feature_extractors import init_spaghetti, pre_processing_phikon
from cell_cycle_sync import (
    build_clock_and_density_matched_controls,
    compute_aligned_sync_statistics,
    compute_module_sync_curves,
    compute_within_track_xcorr_vs_patch_swap,
    detect_cell_cycle_landmarks,
    discover_time_series,
    extract_and_infer_native_patches,
    segment_and_quantify_fov,
    track_cells_across_frames,
)
from dataset import ShaneSeqCellTypeDataset
from model import GeneExpPredVisiumHD

if True:  # In order to bypass isort when saving
    from altairThemes import altairThemes
alt.themes.register("publishTheme", altairThemes.publishTheme)
alt.themes.enable("publishTheme")


GMT_DIR = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/particular_pathway"
LOCAL_GMT_PATHS = {
    "TRRUST_2019": "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/trrust_transcription_factor_2019/TRRUST_Transcription_Factors_2019.gmt",
    "MSigDB_Hallmark": "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/hallmark.gmt",
    "MSigDB_C2": "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/c2_gene_sets.gmt",
}


def load_gmt_genes(gmt_path: str) -> list[str]:
    """Read gene symbols from a single-row or multi-row GMT file."""
    genes: list[str] = []
    if not os.path.exists(gmt_path):
        return genes
    with open(gmt_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) > 2:
                genes.extend([g.strip() for g in parts[2:] if g.strip()])
    return sorted(set(genes))


def build_apriori_cell_cycle_modules() -> dict[str, list[str]]:
    """Define a priori canonical cell-cycle modules from literature + local MSigDB GMTs."""
    modules: dict[str, list[str]] = {
        "G1_Arrest_CDKN1": ["CDKN1A", "CDKN1B"],
        "S_Replication_Core": ["PCNA", "MCM4", "MCM7", "RRM2", "DUT", "GINS4", "RFC2"],
        "G2M_Mitotic_Core": [
            "CCNB2",
            "TOP2A",
            "TPX2",
            "NUF2",
            "CEP55",
            "MELK",
            "HJURP",
            "BUB3",
            "KIF22",
        ],
    }
    gmt_map = {
        "G1_PHASE_MSigDB": os.path.join(GMT_DIR, "G1_PHASE_OF_MITOTIC_CELL_CYCLE.v2026.1.Hs.gmt"),
        "HALLMARK_E2F_TARGETS": os.path.join(GMT_DIR, "HALLMARK_E2F_TARGETS.v2025.1.Hs.gmt"),
        "HALLMARK_G2M_CHECKPOINT": os.path.join(GMT_DIR, "HALLMARK_G2M_CHECKPOINT.v2025.1.Hs.gmt"),
        "KEGG_CELL_CYCLE": os.path.join(GMT_DIR, "KEGG_CELL_CYCLE.v2025.1.Hs.gmt"),
    }
    for name, path in gmt_map.items():
        gs = load_gmt_genes(path)
        if gs:
            modules[name] = gs
    return modules


def load_gene_names_and_filter(
    gene_names_path: str,
    output_dir: str,
    gene_set_arg: str | None = None,
    genes_to_use_path: str | None = None,
) -> tuple[np.ndarray, str, np.ndarray | None]:
    """Load model output gene symbols and build boolean/index filter masks."""
    if gene_names_path.endswith(".tsv.gz"):
        genes = np.loadtxt(gene_names_path, dtype=str, delimiter="\t")
        gene_names = genes[:, 1].reshape(-1)
        gene_symbols = genes[:, 0].reshape(-1)
        np.save(os.path.join(output_dir, "gene_symbols.npy"), gene_symbols)
    else:
        with open(gene_names_path, "r") as f:
            gene_names = [line.strip() for line in f.readlines() if "Unnamed: 0" not in line]
        gene_names = np.array(gene_names).reshape(-1)
    np.save(os.path.join(output_dir, "gene_names.npy"), gene_names)

    if gene_set_arg:
        if os.path.exists(gene_set_arg):
            with open(gene_set_arg, "r") as f:
                file_L = f.readline().strip().split("\t")
            gene_set = set(file_L[2:])
            gene_set_name = file_L[0]
        else:
            gene_set = set(gene_set_arg.strip().split(","))
            gene_set_name = gene_set_arg
    else:
        gene_set = set(gene_names)
        gene_set_name = "all_genes"

    keep_mask = np.isin(gene_names, list(gene_set))
    if not np.any(keep_mask):
        raise ValueError("No genes from the gene set found in the predicted gene list.")

    if genes_to_use_path:
        genes_to_use = np.loadtxt(genes_to_use_path, dtype=str).reshape(-1)
        keep_mask = keep_mask & np.isin(gene_names, genes_to_use)
        if not np.any(keep_mask):
            raise ValueError("No genes remained after applying --genes_to_use filter.")

    return gene_names, gene_set_name, keep_mask


def load_phikon_and_model(
    model_path: str,
    spaghetti_model: str | None,
    num_genes: int,
) -> GeneExpPredVisiumHD:
    """Load Phikon-v2 (offline-safe), Spaghetti converter, and PENNE checkpoint onto GPU/CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        extractor = AutoModel.from_pretrained("owkin/phikon-v2", local_files_only=True).eval()
    except Exception:
        extractor = AutoModel.from_pretrained("owkin/phikon-v2").eval()
    image_processor = pre_processing_phikon()
    feature_extractor = (image_processor, extractor)
    converter = init_spaghetti(spaghetti_model) if spaghetti_model else None

    model = GeneExpPredVisiumHD.load_from_checkpoint(
        model_path,
        num_genes=num_genes,
        converter=converter,
        feature_extractor=feature_extractor,
        bio_feature_size=960,
        domain_feature_size=64,
        map_location=device,
    )
    model.to(device)
    model.freeze()
    model.eval()
    return model


def compute_granger_causality(mean_exp, mit_levels, max_lag=5, save=".", name="all_genes"):
    """Compute Granger causality between mean expression and mitosis levels."""
    from statsmodels.tsa.stattools import grangercausalitytests

    df_forward = pd.DataFrame({
        "mit_levels": mit_levels.reshape(-1),
        "mean_exp": mean_exp.reshape(-1),
    })
    results = grangercausalitytests(df_forward, maxlag=max_lag, verbose=False)
    with open(os.path.join(save, f"granger_causality_results_gene_cause_green_{name}.txt"), "w") as f:
        for lag in results.keys():
            corr, p_value = pearsonr(
                df_forward["mit_levels"].shift(int(lag)).dropna(),
                df_forward["mean_exp"][:-int(lag)],
            )
            f.write(f"Lag {lag}:\n")
            f.write(str(results[lag][0]))
            f.write(f"Pearson correlation at lag {lag}: r={corr}, p={p_value}\n\n")

    df_reverse = pd.DataFrame({
        "mean_exp": mean_exp.reshape(-1),
        "mit_levels": mit_levels.reshape(-1),
    })
    results_reverse = grangercausalitytests(df_reverse, maxlag=max_lag, verbose=False)
    with open(os.path.join(save, f"granger_causality_results_green_cause_gene_{name}.txt"), "w") as f:
        for lag in results_reverse.keys():
            corr, p_value = pearsonr(
                df_reverse["mean_exp"].shift(int(lag)).dropna(),
                df_reverse["mit_levels"][:-int(lag)],
            )
            f.write(f"Lag {lag}:\n")
            f.write(str(results_reverse[lag][0]))
            f.write(f"Pearson correlation at lag {lag}: r={corr}, p={p_value}\n\n")


def compute_difference_test(mean_exp, mit_levels, out, name="all_genes"):
    """Compute first difference sign test between mean expression and mitosis levels."""
    from scipy.stats import binomtest

    window_size = 10
    mean_exp = np.convolve(mean_exp, np.ones(window_size) / window_size, mode="valid")
    mit_levels = np.convolve(mit_levels, np.ones(window_size) / window_size, mode="valid")
    mean_exp_diff = np.diff(mean_exp)
    mit_levels_diff = np.diff(mit_levels)
    mean_exp_sign = np.sign(mean_exp_diff)
    mit_levels_sign = np.sign(mit_levels_diff)
    valid_indices = np.where((mean_exp_sign != 0) & (mit_levels_sign != 0))[0]
    matches = mean_exp_sign[valid_indices] == mit_levels_sign[valid_indices]
    num_matches = int(np.sum(matches))
    num_trials = len(matches)
    p_value = binomtest(num_matches, num_trials, p=0.5).pvalue if num_trials > 0 else 1.0
    with open(os.path.join(out, f"difference_test_results_{name}.txt"), "w") as f:
        f.write(f"Total Time Steps Evaluated: {num_trials}\n")
        f.write(f"Number of Matching Directions: {num_matches}\n")
        f.write(f"Directional Similarity: {(num_matches / max(num_trials, 1)) * 100:.2f}%\n")
        f.write("---------------------------------------------------------------------\n")
        f.write(f"P-Value: {p_value:.5f}\n")


def compute_correlation(mean_exp: np.ndarray, mit_levels: np.ndarray):
    """Compute Pearson, Spearman correlation between mean expression and mitosis levels."""
    pearson_corr, pearson_p = pearsonr(mean_exp.reshape(-1), mit_levels.reshape(-1))
    spearman_corr, spearman_p = spearmanr(mean_exp.reshape(-1), mit_levels.reshape(-1))
    model = LinearRegression().fit(mean_exp.reshape(-1, 1), mit_levels.reshape(-1, 1))
    r2 = model.score(mean_exp.reshape(-1, 1), mit_levels.reshape(-1, 1))
    print(f"Pearson correlation: r={pearson_corr}, p={pearson_p}")
    print(f"Spearman correlation: r={spearman_corr}, p={spearman_p}")
    print(f"R2 score: {r2}")
    return pearson_corr, pearson_p, spearman_corr, spearman_p, r2


def validate_biological_relevance(pred_genes, ground_truth_geminin, save, name="all_genes"):
    """Plot z-scored trend comparison and cross-correlation."""
    z_genes = zscore(pred_genes)
    z_geminin = zscore(ground_truth_geminin)
    r_val = np.corrcoef(z_genes, z_geminin)[0, 1]
    lags = np.arange(-10, 11)
    cross_corr = [np.corrcoef(np.roll(z_genes, lag), z_geminin)[0, 1] for lag in lags]
    best_lag = lags[int(np.argmax(np.abs(cross_corr)))]

    plt.figure(figsize=(12, 5))
    plt.plot(z_genes, label=f"Pred: {name} Genes (Z-score)", color="tab:blue")
    plt.plot(z_geminin, label="True: Geminin (Z-score)", color="tab:orange", alpha=0.7)
    plt.title(f"Normalized Trend Comparison\n(Correlation: {r_val:.2f})")
    plt.legend()
    plt.xlabel("Time Points (in 30 Min Intervals)")
    plt.ylabel("Z-Score Normalized Values")
    plt.tight_layout()
    plt.savefig(os.path.join(save, f"{name}_trend_comparison.png"))
    plt.close()

    altair_df = pd.DataFrame({
        "Time Point": np.concatenate([np.arange(len(z_genes)) * 0.5, np.arange(len(z_geminin)) * 0.5]),
        "Z-Score": np.concatenate([z_genes, z_geminin]),
        "Type": ["Expression"] * len(z_genes) + ["Geminin"] * len(z_geminin),
    })
    alt.Chart(altair_df).mark_line().encode(
        x="Time Point:Q", y="Z-Score:Q", color="Type:N"
    ).interactive().save(os.path.join(save, f"{name}_trend_comparison_altair.html"))

    plt.figure(figsize=(10, 5))
    plt.stem(lags, cross_corr)
    plt.axvline(best_lag, color="r", linestyle="--", alpha=0.5)
    plt.xlabel("Lag (Time Points)")
    plt.ylabel("Correlation Coefficient")
    plt.title("Time-Lagged Cross-Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(save, f"{name}_cross_correlation.png"))
    plt.close()


def per_gene_lag_correlation_heatmap(pred_genes, ground_truth_geminin, gene_names, save, name="all_genes"):
    """Compute lagged correlation between each gene and Geminin, and cluster genes."""
    lags = signal.correlation_lags(pred_genes.shape[0], ground_truth_geminin.shape[0], mode="full")
    val_norm = np.array([len(ground_truth_geminin) - abs(lag) for lag in lags])
    heatmap_data = [
        signal.correlate(
            zscore(pred_genes[:, i].reshape(-1)),
            zscore(ground_truth_geminin.reshape(-1)),
            mode="full",
        )
        / val_norm
        for i in range(gene_names.shape[0])
    ]
    heatmap_data = np.array(heatmap_data)
    np.save(os.path.join(save, f"{name}_lagged_correlation_data.npy"), heatmap_data)

    valid_rows = ~np.isnan(heatmap_data).any(axis=1)
    heatmap_data = heatmap_data[valid_rows, :]
    gene_names = gene_names[valid_rows]
    if len(gene_names) == 0:
        return None

    peak_lag_indices = np.argmax(heatmap_data, axis=1)
    sort_order = np.argsort(peak_lag_indices)
    sorted_data = heatmap_data[sort_order]
    sorted_genes = gene_names[sort_order]

    num_lags = heatmap_data.shape[1]
    chop_size = int(num_lags * 0.3)
    if chop_size > 0 and 2 * chop_size < num_lags:
        sorted_data = sorted_data[:, chop_size:-chop_size]
        lags = lags[chop_size:-chop_size]

    plt.figure(figsize=(16, 12))
    sns.heatmap(sorted_data, xticklabels=lags, yticklabels=False, cmap="coolwarm", center=0)
    plt.title(f"Lagged Correlation between Predicted {name} Genes and Geminin")
    plt.xlabel("Lag (Time Points)")
    plt.ylabel(f"Genes (n={len(sorted_genes)})")
    plt.tight_layout()
    plt.savefig(os.path.join(save, f"{name}_lagged_correlation_heatmap_unbiased.png"))
    plt.close()

    if len(gene_names) > 2:
        dendro = linkage(sorted_data, method="ward")
        leaf_indices = leaves_list(dendro)
        row_sorted_data = sorted_data[leaf_indices, :]
        row_sorted_genes = sorted_genes[leaf_indices]
        heatmap_df_nonmelt = pd.DataFrame(row_sorted_data, columns=lags, index=row_sorted_genes)
        heatmap_df_nonmelt.to_csv(os.path.join(save, f"{name}_lagged_correlation_heatmap_data_unbiased.csv"))

        gene_clusters_dict = {}
        for i in range(5):
            gene_clusters_dict[f"max_cluster_{i + 1}"] = fcluster(dendro, t=i + 1, criterion="maxclust")
        gene_clusters = pd.DataFrame(gene_clusters_dict, index=sorted_genes)
        gene_clusters.to_csv(os.path.join(save, f"{name}_gene_clusters.csv"))
        return gene_clusters, heatmap_df_nonmelt
    return None


def enrichr_analysis(gene_list_df: pd.DataFrame, database: str, save: str, name: str = "gene_set"):
    """Perform safe offline-capable EnrichR enrichment on clustered gene DataFrame."""
    import gseapy as gp

    save_path = os.path.join(save, f"enrichr_{name}")
    os.makedirs(save_path, exist_ok=True)
    enrichr_results: dict[str, dict] = {}

    for col in gene_list_df.columns:
        for cluster in sorted(gene_list_df[col].unique()):
            enrichr_genes = [str(g) for g in gene_list_df[gene_list_df[col] == cluster].index.tolist()]
            if len(enrichr_genes) < 3:
                continue
            try:
                res = gp.enrichr(
                    gene_list=enrichr_genes,
                    gene_sets=database,
                    outdir=None,
                    cutoff=0.5,
                    verbose=False,
                    no_plot=True,
                )
            except Exception as exc:
                print(f"EnrichR warning ({name}, {col}_{cluster}): {exc}")
                continue
            if res.results is not None and res.results.shape[0] > 0:
                sig_df = res.results[res.results["Adjusted P-value"] < 0.25].sort_values(
                    "Combined Score", ascending=False
                )
                if len(sig_df) > 0:
                    top_row = sig_df.iloc[0]
                    enrichr_results[f"{col}_{cluster}"] = {
                        "cluster": f"{col}_{cluster}",
                        "n_genes": len(enrichr_genes),
                        "pathway": top_row["Term"],
                        "adj_p_value": float(top_row["Adjusted P-value"]),
                        "combined_score": float(top_row["Combined Score"]),
                        "overlap_genes": top_row["Genes"],
                    }

    out_csv = os.path.join(save_path, f"enrichr_results_{name}.csv")
    if enrichr_results:
        enrichr_results_df = pd.DataFrame(list(enrichr_results.values()))
        enrichr_results_df.to_csv(out_csv, index=False)
        chart = alt.Chart(enrichr_results_df).mark_bar().encode(
            x=alt.X("combined_score:Q", title="Combined Score"),
            y=alt.Y("pathway:N", title="Pathway"),
            color=alt.Color("cluster:N", title="Cluster"),
            tooltip=["cluster:N", "pathway:N", "adj_p_value:Q", "combined_score:Q"],
        )
        chart.save(os.path.join(save_path, f"enrichr_chart_{name}.html"))
    else:
        pd.DataFrame(
            columns=["cluster", "n_genes", "pathway", "adj_p_value", "combined_score", "overlap_genes"]
        ).to_csv(out_csv, index=False)


def plot_fft(
    gene_cluster_df: pd.DataFrame,
    gene_expression: np.ndarray,
    gene_names: np.ndarray,
    mit_level: np.ndarray,
    save: str,
    name: str = "all_genes",
    pad_length: int = 512,
    dt_hours: float = 0.5,
):
    """Plot FFT magnitude spectra in physical frequency (cycles/hour) and period (hours)."""
    z_expression = zscore(gene_expression, axis=0, nan_policy="omit")
    z_expression = np.nan_to_num(z_expression, nan=0.0)
    z_mitosis = np.nan_to_num(zscore(mit_level), nan=0.0)

    df_dict: dict[str, list] = {"magnitude": [], "frequency_per_hour": [], "period_hours": [], "type": []}
    for col in gene_cluster_df.columns:
        plt.figure(figsize=(10, 5))
        for cluster in sorted(gene_cluster_df[col].unique()):
            cluster_genes = set(gene_cluster_df[gene_cluster_df[col] == cluster].index.tolist())
            cluster_gene_indices = [i for i, g in enumerate(gene_names) if str(g) in cluster_genes]
            if not cluster_gene_indices:
                continue
            cluster_expression = z_expression[:, cluster_gene_indices].mean(axis=1)
            centered = cluster_expression - np.mean(cluster_expression)
            windowed = centered * np.hanning(len(centered))
            yf = rfft(windowed, n=pad_length)
            xf = rfftfreq(pad_length, d=dt_hours)
            mag = np.abs(yf)
            mask = (xf > 0) & (xf <= 0.25)
            plt.plot(xf[mask], mag[mask], label=f"{col}_{cluster} (n={len(cluster_gene_indices)})")
            for f_val, m_val in zip(xf[mask], mag[mask]):
                df_dict["frequency_per_hour"].append(float(f_val))
                df_dict["period_hours"].append(float(1.0 / f_val) if f_val > 0 else np.nan)
                df_dict["magnitude"].append(float(m_val))
                df_dict["type"].append(f"{col}_{cluster}")

        centered_m = z_mitosis - np.mean(z_mitosis)
        yf_m = rfft(centered_m * np.hanning(len(centered_m)), n=pad_length)
        xf_m = rfftfreq(pad_length, d=dt_hours)
        mag_m = np.abs(yf_m)
        mask_m = (xf_m > 0) & (xf_m <= 0.25)
        plt.plot(xf_m[mask_m], mag_m[mask_m], label="Aligned Geminin", color="k", linestyle="--", linewidth=2)
        for f_val, m_val in zip(xf_m[mask_m], mag_m[mask_m]):
            df_dict["frequency_per_hour"].append(float(f_val))
            df_dict["period_hours"].append(float(1.0 / f_val) if f_val > 0 else np.nan)
            df_dict["magnitude"].append(float(m_val))
            df_dict["type"].append("Aligned_Geminin")

        plt.axvline(1.0 / 20.0, color="crimson", linestyle=":", alpha=0.7, label="20h period (0.05 h^-1)")
        plt.xlabel("Frequency (cycles / hour)")
        plt.ylabel("FFT Magnitude")
        plt.title(f"FFT Spectrum ({name}, {col})")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(save, f"fft_aligned_{name}_{col}.png"), dpi=150)
        plt.close()

    df = pd.DataFrame(df_dict)
    df.to_csv(os.path.join(save, f"fft_aligned_{name}.csv"), index=False)
    if len(df) > 0:
        alt.Chart(df).mark_line().encode(
            x=alt.X("frequency_per_hour:Q", title="Frequency (cycles / hour)"),
            y=alt.Y("magnitude:Q", title="FFT Magnitude"),
            color="type:N",
            tooltip=["type:N", alt.Tooltip("frequency_per_hour:Q", format=".4f"), alt.Tooltip("period_hours:Q", format=".1f"), alt.Tooltip("magnitude:Q", format=".2f")],
        ).interactive().save(os.path.join(save, f"fft_aligned_{name}.html"))


def _save_example_patch_strip(
    events_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    fov_frames_map: dict[str, list[dict]],
    landmark: str,
    out_path: str,
    patch_size: int = 224,
) -> None:
    """Save visual strip of native 224x224 PCM + Geminin patches for one focal tracked event."""
    sub_ev = events_df[events_df["landmark"] == landmark]
    if len(sub_ev) == 0:
        return
    # Pick event with longest pre/post coverage
    sub_ev = sub_ev.copy()
    sub_ev["span_bal"] = np.minimum(sub_ev["pre_frames"], sub_ev["post_frames"])
    ev = sub_ev.sort_values(["span_bal", "signal_strength"], ascending=False).iloc[0]

    seg_rows = tracks_df[tracks_df["segment_id"] == ev["segment_id"]].sort_values("frame_idx")
    k_e = int(ev["event_frame"])
    fov_id = str(ev["fov_id"])
    frame_lookup = {int(f["frame_idx"]): f for f in fov_frames_map[fov_id]}

    target_taus_h = [-16.0, -8.0, -4.0, -1.0, 0.0, 1.0, 4.0, 8.0, 16.0]
    row_by_frame = {int(r.frame_idx): r for r in seg_rows.itertuples(index=False)}
    chosen = []
    for th in target_taus_h:
        tf = k_e + int(round(th * 2.0))
        if tf in row_by_frame and tf in frame_lookup:
            chosen.append((th, row_by_frame[tf], frame_lookup[tf]))
    if len(chosen) < 3:
        return

    half = patch_size // 2
    n_cols = len(chosen)
    fig, axes = plt.subplots(2, n_cols, figsize=(2.1 * n_cols, 4.6))
    if n_cols == 1:
        axes = axes[:, None]

    for c_i, (th, r_obs, f_meta) in enumerate(chosen):
        cy, cx = int(r_obs.cy_int), int(r_obs.cx_int)
        p_arr = np.asarray(Image.open(f_meta["phase_path"]).convert("RGB"))
        g_arr = np.asarray(Image.open(f_meta["gfp_path"]).convert("RGB"))
        p_crop = p_arr[cy - half : cy + half, cx - half : cx + half]
        g_crop = g_arr[cy - half : cy + half, cx - half : cx + half]

        axes[0, c_i].imshow(p_crop)
        axes[0, c_i].plot(half, half, "+", color="yellow", markersize=8, markeredgewidth=1.5)
        axes[0, c_i].set_title(f"tau={th:+.0f}h\n({r_obs.t_hours:.1f}h)", fontsize=8.5)
        axes[0, c_i].axis("off")

        axes[1, c_i].imshow(g_crop)
        axes[1, c_i].plot(half, half, "+", color="white", markersize=8, markeredgewidth=1.5)
        axes[1, c_i].set_title(f"Gem={r_obs.gem_norm:.2f}", fontsize=8.5)
        axes[1, c_i].axis("off")

    fig.suptitle(
        f"Native 224x224 Tracked Focal Cell Patches ({landmark}) | {ev['segment_id']}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_landmark_validation(sync_results: dict[str, dict], out_dir: str) -> None:
    """Plot 2x2 validation of aligned Geminin and matched patch cell area/count across landmarks."""
    landmarks = [lm for lm in ("mitotic_exit", "g1s_entry") if lm in sync_results]
    if not landmarks:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    lm_titles = {"mitotic_exit": "Mitotic Exit (tau = t - t_mitosis)", "g1s_entry": "G1/S Entry (tau = t - t_G1/S)"}
    alt_rows = []

    for col_i, lm in enumerate(landmarks):
        d = sync_results[lm]
        tau = d["tau_hours"]
        axes[0, col_i].plot(tau, d["focal_gem_mean"], color="forestgreen", linewidth=2.2, label="Focal Cell (Geminin)")
        axes[0, col_i].plot(tau, d["ctrl_gem_mean"], color="gray", linestyle="--", linewidth=1.8, label="Clock & Density Matched Control")
        axes[0, col_i].axvline(0.0, color="black", linestyle=":", linewidth=1.2)
        axes[0, col_i].set_title(f"{lm_titles[lm]}\nNuclear Geminin-Clover")
        axes[0, col_i].set_xlabel("Time Relative to Landmark tau (hours)")
        axes[0, col_i].set_ylabel("Normalized Nuclear Geminin")
        axes[0, col_i].legend(fontsize=8.5)

        ax_area = axes[1, col_i]
        ax_area.plot(tau, d["focal_area_mean"], color="tab:blue", linewidth=2.0, label="Focal Patch Area Frac")
        ax_area.plot(tau, d["ctrl_area_mean"], color="tab:orange", linestyle="--", linewidth=1.8, label="Control Patch Area Frac")
        ax_cnt = ax_area.twinx()
        ax_cnt.plot(tau, d["focal_count_mean"], color="navy", alpha=0.55, linewidth=1.5, label="Focal Cell Count")
        ax_cnt.plot(tau, d["ctrl_count_mean"], color="brown", alpha=0.55, linestyle=":", linewidth=1.5, label="Control Cell Count")
        ax_area.axvline(0.0, color="black", linestyle=":", linewidth=1.2)
        ax_area.set_title(f"Patch Density Controls (N_max={int(d['n_pairs'].max())})", fontsize=11)
        ax_area.set_xlabel("Time Relative to Landmark tau (hours)")
        ax_area.set_ylabel("Patch Cell Area Fraction")
        ax_cnt.set_ylabel("Patch Cell Count")
        lines1, labels1 = ax_area.get_legend_handles_labels()
        lines2, labels2 = ax_cnt.get_legend_handles_labels()
        ax_area.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

        for i, th in enumerate(tau):
            alt_rows.append({"Landmark": lm, "Tau_Hours": float(th), "Panel": "Geminin", "Series": "Focal", "Value": float(d["focal_gem_mean"][i])})
            alt_rows.append({"Landmark": lm, "Tau_Hours": float(th), "Panel": "Geminin", "Series": "Control", "Value": float(d["ctrl_gem_mean"][i])})
            alt_rows.append({"Landmark": lm, "Tau_Hours": float(th), "Panel": "AreaFrac", "Series": "Focal", "Value": float(d["focal_area_mean"][i])})
            alt_rows.append({"Landmark": lm, "Tau_Hours": float(th), "Panel": "AreaFrac", "Series": "Control", "Value": float(d["ctrl_area_mean"][i])})

    fig.tight_layout(h_pad=2.2, w_pad=2.5)
    fig.savefig(os.path.join(out_dir, "landmark_validation_geminin_and_density.png"), dpi=150)
    plt.close(fig)

    if alt_rows:
        alt_df = pd.DataFrame(alt_rows)
        alt.Chart(alt_df).mark_line().encode(
            x=alt.X("Tau_Hours:Q", title="Tau (hours)"),
            y=alt.Y("Value:Q", title="Value"),
            color="Series:N",
        ).properties(width=280, height=200).facet(
            row="Panel:N", column="Landmark:N"
        ).resolve_scale(y="independent").save(
            os.path.join(out_dir, "landmark_validation_geminin_and_density.html")
        )


def _plot_module_and_marker_curves(
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    landmark: str,
    selected_names: list[str],
    out_prefix: str,
    title: str,
) -> None:
    """Plot Focal vs Control and density-regressed beta_sync(tau) with clustered CI ribbons."""
    sub = curve_df[(curve_df["Landmark"] == landmark) & (curve_df["Module"].isin(selected_names))].copy()
    if len(sub) == 0:
        return
    mods = [m for m in selected_names if m in sub["Module"].unique()]
    n_mods = len(mods)
    n_cols = min(2, n_mods)
    n_rows = int(np.ceil(n_mods / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.0 * n_cols, 4.2 * n_rows), squeeze=False)
    for idx_m, m_name in enumerate(mods):
        ax = axes[idx_m // n_cols, idx_m % n_cols]
        m_df = sub[sub["Module"] == m_name].sort_values("Tau_Hours")
        tau = m_df["Tau_Hours"].to_numpy()
        beta = m_df["Beta_Sync"].to_numpy()
        se_sp = m_df["SE_Spatial"].to_numpy()
        se_lin = m_df["SE_Lineage"].to_numpy()
        gem = m_df["Focal_Geminin_Norm"].to_numpy()

        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.2)
        ax.fill_between(tau, beta - se_sp, beta + se_sp, color="tab:blue", alpha=0.18, label="+-1 SE (Spatial)")
        ax.fill_between(tau, beta - se_lin, beta + se_lin, color="tab:cyan", alpha=0.25, label="+-1 SE (Lineage)")
        ax.plot(tau, beta, color="tab:blue", linewidth=2.2, label="beta_sync (Density-Regressed)")

        ax_g = ax.twinx()
        ax_g.plot(tau, gem, color="forestgreen", alpha=0.45, linestyle="--", linewidth=1.5, label="Focal Geminin")
        ax_g.set_ylabel("Geminin (norm)", color="forestgreen", fontsize=8.5)
        ax_g.tick_params(axis="y", labelcolor="forestgreen", labelsize=8)

        s_row = summary_df[(summary_df["Landmark"] == landmark) & (summary_df["Gene"] == m_name)]
        stat_str = ""
        if len(s_row) > 0:
            sr = s_row.iloc[0]
            n_g = int(sr["N_Module_Genes"]) if "N_Module_Genes" in sr else 1
            stat_str = (
                f"n={n_g} | min_p_sp={sr['Min_P_Spatial']:.3g}, min_p_lin={sr['Min_P_Lineage']:.3g}\n"
                f"perm_p={sr['Omnibus_Perm_P']:.3g}, r_gem={sr['Pearson_With_Aligned_Geminin']:.2f}"
            )
        ax.set_title(f"{m_name}\n{stat_str}", fontsize=9.5)
        ax.set_xlabel("Tau (hours)")
        ax.set_ylabel("Beta_Sync (Z)", fontsize=9.5)
        if idx_m == 0:
            ax.legend(fontsize=7.5, loc="upper left")

    for empty_i in range(n_mods, n_rows * n_cols):
        axes[empty_i // n_cols, empty_i % n_cols].axis("off")

    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout(h_pad=2.0, w_pad=2.4)
    fig.savefig(f"{out_prefix}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    sub["Lo_SE"] = sub["Beta_Sync"] - sub["SE_Lineage"]
    sub["Hi_SE"] = sub["Beta_Sync"] + sub["SE_Lineage"]
    line = alt.Chart(sub).mark_line().encode(
        x=alt.X("Tau_Hours:Q", title="Tau (hours)"),
        y=alt.Y("Beta_Sync:Q", title="Beta_Sync (Z)"),
        color="Module:N",
        tooltip=["Module:N", "Tau_Hours:Q", alt.Tooltip("Beta_Sync:Q", format=".4f"), alt.Tooltip("P_Spatial:Q", format=".3g"), alt.Tooltip("P_Lineage:Q", format=".3g"), "N_Pairs:Q"],
    )
    band = alt.Chart(sub).mark_area(opacity=0.2).encode(
        x="Tau_Hours:Q", y="Lo_SE:Q", y2="Hi_SE:Q", color="Module:N"
    )
    alt.layer(band, line).properties(width=640, height=340, title=title).interactive().save(f"{out_prefix}.html")


def _plot_within_track_xcorr(xcorr_df: pd.DataFrame, out_dir: str) -> None:
    """Plot companion Approach 2 within-track normalized Geminin cross-correlation vs patch-swap."""
    if len(xcorr_df) == 0:
        return
    mods = list(xcorr_df["Module"].unique())
    n_cols = min(2, len(mods))
    n_rows = int(np.ceil(len(mods) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 3.8 * n_rows), squeeze=False)

    for idx_m, m_name in enumerate(mods):
        ax = axes[idx_m // n_cols, idx_m % n_cols]
        sub = xcorr_df[xcorr_df["Module"] == m_name].sort_values("Lag_Hours")
        lags = sub["Lag_Hours"].to_numpy()
        r_m = sub["Real_XCorr_Mean"].to_numpy()
        r_s = sub["Real_XCorr_SEM"].to_numpy()
        p_m = sub["PatchSwap_XCorr_Mean"].to_numpy()
        p_s = sub["PatchSwap_XCorr_SEM"].to_numpy()

        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
        ax.fill_between(lags, r_m - r_s, r_m + r_s, color="tab:blue", alpha=0.2)
        ax.plot(lags, r_m, color="tab:blue", linewidth=2.0, label="Within-Track Real")
        ax.fill_between(lags, p_m - p_s, p_m + p_s, color="crimson", alpha=0.18)
        ax.plot(lags, p_m, color="crimson", linestyle="--", linewidth=1.6, label="Patch-Swap Null")
        ax.set_title(m_name, fontsize=9.5)
        ax.set_xlabel("Lag (hours)")
        ax.set_ylabel("Mean Cross-Correlation")
        if idx_m == 0:
            ax.legend(fontsize=8)

    for empty_i in range(len(mods), n_rows * n_cols):
        axes[empty_i // n_cols, empty_i % n_cols].axis("off")

    fig.suptitle("Within-Track Normalized Geminin Cross-Correlation vs Patch-Swap Null (0-72h)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "within_track_xcorr_vs_patch_swap.png"), dpi=150)
    plt.close(fig)

    xcorr_df.to_csv(os.path.join(out_dir, "within_track_xcorr_vs_patch_swap.csv"), index=False)
    alt.Chart(xcorr_df).mark_line().encode(
        x=alt.X("Lag_Hours:Q", title="Lag (hours)"),
        y=alt.Y("Real_XCorr_Mean:Q", title="Mean Real Cross-Correlation"),
        color="Module:N",
        tooltip=["Module:N", "Lag_Hours:Q", alt.Tooltip("Real_XCorr_Mean:Q", format=".4f"), alt.Tooltip("PatchSwap_XCorr_Mean:Q", format=".4f"), "N_Tracks:Q"],
    ).properties(width=620, height=320, title="Within-Track Geminin Cross-Correlation").interactive().save(
        os.path.join(out_dir, "within_track_xcorr_vs_patch_swap.html")
    )


def _cluster_and_enrich_aligned_genes(
    lm: str,
    lm_dict: dict,
    gene_names: np.ndarray,
    out_dir: str,
    database: str,
) -> None:
    """Plot phase-ordered aligned beta_sync heatmap, 5-cluster dendrogram, EnrichR, and FFT."""
    tau_arr = lm_dict["tau_hours"]
    beta_mat = lm_dict["beta_sync"]  # (T_tau, N_genes)
    # Z-score each gene across tau for phase clustering
    beta_z = np.nan_to_num(zscore(beta_mat, axis=0, nan_policy="omit"), nan=0.0)
    valid_cols = np.std(beta_mat, axis=0) > 1e-12
    if np.sum(valid_cols) < 3:
        return

    beta_sub = beta_z[:, valid_cols].T  # (N_valid_genes, T_tau)
    genes_sub = gene_names[valid_cols]
    peak_idx = np.argmax(beta_sub, axis=1)
    order = np.argsort(peak_idx)
    sorted_mat = beta_sub[order]
    sorted_genes = genes_sub[order]

    # Save raw beta_sync matrix
    beta_df = pd.DataFrame(beta_mat.T, index=gene_names, columns=[f"{t:+.1f}h" for t in tau_arr])
    beta_df.to_csv(os.path.join(out_dir, f"aligned_beta_sync_matrix_{lm}.csv"))

    # Phase-ordered heatmap
    plt.figure(figsize=(14, 10))
    sns.heatmap(
        sorted_mat,
        xticklabels=[f"{t:+.0f}h" if i % 4 == 0 else "" for i, t in enumerate(tau_arr)],
        yticklabels=False,
        cmap="coolwarm",
        center=0.0,
    )
    plt.title(f"Phase-Ordered Density-Regressed Beta_Sync ({lm}, n={len(sorted_genes)} genes)")
    plt.xlabel("Relative Time tau (hours)")
    plt.ylabel("High-Confidence Varying Genes")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"aligned_heatmap_{lm}.png"), dpi=150)
    plt.close()

    # Hierarchical clustering (5 clusters)
    dendro = linkage(sorted_mat, method="ward")
    leaf_idx = leaves_list(dendro)
    pd.DataFrame(sorted_mat[leaf_idx], index=sorted_genes[leaf_idx], columns=tau_arr).to_csv(
        os.path.join(out_dir, f"aligned_clustered_z_beta_{lm}.csv")
    )

    cluster_dict = {f"max_cluster_{k}": fcluster(dendro, t=k, criterion="maxclust") for k in range(1, 6)}
    gene_clusters_df = pd.DataFrame(cluster_dict, index=sorted_genes)
    gene_clusters_df.to_csv(os.path.join(out_dir, f"aligned_gene_clusters_{lm}.csv"))

    # Cluster average curves
    plt.figure(figsize=(10, 5))
    for cl in sorted(gene_clusters_df["max_cluster_5"].unique()):
        cl_genes = set(gene_clusters_df[gene_clusters_df["max_cluster_5"] == cl].index)
        cl_idx = [i for i, g in enumerate(sorted_genes) if g in cl_genes]
        plt.plot(tau_arr, sorted_mat[cl_idx].mean(axis=0), linewidth=2.0, label=f"Cluster {cl} (n={len(cl_idx)})")
    plt.plot(
        tau_arr,
        np.nan_to_num(zscore(lm_dict["focal_gem_mean"]), nan=0.0),
        color="k",
        linestyle="--",
        linewidth=2.0,
        label="Aligned Geminin (Z)",
    )
    plt.axvline(0.0, color="gray", linestyle=":")
    plt.title(f"5-Cluster Mean Aligned Trajectories ({lm})")
    plt.xlabel("Relative Time tau (hours)")
    plt.ylabel("Mean Z-Scored Beta_Sync")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"aligned_5clusters_curves_{lm}.png"), dpi=150)
    plt.close()

    # Offline GMT EnrichR databases + user-supplied database
    dbs = {"TRRUST_or_User": database}
    for db_label, db_path in LOCAL_GMT_PATHS.items():
        if os.path.exists(db_path) and db_path != database:
            dbs[db_label] = db_path
    for db_label, db_path in dbs.items():
        enrichr_analysis(gene_clusters_df[["max_cluster_5"]], database=db_path, save=out_dir, name=f"{lm}_{db_label}")

    # Multi-period FFT on aligned beta_sync across the ~56h tau span
    plot_fft(
        gene_clusters_df[["max_cluster_5"]],
        beta_mat,
        gene_names,
        lm_dict["focal_gem_mean"],
        save=out_dir,
        name=lm,
        pad_length=512,
        dt_hours=0.5,
    )


def run_approach1_pipeline(args: argparse.Namespace) -> None:
    """Execute Approach 1 event-aligned 224x224 synchronization pipeline over 0-72h."""
    if len(args.input_file) < 2:
        raise ValueError("--input_file requires both <phase_dir> and <gfp_dir> for approach1_sync.")
    phase_dir, gfp_dir = args.input_file[0], args.input_file[1]
    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    gene_names, gene_set_name, keep_mask = load_gene_names_and_filter(
        args.gene_names,
        args.output_dir,
        gene_set_arg=args.gene_set,
        genes_to_use_path=args.genes_to_use,
    )
    num_model_genes = len(gene_names)
    selected_genes = gene_names[keep_mask]
    print(f"Loaded {num_model_genes} total model genes; analyzing {len(selected_genes)} genes ({gene_set_name}).")

    fov_frames_map, valid_h, img_width = discover_time_series(
        phase_dir, gfp_dir, max_hours=args.max_hours
    )
    print(
        f"Discovered {len(fov_frames_map)} FOVs up to {args.max_hours:.1f}h "
        f"(frames/FOV={[len(v) for v in fov_frames_map.values()]}), valid_h={valid_h}, width={img_width}"
    )

    tracks_cache = os.path.join(cache_dir, "tracks.csv")
    events_cache = os.path.join(cache_dir, "events.csv")
    periods_cache = os.path.join(cache_dir, "periods.csv")
    pairs_cache = os.path.join(cache_dir, "pairs.csv")
    patches_cache = os.path.join(cache_dir, "unique_patches.csv")
    preds_cache = os.path.join(cache_dir, "patch_preds_fp16.npy")

    have_cached_inference = (
        args.load_saved_npy
        and all(
            os.path.exists(p)
            for p in (tracks_cache, events_cache, periods_cache, pairs_cache, patches_cache, preds_cache)
        )
    )

    if have_cached_inference:
        print("Loading cached tracking, pairs, and native 224x224 PENNE predictions...")
        tracks_df = pd.read_csv(tracks_cache)
        events_df = pd.read_csv(events_cache)
        period_df = pd.read_csv(periods_cache)
        pair_df = pd.read_csv(pairs_cache)
        unique_patches_df = pd.read_csv(patches_cache)
        preds_all = np.load(preds_cache)
    else:
        all_tracks = []
        area_integrals_by_fov: dict[str, np.ndarray] = {}
        for fov_id, flist in fov_frames_map.items():
            seg_cache = os.path.join(cache_dir, f"seg_{fov_id}.npz")
            cell_df, area_integrals, _ = segment_and_quantify_fov(
                flist,
                valid_h=valid_h,
                cache_path=seg_cache,
                diameter=50.0,
                load_cache=args.load_saved_npy,
            )
            area_integrals_by_fov[fov_id] = area_integrals
            fov_tracks = track_cells_across_frames(cell_df, flist)
            all_tracks.append(fov_tracks)

        tracks_raw_df = pd.concat(all_tracks, ignore_index=True)
        tau_min_frames = int(round(args.tau_min_hours * 2.0))
        tau_max_frames = int(round(args.tau_max_hours * 2.0))

        tracks_df, events_df, period_df = detect_cell_cycle_landmarks(
            tracks_raw_df,
            area_integrals_by_fov=area_integrals_by_fov,
            valid_h=valid_h,
            width=img_width,
            patch_size=args.patch_size,
            min_inbounds_frames=36,
            max_events_per_landmark=args.max_events,
        )
        pair_df, unique_patches_df = build_clock_and_density_matched_controls(
            events_df=events_df,
            tracks_df=tracks_df,
            area_integrals_by_fov=area_integrals_by_fov,
            fov_frames_map=fov_frames_map,
            valid_h=valid_h,
            width=img_width,
            tau_min_frames=tau_min_frames,
            tau_max_frames=tau_max_frames,
            patch_size=args.patch_size,
            min_sep_px=160.0,
            seed=42,
        )

        tracks_df.to_csv(tracks_cache, index=False)
        events_df.to_csv(events_cache, index=False)
        period_df.to_csv(periods_cache, index=False)
        pair_df.to_csv(pairs_cache, index=False)
        unique_patches_df.to_csv(patches_cache, index=False)

        model = load_phikon_and_model(args.model_path, args.spaghetti_model, num_model_genes)
        preds_all = extract_and_infer_native_patches(
            unique_patches_df,
            model=model,
            no_spaghetti=args.no_spaghetti,
            scramble=args.scramble,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
        )
        np.save(preds_cache, preds_all)

    # Subset to high-confidence varying genes (or requested gene set)
    pred_sub = preds_all[:, keep_mask]
    n_mit = int((events_df["landmark"] == "mitotic_exit").sum()) if len(events_df) > 0 else 0
    n_g1s = int((events_df["landmark"] == "g1s_entry").sum()) if len(events_df) > 0 else 0

    # Save tracking & landmark summary
    summary_lines = [
        "================ APPROACH 1 EVENT-ALIGNED 224x224 CELL-CYCLE SUMMARY ================",
        f"Phase dir: {phase_dir}",
        f"GFP dir:   {gfp_dir}",
        f"Max clock window: {args.max_hours:.1f} h | Tau range: [{args.tau_min_hours:.1f} h, {args.tau_max_hours:.1f} h]",
        f"Native patch size: {args.patch_size}x{args.patch_size} px | Valid image height: {valid_h} px (overlay excluded)",
        f"Analyzed genes: {len(selected_genes)} ({gene_set_name})",
        f"Total FOVs: {len(fov_frames_map)} | Unique tracked IDs: {tracks_df['track_id_str'].nunique()} | Unique lineages: {tracks_df['lineage_id'].nunique()}",
        f"Contiguous in-bounds segments (>=18h): {tracks_df[tracks_df['segment_id'] != '']['segment_id'].nunique()}",
        f"Detected events: mitotic_exit={n_mit}, g1s_entry={n_g1s}",
        f"Total paired (focal, control) frames: {len(pair_df)} | Unique 224x224 patches inferred: {len(unique_patches_df)}",
    ]
    if len(period_df) > 0:
        med_p = float(period_df["period_hours"].median())
        mean_p = float(period_df["period_hours"].mean())
        iqr_lo, iqr_hi = np.percentile(period_df["period_hours"], [25, 75])
        summary_lines.append(
            f"Empirical inter-mitotic cell-cycle period (n={len(period_df)} pairs): "
            f"median={med_p:.2f}h (IQR {iqr_lo:.2f}-{iqr_hi:.2f}h), mean={mean_p:.2f}h"
        )
        plt.figure(figsize=(7.5, 4.5))
        sns.histplot(period_df["period_hours"], bins=20, kde=True, color="steelblue")
        plt.axvline(med_p, color="crimson", linestyle="--", label=f"Median = {med_p:.1f} h")
        plt.title("Single-Cell Inter-Mitotic Period Distribution (0-72h)")
        plt.xlabel("Inter-Mitotic Interval (hours)")
        plt.ylabel("Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "intermitotic_period_distribution.png"), dpi=150)
        plt.close()

    # Visual strip of tracked native 224x224 focal patches
    for lm in ("mitotic_exit", "g1s_entry"):
        _save_example_patch_strip(
            events_df,
            tracks_df,
            fov_frames_map,
            landmark=lm,
            out_path=os.path.join(args.output_dir, f"example_aligned_patches_{lm}.png"),
            patch_size=args.patch_size,
        )

    # Per-gene density-regressed, cluster-robust aligned statistics
    sync_results = compute_aligned_sync_statistics(
        pair_df,
        pred_sub,
        selected_genes,
        min_pairs_per_tau=15,
        n_perm_omnibus=2000,
        seed=42,
    )
    _plot_landmark_validation(sync_results, args.output_dir)

    for lm, lm_dict in sync_results.items():
        mdf = lm_dict["metrics_df"]
        mdf.to_csv(os.path.join(args.output_dir, f"per_gene_sync_metrics_{lm}.csv"), index=False)
        n_q05 = int((mdf["Omnibus_BH_Q"] < 0.05).sum())
        n_p05 = int((mdf["Omnibus_Perm_P"] < 0.05).sum())
        summary_lines.append(
            f"[{lm}] spatial_cluster={lm_dict['spatial_cluster_col']} "
            f"(G={int(np.median(lm_dict['n_spatial_clusters']))}), "
            f"lineage_clusters_med={int(np.median(lm_dict['n_lineage_clusters']))}, "
            f"max_pairs={int(lm_dict['n_pairs'].max())} | "
            f"genes perm_p<0.05: {n_p05}/{len(mdf)}, BH_q<0.05: {n_q05}/{len(mdf)}"
        )
        _cluster_and_enrich_aligned_genes(lm, lm_dict, selected_genes, args.output_dir, args.database)

    # A priori canonical cell-cycle modules + single key markers
    apriori_modules = build_apriori_cell_cycle_modules()
    single_markers = ["CDKN1A", "PCNA", "MCM7", "RRM2", "TOP2A", "CCNB2", "TPX2", "MELK"]
    for mk in single_markers:
        if mk in selected_genes:
            apriori_modules[f"Marker_{mk}"] = [mk]

    mod_curve_df, mod_summary_df = compute_module_sync_curves(
        pair_df,
        pred_sub,
        selected_genes,
        apriori_modules,
        min_pairs_per_tau=15,
        n_perm_omnibus=2000,
        seed=42,
    )
    if len(mod_curve_df) > 0:
        mod_curve_df.to_csv(os.path.join(args.output_dir, "module_sync_curves.csv"), index=False)
        mod_summary_df.to_csv(os.path.join(args.output_dir, "module_sync_summary.csv"), index=False)

        canonical_list = [
            "G1_Arrest_CDKN1",
            "G1_PHASE_MSigDB",
            "S_Replication_Core",
            "HALLMARK_E2F_TARGETS",
            "G2M_Mitotic_Core",
            "HALLMARK_G2M_CHECKPOINT",
            "KEGG_CELL_CYCLE",
        ]
        marker_list = [f"Marker_{mk}" for mk in single_markers]
        for lm in ("mitotic_exit", "g1s_entry"):
            _plot_module_and_marker_curves(
                mod_curve_df,
                mod_summary_df,
                landmark=lm,
                selected_names=canonical_list,
                out_prefix=os.path.join(args.output_dir, f"canonical_modules_aligned_{lm}"),
                title=f"Canonical Cell-Cycle Modules Aligned to {lm} (Density-Regressed Beta_Sync, 0-72h)",
            )
            _plot_module_and_marker_curves(
                mod_curve_df,
                mod_summary_df,
                landmark=lm,
                selected_names=marker_list,
                out_prefix=os.path.join(args.output_dir, f"single_markers_aligned_{lm}"),
                title=f"Canonical Single Markers Aligned to {lm} (Density-Regressed Beta_Sync, 0-72h)",
            )

        summary_lines.append("--- A Priori Module & Marker Summary ---")
        for row in mod_summary_df.itertuples(index=False):
            summary_lines.append(
                f"  [{row.Landmark} | {row.Gene} (n={row.N_Module_Genes})] "
                f"tau_peak={row.Tau_Peak_Hours:+.1f}h, tau_trough={row.Tau_Trough_Hours:+.1f}h, "
                f"amp={row.Beta_Peak - row.Beta_Trough:.4f}, "
                f"min_p_spatial={row.Min_P_Spatial:.4g}, min_p_lineage={row.Min_P_Lineage:.4g}, "
                f"perm_p={row.Omnibus_Perm_P:.4g}, r_gem={row.Pearson_With_Aligned_Geminin:+.3f}"
            )

        # Subconfluent sensitivity analysis (focal_count <= 15 at tau=0)
        p0 = pair_df[pair_df["tau_frames"] == 0]
        sub_eids = set(p0[p0["focal_count"] <= 15]["event_id"])
        sub_pairs = pair_df[pair_df["event_id"].isin(sub_eids)].copy()
        if len(sub_pairs) > 0:
            sub_curve_df, sub_summary_df = compute_module_sync_curves(
                sub_pairs,
                pred_sub,
                selected_genes,
                apriori_modules,
                min_pairs_per_tau=10,
                n_perm_omnibus=2000,
                seed=42,
            )
            if len(sub_curve_df) > 0:
                sub_curve_df.to_csv(os.path.join(args.output_dir, "subconfluent_module_sync_curves.csv"), index=False)
                sub_summary_df.to_csv(os.path.join(args.output_dir, "subconfluent_module_sync_summary.csv"), index=False)
                for lm in ("mitotic_exit", "g1s_entry"):
                    _plot_module_and_marker_curves(
                        sub_curve_df,
                        sub_summary_df,
                        landmark=lm,
                        selected_names=canonical_list,
                        out_prefix=os.path.join(args.output_dir, f"subconfluent_canonical_modules_aligned_{lm}"),
                        title=f"Subconfluent (count<=15) Modules Aligned to {lm} (Beta_Sync, 0-72h)",
                    )
                summary_lines.append(
                    f"--- Subconfluent Sensitivity (focal_count <= 15 at tau=0; events={sub_pairs['event_id'].nunique()}, pairs={len(sub_pairs)}) ---"
                )
                for row in sub_summary_df.itertuples(index=False):
                    summary_lines.append(
                        f"  [{row.Landmark} | {row.Gene} (n={row.N_Module_Genes})] "
                        f"tau_peak={row.Tau_Peak_Hours:+.1f}h, tau_trough={row.Tau_Trough_Hours:+.1f}h, "
                        f"amp={row.Beta_Peak - row.Beta_Trough:.4f}, "
                        f"min_p_spatial={row.Min_P_Spatial:.4g}, min_p_lineage={row.Min_P_Lineage:.4g}, "
                        f"perm_p={row.Omnibus_Perm_P:.4g}, r_gem={row.Pearson_With_Aligned_Geminin:+.3f}"
                    )

    # Companion Approach 2 check: within-track normalized Geminin xcorr vs patch-swap surrogate
    xcorr_modules = {
        k: v
        for k, v in apriori_modules.items()
        if not k.startswith("Marker_")
    }
    xcorr_df = compute_within_track_xcorr_vs_patch_swap(
        tracks_df,
        unique_patches_df,
        pred_sub,
        xcorr_modules,
        selected_genes,
        min_seg_frames=72,
        max_lag_frames=48,
        seed=42,
    )
    _plot_within_track_xcorr(xcorr_df, args.output_dir)

    summary_text = "\n".join(summary_lines)
    with open(os.path.join(args.output_dir, "tracking_and_landmarks_summary.txt"), "w") as f:
        f.write(summary_text + "\n")
    print(summary_text)


def run_legacy_grid_pipeline(args: argparse.Namespace) -> None:
    """Original whole-FOV 256x256 grid averaging workflow (preserved for backwards compatibility)."""
    dataset = ShaneSeqCellTypeDataset(args.input_file, load_mitotic=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    gene_names, gene_set_name, keep_mask = load_gene_names_and_filter(
        args.gene_names,
        args.output_dir,
        gene_set_arg=args.gene_set,
        genes_to_use_path=args.genes_to_use,
    )
    num_genes = gene_names.shape[0]

    try:
        if args.load_saved_npy and not args.test_mode:
            mitosis_L = np.load(os.path.join(args.output_dir, "mitosis_val.npy"))
            pred_L = np.load(os.path.join(args.output_dir, "mitosis_pred.npy"))
            img_name_L = np.load(os.path.join(args.output_dir, "mitosis_img_names.npy"))
            mitosis_L_unconcat = np.load(os.path.join(args.output_dir, "mitosis_val_unconcat.npy"), allow_pickle=True)
            pred_L_unconcat = np.load(os.path.join(args.output_dir, "mitosis_pred_unconcat.npy"), allow_pickle=True)
        else:
            raise FileNotFoundError
    except FileNotFoundError:
        model = load_phikon_and_model(args.model_path, args.spaghetti_model, num_genes)
        pred_L_unconcat, mitosis_L_unconcat, img_name_L = [], [], []
        max_days = max(1, int(np.ceil(args.max_hours / 24.0)))
        allowed_day_tags = tuple(f"{d:02d}d" for d in range(max_days + 1))
        with torch.no_grad():
            for img, label in tqdm(loader):
                fname = str(label[1][0])
                if not any(tag in fname for tag in allowed_day_tags):
                    continue
                img = img.to(model.device).squeeze(0)
                pred = model(img, if_convert=not args.no_spaghetti, scramble=args.scramble)
                pred_L_unconcat.append(pred.cpu().numpy())
                img_name_L.append(np.array(label[1], dtype=str))
                mitosis_L_unconcat.append(np.array(label[0][0]))
        mitosis_L = np.concatenate(mitosis_L_unconcat, axis=0).reshape(-1)
        pred_L = np.concatenate(pred_L_unconcat, axis=0)
        img_name_L = np.concatenate(img_name_L, axis=0).reshape(-1)
        np.save(os.path.join(args.output_dir, "mitosis_val.npy"), mitosis_L)
        np.save(os.path.join(args.output_dir, "mitosis_pred.npy"), pred_L)
        np.save(os.path.join(args.output_dir, "mitosis_img_names.npy"), img_name_L)
        np.save(os.path.join(args.output_dir, "mitosis_val_unconcat.npy"), mitosis_L_unconcat)
        np.save(os.path.join(args.output_dir, "mitosis_pred_unconcat.npy"), pred_L_unconcat)

    pred_L = pred_L[:, keep_mask]
    pred_L_unconcat = [each[:, keep_mask] for each in pred_L_unconcat]
    gene_names = gene_names[keep_mask]

    num_patches_per_file = len(mitosis_L) // len(img_name_L)
    mean_exp_unconcat = [np.mean(each, axis=1) for each in pred_L_unconcat]
    mean_exp_per_frame, mitosis_per_frame, exp_per_frame = {}, {}, {}
    for batch_num in np.unique([name.split("_")[2] for name in img_name_L]):
        batch_indices = [i for i, name in enumerate(img_name_L) if int(batch_num) == int(name.split("_")[2])]
        mitosis_batch = [mitosis_L_unconcat[i].reshape(-1) for i in batch_indices]
        pred_batch = [mean_exp_unconcat[i] for i in batch_indices]
        pred_unavg = [pred_L_unconcat[i] for i in batch_indices]
        img_batch = [img_name_L[i] for i in batch_indices]
        time_points = sorted({img_name_L[i].split("_")[3] for i in batch_indices})
        for patches in range(num_patches_per_file):
            f_me, f_mit, f_e = [], [], []
            for t in time_points:
                tp_idx = [i for i in range(len(img_batch)) if img_batch[i].split("_")[3] == t][0]
                f_me.append(pred_batch[tp_idx][patches])
                f_mit.append(mitosis_batch[tp_idx][patches])
                f_e.append(pred_unavg[tp_idx][patches])
            key = f"batch_{batch_num}_patch_{patches}"
            mean_exp_per_frame[key] = f_me
            mitosis_per_frame[key] = f_mit
            exp_per_frame[key] = f_e

    all_keys = list(mean_exp_per_frame.keys())
    compute_correlation(
        mean_exp=np.array([v for key in all_keys for v in mean_exp_per_frame[key]]),
        mit_levels=np.array([v for key in all_keys for v in mitosis_per_frame[key]]),
    )
    if args.plot_line:
        mean_exp_all = np.mean(np.array([mean_exp_per_frame[k] for k in all_keys]), axis=0)
        mitosis_all = np.mean(np.array([mitosis_per_frame[k] for k in all_keys]), axis=0)
        exp_all = np.mean(np.array([exp_per_frame[k] for k in all_keys]), axis=0)
        compute_difference_test(mean_exp_all, mitosis_all, args.output_dir, name=gene_set_name)
        compute_granger_causality(mean_exp_all, mitosis_all, max_lag=10, save=args.output_dir, name=gene_set_name)
        if len(gene_names) > 1:
            res = per_gene_lag_correlation_heatmap(exp_all, mitosis_all, gene_names, save=args.output_dir, name=gene_set_name)
            if res is not None:
                gene_cluster_df, _ = res
                enrichr_analysis(gene_cluster_df, database=args.database, save=args.output_dir, name=f"{gene_set_name}_clusters")
                plot_fft(gene_cluster_df, exp_all, gene_names, mitosis_all, save=args.output_dir, name=gene_set_name)
        validate_biological_relevance(mean_exp_all, mitosis_all, save=args.output_dir, name=f"All_Patches_Avg_{gene_set_name}")


def main():
    parser = argparse.ArgumentParser(description="Validate cell-cycle synchronization and mitotic levels")
    parser.add_argument("--input_file", type=str, required=True, nargs="+", help="Path to phase and GFP directories")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained PENNE checkpoint")
    parser.add_argument("--spaghetti_model", type=str, default=None, help="Path to the Spaghetti model")
    parser.add_argument("--no_spaghetti", action="store_true", help="Disable Spaghetti image translation")
    parser.add_argument("--gene_names", type=str, required=True, help="Path to the gene names file")
    parser.add_argument("--gene_set", type=str, default=None, help="Optional subset GMT or comma-separated genes")
    parser.add_argument("--genes_to_use", type=str, default=None, help="Path to high-confidence gene list")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--plot_line", action="store_true", help="Generate time-series and enrichment plots")
    parser.add_argument("--test_mode", action="store_true", help="Legacy diagnostic image export flag")
    parser.add_argument("--load_saved_npy", action="store_true", help="Reload cached segmentation/inference outputs")
    parser.add_argument("--scramble", action="store_true", help="Scramble input patches as a negative baseline")
    parser.add_argument("--database", type=str, default="GO_Biological_Process_2021", help="Database for EnrichR")
    parser.add_argument(
        "--pipeline_mode",
        type=str,
        default="approach1_sync",
        choices=["approach1_sync", "approach3_arrest", "legacy_grid"],
        help="Cell-cycle validation pipeline mode",
    )
    parser.add_argument("--ir_input_file", type=str, nargs=2, default=None, help="5 Gy phase and GFP directories for Approach 3")
    parser.add_argument("--reuse_nir_cache_dir", type=str, default=None, help="Optional Approach 1 cache dir to reuse NIR seg/tracks")
    parser.add_argument("--max_ir_fovs_per_well", type=int, default=4, help="Max FOVs per well for 5 Gy Approach 3")
    parser.add_argument("--grid_stride_frames", type=int, default=1, help="Frame stride for Approach 3 uniform grid")
    parser.add_argument("--max_hours", type=float, default=72.0, help="Movie analysis window in hours (default 72h)")
    parser.add_argument("--tau_min_hours", type=float, default=-28.0, help="Minimum aligned relative time tau (hours)")
    parser.add_argument("--tau_max_hours", type=float, default=28.0, help="Maximum aligned relative time tau (hours)")
    parser.add_argument("--patch_size", type=int, default=224, help="Native crop patch size in pixels (default 224)")
    parser.add_argument("--max_events", type=int, default=400, help="Maximum tracked events per landmark")
    parser.add_argument("--batch_size", type=int, default=64, help="GPU inference batch size for 224x224 crops")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.pipeline_mode == "approach1_sync":
        run_approach1_pipeline(args)
    elif args.pipeline_mode == "approach3_arrest":
        from approach3_validation import run_approach3_pipeline

        run_approach3_pipeline(args)
    else:
        run_legacy_grid_pipeline(args)


if __name__ == "__main__":
    main()
