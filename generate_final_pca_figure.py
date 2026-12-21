"""Generate gene-space PCA Altair visualization (PC1 = G2/M, PC2 = G0 / Early-G1 & p53 Arrest).

Outputs written to:
  <base>/val/pcm/geminin_mitosis/_final/
    - gene_pca_g2m_g0_axes.{png,html}
    - gene_pca_loadings.csv
    - gene_pca_pathway_associations.csv
"""
from __future__ import annotations

import os
import sys

import altair as alt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


REPO_DIR = "/home/zf2dong/ric/codes/he_pcm_to_exp"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from altairThemes import altairThemes  # noqa: E402


VAL_BASE = (
    "/home/zf2dong/ric/results/aim_2_results/aim2/"
    "big_bio_1translator_10.0_marker_domain_three_stage_10xvisium_filtered_gated_acrosscell_"
    "pcm_celltype_hubert_5cosine/val"
)
APP3_DIR = f"{VAL_BASE}/pcm/geminin_mitosis/approach3_arrest_72h_hc_varying"
PREDS_FP16 = f"{APP3_DIR}/cache/grid_preds_fp16.npy"
GENE_NAMES_NPY = f"{APP3_DIR}/gene_names.npy"
HC_GENES_TXT = (
    f"{VAL_BASE}/pcm/shane_sequencing/new_high_confident_genes/high_confidence_genes_varying.txt"
)
HALLMARK_GMT = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/hallmark.gmt"
C2_GMT = "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/c2_gene_sets.gmt"
OUT_DIR = f"{VAL_BASE}/pcm/geminin_mitosis/_final"
CORR_CSV = f"{OUT_DIR}/geminin_gene_correlations.csv"

FONT_FAMILY = "DejaVu Sans"


def register_and_enable_theme() -> None:
    """Register publishTheme using DejaVu Sans so vl_convert renders all glyphs cleanly."""
    def _theme() -> dict:
        cfg = altairThemes.publishTheme()
        c = cfg["config"]
        c["font"] = FONT_FAMILY
        c["title"]["font"] = FONT_FAMILY
        c["title"]["subtitleFont"] = FONT_FAMILY
        c["axis"]["labelFont"] = FONT_FAMILY
        c["axis"]["titleFont"] = FONT_FAMILY
        c["legend"]["labelFont"] = FONT_FAMILY
        c["legend"]["titleFont"] = FONT_FAMILY
        c["header"]["labelFont"] = FONT_FAMILY
        c["header"]["titleFont"] = FONT_FAMILY
        return cfg

    if hasattr(alt, "theme") and hasattr(alt.theme, "register"):
        alt.theme.register("publishTheme", enable=True)(_theme)
    else:
        alt.themes.register("publishTheme", _theme)
        alt.themes.enable("publishTheme")


def load_gmt_sets(gmt_paths: list[str], universe: set[str], keep_terms: set[str]) -> dict[str, list[str]]:
    """Parse requested gene sets filtered to ``universe``."""
    out: dict[str, list[str]] = {}
    for path in gmt_paths:
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) > 2 and parts[0] in keep_terms:
                    out[parts[0]] = sorted({g.strip() for g in parts[2:] if g.strip() in universe})
    return out


def compute_gene_pca() -> tuple[pd.DataFrame, np.ndarray, dict[str, list[str]]]:
    """Compute exact shared PCA on all 41,760 patches x 778 HC varying genes using mmap."""
    all_genes = [str(g) for g in np.load(GENE_NAMES_NPY, allow_pickle=True)]
    with open(HC_GENES_TXT, "r") as f:
        hc_genes = [line.strip() for line in f if line.strip()]
    g2i = {g: i for i, g in enumerate(all_genes)}
    sel_idx = [g2i[g] for g in hc_genes if g in g2i]
    sel_genes = [all_genes[i] for i in sel_idx]

    preds_mm = np.load(PREDS_FP16, mmap_mode="r")
    y_all = np.asarray(preds_mm[:, sel_idx], dtype=np.float64)
    mu = np.mean(y_all, axis=0)
    sd = np.std(y_all, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    yz = (y_all - mu) / sd

    corr_mat = (yz.T @ yz) / float(yz.shape[0])
    eigvals, eigvecs = np.linalg.eigh(corr_mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    var_pct = 100.0 * eigvals / float(np.sum(eigvals))

    loadings = eigvecs[:, :3] * np.sqrt(np.maximum(eigvals[:3], 0.0))[None, :]
    # Orient PC1 so TOP2A > 0 (G2/M & proliferation) and PC2 so CDKN1A > 0 (G0/Early-G1 & arrest)
    if loadings[sel_genes.index("TOP2A"), 0] < 0:
        loadings[:, 0] *= -1.0
    if loadings[sel_genes.index("CDKN1A"), 1] < 0:
        loadings[:, 1] *= -1.0

    keep_terms = {
        "HALLMARK_MYC_TARGETS_V1",
        "GRAHAM_NORMAL_QUIESCENT_VS_NORMAL_DIVIDING_DN",
        "WHITFIELD_CELL_CYCLE_G2_M",
        "REACTOME_MITOTIC_PROMETAPHASE",
        "FISCHER_G2_M_CELL_CYCLE",
        "HALLMARK_G2M_CHECKPOINT",
        "PULVER_FOREY_CELLCYCLE_PEAKING_EG1",
        "PEREZ_TP53_TARGETS",
        "FISCHER_DIRECT_P53_TARGETS_META_ANALYSIS",
        "PULVER_FOREY_CELLCYCLE_PEAKING_LG1",
    }
    gsets = load_gmt_sets([HALLMARK_GMT, C2_GMT], set(sel_genes), keep_terms)

    g2m_set = (
        set(gsets.get("HALLMARK_G2M_CHECKPOINT", []))
        | set(gsets.get("WHITFIELD_CELL_CYCLE_G2_M", []))
        | set(gsets.get("FISCHER_G2_M_CELL_CYCLE", []))
        | set(gsets.get("REACTOME_MITOTIC_PROMETAPHASE", []))
    ) - {"CDKN1A", "CDKN1B", "TGFB1"}

    g0_arrest_set = (
        set(gsets.get("PULVER_FOREY_CELLCYCLE_PEAKING_EG1", []))
        | set(gsets.get("FISCHER_DIRECT_P53_TARGETS_META_ANALYSIS", []))
        | set(gsets.get("PEREZ_TP53_TARGETS", []))
        | {"CDKN1A", "CDKN1B", "TGFB1", "KLF10", "ATF3", "DDIT4", "PLK3", "WIPI2", "IFIH1", "XAF1", "SP100"}
    ) - g2m_set

    cat_drg2 = "Candidate: DRG2"
    cat_g2m = "G2/M & Mitotic Genes"
    cat_g0 = "G0 / Early-G1 & p53 Arrest Genes"
    cat_other = "Other HC Varying Genes"

    cats = []
    for g in sel_genes:
        if g == "DRG2":
            cats.append(cat_drg2)
        elif g in g2m_set:
            cats.append(cat_g2m)
        elif g in g0_arrest_set:
            cats.append(cat_g0)
        else:
            cats.append(cat_other)

    pca_df = pd.DataFrame(
        {
            "gene": sel_genes,
            "PC1_loading": loadings[:, 0],
            "PC2_loading": loadings[:, 1],
            "PC3_loading": loadings[:, 2],
            "category": cats,
        }
    )

    if os.path.exists(CORR_CSV):
        cdf = pd.read_csv(CORR_CSV)
        pca_df = pca_df.merge(cdf[["gene", "geminin_cor", "p_val_from_corr"]], on="gene", how="left")
    else:
        pca_df["geminin_cor"] = np.nan
        pca_df["p_val_from_corr"] = np.nan

    loadings_csv = os.path.join(OUT_DIR, "gene_pca_loadings.csv")
    pca_df.to_csv(loadings_csv, index=False)
    print(
        f"Saved: {loadings_csv} (patches={y_all.shape[0]}, genes={len(pca_df)}, "
        f"PC1={var_pct[0]:.2f}%, PC2={var_pct[1]:.2f}%, PC3={var_pct[2]:.2f}%)"
    )
    print("Category counts:", pca_df["category"].value_counts().to_dict())
    return pca_df, var_pct, gsets


def compute_pathway_table(pca_df: pd.DataFrame, gsets: dict[str, list[str]]) -> pd.DataFrame:
    """Compute mean PC1/PC2 loadings and two-sided Mann-Whitney U p-values vs. remaining genes."""
    specs = [
        ("HALLMARK_MYC_TARGETS_V1", "Hallmark: MYC Targets V1", "G2/M & Proliferation"),
        ("GRAHAM_NORMAL_QUIESCENT_VS_NORMAL_DIVIDING_DN", "Graham: Dividing vs Quiescent", "G2/M & Proliferation"),
        ("WHITFIELD_CELL_CYCLE_G2_M", "Whitfield: Cell Cycle G2/M", "G2/M & Proliferation"),
        ("REACTOME_MITOTIC_PROMETAPHASE", "Reactome: Mitotic Prometaphase", "G2/M & Proliferation"),
        ("FISCHER_G2_M_CELL_CYCLE", "Fischer: G2/M Cell Cycle", "G2/M & Proliferation"),
        ("HALLMARK_G2M_CHECKPOINT", "Hallmark: G2/M Checkpoint", "G2/M & Proliferation"),
        ("PULVER_FOREY_CELLCYCLE_PEAKING_EG1", "Pulver-Forey: Early G1 (EG1)", "G0 / Early-G1 & p53 Arrest"),
        ("PEREZ_TP53_TARGETS", "Perez: TP53 Targets", "G0 / Early-G1 & p53 Arrest"),
        ("FISCHER_DIRECT_P53_TARGETS_META_ANALYSIS", "Fischer: Direct p53 Targets", "G0 / Early-G1 & p53 Arrest"),
        ("PULVER_FOREY_CELLCYCLE_PEAKING_LG1", "Pulver-Forey: Late G1 (LG1)", "G0 / Early-G1 & p53 Arrest"),
    ]
    g_arr = pca_df["gene"].to_numpy()
    pc1 = pca_df["PC1_loading"].to_numpy(dtype=np.float64)
    pc2 = pca_df["PC2_loading"].to_numpy(dtype=np.float64)

    rows = []
    for raw_term, label, grp in specs:
        gl = gsets.get(raw_term, [])
        if not gl:
            continue
        mask = np.isin(g_arr, gl)
        p1 = float(mannwhitneyu(pc1[mask], pc1[~mask]).pvalue)
        p2 = float(mannwhitneyu(pc2[mask], pc2[~mask]).pvalue)
        rows.append(
            {
                "Pathway": label,
                "Raw_Term": raw_term,
                "Group": grp,
                "n_genes": int(np.sum(mask)),
                "mean_PC1": float(np.mean(pc1[mask])),
                "mwu_p_PC1": p1,
                "mean_PC2": float(np.mean(pc2[mask])),
                "mwu_p_PC2": p2,
            }
        )
    pw_df = pd.DataFrame(rows)
    pw_csv = os.path.join(OUT_DIR, "gene_pca_pathway_associations.csv")
    pw_df[["Pathway", "Group", "n_genes", "mean_PC1", "mwu_p_PC1", "mean_PC2", "mwu_p_PC2"]].to_csv(
        pw_csv, index=False
    )
    print(f"Saved: {pw_csv} (rows={len(pw_df)})")
    print(pw_df[["Pathway", "n_genes", "mean_PC1", "mwu_p_PC1", "mean_PC2", "mwu_p_PC2"]].to_string(index=False))
    return pw_df


def build_panel_a(pca_df: pd.DataFrame, var_pct: np.ndarray) -> alt.LayerChart:
    """Build 2D gene-space PCA scatter colored by G2/M, G0/Early-G1 arrest, and DRG2."""
    cat_drg2 = "Candidate: DRG2"
    cat_g2m = "G2/M & Mitotic Genes"
    cat_g0 = "G0 / Early-G1 & p53 Arrest Genes"
    cat_other = "Other HC Varying Genes"

    cat_domain = [cat_g2m, cat_g0, cat_drg2, cat_other]
    cat_range = ["#d62728", "#1f77b4", "#e67e22", "#c7c7c7"]
    cat_color = alt.Color(
        "category:N",
        title=None,
        scale=alt.Scale(domain=cat_domain, range=cat_range),
        legend=alt.Legend(orient="bottom", columns=2, symbolSize=85, symbolOpacity=1.0, labelLimit=280),
    )

    label_targets: dict[str, tuple[float, float, str, str]] = {
        # G2/M & Mitosis (+PC1)
        "CCNB2": (1.06, 0.25, "left", "#9e1c1c"),
        "BUB3": (1.07, 0.14, "left", "#9e1c1c"),
        "TPX2": (1.07, 0.03, "left", "#9e1c1c"),
        "CDK2": (1.07, -0.07, "left", "#9e1c1c"),
        "TOP2A": (1.07, -0.17, "left", "#9e1c1c"),
        "PCNA": (1.06, -0.27, "left", "#9e1c1c"),
        "DONSON": (1.04, -0.37, "left", "#9e1c1c"),
        "TUBB4B": (1.02, -0.48, "left", "#9e1c1c"),
        "ANAPC11": (0.94, -0.59, "left", "#9e1c1c"),
        # G0 / Early-G1 & p53/TGF-beta Arrest (+PC2 / -PC1)
        "TGFB1": (0.04, 0.85, "left", "#145388"),
        "PLK3": (0.10, 0.72, "left", "#145388"),
        "KLF10": (0.11, 0.56, "left", "#145388"),
        "ATF3": (0.11, 0.42, "left", "#145388"),
        "CDKN1B": (0.86, 0.63, "left", "#145388"),
        "CDKN1A": (-0.98, 0.57, "right", "#145388"),
        "XAF1": (-0.99, 0.43, "right", "#145388"),
        "SP100": (-0.99, 0.29, "right", "#145388"),
        "SQSTM1": (-0.99, -0.34, "right", "#145388"),
        # Candidate
        "DRG2": (-0.39, 0.84, "right", "#b85d00"),
    }

    lbl_rows = []
    for g, (lx, ly, align, tcol) in label_targets.items():
        m = pca_df[pca_df["gene"] == g]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        lbl_rows.append(
            {
                "gene": g,
                "PC1_loading": float(r["PC1_loading"]),
                "PC2_loading": float(r["PC2_loading"]),
                "label_x": lx,
                "label_y": ly,
                "align": align,
                "tcol": tcol,
                "category": str(r["category"]),
                "geminin_cor": float(r["geminin_cor"]) if pd.notna(r["geminin_cor"]) else np.nan,
                "p_val_from_corr": float(r["p_val_from_corr"]) if pd.notna(r["p_val_from_corr"]) else np.nan,
            }
        )
    lbl_df = pd.DataFrame(lbl_rows)
    lbl_left = lbl_df[(lbl_df["align"] == "right") & (lbl_df["gene"] != "DRG2")].copy()
    lbl_right = lbl_df[lbl_df["align"] == "left"].copy()
    lbl_drg2 = lbl_df[lbl_df["gene"] == "DRG2"].copy()

    x_dom = [-1.24, 1.32]
    y_dom = [-0.78, 1.04]

    h_zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        strokeDash=[4, 4], color="#777777", strokeWidth=0.9
    ).encode(y="y:Q")
    v_zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(
        strokeDash=[4, 4], color="#777777", strokeWidth=0.9
    ).encode(x="x:Q")

    corner_notes = pd.DataFrame(
        [
            {"x": -1.19, "y": -0.74, "text": "← Anti-proliferative", "align": "left", "color": "#555555"},
            {"x": 1.28, "y": -0.74, "text": "G2/M & Mitosis →", "align": "right", "color": "#9e1c1c"},
            {"x": -1.19, "y": 0.99, "text": "↑ G0 / Early-G1 Quiescence & p53 Arrest", "align": "left", "color": "#145388"},
        ]
    )
    notes_layer = (
        alt.Chart(corner_notes.iloc[[0]])
        .mark_text(align="left", baseline="bottom", fontSize=8.8, fontStyle="italic", color="#555555", font=FONT_FAMILY)
        .encode(x="x:Q", y="y:Q", text="text:N")
        + alt.Chart(corner_notes.iloc[[1]])
        .mark_text(align="right", baseline="bottom", fontSize=8.8, fontStyle="italic", color="#9e1c1c", font=FONT_FAMILY)
        .encode(x="x:Q", y="y:Q", text="text:N")
        + alt.Chart(corner_notes.iloc[[2]])
        .mark_text(align="left", baseline="top", fontSize=8.8, fontStyle="italic", color="#145388", font=FONT_FAMILY)
        .encode(x="x:Q", y="y:Q", text="text:N")
    )

    tooltips = [
        alt.Tooltip("gene:N", title="Gene"),
        alt.Tooltip("category:N", title="Category"),
        alt.Tooltip("PC1_loading:Q", title="PC1 Loading", format="+.3f"),
        alt.Tooltip("PC2_loading:Q", title="PC2 Loading", format="+.3f"),
        alt.Tooltip("geminin_cor:Q", title="Geminin r", format="+.4f"),
        alt.Tooltip("p_val_from_corr:Q", title="Spatial-Swap p", format=".3e"),
    ]

    x_enc = alt.X(
        "PC1_loading:Q",
        title=f"PC1 Loading ({var_pct[0]:.1f}% var) — G2/M & Proliferation Axis",
        scale=alt.Scale(domain=x_dom, nice=False),
        axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
    )
    y_enc = alt.Y(
        "PC2_loading:Q",
        title=f"PC2 Loading ({var_pct[1]:.1f}% var) — G0 / Early-G1 & p53 Arrest Axis",
        scale=alt.Scale(domain=y_dom, nice=False),
        axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
    )

    labeled_set = set(label_targets.keys())
    bg_pts = alt.Chart(pca_df[pca_df["category"] == cat_other]).mark_circle(size=24, opacity=0.45).encode(
        x=x_enc, y=y_enc, color=cat_color, tooltip=tooltips
    )
    fg_unlbl = alt.Chart(
        pca_df[pca_df["category"].isin([cat_g2m, cat_g0]) & (~pca_df["gene"].isin(labeled_set))]
    ).mark_circle(size=44, opacity=0.82).encode(
        x="PC1_loading:Q", y="PC2_loading:Q", color=cat_color, tooltip=tooltips
    )
    fg_lbl = alt.Chart(
        pca_df[pca_df["gene"].isin(labeled_set) & (pca_df["gene"] != "DRG2")]
    ).mark_circle(size=66, opacity=0.96, stroke="#111111", strokeWidth=0.9).encode(
        x="PC1_loading:Q", y="PC2_loading:Q", color=cat_color, tooltip=tooltips
    )
    drg2_pt = alt.Chart(pca_df[pca_df["gene"] == "DRG2"]).mark_point(
        shape="diamond", filled=True, size=160, stroke="#000000", strokeWidth=1.4, opacity=1.0
    ).encode(
        x="PC1_loading:Q", y="PC2_loading:Q", color=cat_color, tooltip=tooltips
    )

    leaders = alt.Chart(lbl_df).mark_rule(color="#444444", strokeWidth=0.75, opacity=0.75).encode(
        x="PC1_loading:Q", y="PC2_loading:Q", x2="label_x:Q", y2="label_y:Q"
    )
    txt_right = alt.Chart(lbl_right).mark_text(
        align="left", baseline="middle", dx=3, fontSize=8.8, fontWeight="bold", font=FONT_FAMILY
    ).encode(x="label_x:Q", y="label_y:Q", text="gene:N", color=alt.Color("tcol:N", scale=None))
    txt_left = alt.Chart(lbl_left).mark_text(
        align="right", baseline="middle", dx=-3, fontSize=8.8, fontWeight="bold", font=FONT_FAMILY
    ).encode(x="label_x:Q", y="label_y:Q", text="gene:N", color=alt.Color("tcol:N", scale=None))
    txt_drg2 = alt.Chart(lbl_drg2).mark_text(
        align="right", baseline="middle", dx=-4, fontSize=10.2, fontWeight="bold",
        color="#b85d00", font=FONT_FAMILY
    ).encode(x="label_x:Q", y="label_y:Q", text="gene:N")

    return (
        h_zero + v_zero + notes_layer + bg_pts + fg_unlbl + fg_lbl + drg2_pt
        + leaders + txt_right + txt_left + txt_drg2
    ).properties(
        width=540,
        height=440,
        title=alt.TitleParams(
            text="A. Gene-Space PCA Loadings (778 HC Varying Genes)",
            fontSize=12,
            anchor="start",
            offset=6,
        ),
    )


def build_panel_b(pw_df: pd.DataFrame) -> alt.LayerChart:
    """Build grouped horizontal bar chart showing PC1/PC2 loading associations."""
    ax_pc1 = "PC1 (G2/M & Proliferation)"
    ax_pc2 = "PC2 (G0 / Early-G1 & p53 Arrest)"
    pw_order = pw_df["Pathway"].tolist()

    long_rows = []
    annot_rows = []
    for _, r in pw_df.iterrows():
        long_rows.append(
            {
                "Pathway": r["Pathway"],
                "Group": r["Group"],
                "n_genes": int(r["n_genes"]),
                "Axis": ax_pc1,
                "Mean_Loading": float(r["mean_PC1"]),
                "MWU_p": float(r["mwu_p_PC1"]),
            }
        )
        long_rows.append(
            {
                "Pathway": r["Pathway"],
                "Group": r["Group"],
                "n_genes": int(r["n_genes"]),
                "Axis": ax_pc2,
                "Mean_Loading": float(r["mean_PC2"]),
                "MWU_p": float(r["mwu_p_PC2"]),
            }
        )
        if r["Group"] == "G2/M & Proliferation":
            annot_rows.append(
                {
                    "Pathway": r["Pathway"],
                    "Axis": ax_pc1,
                    "x": float(r["mean_PC1"]),
                    "text": f"p={float(r['mwu_p_PC1']):.1e}",
                    "side": "right",
                }
            )
        else:
            # Show PC2 (+G0/Early-G1/p53) p-value on the right AND PC1 (-anti-prolif) p-value on the left
            annot_rows.append(
                {
                    "Pathway": r["Pathway"],
                    "Axis": ax_pc2,
                    "x": float(r["mean_PC2"]),
                    "text": f"p={float(r['mwu_p_PC2']):.1e}" if float(r["mwu_p_PC2"]) < 0.01 else f"p={float(r['mwu_p_PC2']):.2f}",
                    "side": "right",
                }
            )
            annot_rows.append(
                {
                    "Pathway": r["Pathway"],
                    "Axis": ax_pc1,
                    "x": float(r["mean_PC1"]),
                    "text": f"p={float(r['mwu_p_PC1']):.1e}",
                    "side": "left",
                }
            )

    long_df = pd.DataFrame(long_rows)
    annot_df = pd.DataFrame(annot_rows)
    annot_r = annot_df[annot_df["side"] == "right"].copy()
    annot_l = annot_df[annot_df["side"] == "left"].copy()

    ax_color = alt.Color(
        "Axis:N",
        title=None,
        scale=alt.Scale(domain=[ax_pc1, ax_pc2], range=["#d62728", "#1f77b4"]),
        legend=alt.Legend(orient="bottom", columns=1, labelLimit=280),
    )

    zero_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(
        color="#333333", strokeWidth=0.9
    ).encode(x="x:Q")

    bars = alt.Chart(long_df).mark_bar(height=12, cornerRadiusEnd=1.5).encode(
        x=alt.X(
            "Mean_Loading:Q",
            title="Mean Gene Loading on PC Axis",
            scale=alt.Scale(domain=[-0.68, 1.32], nice=False),
            axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
        ),
        y=alt.Y(
            "Pathway:N",
            sort=pw_order,
            title=None,
            axis=alt.Axis(labelLimit=240, ticks=False, labelPadding=6),
        ),
        yOffset=alt.YOffset("Axis:N", sort=[ax_pc1, ax_pc2]),
        color=ax_color,
        tooltip=[
            alt.Tooltip("Pathway:N"),
            alt.Tooltip("Group:N"),
            alt.Tooltip("n_genes:Q", title="N Genes"),
            alt.Tooltip("Axis:N"),
            alt.Tooltip("Mean_Loading:Q", title="Mean Loading", format="+.3f"),
            alt.Tooltip("MWU_p:Q", title="MWU p-value", format=".2e"),
        ],
    )

    txt_r = alt.Chart(annot_r).mark_text(
        align="left", baseline="middle", dx=4, fontSize=8.5, color="#222222", font=FONT_FAMILY
    ).encode(
        x="x:Q",
        y=alt.Y("Pathway:N", sort=pw_order),
        yOffset=alt.YOffset("Axis:N", sort=[ax_pc1, ax_pc2]),
        text="text:N",
    )
    txt_l = alt.Chart(annot_l).mark_text(
        align="right", baseline="middle", dx=-4, fontSize=8.5, color="#222222", font=FONT_FAMILY
    ).encode(
        x="x:Q",
        y=alt.Y("Pathway:N", sort=pw_order),
        yOffset=alt.YOffset("Axis:N", sort=[ax_pc1, ax_pc2]),
        text="text:N",
    )

    return (zero_rule + bars + txt_r + txt_l).properties(
        width=320,
        height=440,
        title=alt.TitleParams(
            text="B. Pathway Loading Separation (MWU vs. Rest)",
            fontSize=12,
            anchor="start",
            offset=6,
        ),
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    register_and_enable_theme()

    pca_df, var_pct, gsets = compute_gene_pca()
    pw_df = compute_pathway_table(pca_df, gsets)

    panel_a = build_panel_a(pca_df, var_pct)
    panel_b = build_panel_b(pw_df)

    chart = (
        alt.hconcat(panel_a, panel_b, spacing=30)
        .resolve_scale(color="independent")
        .properties(
            title=alt.TitleParams(
                text="Gene-Space PCA Reveals Orthogonal G2/M Proliferation (PC1) and G0 / Early-G1 Arrest (PC2) Axes",
                subtitle=(
                    f"Shared PCA across 41,760 native 224×224 PCM patches (NIR + 5 Gy) | "
                    f"PC1 = {var_pct[0]:.2f}%, PC2 = {var_pct[1]:.2f}%, PC1+PC2 = {var_pct[0] + var_pct[1]:.2f}% variance"
                ),
                fontSize=13.5,
                subtitleFontSize=10,
                subtitleColor="#444444",
                anchor="start",
                offset=10,
            )
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=9.8, titleFontSize=10.5)
        .configure_legend(labelFontSize=9.5, titleFontSize=9.8)
    )

    html_path = os.path.join(OUT_DIR, "gene_pca_g2m_g0_axes.html")
    png_path = os.path.join(OUT_DIR, "gene_pca_g2m_g0_axes.png")
    chart.save(html_path)
    chart.save(png_path, scale_factor=3.0)
    print(f"Saved: {html_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
