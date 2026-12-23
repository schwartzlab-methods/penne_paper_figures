"""Generate publication-ready Altair PNG and HTML figures in _final/.

Outputs written to:
  <base>/val/pcm/geminin_mitosis/_final/
    - geminin_gene_correlations.csv
    - enrichr_high_geminin_c2_results.csv
    - enrichr_high_geminin_g2m.{png,html}
    - enrichr_low_geminin_c2_results.csv
    - enrichr_low_geminin_g1.{png,html}
    - geminin_correlation_volcano.{png,html}
    - nir_quartile_dose_response.{png,html}
    - longitudinal_treatment_divergence_5gy_minus_nir.{png,html}
"""
from __future__ import annotations

import os
import re
import sys

import altair as alt
import gseapy as gp
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm, t as student_t


REPO_DIR = "/home/zf2dong/ric/codes/he_pcm_to_exp"
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from altairThemes import altairThemes  # noqa: E402


VAL_ROOT = (
    "/home/zf2dong/ric/results/aim_2_results/aim2/"
    "big_bio_1translator_10.0_marker_domain_three_stage_10xvisium_filtered_gated_acrosscell_"
    "pcm_celltype_hubert_5cosine/val/pcm/geminin_mitosis"
)
PER_GENE_CSV = (
    f"{VAL_ROOT}/approach3_arrest_72h_hc_varying/high_low_geminin_programs/"
    "per_gene_high_low_geminin.csv"
)
QUARTILE_CSV = (
    f"{VAL_ROOT}/approach3_arrest_72h_hc_varying/high_low_geminin_programs/"
    "high_low_quartile_pathway_summary.csv"
)
LONGITUDINAL_CSV = (
    f"{VAL_ROOT}/approach3_arrest_72h_hc_varying/longitudinal_plan1/"
    "longitudinal_5gy_vs_nir_density_adjusted_curves.csv"
)
C2_GMT = (
    "/home/zf2dong/ric/schwartz-lab-ric/data/external/bulk_rna_seq/msigdb/c2_gene_sets.gmt"
)
OUT_DIR = f"{VAL_ROOT}/_final"

N_NIR_PATCHES = 12945
# 1 intercept + 7 numeric covariates (area, area^2, cnt, cnt^2, marea, t_h, t_h^2)
# + 3 FOV dummies (4 NIR FOVs) + 1 target slope = 12 parameters
DF_DOF = N_NIR_PATCHES - 12

PRESERVE_UPPER = {
    "DREAM", "CHEK2", "EWSR1", "FLI1", "EGFR", "TKI", "KEGG", "REACTOME",
    "TP53", "TP63", "EZH2", "HSC", "S1PR3", "COVID19", "SARS", "COV", "RSV",
    "RNA", "PCC", "WTAP", "DNA", "NS1", "BRCA1", "CTNNB1", "WP", "G1", "G2",
    "G2/M", "M", "S", "S1", "S2", "EG1", "LG1", "A594", "CALU3", "UP", "DN",
    "OE", "ST", "DEL", "II", "V1", "V2",
}
SPECIAL_WORD_MAP = {
    "MRNA": "mRNA",
    "PRE": "pre-",
    "G2M": "G2/M",
    "FLII": "FLI1",
    "P53": "p53",
    "NIPP1": "NIPP1",
}


FONT_FAMILY = "DejaVu Sans"


def register_and_enable_theme() -> None:
    """Register publishTheme using an installed sans-serif font for vl_convert PNG export."""
    def _theme_with_installed_font() -> dict:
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
        alt.theme.register("publishTheme", enable=True)(_theme_with_installed_font)
    else:
        alt.themes.register("publishTheme", _theme_with_installed_font)
        alt.themes.enable("publishTheme")


def format_c2_term(term: str) -> str:
    """Convert raw MSigDB C2 term names into crisp publication labels."""
    t = term
    t = t.replace("G2_M", "G2/M")
    t = t.replace("PRE_MRNA", "pre-mRNA")
    t = t.replace("SARS_COV_2", "SARS-CoV-2")
    t = t.replace("DEL_NS1", "ΔNS1")
    t = t.replace("A594", "A549")

    tokens = t.split("_")
    out_words: list[str] = []
    for tok in tokens:
        if tok in SPECIAL_WORD_MAP:
            out_words.append(SPECIAL_WORD_MAP[tok])
        elif tok in PRESERVE_UPPER:
            out_words.append(tok)
        elif "-" in tok:
            out_words.append(tok)
        else:
            out_words.append(tok.capitalize())
    label = " ".join(out_words)
    label = label.replace("REACTOME ", "Reactome: ").replace("KEGG ", "KEGG: ")
    if term == "PULVER_FOREY_CELLCYCLE_PEAKING_EG1":
        label = "Pulver Forey Cell Cycle Peaking EG1 (Early G1)"
    elif term == "PULVER_FOREY_CELLCYCLE_PEAKING_LG1":
        label = "Pulver Forey Cell Cycle Peaking LG1 (Late G1)"
    elif term == "PULVER_FOREY_CELLCYCLE_PEAKING_M":
        label = "Pulver Forey Cell Cycle Peaking M"
    elif term == "FIGAROL_EGFR_TKI_DRUG_TOLERANT_CELL_DN":
        label = "Figarol EGFR TKI Drug-Tolerant Cell DN"
    elif term == "BLANCO_MELO_BRONCHIAL_EPITHELIAL_CELLS_INFLUENZA_A_DEL_NS1_INFECTION_UP":
        label = "Blanco-Melo Bronchial Epithelial Influenza A ΔNS1 UP"
    elif term == "BLANCO_MELO_COVID19_SARS_COV_2_INFECTION_CALU3_CELLS_UP":
        label = "Blanco-Melo COVID-19 SARS-CoV-2 Calu-3 UP"
    elif term == "BLANCO_MELO_RESPIRATORY_SYNCYTIAL_VIRUS_INFECTION_A594_CELLS_UP":
        label = "Blanco-Melo RSV Infection A549 UP"
    elif term == "REACTOME_PROCESSING_OF_CAPPED_INTRON_CONTAINING_PRE_MRNA":
        label = "Reactome: Processing of Capped Intron-Containing pre-mRNA"
    elif term == "REACTOME_RESOLUTION_OF_SISTER_CHROMATID_COHESION":
        label = "Reactome: Resolution of Sister Chromatid Cohesion"
    elif term == "FISCHER_DIRECT_P53_TARGETS_META_ANALYSIS":
        label = "Fischer Direct p53 Targets Meta-Analysis"
    elif term == "XIE_ST_HSC_S1PR3_OE_UP":
        label = "Xie ST-HSC S1PR3 OE UP"
    return label


def save_chart_both(chart: alt.TopLevelMixin, stem: str, scale_factor: float = 3.0) -> None:
    """Save Altair chart to both HTML and high-DPI PNG via vl_convert."""
    html_path = os.path.join(OUT_DIR, f"{stem}.html")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    chart.save(html_path)
    chart.save(png_path, scale_factor=scale_factor)
    print(f"Saved: {html_path}")
    print(f"Saved: {png_path}")


def load_nir_correlations() -> pd.DataFrame:
    """Load NIR_only correlations with spatial patch-swap Z p-values (+ t-test q for EnrichR)."""
    df = pd.read_csv(PER_GENE_CSV)
    nir = df[df["Cohort"] == "NIR_only"].copy().reset_index(drop=True)
    r = nir["Partial_r_DensTime"].to_numpy(dtype=np.float64)

    # Keep naive t-test BH Q strictly for existing EnrichR input lists
    t_stat = r * np.sqrt(DF_DOF / np.maximum(1.0 - r ** 2, 1e-12))
    p_ttest = 2.0 * student_t.sf(np.abs(t_stat), DF_DOF)
    bh_q_ttest = false_discovery_control(p_ttest, method="bh")

    # Option 1: two-sided p-value from empirical within-(FOV, frame) spatial patch-swap Z
    swap_z = nir["Spatial_Swap_Z_DensTime"].to_numpy(dtype=np.float64)
    p_swap_z = 2.0 * norm.sf(np.abs(swap_z))
    bh_q_swap_z = false_discovery_control(p_swap_z, method="bh")

    out = pd.DataFrame(
        {
            "gene": nir["Gene"].astype(str),
            "geminin_cor": r,
            "swap_z": swap_z,
            "p_val_from_corr": p_swap_z,
            "bh_q": bh_q_swap_z,
            "bh_q_ttest": bh_q_ttest,
            "spatial_swap_bh_q": nir["Spatial_Swap_BH_Q_DensTime"].to_numpy(dtype=np.float64),
        }
    ).sort_values("geminin_cor", ascending=False).reset_index(drop=True)

    csv_out = os.path.join(OUT_DIR, "geminin_gene_correlations.csv")
    out[["gene", "geminin_cor", "p_val_from_corr"]].to_csv(csv_out, index=False)
    print(
        f"Saved: {csv_out} (rows={len(out)}, "
        f"swap_z_pos_sig={int(((out['geminin_cor'] > 0) & (out['bh_q'] < 0.05)).sum())}, "
        f"swap_z_neg_sig={int(((out['geminin_cor'] < 0) & (out['bh_q'] < 0.05)).sum())}, "
        f"ttest_pos_sig={int(((out['geminin_cor'] > 0) & (out['bh_q_ttest'] < 0.05)).sum())}, "
        f"ttest_neg_sig={int(((out['geminin_cor'] < 0) & (out['bh_q_ttest'] < 0.05)).sum())})"
    )
    return out


def build_enrichr_barplot(
    gene_list: list[str],
    bg_genes: list[str],
    csv_name: str,
    stem: str,
    title: str,
    subtitle: str,
    highlight_regex: str,
    highlight_label: str,
    other_label: str,
    highlight_color: str,
    other_color: str,
    top_n: int,
    height: int,
    label_limit: int,
) -> pd.DataFrame:
    """Run offline EnrichR (MSigDB C2, 778-gene background) and save Altair bar plot."""
    enr = gp.enrich(
        gene_list=gene_list,
        gene_sets=C2_GMT,
        background=bg_genes,
        outdir=None,
        no_plot=True,
        cutoff=1.0,
    )
    res = enr.results.copy()
    res = res.sort_values("Combined Score", ascending=False).reset_index(drop=True)
    csv_path = os.path.join(OUT_DIR, csv_name)
    res.to_csv(csv_path, index=False)

    sig = res[res["Adjusted P-value"] < 0.05].copy().reset_index(drop=True)
    plot_df = sig.head(top_n).copy()
    plot_df["Term_Label"] = plot_df["Term"].map(format_c2_term)
    pat = re.compile(highlight_regex, re.IGNORECASE)
    plot_df["Category"] = np.where(
        plot_df["Term"].str.contains(pat, na=False), highlight_label, other_label
    )
    plot_df["Annotation"] = [
        f"q={q:.2g} ({ov})"
        for q, ov in zip(plot_df["Adjusted P-value"], plot_df["Overlap"])
    ]
    plot_df["neg_log10_adjp"] = -np.log10(np.maximum(plot_df["Adjusted P-value"], 1e-300))

    max_score = float(plot_df["Combined Score"].max()) if len(plot_df) > 0 else 1.0
    x_max = max_score * 1.30

    term_order = plot_df["Term_Label"].tolist()
    base = alt.Chart(plot_df)
    bars = base.mark_bar(height=16, cornerRadiusEnd=2).encode(
        x=alt.X(
            "Combined Score:Q",
            title="EnrichR Combined Score",
            scale=alt.Scale(domain=[0, x_max], nice=False),
            axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
        ),
        y=alt.Y(
            "Term_Label:N",
            sort=term_order,
            title=None,
            axis=alt.Axis(labelLimit=label_limit, ticks=False, domain=True, labelPadding=6),
        ),
        color=alt.Color(
            "Category:N",
            title="Program Category",
            scale=alt.Scale(
                domain=[highlight_label, other_label],
                range=[highlight_color, other_color],
            ),
            legend=alt.Legend(orient="bottom", direction="horizontal", titleOrient="left"),
        ),
        tooltip=[
            alt.Tooltip("Term:N", title="MSigDB C2 Term"),
            alt.Tooltip("Combined Score:Q", format=".2f"),
            alt.Tooltip("P-value:Q", format=".3e"),
            alt.Tooltip("Adjusted P-value:Q", format=".3e"),
            alt.Tooltip("Odds Ratio:Q", format=".2f"),
            alt.Tooltip("Overlap:N"),
            alt.Tooltip("Genes:N", title="Overlap Genes"),
        ],
    )
    texts = base.mark_text(
        align="left", baseline="middle", dx=5, fontSize=9.2, color="#222222", font="DejaVu Sans"
    ).encode(
        x=alt.X("Combined Score:Q"),
        y=alt.Y("Term_Label:N", sort=term_order),
        text="Annotation:N",
    )

    chart = (
        (bars + texts)
        .properties(
            width=430,
            height=height,
            title=alt.TitleParams(
                text=title,
                subtitle=subtitle,
                fontSize=13,
                subtitleFontSize=10,
                subtitleColor="#444444",
                anchor="start",
                offset=8,
            ),
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=10, titleFontSize=11)
        .configure_legend(labelFontSize=10, titleFontSize=10)
    )
    save_chart_both(chart, stem, scale_factor=3.0)
    print(f"  {stem}: total_sig(q<0.05)={len(sig)}, plotted={len(plot_df)}, csv={csv_path}")
    return sig


def build_volcano_plot(corr_df: pd.DataFrame) -> None:
    """Create interactive volcano scatter plot with leader-lined known genes."""
    df = corr_df.copy()
    df["neg_log10_p"] = -np.log10(np.maximum(df["p_val_from_corr"].to_numpy(dtype=np.float64), 1e-300))

    pos_lbl = "High-Geminin Significant (BH Q < 0.05)"
    neg_lbl = "Low-Geminin Significant (BH Q < 0.05)"
    ns_lbl = "Not Significant"

    conds = [
        (df["geminin_cor"] > 0) & (df["bh_q"] < 0.05),
        (df["geminin_cor"] < 0) & (df["bh_q"] < 0.05),
    ]
    df["Category"] = np.select(conds, [pos_lbl, neg_lbl], default=ns_lbl)

    # Explicit non-overlapping label positions around the actual (geminin_cor, -log10 p_swap_z) coordinates
    label_targets: dict[str, tuple[float, float, str]] = {
        # Positive arm (High-Geminin S/G2/M)
        "KCMF1": (0.061, 5.55, "left"),
        "TUBB4B": (0.061, 5.05, "left"),
        "DONSON": (0.061, 4.55, "left"),
        "ANAPC11": (0.061, 4.05, "left"),
        "SPDL1": (0.060, 3.55, "left"),
        "TOP2A": (0.058, 3.05, "left"),
        "CDK2": (0.056, 2.55, "left"),
        "PCNA": (0.054, 2.05, "left"),
        "CCNB2": (0.050, 1.55, "left"),
        # Negative arm (Low-Geminin G1 / Arrest / Stress)
        "XAF1": (-0.058, 5.05, "right"),
        "DDA1": (-0.059, 4.45, "right"),
        "SP100": (-0.059, 3.85, "right"),
        "CDKN1A": (-0.058, 3.25, "right"),
        "SQSTM1": (-0.055, 2.65, "right"),
        "DRG2": (-0.058, 1.95, "right"),
    }

    lbl_rows = []
    for g, (lx, ly, align) in label_targets.items():
        match = df[df["gene"] == g]
        if len(match) == 0:
            continue
        row = match.iloc[0]
        lbl_rows.append(
            {
                "gene": g,
                "geminin_cor": float(row["geminin_cor"]),
                "neg_log10_p": float(row["neg_log10_p"]),
                "label_x": lx,
                "label_y": ly,
                "Category": row["Category"],
                "align": align,
            }
        )
    lbl_df = pd.DataFrame(lbl_rows)
    lbl_left = lbl_df[lbl_df["align"] == "right"].copy()
    lbl_right = lbl_df[lbl_df["align"] == "left"].copy()

    x_dom = [-0.072, 0.076]
    y_dom = [0.0, 5.85]

    p_thresh = -np.log10(0.05)
    h_rule = alt.Chart(pd.DataFrame({"y": [p_thresh]})).mark_rule(
        strokeDash=[5, 4], color="#666666", strokeWidth=1.0
    ).encode(y="y:Q")
    v_rule = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(
        strokeDash=[4, 4], color="#888888", strokeWidth=1.0
    ).encode(x="x:Q")
    p_text = alt.Chart(pd.DataFrame({"x": [x_dom[0] + 0.002], "y": [p_thresh + 0.08], "t": ["p = 0.05"]})).mark_text(
        align="left", baseline="bottom", fontSize=9.0, color="#555555", font="DejaVu Sans"
    ).encode(x="x:Q", y="y:Q", text="t:N")

    sig_color = alt.Color(
        "Category:N",
        title="Correlation Significance",
        scale=alt.Scale(
            domain=[pos_lbl, neg_lbl, ns_lbl],
            range=["#d62728", "#1f77b4", "#b0b0b0"],
        ),
        legend=alt.Legend(orient="top", direction="horizontal", titleOrient="left", columns=3),
    )

    # Background non-labeled points + slightly emphasized labeled points
    df["is_labeled"] = df["gene"].isin(label_targets.keys())
    points = alt.Chart(df[~df["is_labeled"]]).mark_circle(size=32, opacity=0.68).encode(
        x=alt.X(
            "geminin_cor:Q",
            title="Density-, Time- & FOV-Controlled Partial Correlation with % Geminin+ (r)",
            scale=alt.Scale(domain=x_dom, nice=False),
            axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
        ),
        y=alt.Y(
            "neg_log10_p:Q",
            title="−log₁₀(p-value from spatial patch-swap Z)",
            scale=alt.Scale(domain=y_dom, nice=False),
            axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
        ),
        color=sig_color,
        tooltip=[
            alt.Tooltip("gene:N", title="Gene"),
            alt.Tooltip("geminin_cor:Q", title="geminin_cor (r)", format="+.5f"),
            alt.Tooltip("swap_z:Q", title="Spatial Swap Z", format="+.3f"),
            alt.Tooltip("p_val_from_corr:Q", title="p_val_from_corr", format=".3e"),
            alt.Tooltip("bh_q:Q", title="BH Q-value", format=".3e"),
            alt.Tooltip("Category:N"),
        ],
    )

    hl_points = alt.Chart(df[df["is_labeled"]]).mark_circle(
        size=58, opacity=0.95, stroke="#111111", strokeWidth=0.9
    ).encode(
        x="geminin_cor:Q",
        y="neg_log10_p:Q",
        color=sig_color,
        tooltip=[
            alt.Tooltip("gene:N", title="Gene"),
            alt.Tooltip("geminin_cor:Q", title="geminin_cor (r)", format="+.5f"),
            alt.Tooltip("swap_z:Q", title="Spatial Swap Z", format="+.3f"),
            alt.Tooltip("p_val_from_corr:Q", title="p_val_from_corr", format=".3e"),
            alt.Tooltip("bh_q:Q", title="BH Q-value", format=".3e"),
            alt.Tooltip("Category:N"),
        ],
    )

    leaders = alt.Chart(lbl_df).mark_rule(color="#444444", strokeWidth=0.8, opacity=0.75).encode(
        x="geminin_cor:Q",
        y="neg_log10_p:Q",
        x2="label_x:Q",
        y2="label_y:Q",
    )
    txt_right = alt.Chart(lbl_right).mark_text(
        align="left", baseline="middle", dx=3, fontSize=9.5, fontWeight="bold",
        color="#8b1a1a", font="DejaVu Sans",
    ).encode(x="label_x:Q", y="label_y:Q", text="gene:N")
    txt_left = alt.Chart(lbl_left).mark_text(
        align="right", baseline="middle", dx=-3, fontSize=9.5, fontWeight="bold",
        color="#124578", font="DejaVu Sans",
    ).encode(x="label_x:Q", y="label_y:Q", text="gene:N")

    n_pos = int(((df["geminin_cor"] > 0) & (df["bh_q"] < 0.05)).sum())
    n_neg = int(((df["geminin_cor"] < 0) & (df["bh_q"] < 0.05)).sum())

    chart = (
        (h_rule + v_rule + p_text + points + hl_points + leaders + txt_right + txt_left)
        .properties(
            width=660,
            height=450,
            title=alt.TitleParams(
                text="Gene-Level Partial Correlation with Patch % Geminin+ (NIR, 778 HC Varying Genes)",
                subtitle=f"Within-(FOV, frame) spatial patch-swap null (n = 12,945 patches, 4 FOVs) | {n_pos} positive, {n_neg} negative at BH Q < 0.05",
                fontSize=13,
                subtitleFontSize=10,
                subtitleColor="#444444",
                anchor="start",
                offset=8,
            ),
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=10, titleFontSize=11)
        .configure_legend(labelFontSize=9.8, titleFontSize=10)
    )
    save_chart_both(chart, "geminin_correlation_volcano", scale_factor=3.0)


def build_quartile_dose_response() -> None:
    """Create two-panel NIR quartile dose-response Altair chart (±SEM across 4 FOVs)."""
    qdf = pd.read_csv(QUARTILE_CSV)
    q_map = {
        "Q1_Low": "Q1 (Low)",
        "Q2_MidLow": "Q2 (Mid-Low)",
        "Q3_MidHigh": "Q3 (Mid-High)",
        "Q4_High": "Q4 (High)",
    }
    p_map = {
        "HALLMARK_MYC_TARGETS_V1": "MYC Targets V1",
        "HALLMARK_E2F_TARGETS": "E2F Targets",
        "HALLMARK_G2M_CHECKPOINT": "G2M Checkpoint",
        "HALLMARK_OXIDATIVE_PHOSPHORYLATION": "Oxidative Phosphorylation",
        "HALLMARK_P53_PATHWAY": "p53 Pathway",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE": "IFN-γ Response",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE": "IFN-α Response",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB": "TNFα via NF-κB",
    }
    qdf["Quartile_Label"] = qdf["Quartile"].map(q_map)
    qdf["Pathway_Label"] = qdf["Pathway"].map(p_map).fillna(qdf["Pathway"])

    agg = (
        qdf.groupby(["Pathway_Label", "Direction", "Quartile_Label", "Quartile_Idx"], as_index=False)
        .agg(
            mean_z=("Mean_Pathway_Z", "mean"),
            sd_z=("Mean_Pathway_Z", "std"),
            n_fov=("fov_id", "nunique"),
        )
    )
    agg["sem_z"] = agg["sd_z"] / np.sqrt(np.maximum(agg["n_fov"], 1))
    agg["y_lo"] = agg["mean_z"] - agg["sem_z"]
    agg["y_hi"] = agg["mean_z"] + agg["sem_z"]

    max_abs = float(np.max(np.abs(agg[["y_lo", "y_hi"]].to_numpy(dtype=np.float64))))
    y_lim = max(0.10, float(np.ceil(max_abs * 20.0) / 20.0))
    y_dom = [-y_lim, y_lim]
    q_order = ["Q1 (Low)", "Q2 (Mid-Low)", "Q3 (Mid-High)", "Q4 (High)"]

    def _panel(direction: str, panel_title: str, p_domain: list[str], p_range: list[str], show_y_title: bool) -> alt.LayerChart:
        sub = agg[agg["Direction"] == direction].copy()
        color_enc = alt.Color(
            "Pathway_Label:N",
            title=None,
            scale=alt.Scale(domain=p_domain, range=p_range),
            legend=alt.Legend(orient="bottom", columns=2, symbolStrokeWidth=2.5, labelLimit=240),
        )
        zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
            strokeDash=[4, 4], color="#777777", strokeWidth=0.9
        ).encode(y="y:Q")
        err_line = alt.Chart(sub).mark_rule(strokeWidth=1.4, opacity=0.85).encode(
            x=alt.X("Quartile_Label:N", sort=q_order),
            y=alt.Y("y_lo:Q"),
            y2=alt.Y2("y_hi:Q"),
            color=color_enc,
        )
        cap_lo = alt.Chart(sub).mark_tick(thickness=1.4, size=8, orient="horizontal", opacity=0.85).encode(
            x=alt.X("Quartile_Label:N", sort=q_order),
            y="y_lo:Q",
            color=color_enc,
        )
        cap_hi = alt.Chart(sub).mark_tick(thickness=1.4, size=8, orient="horizontal", opacity=0.85).encode(
            x=alt.X("Quartile_Label:N", sort=q_order),
            y="y_hi:Q",
            color=color_enc,
        )
        lines = alt.Chart(sub).mark_line(strokeWidth=2.3).encode(
            x=alt.X(
                "Quartile_Label:N",
                sort=q_order,
                title="Residualized % Geminin+ Quartile (NIR)",
                axis=alt.Axis(labelAngle=0, grid=False),
            ),
            y=alt.Y(
                "mean_z:Q",
                title="Mean Pathway Activity (Z-score, ±SEM across 4 FOVs)" if show_y_title else None,
                scale=alt.Scale(domain=y_dom, nice=False),
                axis=alt.Axis(grid=True, gridColor="#eeeeee", gridOpacity=0.8),
            ),
            color=color_enc,
        )
        pts = alt.Chart(sub).mark_point(filled=True, size=62).encode(
            x=alt.X("Quartile_Label:N", sort=q_order),
            y="mean_z:Q",
            color=color_enc,
            tooltip=[
                alt.Tooltip("Pathway_Label:N", title="Pathway"),
                alt.Tooltip("Quartile_Label:N", title="Quartile"),
                alt.Tooltip("mean_z:Q", title="Mean Z", format="+.4f"),
                alt.Tooltip("sem_z:Q", title="SEM", format=".4f"),
                alt.Tooltip("n_fov:Q", title="N FOVs"),
            ],
        )
        return (zero_rule + err_line + cap_lo + cap_hi + lines + pts).properties(
            width=320,
            height=300,
            title=alt.TitleParams(text=panel_title, fontSize=11.5, anchor="start", offset=6),
        )

    left = _panel(
        "High-Geminin (+)",
        "A. High-Geminin (+) Programs",
        ["MYC Targets V1", "E2F Targets", "G2M Checkpoint", "Oxidative Phosphorylation"],
        ["#d62728", "#ff7f0e", "#e377c2", "#8c564b"],
        show_y_title=True,
    )
    right = _panel(
        "Low-Geminin (-)",
        "B. Low-Geminin (−) Programs",
        ["p53 Pathway", "IFN-γ Response", "IFN-α Response", "TNFα via NF-κB"],
        ["#1f77b4", "#2ca02c", "#17becf", "#9467bd"],
        show_y_title=False,
    )

    chart = (
        alt.hconcat(left, right, spacing=36)
        .resolve_scale(color="independent")
        .properties(
            title=alt.TitleParams(
                text="NIR Quartile Dose-Response Curves Across Geminin Activity Levels",
                subtitle="Density-, cell-area-, time-, and FOV-controlled patch quartiles (n = 12,945 patches; mean ± SEM across 4 NIR FOVs)",
                fontSize=13,
                subtitleFontSize=10,
                subtitleColor="#444444",
                anchor="start",
                offset=10,
            )
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=10, titleFontSize=11)
        .configure_legend(labelFontSize=9.8, titleFontSize=10)
    )
    save_chart_both(chart, "nir_quartile_dose_response", scale_factor=3.0)


def build_longitudinal_divergence() -> None:
    """Create longitudinal 5 Gy minus NIR treatment divergence kinetics Altair chart."""
    ldf = pd.read_csv(LONGITUDINAL_CSV)
    sig_map = {
        "G1_Arrest_CDKN1": "G1 Arrest (CDKN1A/B)",
        "KEGG_CELL_CYCLE": "KEGG Cell Cycle",
        "Marker_CCNB2": "CCNB2",
        "PC1": "Transcriptome PC1",
    }
    sub = ldf[ldf["Signal"].isin(sig_map.keys())].copy().sort_values(["Signal", "t_hours"])
    sub["Label"] = sub["Signal"].map(sig_map)
    sub["Diff_SEM"] = np.sqrt(sub["5Gy_FOV_SEM"] ** 2 + sub["NIR_FOV_SEM"] ** 2)

    y_min = float(np.floor((sub["Diff_5Gy_minus_NIR"].min() - 0.08) * 10.0) / 10.0)
    y_max = float(np.ceil((sub["Diff_5Gy_minus_NIR"].max() + 0.14) * 10.0) / 10.0)

    phases = pd.DataFrame(
        [
            {"x0": 0.0, "x1": 24.0, "fill": "#ececec", "op": 0.65, "xc": 12.0, "label": "0–24 h: Onset"},
            {"x0": 24.0, "x1": 48.0, "fill": "#fff2cc", "op": 0.60, "xc": 36.0, "label": "24–48 h: Divergence"},
            {"x0": 48.0, "x1": 72.0, "fill": "#fde8e8", "op": 0.30, "xc": 60.0, "label": "48–72 h: Sustained"},
        ]
    )
    phase_rects = (
        alt.Chart(phases.iloc[[0]])
        .mark_rect(color="#ececec", opacity=0.65)
        .encode(
            x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 72], nice=False)),
            x2="x1:Q",
            y=alt.value(0),
            y2=alt.value(400),
        )
        + alt.Chart(phases.iloc[[1]])
        .mark_rect(color="#fff2cc", opacity=0.60)
        .encode(
            x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 72], nice=False)),
            x2="x1:Q",
            y=alt.value(0),
            y2=alt.value(400),
        )
        + alt.Chart(phases.iloc[[2]])
        .mark_rect(color="#fde8e8", opacity=0.30)
        .encode(
            x=alt.X("x0:Q", scale=alt.Scale(domain=[0, 72], nice=False)),
            x2="x1:Q",
            y=alt.value(0),
            y2=alt.value(400),
        )
    )
    phase_labels = alt.Chart(phases).mark_text(
        align="center", baseline="top", dy=6, fontSize=9.5, color="#555555",
        font="DejaVu Sans", fontStyle="italic",
    ).encode(
        x="xc:Q",
        y=alt.value(0),
        text="label:N",
    )

    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        strokeDash=[5, 4], color="#666666", strokeWidth=1.0
    ).encode(y="y:Q")

    sig_domain = ["G1 Arrest (CDKN1A/B)", "KEGG Cell Cycle", "CCNB2", "Transcriptome PC1"]
    sig_colors = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd"]

    sig_color = alt.Color(
        "Label:N",
        title=None,
        scale=alt.Scale(domain=sig_domain, range=sig_colors),
        legend=alt.Legend(orient="top", columns=4, symbolStrokeWidth=2.8, labelLimit=240),
    )

    lines = alt.Chart(sub).mark_line(strokeWidth=2.2).encode(
        x=alt.X(
            "t_hours:Q",
            title="Clock Time (hours)",
            scale=alt.Scale(domain=[0, 72], nice=False),
            axis=alt.Axis(values=list(range(0, 73, 12)), grid=False),
        ),
        y=alt.Y(
            "Diff_5Gy_minus_NIR:Q",
            title="Density-Adjusted 5 Gy − NIR (Z-units)",
            scale=alt.Scale(domain=[y_min, y_max], nice=False),
            axis=alt.Axis(grid=True, gridColor="#e2e2e2", gridOpacity=0.7),
        ),
        color=sig_color,
    )

    # Invisible hover layer so tooltips snap cleanly to every 0.5 h sample
    hover_pts = alt.Chart(sub).mark_circle(size=45, opacity=0.0).encode(
        x="t_hours:Q",
        y="Diff_5Gy_minus_NIR:Q",
        color=sig_color,
        tooltip=[
            alt.Tooltip("Label:N", title="Signal"),
            alt.Tooltip("t_hours:Q", title="Time (h)", format=".1f"),
            alt.Tooltip("Diff_5Gy_minus_NIR:Q", title="5 Gy − NIR (Z)", format="+.4f"),
            alt.Tooltip("5Gy_FOV_Mean:Q", title="5 Gy Mean (Z)", format="+.4f"),
            alt.Tooltip("NIR_FOV_Mean:Q", title="NIR Mean (Z)", format="+.4f"),
            alt.Tooltip("Diff_SEM:Q", title="Combined SEM", format=".4f"),
        ],
    )

    chart = (
        (phase_rects + zero_rule + phase_labels + lines + hover_pts)
        .properties(
            width=680,
            height=400,
            title=alt.TitleParams(
                text="Longitudinal Treatment Divergence Kinetics (5 Gy − NIR, 0 → 72 h)",
                subtitle="Density-adjusted FOV-mean difference trajectories across 8 irradiated (A1/B1) vs. 4 untreated NIR FOVs (0.5 h cadence)",
                fontSize=13,
                subtitleFontSize=10,
                subtitleColor="#444444",
                anchor="start",
                offset=8,
            ),
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=10, titleFontSize=11)
        .configure_legend(labelFontSize=10, titleFontSize=10)
    )
    save_chart_both(chart, "longitudinal_treatment_divergence_5gy_minus_nir", scale_factor=3.0)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    register_and_enable_theme()

    corr_df = load_nir_correlations()
    bg_genes = corr_df["gene"].tolist()
    pos_genes = corr_df[(corr_df["geminin_cor"] > 0) & (corr_df["bh_q_ttest"] < 0.05)]["gene"].tolist()
    neg_genes = corr_df[(corr_df["geminin_cor"] < 0) & (corr_df["bh_q_ttest"] < 0.05)]["gene"].tolist()

    build_enrichr_barplot(
        gene_list=pos_genes,
        bg_genes=bg_genes,
        csv_name="enrichr_high_geminin_c2_results.csv",
        stem="enrichr_high_geminin_g2m",
        title="EnrichR (MSigDB C2): High-Geminin Correlated Genes Enriched for G2/M & Mitosis",
        subtitle=f"Input: {len(pos_genes)} positive NIR genes (BH Q < 0.05) | Background: 778 HC varying genes | Top 15 terms at adj. p < 0.05",
        highlight_regex=r"G2_M|G2M|MITOTIC|SISTER_CHROMATID|DREAM_TARGETS|CYCLING_GENES|CELL_CYCLE",
        highlight_label="G2/M, Mitotic & Cycling",
        other_label="Other Enriched Terms",
        highlight_color="#c0392b",
        other_color="#e6a59e",
        top_n=15,
        height=390,
        label_limit=430,
    )

    build_enrichr_barplot(
        gene_list=neg_genes,
        bg_genes=bg_genes,
        csv_name="enrichr_low_geminin_c2_results.csv",
        stem="enrichr_low_geminin_g1",
        title="EnrichR (MSigDB C2): Low-Geminin Correlated Genes Enriched for G1 Phase & p53 Arrest",
        subtitle=f"Input: {len(neg_genes)} negative NIR genes (BH Q < 0.05) | Background: 778 HC varying genes | All terms at adj. p < 0.05",
        highlight_regex=r"PEAKING_EG1|PEAKING_LG1|P53_TARGETS|TP53_TARGETS",
        highlight_label="G1 Phase & p53 Arrest",
        other_label="Other Enriched Terms",
        highlight_color="#1f5a99",
        other_color="#9bbcd9",
        top_n=15,
        height=320,
        label_limit=460,
    )

    build_volcano_plot(corr_df)
    build_quartile_dose_response()
    build_longitudinal_divergence()
    print("All _final Altair outputs generated successfully.")


if __name__ == "__main__":
    main()
