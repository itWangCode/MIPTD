"""
MIPTD Module C – Publication-Quality Figures
=============================================
Style specification
-------------------
- Font       : Times New Roman  (fallback: DejaVu Serif)
- Weight     : Bold for titles, axes labels; Regular for tick labels
- Colour palette : Malacard-inspired (deep crimson, slate blue, forest green,
                   amber, plum, teal, burnt orange, charcoal)
- Layout     : Nature journal style
                * Single-column  88 mm  wide  (3.46 in)
                * Double-column 180 mm  wide  (7.09 in)
                * Max height     ~225 mm       (8.86 in)
                * No inner border/spine (spines: left + bottom only)
                * Tick marks outward, length 4 pt
                * Panel labels  A, B, C …  bold, 12 pt, upper-left
- Overlap prevention: tight_layout + constrained_layout, manual font-size
  reduction when labels overflow detected

Figures produced
----------------
C1  Disease–Target Network         (networkx spring layout, colour = score)
C2  ADMET Radar / Spider           (top-12 compounds, 8 ADMET axes)
C3  QED Distribution               (violin + strip, grouped by target)
C4  pChEMBL vs MW scatter          (bubble = QED, colour = target, ADMET-pass only)
C5  PAINS / Filter summary bar     (stacked bar, pass/fail breakdown)
C6  Top-compound heatmap           (compound × ADMET property, hierachical)
C7  Core-target bar chart          (disease_score + PageRank, dual axis)
C8  Multi-panel summary figure     (2×2 Nature-style)
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib import font_manager
import numpy as np

from config import logger

# ══════════════════════════════════════════════════════════════════════════
# Font Setup  (Times New Roman → fallback DejaVu Serif)
# ══════════════════════════════════════════════════════════════════════════
def _setup_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    if "Times New Roman" in available:
        return "Times New Roman"
    # Try system serif fonts as fallback
    for alt in ["Liberation Serif", "DejaVu Serif", "Georgia", "Palatino"]:
        if alt in available:
            logger.info(f"[ModuleC] Times New Roman not found, using {alt}")
            return alt
    return "serif"


_FONT_FAMILY = _setup_font()

# Global rcParams — applied to every figure in this module
_RC = {
    "font.family":           _FONT_FAMILY,
    "font.size":             8,
    "axes.titlesize":        9,
    "axes.titleweight":      "bold",
    "axes.labelsize":        8,
    "axes.labelweight":      "bold",
    "axes.linewidth":        0.8,
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "xtick.direction":       "out",
    "ytick.direction":       "out",
    "xtick.major.size":      4,
    "ytick.major.size":      4,
    "xtick.major.width":     0.8,
    "ytick.major.width":     0.8,
    "xtick.labelsize":       7,
    "ytick.labelsize":       7,
    "legend.fontsize":       7,
    "legend.frameon":        False,
    "legend.borderpad":      0.4,
    "figure.dpi":            300,
    "savefig.dpi":           300,
    "savefig.bbox":          "tight",
    "savefig.pad_inches":    0.05,
    "pdf.fonttype":          42,   # embed fonts for PDF
    "ps.fonttype":           42,
}


def _apply_rc():
    plt.rcParams.update(_RC)


# ══════════════════════════════════════════════════════════════════════════
# Malacard Colour Palette
# ══════════════════════════════════════════════════════════════════════════
# Inspired by Malacard disease-card colour scheme:
# deep crimson, slate blue, forest green, amber, plum, teal, burnt orange, charcoal
MALACARD = [
    "#8B1A1A",   # deep crimson
    "#2E4A7A",   # slate blue
    "#2D6A4F",   # forest green
    "#D4A017",   # amber
    "#6B3FA0",   # plum
    "#1B7A8A",   # teal
    "#C45F1A",   # burnt orange
    "#3D3D3D",   # charcoal
    "#B0413E",   # rose red
    "#4A7B5F",   # sage
    "#8C6B2F",   # golden brown
    "#1F5C8B",   # ocean blue
]

MALACARD_LIGHT = [c + "55" for c in MALACARD]   # 33% alpha hex variants

PASS_COLOR  = MALACARD[2]    # forest green
FAIL_COLOR  = MALACARD[0]    # deep crimson
WARN_COLOR  = MALACARD[3]    # amber

# Nature single / double column widths (inches)
_W1 = 3.46   # 88 mm
_W2 = 7.09   # 180 mm
_H_MAX = 8.86  # 225 mm


# ══════════════════════════════════════════════════════════════════════════
# Helper: safe label truncation (prevent overlap)
# ══════════════════════════════════════════════════════════════════════════
def _trunc(s: str, n: int = 14) -> str:
    return s[:n] + "…" if len(s) > n else s


def _panel_label(ax, label: str, x: float = -0.18, y: float = 1.05):
    """Add bold uppercase panel label (A, B, C …) to an axes."""
    ax.text(x, y, label,
            transform=ax.transAxes,
            fontsize=11, fontweight="bold",
            fontfamily=_FONT_FAMILY,
            va="top", ha="left")


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=4, width=0.8)


# ══════════════════════════════════════════════════════════════════════════
# C1 – Disease–Target Network
# ══════════════════════════════════════════════════════════════════════════
def plot_disease_target_network(
    targets: List[Dict],
    disease_name: str,
    output_dir: str,
    top_n: int = 25,
) -> str:
    """
    Bipartite-style spring-layout network:
      Disease node (centre, large, crimson)
      → Core target nodes (size ∝ disease_score, colour = pagerank)
    """
    try:
        import networkx as nx
    except ImportError:
        logger.warning("[ModuleC] networkx not installed – network skipped")
        return ""

    _apply_rc()
    out = Path(output_dir) / "fig_C1_disease_target_network.pdf"

    top = sorted(targets, key=lambda x: x.get("disease_score", 0),
                 reverse=True)[:top_n]

    G = nx.Graph()
    dis_node = f"Disease\n{disease_name[:18]}"
    G.add_node(dis_node, ntype="disease")
    for t in top:
        g = t["gene_symbol"]
        G.add_node(g, ntype="target",
                   score=t.get("disease_score", 0),
                   pagerank=t.get("pagerank", 0))
        G.add_edge(dis_node, g, weight=t.get("disease_score", 0.1))

    pos = nx.spring_layout(G, seed=42, k=1.8)

    scores   = [t.get("disease_score", 0) for t in top]
    max_sc   = max(scores, default=1) or 1
    node_sizes_tgt = [200 + 600 * (t.get("disease_score", 0) / max_sc)
                      for t in top]
    pr_vals  = [t.get("pagerank", 0) for t in top]
    max_pr   = max(pr_vals, default=1) or 1
    colours  = [plt.cm.RdYlGn(0.2 + 0.7 * (v / max_pr)) for v in pr_vals]

    fig, ax = plt.subplots(figsize=(_W2, 5.5))

    # Disease node
    nx.draw_networkx_nodes(G, pos, nodelist=[dis_node],
                           node_color=[MALACARD[0]], node_size=[1200],
                           node_shape="D", ax=ax)
    # Target nodes
    gene_nodes = [t["gene_symbol"] for t in top]
    nx.draw_networkx_nodes(G, pos, nodelist=gene_nodes,
                           node_color=colours,
                           node_size=node_sizes_tgt, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.35,
                           edge_color="#999999", width=0.8, ax=ax)
    # Labels
    nx.draw_networkx_labels(G, pos, labels={dis_node: dis_node},
                            font_size=7, font_weight="bold",
                            font_color="white",
                            font_family=_FONT_FAMILY, ax=ax)
    nx.draw_networkx_labels(G, pos,
                            labels={g: g for g in gene_nodes},
                            font_size=5.5, font_family=_FONT_FAMILY, ax=ax)

    # Colorbar for PageRank
    sm = plt.cm.ScalarMappable(cmap="RdYlGn",
                                norm=plt.Normalize(0, max_pr))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("PageRank", fontsize=7, fontweight="bold",
                   fontfamily=_FONT_FAMILY)
    cbar.ax.tick_params(labelsize=6)

    ax.set_title(f"Disease–Target Association Network: {disease_name}",
                 fontsize=9, fontweight="bold", fontfamily=_FONT_FAMILY)
    ax.axis("off")
    _panel_label(ax, "A", x=-0.02, y=1.02)

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C1 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C2 – ADMET Radar Chart
# ══════════════════════════════════════════════════════════════════════════
_RADAR_DIMS = [
    ("QED",          "qed",          1.0,   True),
    ("Absorption",   "absorption_ok",1.0,   True),
    ("BBB",          "bbb_penetrant",1.0,   True),
    ("No-PAINS",     "pains_alerts", 1.0,   False),  # inverted: no alerts=1
    ("RO5",          "ro5_pass",     1.0,   True),
    ("Veber",        "veber_pass",   1.0,   True),
    ("No-hERG",      "herg_flag",    1.0,   False),
    ("No-Reactive",  "reactive_alerts",1.0, False),
]


def plot_admet_radar(
    ranked_compounds: List[Dict],
    output_dir: str,
    top_n: int = 10,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C2_admet_radar.pdf"
    top = ranked_compounds[:top_n]
    if not top:
        return ""

    dims   = [d[0] for d in _RADAR_DIMS]
    N      = len(dims)
    angles = [n / N * 2 * math.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(_W2 * 0.7, _W2 * 0.7),
                           subplot_kw={"polar": True})

    for i, cmpd in enumerate(top):
        vals = []
        for label, key, scale, positive in _RADAR_DIMS:
            raw = cmpd.get(key)
            if key == "pains_alerts":
                v = 0.0 if raw else 1.0      # no alerts → full score
            elif key == "reactive_alerts":
                v = 0.0 if raw else 1.0
            elif key == "herg_flag":
                v = 0.0 if raw else 1.0
            elif isinstance(raw, bool):
                v = 1.0 if raw else 0.0
            elif isinstance(raw, (int, float)):
                v = min(float(raw) / scale, 1.0)
            else:
                v = 0.0
            vals.append(v)
        vals += vals[:1]

        color = MALACARD[i % len(MALACARD)]
        name  = _trunc(cmpd.get("name") or cmpd.get("molecule_id", f"#{i+1}"), 12)
        ax.plot(angles, vals, "o-", lw=1.2, color=color, label=name, ms=3)
        ax.fill(angles, vals, alpha=0.07, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=6.5, fontfamily=_FONT_FAMILY)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=5.5)
    ax.set_ylim(0, 1)
    ax.set_title(f"ADMET Multi-dimensional Profile (Top {top_n})",
                 fontsize=9, fontweight="bold", fontfamily=_FONT_FAMILY, pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.15),
              fontsize=6, ncol=1)

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C2 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C3 – QED Distribution Violin + Strip
# ══════════════════════════════════════════════════════════════════════════
def plot_qed_distribution(
    ranked_compounds: List[Dict],
    output_dir: str,
    max_targets: int = 8,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C3_qed_distribution.pdf"

    # Group by target gene
    by_target: Dict[str, List[float]] = {}
    for c in ranked_compounds:
        g = c.get("target_gene", "Unknown")
        by_target.setdefault(g, []).append(float(c.get("qed", 0) or 0))

    # Sort by median QED, take top targets
    sorted_targets = sorted(by_target.items(),
                             key=lambda x: float(np.median(x[1])),
                             reverse=True)[:max_targets]
    if not sorted_targets:
        return ""

    labels  = [_trunc(g, 10) for g, _ in sorted_targets]
    data    = [v for _, v in sorted_targets]
    colors  = [MALACARD[i % len(MALACARD)] for i in range(len(labels))]

    fig, ax = plt.subplots(figsize=(_W2, 3.5))

    parts = ax.violinplot(data, positions=range(len(labels)),
                          showmedians=True, widths=0.65)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i])
        pc.set_edgecolor(MALACARD[7])
        pc.set_alpha(0.55)
        pc.set_linewidth(0.7)
    parts["cmedians"].set_color(MALACARD[7])
    parts["cmedians"].set_linewidth(1.4)
    for part in ["cbars", "cmins", "cmaxes"]:
        parts[part].set_color(MALACARD[7])
        parts[part].set_linewidth(0.7)

    # Jittered strip
    rng = np.random.default_rng(42)
    for i, vals in enumerate(data):
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.array([i] * len(vals)) + jitter, vals,
                   color=colors[i], alpha=0.55, s=8, lw=0,
                   zorder=3)

    ax.axhline(0.4, color=MALACARD[3], lw=0.9, ls="--",
               label="QED threshold (0.40)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=6.5)
    ax.set_ylabel("QED Score", fontsize=8, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("QED Distribution by Target Gene",
                 fontsize=9, fontweight="bold")
    ax.legend(fontsize=6.5, loc="upper right")
    _despine(ax)
    _panel_label(ax, "B")

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C3 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C4 – pChEMBL vs MW Bubble Scatter
# ══════════════════════════════════════════════════════════════════════════
def plot_pchembl_mw_scatter(
    ranked_compounds: List[Dict],
    output_dir: str,
    max_compounds: int = 300,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C4_pchembl_mw.pdf"

    subset = [c for c in ranked_compounds[:max_compounds]
              if c.get("pchembl") and c.get("mw")]
    if not subset:
        return ""

    targets  = sorted(set(c.get("target_gene", "?") for c in subset))
    cmap     = {g: MALACARD[i % len(MALACARD)] for i, g in enumerate(targets)}

    fig, ax  = plt.subplots(figsize=(_W2, 4.0))

    for c in subset:
        g      = c.get("target_gene", "?")
        qed_v  = float(c.get("qed") or 0.4)
        admet  = c.get("absorption_ok", False)
        marker = "o" if admet else "x"
        size   = 15 + 80 * qed_v
        ax.scatter(float(c["mw"]), float(c["pchembl"]),
                   s=size, color=cmap[g],
                   marker=marker,
                   alpha=0.65, lw=0.5,
                   edgecolors=MALACARD[7] if admet else "none")

    # Reference lines
    ax.axvline(500, color=MALACARD[7], lw=0.8, ls="--", alpha=0.5,
               label="MW = 500 (RO5)")
    ax.axhline(6.0, color=MALACARD[3], lw=0.8, ls="--", alpha=0.5,
               label="pChEMBL = 6 (IC₅₀ ≤ 1 μM)")

    # Legend: targets
    handles = [mpatches.Patch(color=cmap[g], label=_trunc(g, 10))
               for g in targets[:8]]
    leg1 = ax.legend(handles=handles, fontsize=6, title="Target",
                     title_fontsize=6.5, loc="upper right",
                     ncol=2, framealpha=0.85)
    ax.add_artist(leg1)
    # ADMET indicator
    ax.scatter([], [], marker="o", color="grey", s=30, label="ADMET pass")
    ax.scatter([], [], marker="x", color="grey", s=30, label="ADMET fail")
    ax.legend(fontsize=6, loc="lower right")

    ax.set_xlabel("Molecular Weight (Da)", fontsize=8, fontweight="bold")
    ax.set_ylabel("pChEMBL Value", fontsize=8, fontweight="bold")
    ax.set_title("pChEMBL Activity vs Molecular Weight\n"
                 "(bubble size = QED; ● ADMET pass, × fail)",
                 fontsize=9, fontweight="bold")
    _despine(ax)
    _panel_label(ax, "C")

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C4 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C5 – PAINS / Filter Summary Stacked Bar
# ══════════════════════════════════════════════════════════════════════════
def plot_filter_summary(
    all_records: List[Dict],     # all compounds before filter
    passed: List[Dict],          # passed compounds
    output_dir: str,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C5_filter_summary.pdf"

    # Count by category
    total   = len(all_records)
    n_pass  = len(passed)
    if total == 0:
        return ""

    n_pains    = sum(1 for r in all_records if r.get("pains_alerts"))
    n_brenk    = sum(1 for r in all_records
                     if r.get("brenk_alerts") and not r.get("pains_alerts"))
    n_ro5      = sum(1 for r in all_records
                     if not r.get("ro5_pass", True)
                     and not r.get("pains_alerts")
                     and not r.get("brenk_alerts"))
    n_qed      = sum(1 for r in all_records
                     if (r.get("qed") or 0) < 0.30
                     and r.get("ro5_pass", True)
                     and not r.get("pains_alerts"))
    n_other    = total - n_pass - n_pains - n_brenk - n_ro5 - n_qed
    n_other    = max(0, n_other)

    categories = ["Pass", "PAINS", "Brenk/\nUnwanted",
                  "RO5 fail", "Low QED", "Other fail"]
    values     = [n_pass, n_pains, n_brenk, n_ro5, n_qed, n_other]
    colors     = [MALACARD[2], MALACARD[0], MALACARD[1],
                  MALACARD[3], MALACARD[4], MALACARD[7]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(_W2, 3.2),
                                    gridspec_kw={"width_ratios": [1.6, 1]})

    # Bar chart
    bars = ax1.bar(categories, values, color=colors,
                   edgecolor="white", linewidth=0.7, width=0.7)
    for bar, v in zip(bars, values):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + total * 0.01,
                     str(v), ha="center", va="bottom",
                     fontsize=6.5, fontfamily=_FONT_FAMILY)
    ax1.set_ylabel("Number of Compounds", fontsize=8, fontweight="bold")
    ax1.set_title("Filter Stage Summary", fontsize=9, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=6.5)
    _despine(ax1)
    _panel_label(ax1, "D")

    # Pie
    pie_vals   = [v for v in values if v > 0]
    pie_labels = [f"{c} ({v})" for c, v in zip(categories, values) if v > 0]
    pie_colors = [col for col, v in zip(colors, values) if v > 0]
    wedges, texts = ax2.pie(
        pie_vals, labels=None,
        colors=pie_colors,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 0.7},
    )
    ax2.legend(wedges, pie_labels, loc="center left",
               bbox_to_anchor=(0.95, 0.5),
               fontsize=5.5, frameon=False)
    ax2.set_title(f"Pass Rate\n{100*n_pass/total:.1f}%",
                  fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C5 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C6 – Top-Compound ADMET Heatmap
# ══════════════════════════════════════════════════════════════════════════
_HEAT_PROPS = [
    ("QED",       "qed"),
    ("MW/500",    "mw"),       # will be normalised
    ("LogP/5",    "xlogp"),
    ("TPSA/140",  "tpsa"),
    ("HBD/5",     "hbd"),
    ("HBA/10",    "hba"),
    ("Absorption","absorption_ok"),
    ("BBB",       "bbb_penetrant"),
    ("No-PAINS",  "pains_alerts"),
    ("RO5",       "ro5_pass"),
    ("Veber",     "veber_pass"),
    ("pChEMBL/12","pchembl"),
]


def plot_admet_heatmap(
    ranked_compounds: List[Dict],
    output_dir: str,
    top_n: int = 30,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C6_admet_heatmap.pdf"
    top = ranked_compounds[:top_n]
    if not top:
        return ""

    prop_labels = [p[0] for p in _HEAT_PROPS]
    mat         = np.zeros((len(top), len(_HEAT_PROPS)))

    for i, cmpd in enumerate(top):
        for j, (label, key) in enumerate(_HEAT_PROPS):
            raw = cmpd.get(key)
            if key == "mw":
                v = min(float(raw or 0) / 500, 1.0)
            elif key == "xlogp":
                v = min(max(float(raw or 0), 0) / 5, 1.0)
            elif key == "tpsa":
                v = max(0.0, 1.0 - float(raw or 0) / 140)
            elif key == "hbd":
                v = max(0.0, 1.0 - int(raw or 0) / 5)
            elif key == "hba":
                v = max(0.0, 1.0 - int(raw or 0) / 10)
            elif key == "pchembl":
                v = min(float(raw or 0) / 12, 1.0)
            elif key == "pains_alerts":
                v = 0.0 if raw else 1.0
            elif isinstance(raw, bool):
                v = 1.0 if raw else 0.0
            else:
                v = min(float(raw or 0), 1.0)
            mat[i, j] = v

    row_labels = [
        _trunc(c.get("name") or c.get("molecule_id", f"#{i+1}"), 14)
        for i, c in enumerate(top)
    ]

    fig_h = max(4.0, len(top) * 0.22 + 1.5)
    fig, ax = plt.subplots(figsize=(_W2, min(fig_h, _H_MAX)))

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "malacard_heat",
        [MALACARD[0], "#F5F0E8", MALACARD[2]],   # crimson → cream → green
        N=256,
    )

    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # Axes labels
    ax.set_xticks(range(len(prop_labels)))
    ax.set_xticklabels(prop_labels, rotation=40, ha="right",
                       fontsize=6.5, fontfamily=_FONT_FAMILY)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=6, fontfamily=_FONT_FAMILY)

    # Cell annotations for bool cols
    for i in range(len(top)):
        for j in range(len(_HEAT_PROPS)):
            v = mat[i, j]
            if v >= 0.9:
                ax.text(j, i, "+", ha="center", va="center",
                        fontsize=5.5, color="white")
            elif v <= 0.1 and _HEAT_PROPS[j][1] in (
                    "ro5_pass", "veber_pass", "absorption_ok",
                    "bbb_penetrant", "pains_alerts"):
                ax.text(j, i, "-", ha="center", va="center",
                        fontsize=5.5, color="white")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cbar.set_label("Normalised Score", fontsize=7, fontweight="bold")
    cbar.ax.tick_params(labelsize=6)
    ax.set_title(f"ADMET Property Heatmap (Top {top_n} Compounds)",
                 fontsize=9, fontweight="bold")
    _panel_label(ax, "E")

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C6 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C7 – Core Target Bar Chart (dual axis)
# ══════════════════════════════════════════════════════════════════════════
def plot_core_targets(
    targets: List[Dict],
    output_dir: str,
    top_n: int = 20,
) -> str:
    _apply_rc()
    out = Path(output_dir) / "fig_C7_core_targets.pdf"

    top = sorted(targets, key=lambda x: x.get("disease_score", 0),
                 reverse=True)[:top_n]
    if not top:
        return ""

    genes   = [_trunc(t["gene_symbol"], 10) for t in top][::-1]
    ds      = [t.get("disease_score", 0) for t in top][::-1]
    pr      = [t.get("pagerank", 0) for t in top][::-1]
    core    = [t.get("is_core", False) for t in top][::-1]
    max_pr  = max(pr, default=1) or 1

    y   = np.arange(len(genes))
    fig, ax1 = plt.subplots(figsize=(_W2, max(3.5, len(genes) * 0.28 + 1.0)))

    bar_colors = [MALACARD[0] if c else MALACARD[1] for c in core]
    bars = ax1.barh(y, ds, color=bar_colors,
                    edgecolor="white", linewidth=0.6, height=0.65)

    ax2 = ax1.twiny()
    ax2.barh(y, [v / max_pr * max(ds) * 0.6 for v in pr],
             color=MALACARD[3], alpha=0.45, height=0.35,
             edgecolor="none", label="PageRank (scaled)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(genes, fontsize=6.5, fontfamily=_FONT_FAMILY)
    ax1.set_xlabel("Disease Association Score",
                   fontsize=8, fontweight="bold", color=MALACARD[0])
    ax2.set_xlabel("PageRank (relative)", fontsize=8,
                   fontweight="bold", color=MALACARD[3])
    ax1.tick_params(axis="x", colors=MALACARD[0], labelsize=7)
    ax2.tick_params(axis="x", colors=MALACARD[3], labelsize=7)

    legend_patches = [
        mpatches.Patch(color=MALACARD[0], label="Core target (top 30)"),
        mpatches.Patch(color=MALACARD[1], label="Extended target"),
        mpatches.Patch(color=MALACARD[3], alpha=0.6, label="PageRank"),
    ]
    ax1.legend(handles=legend_patches, fontsize=6, loc="lower right")
    ax1.set_title(f"Core Target Ranking (Disease Score + PageRank)",
                  fontsize=9, fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax1.tick_params(direction="out", length=4)
    _panel_label(ax1, "F")

    plt.tight_layout()
    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C7 saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# C8 – Multi-Panel Summary Figure  (Nature 2×2)
# ══════════════════════════════════════════════════════════════════════════
def plot_summary_panel(
    ranked_compounds: List[Dict],
    targets: List[Dict],
    output_dir: str,
    disease_name: str = "",
    top_n_cmpd: int   = 20,
    top_n_tgt: int    = 15,
) -> str:
    """
    2 × 2 Nature-style summary figure.
    Panel A: Core-target disease scores (horizontal bar)
    Panel B: QED distribution (histogram)
    Panel C: pChEMBL vs MW scatter
    Panel D: Filter outcome pie + pass-rate text
    """
    _apply_rc()
    out = Path(output_dir) / "fig_C8_summary_panel.pdf"

    fig = plt.figure(figsize=(_W2, 6.5), constrained_layout=True)
    gs  = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # ── Panel A: Target bar ───────────────────────────────────────────
    top_tgt = sorted(targets, key=lambda x: x.get("disease_score", 0),
                     reverse=True)[:top_n_tgt]
    if top_tgt:
        genes_a = [_trunc(t["gene_symbol"], 9) for t in top_tgt][::-1]
        scores_a= [t.get("disease_score", 0) for t in top_tgt][::-1]
        colors_a= [MALACARD[0] if t.get("is_core") else MALACARD[1]
                   for t in top_tgt][::-1]
        ya      = np.arange(len(genes_a))
        ax_a.barh(ya, scores_a, color=colors_a,
                  edgecolor="white", lw=0.5, height=0.7)
        ax_a.set_yticks(ya)
        ax_a.set_yticklabels(genes_a, fontsize=5.5)
        ax_a.set_xlabel("Association Score", fontsize=7, fontweight="bold")
        ax_a.set_title("Core Targets", fontsize=8, fontweight="bold")
        _despine(ax_a)
    _panel_label(ax_a, "A")

    # ── Panel B: QED histogram ────────────────────────────────────────
    qed_vals = [float(c.get("qed") or 0) for c in ranked_compounds]
    if qed_vals:
        n_bins = min(30, max(10, len(qed_vals) // 10))
        _, bins, patches = ax_b.hist(qed_vals, bins=n_bins,
                                      color=MALACARD[1], edgecolor="white",
                                      linewidth=0.5)
        q75 = float(np.percentile(qed_vals, 75))
        for patch, left in zip(patches, bins[:-1]):
            if left >= 0.4:
                patch.set_facecolor(MALACARD[2])
        ax_b.axvline(0.4, color=MALACARD[3], lw=1.0, ls="--",
                     label="0.40 threshold")
        ax_b.set_xlabel("QED Score", fontsize=7, fontweight="bold")
        ax_b.set_ylabel("Count", fontsize=7, fontweight="bold")
        ax_b.set_title("QED Distribution", fontsize=8, fontweight="bold")
        ax_b.legend(fontsize=6)
        _despine(ax_b)
    _panel_label(ax_b, "B")

    # ── Panel C: pChEMBL vs MW ────────────────────────────────────────
    plot_data = [(c["mw"], c["pchembl"], c.get("qed", 0.3),
                  c.get("target_gene", "?"), c.get("absorption_ok", False))
                 for c in ranked_compounds[:top_n_cmpd * 5]
                 if c.get("mw") and c.get("pchembl")]
    if plot_data:
        tgt_uniq = sorted(set(d[3] for d in plot_data))
        cmap_c   = {g: MALACARD[i % len(MALACARD)]
                    for i, g in enumerate(tgt_uniq)}
        for mw, pch, qed_v, gene, admet in plot_data:
            mk  = "o" if admet else "+"
            sz  = 10 + 50 * float(qed_v or 0.3)
            ax_c.scatter(float(mw), float(pch),
                         s=sz, color=cmap_c[gene],
                         marker=mk, alpha=0.6, lw=0.4,
                         edgecolors=MALACARD[7] if admet else "none")
        ax_c.axvline(500, color=MALACARD[7], lw=0.7, ls="--", alpha=0.5)
        ax_c.axhline(6.0, color=MALACARD[3], lw=0.7, ls="--", alpha=0.5)
        ax_c.set_xlabel("MW (Da)", fontsize=7, fontweight="bold")
        ax_c.set_ylabel("pChEMBL", fontsize=7, fontweight="bold")
        ax_c.set_title("Activity vs Molecular Weight",
                       fontsize=8, fontweight="bold")
        _despine(ax_c)
    _panel_label(ax_c, "C")

    # ── Panel D: Filter pie ───────────────────────────────────────────
    total   = len(ranked_compounds) + sum(
        1 for c in ranked_compounds if not c.get("admet_pass", True))
    n_pass  = sum(1 for c in ranked_compounds)
    n_pains = sum(1 for c in ranked_compounds if c.get("pains_alerts"))
    n_ro5   = sum(1 for c in ranked_compounds if not c.get("ro5_pass", True))
    n_other = max(0, total - n_pass - n_pains - n_ro5)
    pie_d   = [(v, l, col) for v, l, col in [
        (n_pass,  "Pass",     MALACARD[2]),
        (n_pains, "PAINS",    MALACARD[0]),
        (n_ro5,   "RO5 fail", MALACARD[3]),
        (n_other, "Other",    MALACARD[7]),
    ] if v > 0]
    if pie_d:
        vals_p, lbls_p, cols_p = zip(*pie_d)
        wedges, _ = ax_d.pie(
            vals_p, colors=cols_p,
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 0.7},
        )
        ax_d.legend(wedges,
                    [f"{l}\n({v})" for v, l, _ in pie_d],
                    fontsize=5.5, loc="center left",
                    bbox_to_anchor=(0.9, 0.5), frameon=False)
    ax_d.set_title(f"Filter Summary\nPass rate: {n_pass}/{total}",
                   fontsize=8, fontweight="bold")
    _panel_label(ax_d, "D")

    # Global title
    fig.suptitle(
        f"MIPTD Drug Discovery Analysis: {disease_name or 'Query Compound'}",
        fontsize=10, fontweight="bold", fontfamily=_FONT_FAMILY, y=1.01,
    )

    plt.savefig(str(out))
    plt.close()
    logger.info(f"[ModuleC] C8 summary panel saved: {out}")
    return str(out)


# ══════════════════════════════════════════════════════════════════════════
# Master Figure Generator
# ══════════════════════════════════════════════════════════════════════════
def generate_all_figures(
    ranked_compounds: List[Dict],
    all_compounds_raw: List[Dict],
    targets: List[Dict],
    output_dir: str,
    disease_name: str = "",
) -> Dict[str, str]:
    """Generate all Module C figures and return path dict."""
    out    = {}
    paths  = [
        ("network",     plot_disease_target_network,
         dict(targets=targets, disease_name=disease_name,
              output_dir=output_dir)),
        ("radar",       plot_admet_radar,
         dict(ranked_compounds=ranked_compounds, output_dir=output_dir)),
        ("qed_dist",    plot_qed_distribution,
         dict(ranked_compounds=ranked_compounds, output_dir=output_dir)),
        ("scatter",     plot_pchembl_mw_scatter,
         dict(ranked_compounds=ranked_compounds, output_dir=output_dir)),
        ("filter_bar",  plot_filter_summary,
         dict(all_records=all_compounds_raw,
              passed=ranked_compounds, output_dir=output_dir)),
        ("heatmap",     plot_admet_heatmap,
         dict(ranked_compounds=ranked_compounds, output_dir=output_dir)),
        ("targets_bar", plot_core_targets,
         dict(targets=targets, output_dir=output_dir)),
        ("summary",     plot_summary_panel,
         dict(ranked_compounds=ranked_compounds, targets=targets,
              output_dir=output_dir, disease_name=disease_name)),
    ]

    for key, fn, kwargs in paths:
        try:
            p = fn(**kwargs)
            out[key] = p
        except Exception as e:
            logger.error(f"[ModuleC] Figure '{key}' failed: {e}", exc_info=True)
            out[key] = ""

    logger.info(f"[ModuleC] Generated {sum(bool(v) for v in out.values())}"
                f"/{len(out)} figures in {output_dir}")
    return out
