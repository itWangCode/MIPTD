"""
MIPTD Stage 5 – Results Export & Visualisation
===============================================
Generates:
  • ranked_targets.csv         – final ranked candidate table
  • top_targets_summary.json   – top-20 targets in JSON
  • score_distribution.png     – histogram of final_score
  • target_radar.png           – radar chart of top-10 scoring dimensions
  • network_plot.png           – target–source bipartite network (matplotlib)
  • lollipop_rank.png          – lollipop chart of top-30 targets
  • run_report.md              – human-readable Markdown report
  • run_report.html            – rendered HTML version

All figures use a consistent publication-quality style.
"""

from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path
from typing import List, Dict, Optional, Any
from datetime import datetime

from config import logger

# Matplotlib guard
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    logger.warning("[Stage 5] matplotlib/numpy not installed – figures will be skipped")


# ─────────────────────────────────────────────
# Colour Palette (colour-blind safe)
# ─────────────────────────────────────────────
PALETTE = [
    "#E63946", "#457B9D", "#2A9D8F", "#E9C46A",
    "#F4A261", "#264653", "#A8DADC", "#6D6875",
]


# ─────────────────────────────────────────────
# CSV Export
# ─────────────────────────────────────────────
def export_csv(ranked: List[Dict], output_dir: str) -> str:
    path = Path(output_dir) / "ranked_targets.csv"
    if not ranked:
        logger.warning("[Stage 5] Empty ranked list – CSV not written")
        return str(path)

    fieldnames = [
        "rank", "gene_symbol", "final_score", "chemprop_prob",
        "composite_score", "source_count", "sources",
        "disease_relevance", "pchembl_max", "scoring_method",
        "uniprot_id", "protein_name", "evidence",
    ]
    # Only keep keys that exist in at least one record
    all_keys = set()
    for r in ranked:
        all_keys.update(r.keys())
    fieldnames = [f for f in fieldnames if f in all_keys]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ranked)

    logger.info(f"[Stage 5] CSV exported: {path}")
    return str(path)


# ─────────────────────────────────────────────
# JSON Summary
# ─────────────────────────────────────────────
def export_json(ranked: List[Dict], compound_info: Dict, output_dir: str) -> str:
    path = Path(output_dir) / "top_targets_summary.json"
    summary = {
        "compound":     compound_info,
        "generated_at": datetime.now().isoformat(),
        "total_targets": len(ranked),
        "top_20":       ranked[:20],
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[Stage 5] JSON exported: {path}")
    return str(path)


# ─────────────────────────────────────────────
# Figure 1 – Score Distribution Histogram
# ─────────────────────────────────────────────
def plot_score_distribution(ranked: List[Dict], output_dir: str) -> Optional[str]:
    if not _HAS_MPL or not ranked:
        return None

    scores = [r.get("final_score", 0) for r in ranked]
    path   = str(Path(output_dir) / "score_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    n, bins, patches = ax.hist(scores, bins=30, color=PALETTE[1],
                                edgecolor="white", linewidth=0.5)

    # Colour top-quartile red
    q75 = np.percentile(scores, 75)
    for patch, left in zip(patches, bins[:-1]):
        if left >= q75:
            patch.set_facecolor(PALETTE[0])

    ax.axvline(q75, color=PALETTE[0], linestyle="--", linewidth=1.5,
               label=f"Q75 = {q75:.3f}")
    ax.set_xlabel("Final Priority Score", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Target Priority Score Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"[Stage 5] Score histogram: {path}")
    return path


# ─────────────────────────────────────────────
# Figure 2 – Lollipop Rank Chart (Top-30)
# ─────────────────────────────────────────────
def plot_lollipop(ranked: List[Dict], output_dir: str, top_n: int = 30) -> Optional[str]:
    if not _HAS_MPL or not ranked:
        return None

    top  = ranked[:top_n]
    path = str(Path(output_dir) / "lollipop_rank.png")

    genes  = [r["gene_symbol"] for r in top][::-1]
    scores = [r.get("final_score", 0) for r in top][::-1]
    methods = [r.get("scoring_method", "fallback") for r in top][::-1]
    colors = [PALETTE[0] if m == "D-MPNN" else PALETTE[2] for m in methods]

    fig, ax = plt.subplots(figsize=(10, max(6, len(genes) * 0.35)))
    y_pos = range(len(genes))

    ax.hlines(y_pos, 0, scores, color="#dddddd", linewidth=1.2, zorder=1)
    ax.scatter(scores, y_pos, color=colors, s=60, zorder=2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(genes, fontsize=8)
    ax.set_xlabel("Final Priority Score", fontsize=11)
    ax.set_title(f"Top-{top_n} Candidate Targets", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, 1.05)

    legend_patches = [
        mpatches.Patch(color=PALETTE[0], label="D-MPNN scored"),
        mpatches.Patch(color=PALETTE[2], label="Fallback scored"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"[Stage 5] Lollipop chart: {path}")
    return path


# ─────────────────────────────────────────────
# Figure 3 – Bipartite Network (Target ↔ Source)
# ─────────────────────────────────────────────
def plot_network(ranked: List[Dict], output_dir: str, top_n: int = 25) -> Optional[str]:
    if not _HAS_MPL or not ranked:
        return None

    try:
        import networkx as nx
    except ImportError:
        logger.warning("[Stage 5] networkx not installed – network plot skipped")
        return None

    top  = ranked[:top_n]
    path = str(Path(output_dir) / "network_plot.png")

    G = nx.Graph()
    all_sources: set = set()
    for rec in top:
        gene = rec["gene_symbol"]
        G.add_node(gene, ntype="gene")
        for src in rec.get("sources", []):
            G.add_node(src, ntype="source")
            G.add_edge(gene, src, weight=rec.get("final_score", 0.5))
            all_sources.add(src)

    # Layout
    pos = nx.spring_layout(G, seed=42, k=2.0)
    fig, ax = plt.subplots(figsize=(14, 10))

    gene_nodes   = [n for n, d in G.nodes(data=True) if d.get("ntype") == "gene"]
    source_nodes = list(all_sources)

    nx.draw_networkx_nodes(G, pos, nodelist=gene_nodes, node_color=PALETTE[1],
                           node_size=400, alpha=0.9, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=source_nodes, node_color=PALETTE[0],
                           node_size=300, node_shape="s", alpha=0.9, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.3, edge_color="#aaaaaa", ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in gene_nodes},
                             font_size=6, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in source_nodes},
                             font_size=7, font_color=PALETTE[0], ax=ax)

    legend_patches = [
        mpatches.Patch(color=PALETTE[1], label="Target Gene"),
        mpatches.Patch(color=PALETTE[0], label="Data Source"),
    ]
    ax.legend(handles=legend_patches, fontsize=9)
    ax.set_title(f"Target–Source Bipartite Network (Top-{top_n})",
                 fontsize=13, fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"[Stage 5] Network plot: {path}")
    return path


# ─────────────────────────────────────────────
# Figure 4 – Radar / Spider Chart (Top-10)
# ─────────────────────────────────────────────
def plot_radar(ranked: List[Dict], output_dir: str, top_n: int = 10) -> Optional[str]:
    if not _HAS_MPL or not ranked:
        return None

    top    = ranked[:top_n]
    path   = str(Path(output_dir) / "target_radar.png")
    dims   = ["composite_score", "disease_relevance_n",
              "pchembl_n", "source_frac", "chemprop_n"]
    labels = ["Composite", "Disease\nRelevance", "pChEMBL", "Source\nCoverage", "Chemprop\nP(active)"]

    max_disease = max((r.get("disease_relevance", 0) for r in ranked), default=1) or 1
    max_sources = max((r.get("source_count",    0) for r in ranked), default=1) or 1

    def normalise(rec):
        return [
            rec.get("composite_score", 0),
            rec.get("disease_relevance", 0) / max_disease,
            min((rec.get("pchembl_max") or 0) / 12.0, 1.0),
            rec.get("source_count", 0) / max_sources,
            rec.get("chemprop_prob") or rec.get("final_score", 0),
        ]

    N   = len(dims)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, polar=True)

    for i, rec in enumerate(top):
        vals  = normalise(rec) + normalise(rec)[:1]
        color = PALETTE[i % len(PALETTE)]
        ax.plot(angles, vals, "o-", linewidth=1.5, color=color,
                label=rec["gene_symbol"], markersize=4)
        ax.fill(angles, vals, color=color, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
    ax.set_title(f"Top-{top_n} Multi-dimensional Radar",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"[Stage 5] Radar chart: {path}")
    return path


# ─────────────────────────────────────────────
# Markdown Report
# ─────────────────────────────────────────────
_MD_TEMPLATE = textwrap.dedent("""\
# MIPTD Analysis Report
**Generated**: {date}
**CAS Number**: `{cas}`
**Run ID**: `{run_id}`

---

## 1. Compound Identity

| Field         | Value |
|---------------|-------|
| CID (PubChem) | {cid} |
| SMILES        | `{smiles}` |
| InChIKey      | `{inchikey}` |
| Formula       | {formula} |
| MW            | {mw} Da |
| RO5 Pass      | {ro5} |
| XLogP         | {xlogp} |

---

## 2. Target Collection Summary

{source_table}

**Total unique targets**: {total_unique}

---

## 3. Top-{top_n} Ranked Candidate Targets

{top_table}

---

## 4. Analysis Notes

- Scoring method: {score_method}
- Disease keywords applied: {keywords}
- GO/KEGG enrichment: R/clusterProfiler
- Intersection visualisation: R/ggvenn + UpSetR
- Deep learning ranking: Chemprop D-MPNN (bond-centric MPNN, depth={depth})

---

*MIPTD v1.0 · Multi-source Integrative Progressive Target Discovery Framework*
""")


def _md_table(rows: List[Dict], cols: List[str]) -> str:
    header = "| " + " | ".join(cols) + " |"
    sep    = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines  = [header, sep]
    for r in rows:
        vals = [str(r.get(c, "")) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_report(
    compound_info: Dict,
    source_counts: Dict[str, int],
    ranked: List[Dict],
    output_dir: str,
    run_id: str,
    disease_keywords: List[str],
    top_n: int = 20,
) -> str:
    path = Path(output_dir) / "run_report.md"

    source_rows = [{"Source": s, "Targets": c} for s, c in source_counts.items()]
    source_table = _md_table(source_rows, ["Source", "Targets"])

    top_cols  = ["rank", "gene_symbol", "final_score", "chemprop_prob",
                 "source_count", "disease_relevance", "pchembl_max", "scoring_method"]
    top_table = _md_table(ranked[:top_n], top_cols)

    methods = set(r.get("scoring_method", "?") for r in ranked[:top_n])

    md = _MD_TEMPLATE.format(
        date        = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        cas         = compound_info.get("cas", ""),
        run_id      = run_id,
        cid         = compound_info.get("cid", "N/A"),
        smiles      = (compound_info.get("smiles") or "N/A")[:60],
        inchikey    = compound_info.get("inchikey", "N/A"),
        formula     = compound_info.get("formula", "N/A"),
        mw          = compound_info.get("mw", "N/A"),
        ro5         = compound_info.get("ro5_pass", "N/A"),
        xlogp       = compound_info.get("xlogp", "N/A"),
        source_table= source_table,
        total_unique= len(ranked),
        top_n       = top_n,
        top_table   = top_table,
        score_method= ", ".join(methods),
        keywords    = ", ".join(disease_keywords[:10]),
        depth       = CHEMPROP_CONFIG_REF,
    )

    path.write_text(md, encoding="utf-8")

    # Convert to HTML (basic)
    try:
        import markdown
        html_path = Path(output_dir) / "run_report.html"
        html_body = markdown.markdown(md, extensions=["tables"])
        html_page = (f"<!DOCTYPE html><html><head>"
                     f"<meta charset='utf-8'>"
                     f"<style>body{{font-family:sans-serif;max-width:960px;margin:auto;padding:2em}}"
                     f"table{{border-collapse:collapse;width:100%}}"
                     f"th,td{{border:1px solid #ddd;padding:6px 8px;text-align:left}}"
                     f"th{{background:#f2f2f2}}"
                     f"code{{background:#f8f8f8;padding:2px 4px;border-radius:3px}}"
                     f"</style></head><body>{html_body}</body></html>")
        html_path.write_text(html_page, encoding="utf-8")
        logger.info(f"[Stage 5] HTML report: {html_path}")
    except ImportError:
        logger.info("[Stage 5] Install 'markdown' for HTML report generation")

    logger.info(f"[Stage 5] Markdown report: {path}")
    return str(path)


# Avoid circular import
try:
    from config import CHEMPROP_CONFIG
    CHEMPROP_CONFIG_REF = CHEMPROP_CONFIG["depth"]
except Exception:
    CHEMPROP_CONFIG_REF = 3


# ─────────────────────────────────────────────
# Full Stage 5 Entry Point
# ─────────────────────────────────────────────
def run_stage5(
    ranked_targets: List[Dict],
    compound_info: Dict,
    all_source_results: Dict,
    output_dir: str,
    run_id: str,
    disease_keywords: List[str],
) -> Dict[str, str]:
    """Generate all outputs and return dict of output file paths."""
    out    = {}
    counts = {src: len(hits) for src, hits in all_source_results.items()}

    out["csv"]    = export_csv(ranked_targets, output_dir)
    out["json"]   = export_json(ranked_targets, compound_info, output_dir)
    out["report"] = generate_report(
        compound_info, counts, ranked_targets,
        output_dir, run_id, disease_keywords,
    )

    if _HAS_MPL:
        out["histogram"] = plot_score_distribution(ranked_targets, output_dir)
        out["lollipop"]  = plot_lollipop(ranked_targets, output_dir)
        out["network"]   = plot_network(ranked_targets, output_dir)
        out["radar"]     = plot_radar(ranked_targets, output_dir)

    logger.info(f"[Stage 5] Output directory: {output_dir}")
    for k, v in out.items():
        logger.info(f"  [{k}] {v}")

    return out
