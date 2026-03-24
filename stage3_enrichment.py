"""
MIPTD Stage 3 – Intersection Analysis & Functional Enrichment
=============================================================
Sub-stages:
  3A – Venn/UpSet intersection visualisation (R: ggvenn / UpSetR)
  3B – GO (BP / MF / CC) enrichment (R: clusterProfiler + org.Hs.eg.db)
  3C – KEGG pathway enrichment (R: clusterProfiler)
  3D – Disease keyword filter: retain only terms/targets relevant to
       user-specified disease context

Python orchestrates; computation runs in R subprocess.
R scripts are written to temp files then executed via subprocess.
All outputs (CSV tables + PNG/SVG figures) are saved to the run output dir.
"""

from __future__ import annotations

import os
import sys
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import List, Dict, Optional, Any

from config import (
    ENRICHMENT_CONFIG, DISEASE_KEYWORDS,
    DIRS, logger,
)


# ─────────────────────────────────────────────
# R Environment Detection
# ─────────────────────────────────────────────
def _find_r() -> Optional[str]:
    """Locate R executable."""
    for candidate in ["Rscript", "/usr/bin/Rscript", "/usr/local/bin/Rscript"]:
        try:
            r = subprocess.run([candidate, "--version"],
                               capture_output=True, timeout=10)
            if r.returncode == 0:
                return candidate
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return None


R_EXEC = _find_r()
if R_EXEC is None:
    logger.warning("[Stage 3] R not found – enrichment analysis will be skipped. "
                   "Install R and clusterProfiler to enable this stage.")


def _run_r(script: str, label: str = "R") -> bool:
    """Write script to temp file and execute with Rscript."""
    if R_EXEC is None:
        logger.error(f"[{label}] Rscript not available")
        return False
    with tempfile.NamedTemporaryFile(mode="w", suffix=".R",
                                     delete=False, encoding="utf-8") as f:
        f.write(script)
        f.flush()
        tmp_path = f.name
    try:
        result = subprocess.run(
            [R_EXEC, "--vanilla", tmp_path],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            logger.error(f"[{label}] R stderr:\n{result.stderr[-3000:]}")
            return False
        if result.stdout.strip():
            logger.debug(f"[{label}] R stdout:\n{result.stdout[-1000:]}")
        return True
    except subprocess.TimeoutExpired:
        logger.error(f"[{label}] R script timed out (600 s)")
        return False
    finally:
        os.unlink(tmp_path)


# ─────────────────────────────────────────────
# 3A – Venn / UpSet Intersection
# ─────────────────────────────────────────────
_R_VENN_TEMPLATE = textwrap.dedent(r"""
suppressPackageStartupMessages({{
  library(tidyverse)
  library(ggvenn)
  library(UpSetR)
}})

data_json <- '{data_json}'
sets      <- fromJSON(data_json)

# ── ggvenn (≤ 4 sets) ────────────────────────────────────────────────────
if (length(sets) <= 4) {{
  p <- ggvenn(sets, fill_color = c("#E69F00","#56B4E9","#009E73",
                                   "#F0E442","#0072B2","#D55E00","#CC79A7")[seq_along(sets)],
              stroke_size = 0.5, text_size = 3)
  ggsave("{venn_out}", p, width = 8, height = 7, dpi = 300)
  message("Venn saved: {venn_out}")
}}

# ── UpSet plot (all set counts) ──────────────────────────────────────────
upset_data <- fromList(sets)
png("{upset_out}", width = 1200, height = 700, res = 150)
upset(upset_data, sets = names(sets),
      order.by = "freq", keep.order = TRUE,
      mb.ratio = c(0.55, 0.45),
      text.scale = c(1.5, 1.3, 1, 1, 1.5, 1.3))
dev.off()
message("UpSet saved: {upset_out}")

# ── Intersection matrix (CSV) ────────────────────────────────────────────
all_genes <- unique(unlist(sets))
mat       <- sapply(sets, function(s) as.integer(all_genes %in% s))
rownames(mat) <- all_genes
write.csv(as.data.frame(mat), "{matrix_out}", row.names = TRUE)
message("Matrix saved: {matrix_out}")
""")

def run_intersection_analysis(
    source_results: Dict[str, List],    # source → list of gene symbols
    output_dir: str,
    min_genes_per_source: int = 2,
) -> Dict[str, Any]:
    """
    Build Venn diagram and UpSet plot for source intersection.
    Returns dict with paths to output files.
    """
    out  = Path(output_dir)
    sets = {src: sorted(set(genes))
            for src, genes in source_results.items()
            if len(genes) >= min_genes_per_source}

    if len(sets) < 2:
        logger.warning("[Stage 3A] Fewer than 2 sources with targets – skipping Venn")
        return {}

    import json as _json
    data_json = _json.dumps(sets).replace("'", "\\'")

    venn_out  = str(out / "venn_diagram.png")
    upset_out = str(out / "upset_plot.png")
    matrix_out= str(out / "source_matrix.csv")

    # R requires jsonlite
    preamble = "library(jsonlite)\n"
    script   = preamble + _R_VENN_TEMPLATE.format(
        data_json  = data_json,
        venn_out   = venn_out,
        upset_out  = upset_out,
        matrix_out = matrix_out,
    )
    ok = _run_r(script, label="Stage3A-Venn")
    return {
        "venn":   venn_out   if ok else None,
        "upset":  upset_out  if ok else None,
        "matrix": matrix_out if ok else None,
    }


# ─────────────────────────────────────────────
# 3B/3C – GO & KEGG Enrichment
# ─────────────────────────────────────────────
_R_ENRICHMENT_TEMPLATE = textwrap.dedent(r"""
suppressPackageStartupMessages({{
  library(clusterProfiler)
  library(org.Hs.eg.db)
  library(ggplot2)
  library(enrichplot)
}})

genes <- c({gene_list})

# ── ID conversion: SYMBOL → ENTREZID ────────────────────────────────────
eg <- bitr(genes, fromType="SYMBOL", toType="ENTREZID",
           OrgDb = org.Hs.eg.db)
entrez <- eg$ENTREZID
message(sprintf("Mapped %d / %d symbols to Entrez IDs", length(entrez), length(genes)))

# ── GO Enrichment (BP + MF + CC) ─────────────────────────────────────────
go_res <- enrichGO(gene          = entrez,
                   OrgDb         = org.Hs.eg.db,
                   ont           = "{go_ont}",
                   pvalueCutoff  = {pval},
                   qvalueCutoff  = {qval},
                   minGSSize     = {min_gs},
                   maxGSSize     = {max_gs},
                   readable      = TRUE)

if (!is.null(go_res) && nrow(go_res@result) > 0) {{
  write.csv(go_res@result, "{go_csv}", row.names=FALSE)

  # Dot plot
  p1 <- dotplot(go_res, showCategory=min(30, nrow(go_res@result)),
                font.size=9, title="GO Enrichment") +
        theme(axis.text.y = element_text(size=8))
  ggsave("{go_dot}", p1, width=10, height=12, dpi=200)

  # Enrichment map (network)
  go_sim <- pairwise_termsim(go_res)
  p2 <- emapplot(go_sim, showCategory=min(40, nrow(go_res@result)))
  ggsave("{go_emap}", p2, width=14, height=12, dpi=200)

  message(sprintf("GO: %d significant terms", nrow(go_res@result)))
}} else {{
  message("GO: no significant terms")
  write.csv(data.frame(), "{go_csv}", row.names=FALSE)
}}

# ── KEGG Pathway Enrichment ───────────────────────────────────────────────
kegg_res <- enrichKEGG(gene         = entrez,
                        organism     = "{kegg_org}",
                        pvalueCutoff = {pval},
                        qvalueCutoff = {qval},
                        minGSSize    = {min_gs},
                        maxGSSize    = {max_gs})

if (!is.null(kegg_res) && nrow(kegg_res@result) > 0) {{
  # Readable gene names in result
  kegg_res <- setReadable(kegg_res, OrgDb=org.Hs.eg.db, keyType="ENTREZID")
  write.csv(kegg_res@result, "{kegg_csv}", row.names=FALSE)

  p3 <- dotplot(kegg_res, showCategory=min(25, nrow(kegg_res@result)),
                font.size=9, title="KEGG Pathway Enrichment")
  ggsave("{kegg_dot}", p3, width=10, height=10, dpi=200)

  # KEGG cnet plot
  p4 <- cnetplot(kegg_res, categorySize="pvalue", foldChange=NULL)
  ggsave("{kegg_cnet}", p4, width=14, height=12, dpi=200)

  message(sprintf("KEGG: %d significant pathways", nrow(kegg_res@result)))
}} else {{
  message("KEGG: no significant pathways")
  write.csv(data.frame(), "{kegg_csv}", row.names=FALSE)
}}

message("Enrichment analysis complete")
""")


def run_enrichment(
    gene_symbols: List[str],
    output_dir: str,
    config: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Run GO and KEGG enrichment analyses via R/clusterProfiler.
    Returns paths to output files.
    """
    if not gene_symbols:
        logger.warning("[Stage 3B] Empty gene list – skipping enrichment")
        return {}

    cfg = {**ENRICHMENT_CONFIG, **(config or {})}
    out = Path(output_dir)

    gene_r_vec = ", ".join(f'"{g}"' for g in gene_symbols)

    paths = dict(
        go_csv    = str(out / "go_enrichment.csv"),
        go_dot    = str(out / "go_dotplot.png"),
        go_emap   = str(out / "go_emapplot.png"),
        kegg_csv  = str(out / "kegg_enrichment.csv"),
        kegg_dot  = str(out / "kegg_dotplot.png"),
        kegg_cnet = str(out / "kegg_cnetplot.png"),
    )

    script = _R_ENRICHMENT_TEMPLATE.format(
        gene_list = gene_r_vec,
        go_ont    = cfg["ont"],
        pval      = cfg["pvalue_cutoff"],
        qval      = cfg["qvalue_cutoff"],
        min_gs    = cfg["min_gene_size"],
        max_gs    = cfg["max_gene_size"],
        kegg_org  = cfg["kegg_organism"],
        **paths,
    )

    ok = _run_r(script, label="Stage3B-Enrichment")
    return paths if ok else {}


# ─────────────────────────────────────────────
# 3D – Disease Keyword Filter
# ─────────────────────────────────────────────
def filter_by_disease(
    merged_targets: List[Dict],
    enrichment_paths: Dict[str, str],
    disease_keywords: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Filter merged targets and enrichment terms to retain only those
    with biological relevance to the specified disease context.

    Algorithm:
    1. Load GO and KEGG CSV results.
    2. For each enriched term, check if Description or geneID
       contains any disease keyword (case-insensitive).
    3. Collect the union of gene symbols in disease-relevant terms.
    4. Score each target by:
         disease_relevance = # disease-linked terms it appears in
    5. Merge disease_relevance score back into merged_targets.
    6. Return filtered targets (disease_relevance ≥ 1).
    """
    import csv
    import re

    kw = [k.lower() for k in (disease_keywords or DISEASE_KEYWORDS)]
    kw_pattern = re.compile("|".join(re.escape(k) for k in kw), re.IGNORECASE)

    disease_genes: Dict[str, int] = {}   # gene → count of disease-linked terms

    for csv_key in ("go_csv", "kegg_csv"):
        csv_path = enrichment_paths.get(csv_key, "")
        if not csv_path or not Path(csv_path).exists():
            continue
        try:
            with open(csv_path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    desc    = row.get("Description", "")
                    gene_id = row.get("geneID", "")
                    if not kw_pattern.search(desc):
                        continue
                    for gene in gene_id.split("/"):
                        g = gene.strip().upper()
                        if g:
                            disease_genes[g] = disease_genes.get(g, 0) + 1
        except Exception as e:
            logger.error(f"[Stage 3D] Error reading {csv_path}: {e}")

    logger.info(f"[Stage 3D] {len(disease_genes)} genes linked to disease keywords")

    # Annotate merged targets
    for rec in merged_targets:
        g   = rec["gene_symbol"]
        rec["disease_relevance"] = disease_genes.get(g, 0)

    # Filter: keep genes with any disease link OR high composite score
    filtered = [r for r in merged_targets
                if r["disease_relevance"] > 0 or r["composite_score"] > 0.7]

    filtered.sort(key=lambda x: (x["disease_relevance"], x["composite_score"]), reverse=True)

    logger.info(f"[Stage 3D] {len(filtered)} targets pass disease filter "
                f"(from {len(merged_targets)} total)")
    return {
        "filtered_targets": filtered,
        "disease_gene_map": disease_genes,
    }


# ─────────────────────────────────────────────
# Heatmap of Source × Target
# ─────────────────────────────────────────────
_R_HEATMAP_TEMPLATE = textwrap.dedent(r"""
suppressPackageStartupMessages({{
  library(ComplexHeatmap)
  library(circlize)
  library(tidyverse)
}})

mat <- read.csv("{matrix_csv}", row.names=1)
mat <- as.matrix(mat)

# Keep top N genes by row sum
top_n <- min({top_n}, nrow(mat))
mat   <- mat[order(rowSums(mat), decreasing=TRUE)[1:top_n], , drop=FALSE]

col_fun <- colorRamp2(c(0, 1), c("white", "#E63946"))

ht <- Heatmap(mat,
              name          = "Present",
              col           = col_fun,
              row_names_gp  = gpar(fontsize=7),
              column_names_gp = gpar(fontsize=9),
              column_title  = "Data Source",
              row_title     = "Gene Symbol",
              cluster_rows  = TRUE,
              cluster_columns = FALSE,
              show_row_dend = FALSE,
              border        = TRUE)

png("{heatmap_out}", width=1400, height=max(600, top_n*14), res=150)
draw(ht, heatmap_legend_side="right")
dev.off()
message("Heatmap saved: {heatmap_out}")
""")


def run_source_heatmap(matrix_csv: str, output_dir: str, top_n: int = 60) -> Optional[str]:
    out_path = str(Path(output_dir) / "source_heatmap.png")
    if not Path(matrix_csv).exists():
        return None
    script = _R_HEATMAP_TEMPLATE.format(
        matrix_csv  = matrix_csv,
        top_n       = top_n,
        heatmap_out = out_path,
    )
    ok = _run_r(script, label="Stage3-Heatmap")
    return out_path if ok else None


# ─────────────────────────────────────────────
# Full Stage 3 Entry Point
# ─────────────────────────────────────────────
def run_stage3(
    all_source_results: Dict[str, List],   # source → List[TargetHit]
    merged_targets: List[Dict],
    output_dir: str,
    disease_keywords: Optional[List[str]] = None,
    ckpt = None,
) -> Dict[str, Any]:
    """Orchestrate all sub-stages of stage 3."""
    results: Dict[str, Any] = {}

    # Extract gene lists per source
    source_genes = {
        src: [h["gene_symbol"] if isinstance(h, dict) else h.gene_symbol
              for h in hits]
        for src, hits in all_source_results.items()
    }

    all_genes = sorted(set(r["gene_symbol"] for r in merged_targets))

    # ── 3A: Venn / UpSet ─────────────────────────────────────────────────
    stage_key = "stage3_venn"
    if ckpt and ckpt.done(stage_key):
        results["venn"] = ckpt.get(stage_key)
        logger.info("[Stage 3A] Loaded from checkpoint")
    else:
        venn_out = run_intersection_analysis(source_genes, output_dir)
        results["venn"] = venn_out
        if ckpt:
            ckpt.set(stage_key, venn_out)

    # ── 3B/C: GO + KEGG Enrichment ───────────────────────────────────────
    stage_key = "stage3_enrichment"
    if ckpt and ckpt.done(stage_key):
        enrichment_paths = ckpt.get(stage_key)
        logger.info("[Stage 3B] Loaded from checkpoint")
    else:
        enrichment_paths = run_enrichment(all_genes, output_dir)
        if ckpt:
            ckpt.set(stage_key, enrichment_paths)

    results["enrichment"] = enrichment_paths

    # ── Heatmap ──────────────────────────────────────────────────────────
    matrix_csv = results.get("venn", {}).get("matrix")
    if matrix_csv:
        hm_path = run_source_heatmap(matrix_csv, output_dir)
        results["heatmap"] = hm_path

    # ── 3D: Disease Filter ───────────────────────────────────────────────
    stage_key = "stage3_disease_filter"
    if ckpt and ckpt.done(stage_key):
        filter_out = ckpt.get(stage_key)
        logger.info("[Stage 3D] Loaded from checkpoint")
    else:
        filter_out = filter_by_disease(merged_targets, enrichment_paths, disease_keywords)
        if ckpt:
            ckpt.set(stage_key, filter_out)

    results["disease_filter"] = filter_out
    return results
