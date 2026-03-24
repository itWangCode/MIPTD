#!/usr/bin/env Rscript
# MIPTD – R Dependency Installer
# Run once: Rscript install_r_deps.R

message("=== MIPTD R Dependency Installer ===")

pkgs_cran <- c(
  "tidyverse",     # data manipulation
  "ggvenn",        # Venn diagrams
  "UpSetR",        # UpSet plots
  "jsonlite",      # JSON parsing
  "markdown",      # report rendering
  "circlize",      # circular plots
  "RColorBrewer"   # palettes
)

pkgs_bioc <- c(
  "clusterProfiler",  # GO/KEGG enrichment
  "org.Hs.eg.db",     # human gene annotation
  "enrichplot",       # enrichment visualisation
  "ComplexHeatmap",   # heatmap
  "DOSE"              # disease ontology
)

# ── CRAN ──────────────────────────────────────────────────────────────────
install_if_missing <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    message(sprintf("  Installing %s from CRAN …", pkg))
    install.packages(pkg, repos = "https://cloud.r-project.org", quiet = TRUE)
  } else {
    message(sprintf("  %s already installed", pkg))
  }
}

for (p in pkgs_cran) install_if_missing(p)

# ── Bioconductor ──────────────────────────────────────────────────────────
if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

for (p in pkgs_bioc) {
  if (!requireNamespace(p, quietly = TRUE)) {
    message(sprintf("  Installing %s from Bioconductor …", p))
    BiocManager::install(p, ask = FALSE, update = FALSE)
  } else {
    message(sprintf("  %s already installed", p))
  }
}

message("=== R dependency installation complete ===")
