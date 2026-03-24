"""
MIPTD v2 – Unified Entry Point
================================
Three analysis modes:

  Mode 1  CAS → Targets
    python run.py --mode cas --cas 58-08-2 --disease cancer

  Mode 2  Target → Compounds
    python run.py --mode target --gene EGFR --gene BRAF --disease cancer

  Mode 3  Disease → Core Targets → Compounds  (full automatic)
    python run.py --mode disease --disease "breast cancer"

All modes:
  • Checkpointed (断点续传)
  • ADMET / QED / PAINS / Brenk filter
  • Publication figures (Nature style, Malacard, Times New Roman)
  • CSV + JSON + Markdown report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from config import (
    RunConfig, CheckpointManager, DISEASE_KEYWORDS,
    DIRS, logger, setup_logger,
)


# ── Mode 1 imports ─────────────────────────────────────────────────────
from stage1_compound   import resolve_compound, validate_compound
from stage2_targets    import collect_all_targets, merge_targets
from stage3_enrichment import run_stage3
from stage4_ranking    import run_stage4
from stage5_report     import run_stage5

# ── Mode 2 / 3 imports ────────────────────────────────────────────────
from module_a_reverse import (
    collect_compounds_for_target,
    disease_to_compounds,
    DiseaseTargetRecord,
)
from module_b_filter import (
    filter_compounds, rank_compounds, batch_profile,
)
from module_c_figures import generate_all_figures


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="miptd_run",
        description="MIPTD v2 – Multi-source Integrative Progressive Target Discovery",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--mode", required=True,
                   choices=["cas", "target", "disease"],
                   help=(
                       "cas     : CAS number → targets (original MIPTD pipeline)\n"
                       "target  : gene symbol(s) → filtered compounds\n"
                       "disease : disease name → core targets → compounds"
                   ))
    # Mode 1
    p.add_argument("--cas",     help="CAS number (mode=cas)")
    # Mode 2
    p.add_argument("--gene",    action="append", metavar="GENE",
                   help="Gene symbol(s), repeat for multiple (mode=target)")
    # Mode 3
    p.add_argument("--disease", help="Disease name (mode=disease / enrichment filter)")
    # Shared
    p.add_argument("--species", default="human",
                   choices=["human", "mouse", "rat"])
    p.add_argument("--resume",  action="store_true")
    p.add_argument("--reset-stage", metavar="KEY")
    p.add_argument("--max-targets",    type=int, default=30)
    p.add_argument("--max-compounds",  type=int, default=300)
    p.add_argument("--max-workers",    type=int, default=4)
    p.add_argument("--qed-cutoff",     type=float, default=0.40)
    p.add_argument("--strict-filter",  action="store_true",
                   help="Use strict filter (pass_all). Default: pass_soft")
    p.add_argument("--output-dir",     default=None)
    p.add_argument("--top-compounds",  type=int, default=100)
    p.add_argument("--verbose",        action="store_true")
    return p


# ══════════════════════════════════════════════════════════════════════════
# Shared Output Utilities
# ══════════════════════════════════════════════════════════════════════════
def _save_compounds_csv(ranked: List[Dict], out_dir: str) -> str:
    if not ranked:
        return ""
    path = Path(out_dir) / "ranked_compounds.csv"
    keys = list(ranked[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(ranked)
    logger.info(f"[Output] Compounds CSV: {path}")
    return str(path)


def _save_targets_csv(targets: List, out_dir: str) -> str:
    if not targets:
        return ""
    path = Path(out_dir) / "core_targets.csv"
    from dataclasses import asdict
    rows = [asdict(t) if hasattr(t, "__dataclass_fields__") else t
            for t in targets]
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()),
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    logger.info(f"[Output] Targets CSV: {path}")
    return str(path)


def _save_report_md(
    mode: str, query: str,
    targets: List, ranked: List[Dict],
    fig_paths: Dict[str, str],
    out_dir: str,
) -> str:
    path = Path(out_dir) / "analysis_report.md"
    lines = [
        f"# MIPTD Analysis Report",
        f"**Mode**: {mode}  |  **Query**: `{query}`  |  "
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"## Summary",
        f"- Core targets: **{len(targets)}**",
        f"- Compounds after filter: **{len(ranked)}**",
        "",
        "## Top-20 Compounds",
        "",
        "| Rank | ID | Name | Target | QED | pChEMBL | MW | ADMET |",
        "|------|-----|------|--------|-----|---------|-----|-------|",
    ]
    for r in ranked[:20]:
        lines.append(
            f"| {r.get('rank','-')} "
            f"| {r.get('molecule_id','-')} "
            f"| {r.get('name','-')[:20]} "
            f"| {r.get('target_gene','-')} "
            f"| {r.get('qed',0):.2f} "
            f"| {r.get('pchembl','-')} "
            f"| {r.get('mw','-')} "
            f"| {'✓' if r.get('absorption_ok') else '✗'} |"
        )
    lines += [
        "",
        "## Figures",
    ]
    for key, fp in fig_paths.items():
        if fp:
            lines.append(f"- **{key}**: `{Path(fp).name}`")
    lines += ["", "---", "*MIPTD v2*"]
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"[Output] Report: {path}")
    return str(path)


# ══════════════════════════════════════════════════════════════════════════
# Mode 2: Target → Compounds
# ══════════════════════════════════════════════════════════════════════════
def run_target_mode(args, out_dir: str, ckpt: CheckpointManager):
    genes = [g.upper() for g in (args.gene or [])]
    if not genes:
        logger.error("[Mode target] No genes specified (--gene SYMBOL)")
        return

    logger.info(f"[Mode target] Genes: {genes}")

    # Collect compounds per gene (parallel, checkpointed)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    all_recs = []

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {pool.submit(collect_compounds_for_target,
                            g, ckpt, args.max_compounds): g
                for g in genes}
        for f in as_completed(futs):
            all_recs.extend(f.result())

    # Deduplicate
    seen, deduped = set(), []
    for r in all_recs:
        if r.smiles not in seen:
            seen.add(r.smiles)
            deduped.append(r)

    logger.info(f"[Mode target] {len(deduped)} unique compounds collected")

    # Filter
    passed, failed = filter_compounds(
        deduped,
        strict=args.strict_filter,
        qed_cutoff=args.qed_cutoff,
        min_qed=0.30,
    )
    ranked = rank_compounds(passed, top_n=args.top_compounds)

    # Fake target dicts for figures
    target_dicts = [{"gene_symbol": g, "disease_score": 0.8,
                      "pagerank": 0.5, "is_core": True}
                    for g in genes]
    all_raw_dicts = [{"smiles": r.smiles, "pains_alerts": r.pains_alert,
                      "ro5_pass": r.admet_pass, "qed": r.qed}
                     for r in deduped]

    # Figures
    fig_paths = generate_all_figures(
        ranked_compounds=ranked,
        all_compounds_raw=all_raw_dicts,
        targets=target_dicts,
        output_dir=out_dir,
        disease_name=args.disease or ", ".join(genes),
    )

    _save_compounds_csv(ranked, out_dir)
    _save_targets_csv(target_dicts, out_dir)
    _save_report_md("target", ", ".join(genes),
                    target_dicts, ranked, fig_paths, out_dir)

    logger.info(f"[Mode target] DONE – {len(ranked)} ranked compounds")
    _print_top5(ranked)


# ══════════════════════════════════════════════════════════════════════════
# Mode 3: Disease → Core Targets → Compounds
# ══════════════════════════════════════════════════════════════════════════
def run_disease_mode(args, out_dir: str, ckpt: CheckpointManager):
    disease = args.disease
    if not disease:
        logger.error("[Mode disease] --disease required")
        return

    logger.info(f"[Mode disease] '{disease}'")

    targets, compounds = disease_to_compounds(
        disease_name=disease,
        ckpt=ckpt,
        max_targets=args.max_targets,
        max_compounds_per_target=args.max_compounds,
        max_workers=args.max_workers,
    )

    logger.info(f"[Mode disease] {len(targets)} targets, "
                f"{len(compounds)} compounds collected")

    passed, failed = filter_compounds(
        compounds,
        strict=args.strict_filter,
        qed_cutoff=args.qed_cutoff,
        min_qed=0.30,
    )
    ranked = rank_compounds(passed, top_n=args.top_compounds)

    from dataclasses import asdict
    target_dicts = [asdict(t) for t in targets]
    all_raw = [{"smiles": r.smiles,
                "pains_alerts": r.pains_alert,
                "ro5_pass": r.admet_pass,
                "qed": r.qed}
               for r in compounds]

    fig_paths = generate_all_figures(
        ranked_compounds=ranked,
        all_compounds_raw=all_raw,
        targets=target_dicts,
        output_dir=out_dir,
        disease_name=disease,
    )

    _save_compounds_csv(ranked, out_dir)
    _save_targets_csv(targets, out_dir)
    _save_report_md("disease", disease,
                    target_dicts, ranked, fig_paths, out_dir)

    logger.info(f"[Mode disease] DONE – {len(ranked)} ranked compounds")
    _print_top5(ranked)


# ══════════════════════════════════════════════════════════════════════════
# Mode 1: CAS → Targets  (original pipeline, wrapped)
# ══════════════════════════════════════════════════════════════════════════
def run_cas_mode(args, out_dir: str, ckpt: CheckpointManager):
    """Delegates to original main.py pipeline."""
    from main import (run_stage1, run_stage2,
                      run_stage3_wrapper, run_stage4_wrapper)
    from config import RunConfig, SOURCES

    cfg = RunConfig(
        cas              = args.cas,
        species          = args.species,
        disease_keywords = args.disease.split(",") if args.disease else DISEASE_KEYWORDS,
        sources          = list(SOURCES.keys()),
        output_dir       = out_dir,
    )
    cfg.save()

    compound = run_stage1(cfg, ckpt)
    all_results, merged = run_stage2(cfg, ckpt, compound)
    s3 = run_stage3_wrapper(cfg, ckpt, all_results, merged)
    filter_out  = s3.get("disease_filter", {})
    filtered    = filter_out.get("filtered_targets", merged)
    ranked_tgts = run_stage4_wrapper(cfg, ckpt, compound, filtered, 50)

    from stage5_report import run_stage5
    run_stage5(
        ranked_targets=ranked_tgts,
        compound_info=compound.to_dict(),
        all_source_results=all_results,
        output_dir=out_dir,
        run_id=cfg.run_id,
        disease_keywords=cfg.disease_keywords,
    )

    logger.info(f"[Mode cas] DONE – {len(ranked_tgts)} ranked targets")
    for r in ranked_tgts[:5]:
        logger.info(f"  #{r.get('rank','-'):>2}  {r['gene_symbol']:<12}"
                    f"  score={r.get('final_score',0):.4f}")


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════
def _print_top5(ranked: List[Dict]):
    logger.info("Top-5 compounds:")
    for r in ranked[:5]:
        logger.info(f"  #{r.get('rank'):>2}  {r.get('molecule_id','?'):<14}"
                    f"  {r.get('name','')[:16]:<16}"
                    f"  target={r.get('target_gene','?'):<8}"
                    f"  QED={r.get('qed',0):.3f}"
                    f"  pChEMBL={r.get('pchembl','-')}"
                    f"  score={r.get('final_score',0):.4f}")


def _make_out_dir(args, mode: str) -> str:
    if args.output_dir:
        p = Path(args.output_dir)
    else:
        ts    = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug  = (args.cas or args.disease or
                 "_".join(args.gene or ["query"])).replace(" ", "_")[:20]
        p     = DIRS["outputs"] / f"{mode}_{slug}_{ts}"
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


# ══════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════
def main(argv=None) -> int:
    parser = build_parser()
    args   = parser.parse_args(argv)

    import logging
    if args.verbose:
        logging.getLogger("MIPTD").setLevel(logging.DEBUG)

    mode    = args.mode
    out_dir = _make_out_dir(args, mode)
    slug    = Path(out_dir).name
    ckpt    = CheckpointManager(slug)

    if args.reset_stage:
        ckpt.reset_stage(args.reset_stage)

    logger.info(f"{'='*60}")
    logger.info(f"  MIPTD v2  |  mode={mode}  |  output={out_dir}")
    logger.info(f"{'='*60}")

    if mode == "cas":
        if not args.cas:
            parser.error("--cas required for mode=cas")
        run_cas_mode(args, out_dir, ckpt)

    elif mode == "target":
        if not args.gene:
            parser.error("--gene required for mode=target")
        run_target_mode(args, out_dir, ckpt)

    elif mode == "disease":
        if not args.disease:
            parser.error("--disease required for mode=disease")
        run_disease_mode(args, out_dir, ckpt)

    logger.info(f"Output directory: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
