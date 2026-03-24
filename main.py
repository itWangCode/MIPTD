"""
MIPTD – Main Pipeline Orchestrator
====================================
Multi-source Integrative Progressive Target Discovery Framework

Usage
-----
  python main.py --cas 58-08-2 --species human --disease cancer inflammation
  python main.py --cas 58-08-2 --resume
  python main.py --cas 58-08-2 --reset-stage stage4_model_trained --resume

Pipeline Stages
---------------
  Stage 1 : Compound identity resolution (CAS → PubChem → SMILES, InChIKey, …)
  Stage 2 : Multi-source target collection (8 databases, checkpointed per-source)
  Stage 3 : Intersection analysis + GO/KEGG enrichment + disease filter
  Stage 4 : Chemprop D-MPNN priority ranking
  Stage 5 : Report generation & visualisation

断点续传 (Resume)
-----------------
Every stage writes its result to a JSON checkpoint file.
On re-run with --resume, completed stages are skipped automatically.
Use --reset-stage <key> to force re-execution of a specific stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

# ── Local imports ────────────────────────────────────────────────────────
from config import (
    RunConfig, CheckpointManager,
    DISEASE_KEYWORDS, SOURCES, DEFAULT_SPECIES,
    logger, setup_logger,
)
from stage1_compound  import resolve_compound, validate_compound, CompoundInfo
from stage2_targets   import collect_all_targets, merge_targets, TargetHit
from stage3_enrichment import run_stage3
from stage4_ranking   import run_stage4
from stage5_report    import run_stage5


# ─────────────────────────────────────────────
# CLI Argument Parser
# ─────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="miptd",
        description="MIPTD – Multi-source Integrative Progressive Target Discovery",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--cas", required=True,
                   help="CAS registry number of the query compound (e.g. 58-08-2)")
    p.add_argument("--species", default=DEFAULT_SPECIES,
                   choices=["human", "mouse", "rat"],
                   help="Target organism (default: human)")
    p.add_argument("--disease", nargs="*", default=None,
                   metavar="KEYWORD",
                   help="Disease keywords for enrichment filtering\n"
                        "(default: predefined list in config.py)")
    p.add_argument("--sources", nargs="*", default=None,
                   choices=["swisstargetprediction", "sea", "chembl",
                             "pubchem_bioassay", "stitch", "bindingdb",
                             "ppb2", "drugbank"],
                   help="Subset of data sources to query (default: all)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from last checkpoint (skip completed stages)")
    p.add_argument("--reset-stage", metavar="CHECKPOINT_KEY",
                   help="Delete a specific checkpoint key before running\n"
                        "e.g. stage4_model_trained  to force re-training")
    p.add_argument("--min-sources", type=int, default=1,
                   help="Min data sources a target must appear in (default: 1)")
    p.add_argument("--max-train-targets", type=int, default=50,
                   help="Max targets to include in Chemprop training (default: 50)")
    p.add_argument("--skip-stage", nargs="*", default=[],
                   choices=["stage1", "stage2", "stage3", "stage4", "stage5"],
                   help="Stages to skip entirely")
    p.add_argument("--output-dir", default=None,
                   help="Custom output directory (default: outputs/<run_id>)")
    p.add_argument("--verbose", action="store_true",
                   help="Increase logging verbosity")
    return p


# ─────────────────────────────────────────────
# Stage Wrappers (with checkpoint awareness)
# ─────────────────────────────────────────────
def run_stage1(cfg: RunConfig, ckpt: CheckpointManager) -> CompoundInfo:
    key = "stage1_compound"
    if ckpt.done(key):
        data = ckpt.get(key)
        info = CompoundInfo.from_dict(data)
        logger.info(f"[Stage 1] Loaded from checkpoint: CID={info.cid}")
        return info

    info = resolve_compound(cfg.cas)
    warns = validate_compound(info)
    for w in warns:
        logger.warning(f"[Stage 1] ⚠  {w}")

    ckpt.set(key, info.to_dict())
    return info


def run_stage2(cfg: RunConfig, ckpt: CheckpointManager,
               compound: CompoundInfo) -> tuple:
    """Returns (all_source_results, merged_targets)."""
    merge_key = "stage2_merged"

    # Collect per-source (each source internally checkpointed)
    all_results = collect_all_targets(
        compound,
        ckpt,
        enabled_sources=cfg.sources,
        species=cfg.species,
    )

    if ckpt.done(merge_key):
        merged = ckpt.get(merge_key)
        logger.info(f"[Stage 2] Merged targets from checkpoint ({len(merged)} entries)")
    else:
        merged = merge_targets(all_results, min_sources=1)
        ckpt.set(merge_key, merged)

    return all_results, merged


def run_stage3_wrapper(cfg: RunConfig, ckpt: CheckpointManager,
                       all_results: dict, merged: list) -> dict:
    stage3_key = "stage3_complete"
    if ckpt.done(stage3_key):
        logger.info("[Stage 3] All sub-stages loaded from checkpoint")
        return ckpt.get(stage3_key)

    s3 = run_stage3(
        all_source_results = all_results,
        merged_targets     = merged,
        output_dir         = cfg.output_dir,
        disease_keywords   = cfg.disease_keywords,
        ckpt               = ckpt,
    )
    ckpt.set(stage3_key, {
        "venn":            s3.get("venn"),
        "enrichment":      s3.get("enrichment"),
        "disease_filter":  s3.get("disease_filter"),
    })
    return s3


def run_stage4_wrapper(cfg: RunConfig, ckpt: CheckpointManager,
                       compound: CompoundInfo,
                       filtered: list,
                       max_targets: int) -> list:
    key = "stage4_ranked"
    if ckpt.done(key):
        ranked = ckpt.get(key)
        logger.info(f"[Stage 4] Ranked targets from checkpoint ({len(ranked)} entries)")
        return ranked

    ranked = run_stage4(
        smiles            = compound.smiles or "",
        filtered_targets  = filtered,
        output_dir        = cfg.output_dir,
        ckpt              = ckpt,
        max_targets_to_train = max_targets,
    )
    ckpt.set(key, ranked)
    return ranked


# ─────────────────────────────────────────────
# Progress Banner
# ─────────────────────────────────────────────
def _banner(stage: str, total: int = 5, current: int = 1):
    bar = "█" * current + "░" * (total - current)
    logger.info(f"\n{'='*60}")
    logger.info(f"  MIPTD │ [{bar}] Stage {current}/{total} – {stage}")
    logger.info(f"{'='*60}")


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args   = parser.parse_args(argv)

    # ── Build RunConfig ──────────────────────────────────────────────────
    disease_kw = args.disease if args.disease else DISEASE_KEYWORDS
    sources    = args.sources  # None → all

    cfg = RunConfig(
        cas              = args.cas,
        species          = args.species,
        disease_keywords = disease_kw,
        sources          = sources or list(SOURCES.keys()),
    )

    if args.output_dir:
        cfg.output_dir = args.output_dir
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    cfg.save()

    # ── Logger ───────────────────────────────────────────────────────────
    import logging
    if args.verbose:
        logging.getLogger("MIPTD").setLevel(logging.DEBUG)

    logger.info(f"MIPTD Starting  │  CAS={cfg.cas}  │  RunID={cfg.run_id}")
    logger.info(f"Output dir      │  {cfg.output_dir}")
    logger.info(f"Species         │  {cfg.species}")
    logger.info(f"Disease KWs     │  {cfg.disease_keywords[:5]}{'…' if len(cfg.disease_keywords)>5 else ''}")
    logger.info(f"Sources         │  {cfg.sources}")

    # ── Checkpoint Manager ───────────────────────────────────────────────
    ckpt = CheckpointManager(cfg.run_id)

    if args.reset_stage:
        ckpt.reset_stage(args.reset_stage)
        logger.info(f"[Main] Checkpoint key '{args.reset_stage}' cleared")

    if args.resume:
        done = ckpt.list_stages()
        logger.info(f"[Main] Resuming – completed stages: {done}")

    t0 = time.time()

    # ────────────────────────────────────────────────────────────────────
    # STAGE 1 – Compound Identity
    # ────────────────────────────────────────────────────────────────────
    if "stage1" not in args.skip_stage:
        _banner("Compound Identity", current=1)
        compound = run_stage1(cfg, ckpt)
    else:
        logger.info("[Main] Stage 1 SKIPPED")
        # Attempt to load from checkpoint
        data     = ckpt.get("stage1_compound") or {}
        compound = CompoundInfo.from_dict(data) if data else CompoundInfo(cas=cfg.cas)

    # ────────────────────────────────────────────────────────────────────
    # STAGE 2 – Target Collection
    # ────────────────────────────────────────────────────────────────────
    if "stage2" not in args.skip_stage:
        _banner("Multi-Source Target Collection", current=2)
        all_results, merged = run_stage2(cfg, ckpt, compound)
    else:
        logger.info("[Main] Stage 2 SKIPPED")
        all_results = {}
        merged      = ckpt.get("stage2_merged") or []

    # ────────────────────────────────────────────────────────────────────
    # STAGE 3 – Enrichment & Disease Filter
    # ────────────────────────────────────────────────────────────────────
    if "stage3" not in args.skip_stage:
        _banner("Enrichment & Disease Filter", current=3)
        s3          = run_stage3_wrapper(cfg, ckpt, all_results, merged)
        filter_out  = s3.get("disease_filter", {})
        filtered    = filter_out.get("filtered_targets", merged)
    else:
        logger.info("[Main] Stage 3 SKIPPED")
        s3          = ckpt.get("stage3_complete") or {}
        filter_out  = s3.get("disease_filter", {})
        filtered    = filter_out.get("filtered_targets", merged)

    # ────────────────────────────────────────────────────────────────────
    # STAGE 4 – D-MPNN Priority Ranking
    # ────────────────────────────────────────────────────────────────────
    if "stage4" not in args.skip_stage:
        _banner("Chemprop D-MPNN Ranking", current=4)
        ranked = run_stage4_wrapper(
            cfg, ckpt, compound, filtered,
            max_targets=args.max_train_targets,
        )
    else:
        logger.info("[Main] Stage 4 SKIPPED")
        ranked = ckpt.get("stage4_ranked") or filtered

    # ────────────────────────────────────────────────────────────────────
    # STAGE 5 – Report & Figures
    # ────────────────────────────────────────────────────────────────────
    if "stage5" not in args.skip_stage:
        _banner("Report & Visualisation", current=5)
        outputs = run_stage5(
            ranked_targets    = ranked,
            compound_info     = compound.to_dict(),
            all_source_results= all_results,
            output_dir        = cfg.output_dir,
            run_id            = cfg.run_id,
            disease_keywords  = cfg.disease_keywords,
        )
    else:
        logger.info("[Main] Stage 5 SKIPPED")
        outputs = {}

    # ────────────────────────────────────────────────────────────────────
    # Final Summary
    # ────────────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    logger.info("\n" + "="*60)
    logger.info(f"  MIPTD COMPLETE  │  Elapsed: {elapsed:.1f} s")
    logger.info(f"  Run ID          │  {cfg.run_id}")
    logger.info(f"  Output dir      │  {cfg.output_dir}")
    logger.info(f"  Total targets   │  {len(ranked)}")
    if ranked:
        logger.info("  Top-5 targets:")
        for r in ranked[:5]:
            logger.info(f"    #{r.get('rank','-'):>2}  {r['gene_symbol']:<12}"
                        f"  score={r.get('final_score',0):.4f}"
                        f"  method={r.get('scoring_method','?')}")
    logger.info("="*60)

    return 0


# ─────────────────────────────────────────────
# Resume Utility (find existing run by CAS)
# ─────────────────────────────────────────────
def find_run(cas: str) -> Optional[str]:
    """Scan outputs directory for an existing run matching the given CAS."""
    from config import DIRS
    slug = cas.replace("-", "")
    for d in sorted(DIRS["outputs"].iterdir(), reverse=True):
        if d.is_dir() and d.name.startswith(slug):
            return d.name
    return None


# ─────────────────────────────────────────────
# Batch Mode
# ─────────────────────────────────────────────
def run_batch(cas_list: List[str], **kwargs) -> List[dict]:
    """
    Run MIPTD for multiple CAS numbers sequentially.
    Returns list of result summaries.
    """
    summaries = []
    for cas in cas_list:
        logger.info(f"\n{'#'*60}\n  BATCH: Processing {cas}\n{'#'*60}")
        argv = ["--cas", cas]
        for k, v in kwargs.items():
            argv += [f"--{k.replace('_','-')}"] + ([str(v)] if not isinstance(v, list) else v)
        try:
            code = main(argv)
            summaries.append({"cas": cas, "status": "ok" if code == 0 else "error"})
        except Exception as e:
            logger.error(f"[Batch] CAS {cas} failed: {e}", exc_info=True)
            summaries.append({"cas": cas, "status": "exception", "error": str(e)})
    return summaries


# ─────────────────────────────────────────────
if __name__ == "__main__":
    sys.exit(main())
