"""
MIPTD Stage 4 – Chemprop D-MPNN Priority Ranking
=================================================
Architecture
------------
Chemprop implements a Directed Message Passing Neural Network (D-MPNN)
for molecular property prediction. Unlike undirected GNNs, D-MPNN
passes messages along *directed bonds* (edge-centric), which avoids
"tottering" (revisiting atoms along the same bond) and improves
sensitivity to local chemical environments.

Message Passing (depth D iterations):
  h_v^(0) = atom_features(v)          # initial atom embedding
  h_vw    = bond_features(v,w)        # static bond embedding

  # Forward message (directed edge v->w):
  m_vw^(t) = M( h_v^(t-1),           # message function
                  h_vw,
                  sum_{u in N(v) not w} h_uw^(t-1) )  # neighbours except w

  h_vw^(t) = U( h_vw^(0), m_vw^(t) )  # update function (GRU-like)

Readout:
  h_mol = R( sum_v h_v^(D) )          # atom-level aggregation (mean/sum)

Feed-Forward Network (FFN):
  y_hat = FFN( h_mol )                # target-specific head(s)

For multi-task learning, each target becomes one output node.
Binary cross-entropy loss with class imbalance correction.

In MIPTD we train one binary classification head per candidate target:
  label = 1  if pChEMBL ≥ 6 (IC50 ≤ 1 µM, binding confirmed)
  label = 0  otherwise

The model produces P(active | molecule, target) for the query compound,
which is used as the final priority score.
"""

from __future__ import annotations

import os
import sys
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any

from config import (
    CHEMPROP_CONFIG, ACTIVITY_PCHEMBL_CUTOFF,
    DIRS, logger, build_session, safe_get,
)


# ─────────────────────────────────────────────
# Chemprop CLI availability
# ─────────────────────────────────────────────
def _chemprop_available() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-m", "chemprop", "--help"],
            capture_output=True, timeout=15,
        )
        return r.returncode == 0
    except Exception:
        pass
    # Try direct chemprop_train command
    try:
        r = subprocess.run(["chemprop_train", "--help"],
                           capture_output=True, timeout=15)
        return r.returncode == 0
    except Exception:
        return False


_HAS_CHEMPROP = _chemprop_available()

if not _HAS_CHEMPROP:
    logger.warning("[Stage 4] Chemprop not installed. "
                   "Install via: pip install chemprop  "
                   "Fallback scoring will be used.")


# ─────────────────────────────────────────────
# ChEMBL Training Data Fetcher
# ─────────────────────────────────────────────
def fetch_training_data_for_target(
    gene_symbol: str,
    pchembl_cutoff: float = ACTIVITY_PCHEMBL_CUTOFF,
    max_records: int = 5000,
) -> List[Dict]:
    """
    Fetch SMILES + binary activity label from ChEMBL for a given target.

    Query:
      /activity?target_gene_symbol=GENE
               &pchembl_value__isnull=false
               &target_organism=Homo+sapiens
               &assay_type__in=B,F
               &limit=1000&offset=…

    Label rule:
      positive (1): pChEMBL ≥ cutoff AND relation ∈ {=, <, <=}
      negative (0): pChEMBL < cutoff
    """
    api     = "https://www.ebi.ac.uk/chembl/api/data"
    session = build_session()
    records: List[Dict] = []
    offset  = 0
    limit   = 1000

    while len(records) < max_records:
        url = (f"{api}/activity?target_gene_symbol={gene_symbol}"
               f"&pchembl_value__isnull=false"
               f"&target_organism=Homo+sapiens"
               f"&assay_type__in=B,F"
               f"&format=json&limit={limit}&offset={offset}")
        resp = safe_get(session, url)
        if not resp:
            break
        try:
            payload    = resp.json()
            activities = payload.get("activities", {}).get("activities", [])
        except (ValueError, KeyError):
            break

        if not activities:
            break

        for act in activities:
            smiles  = act.get("canonical_smiles")
            pchembl = act.get("pchembl_value")
            if not smiles or pchembl is None:
                continue
            try:
                pchembl_f = float(pchembl)
            except (TypeError, ValueError):
                continue
            relation = act.get("standard_relation", "=")
            label = int(pchembl_f >= pchembl_cutoff and relation in {"=", "<", "<="})
            records.append({"smiles": smiles, "label": label,
                            "pchembl": pchembl_f, "gene": gene_symbol})

        total = payload.get("activities", {}).get("page_meta", {}).get("total_count", 0)
        offset += limit
        if offset >= total:
            break

        import time; time.sleep(0.5)

    logger.info(f"[ChEMBL] {gene_symbol}: {len(records)} records "
                f"({sum(r['label'] for r in records)} positives)")
    return records


def build_training_csvs(
    candidate_genes: List[str],
    training_dir: Path,
    min_actives: int = 10,
    min_inactives: int = 10,
    ckpt = None,
) -> Dict[str, Path]:
    """
    Build per-target training CSV files.
    Each CSV has columns: smiles, {gene_symbol}
    (Chemprop multi-task format: separate columns for each task)

    Returns dict: gene → Path to CSV
    """
    training_dir.mkdir(parents=True, exist_ok=True)
    gene_csvs: Dict[str, Path] = {}

    for gene in candidate_genes:
        ckpt_key = f"stage4_train_{gene}"
        csv_path  = training_dir / f"{gene}_train.csv"

        if ckpt and ckpt.done(ckpt_key):
            if csv_path.exists():
                gene_csvs[gene] = csv_path
                logger.info(f"[Stage 4] {gene} training data from checkpoint")
                continue

        records = fetch_training_data_for_target(gene)
        actives   = [r for r in records if r["label"] == 1]
        inactives = [r for r in records if r["label"] == 0]

        if len(actives) < min_actives or len(inactives) < min_inactives:
            logger.warning(f"[Stage 4] {gene}: insufficient data "
                           f"(actives={len(actives)}, inactives={len(inactives)}) – skip")
            continue

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["smiles", gene])
            writer.writeheader()
            for r in records:
                writer.writerow({"smiles": r["smiles"], gene: r["label"]})

        if ckpt:
            ckpt.set(ckpt_key, str(csv_path))
        gene_csvs[gene] = csv_path
        logger.info(f"[Stage 4] {gene}: {len(records)} samples written to {csv_path}")

    return gene_csvs


# ─────────────────────────────────────────────
# Multi-Task Chemprop Training
# ─────────────────────────────────────────────
def merge_to_multitask_csv(
    gene_csvs: Dict[str, Path],
    output_path: Path,
) -> Optional[Path]:
    """
    Merge individual per-gene CSVs into a single multi-task training file.
    Columns: smiles, gene1, gene2, …, geneN
    Missing values → empty string (Chemprop treats as missing).

    Merge strategy:
      1. Build per-SMILES label dict for each gene.
      2. Union all SMILES.
      3. Write full matrix (NaN for missing gene-compound pairs).
    """
    import pandas as pd

    dfs: List[Any] = []
    for gene, path in gene_csvs.items():
        try:
            df = pd.read_csv(path, usecols=["smiles", gene])
            df = df.drop_duplicates(subset="smiles")
            dfs.append(df)
        except Exception as e:
            logger.warning(f"[Stage 4] Cannot read {path}: {e}")

    if not dfs:
        return None

    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(merged, df, on="smiles", how="outer")

    merged.to_csv(output_path, index=False)
    logger.info(f"[Stage 4] Multi-task CSV: {merged.shape[0]} compounds × "
                f"{merged.shape[1]-1} targets → {output_path}")
    return output_path


def train_chemprop(
    train_csv: Path,
    model_dir: Path,
    config: Optional[Dict] = None,
    ckpt = None,
) -> bool:
    """
    Launch chemprop_train via subprocess with full D-MPNN configuration.

    Key hyperparameters (from CHEMPROP_CONFIG):
      --hidden_size       : MPNN hidden dimension
      --depth             : number of message-passing iterations
      --dropout           : regularisation
      --ffn_num_layers    : depth of the feed-forward head
      --epochs            : training epochs
      --batch_size        : mini-batch size
      --init_lr / max_lr / final_lr : learning rate schedule (warmup + cosine)
    """
    ckpt_key = "stage4_model_trained"
    if ckpt and ckpt.done(ckpt_key):
        logger.info("[Stage 4] Model already trained (checkpoint)")
        return True

    if not _HAS_CHEMPROP:
        logger.error("[Stage 4] Chemprop not available – cannot train")
        return False

    cfg = {**CHEMPROP_CONFIG, **(config or {})}
    model_dir.mkdir(parents=True, exist_ok=True)

    # Determine number of tasks
    import pandas as pd
    try:
        df       = pd.read_csv(train_csv, nrows=1)
        n_tasks  = len(df.columns) - 1   # subtract smiles column
    except Exception:
        n_tasks = 1

    cmd = [
        sys.executable, "-m", "chemprop", "train",
        "--data_path",       str(train_csv),
        "--dataset_type",    cfg["dataset_type"],
        "--save_dir",        str(model_dir),
        "--hidden_size",     str(cfg["hidden_size"]),
        "--depth",           str(cfg["depth"]),
        "--dropout",         str(cfg["dropout"]),
        "--ffn_num_layers",  str(cfg["ffn_num_layers"]),
        "--ffn_hidden_size", str(cfg["ffn_hidden_size"]),
        "--epochs",          str(cfg["epochs"]),
        "--batch_size",      str(cfg["batch_size"]),
        "--init_lr",         str(cfg["init_lr"]),
        "--max_lr",          str(cfg["max_lr"]),
        "--final_lr",        str(cfg["final_lr"]),
        "--warmup_epochs",   str(cfg["warmup_epochs"]),
        "--metric",          cfg["metric"],
        "--aggregation",     cfg["aggregation"],
        "--activation",      cfg["activation"],
        "--num_tasks",       str(n_tasks),
        "--split_type",      "random",
        "--split_sizes",     "0.8", "0.1", "0.1",
        "--seed",            "42",
        "--quiet",
    ]

    if cfg.get("atom_messages"):
        cmd.append("--atom_messages")

    logger.info(f"[Stage 4] Training Chemprop D-MPNN: {n_tasks} tasks, "
                f"depth={cfg['depth']}, hidden={cfg['hidden_size']}, "
                f"epochs={cfg['epochs']}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=7200,
        )
        if result.returncode != 0:
            logger.error(f"[Stage 4] Chemprop training failed:\n{result.stderr[-3000:]}")
            return False
        logger.info("[Stage 4] Training complete")
        if ckpt:
            ckpt.set(ckpt_key, str(model_dir))
        return True
    except subprocess.TimeoutExpired:
        logger.error("[Stage 4] Training timed out (2 h)")
        return False


# ─────────────────────────────────────────────
# Prediction (Scoring)
# ─────────────────────────────────────────────
def predict_chemprop(
    smiles: str,
    model_dir: Path,
    target_genes: List[str],
    output_dir: Path,
) -> Dict[str, float]:
    """
    Run chemprop_predict on the query compound SMILES.
    Returns dict: gene_symbol → predicted_probability (0–1)
    """
    if not _HAS_CHEMPROP:
        logger.warning("[Stage 4] Chemprop unavailable – returning fallback scores")
        return {}

    # Write query SMILES to temp CSV
    query_csv  = output_dir / "query.csv"
    pred_csv   = output_dir / "predictions.csv"
    query_csv.write_text("smiles\n" + smiles + "\n", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "chemprop", "predict",
        "--test_path",  str(query_csv),
        "--checkpoint_dir", str(model_dir),
        "--preds_path", str(pred_csv),
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            logger.error(f"[Stage 4] Prediction failed:\n{result.stderr[-2000:]}")
            return {}
    except subprocess.TimeoutExpired:
        logger.error("[Stage 4] Prediction timed out")
        return {}

    # Parse predictions CSV
    scores: Dict[str, float] = {}
    try:
        import pandas as pd
        pred_df = pd.read_csv(pred_csv)
        for gene in target_genes:
            if gene in pred_df.columns:
                scores[gene] = float(pred_df[gene].iloc[0])
    except Exception as e:
        logger.error(f"[Stage 4] Prediction parse error: {e}")

    return scores


# ─────────────────────────────────────────────
# Fallback Scorer (when Chemprop unavailable)
# ─────────────────────────────────────────────
def fallback_score(merged_targets: List[Dict]) -> List[Dict]:
    """
    When Chemprop is unavailable, use composite_score + pchembl_max
    to produce a final_score.

    final_score = 0.6 * composite_score
               + 0.3 * pchembl_normalised (pChEMBL / 12)
               + 0.1 * disease_relevance_normalised
    """
    max_disease = max((r.get("disease_relevance", 0) for r in merged_targets), default=1) or 1

    for rec in merged_targets:
        pchembl_n = min((rec.get("pchembl_max") or 0) / 12.0, 1.0)
        disease_n = rec.get("disease_relevance", 0) / max_disease
        rec["final_score"] = round(
            0.6 * rec.get("composite_score", 0)
            + 0.3 * pchembl_n
            + 0.1 * disease_n,
            4,
        )
        rec["scoring_method"] = "fallback"

    merged_targets.sort(key=lambda x: x["final_score"], reverse=True)
    return merged_targets


# ─────────────────────────────────────────────
# Full Stage 4 Entry Point
# ─────────────────────────────────────────────
def run_stage4(
    smiles: str,
    filtered_targets: List[Dict],
    output_dir: str,
    ckpt = None,
    retrain: bool = False,
    max_targets_to_train: int = 50,
) -> List[Dict]:
    """
    Full Chemprop D-MPNN priority ranking pipeline.

    Steps:
    1. Select top candidate targets for training (by composite_score).
    2. Fetch ChEMBL training data for each target.
    3. Merge into multi-task training CSV.
    4. Train D-MPNN (or load checkpoint).
    5. Predict activity probability for query SMILES.
    6. Merge prediction scores back into target list.
    7. Compute final_score = α·P_chemprop + β·composite + γ·disease.
    8. Sort and return ranked target list.
    """
    out_dir      = Path(output_dir)
    model_dir    = DIRS["models"] / f"model_{out_dir.name}"
    training_dir = DIRS["training"]

    if not filtered_targets:
        logger.warning("[Stage 4] No targets to rank")
        return []

    if not smiles:
        logger.warning("[Stage 4] No SMILES – using fallback scorer")
        return fallback_score(filtered_targets)

    # Select top candidates for Chemprop
    candidates = sorted(filtered_targets,
                        key=lambda x: x.get("composite_score", 0), reverse=True)
    candidates = candidates[:max_targets_to_train]
    gene_list  = [r["gene_symbol"] for r in candidates]

    logger.info(f"[Stage 4] Training on {len(gene_list)} targets")

    # ── Build training data ───────────────────────────────────────────────
    ckpt_key = "stage4_train_csvs"
    if ckpt and ckpt.done(ckpt_key) and not retrain:
        gene_csv_raw = ckpt.get(ckpt_key)
        gene_csvs    = {g: Path(p) for g, p in gene_csv_raw.items() if Path(p).exists()}
        logger.info(f"[Stage 4] {len(gene_csvs)} training CSVs from checkpoint")
    else:
        gene_csvs = build_training_csvs(gene_list, training_dir, ckpt=ckpt)
        if ckpt:
            ckpt.set(ckpt_key, {g: str(p) for g, p in gene_csvs.items()})

    if not gene_csvs:
        logger.warning("[Stage 4] No training data obtained – fallback scoring")
        return fallback_score(filtered_targets)

    # ── Multi-task CSV ────────────────────────────────────────────────────
    multitask_csv = training_dir / f"multitask_{out_dir.name}.csv"
    if not multitask_csv.exists() or retrain:
        multitask_csv = merge_to_multitask_csv(gene_csvs, multitask_csv)

    if multitask_csv is None:
        return fallback_score(filtered_targets)

    # ── Train ─────────────────────────────────────────────────────────────
    trained = train_chemprop(multitask_csv, model_dir, ckpt=ckpt)
    if not trained:
        return fallback_score(filtered_targets)

    # ── Predict ───────────────────────────────────────────────────────────
    trained_genes = list(gene_csvs.keys())
    pred_scores   = predict_chemprop(smiles, model_dir, trained_genes, out_dir)

    if not pred_scores:
        return fallback_score(filtered_targets)

    # ── Merge scores & compute final_score ───────────────────────────────
    # α=0.50 Chemprop P(active)  β=0.30 composite  γ=0.20 disease
    alpha, beta, gamma = 0.50, 0.30, 0.20
    max_disease = max((r.get("disease_relevance", 0) for r in filtered_targets), default=1) or 1

    for rec in filtered_targets:
        g           = rec["gene_symbol"]
        p_chemprop  = pred_scores.get(g, None)
        composite   = rec.get("composite_score", 0)
        disease_n   = rec.get("disease_relevance", 0) / max_disease

        if p_chemprop is not None:
            rec["chemprop_prob"]   = round(p_chemprop, 4)
            rec["final_score"]     = round(alpha * p_chemprop +
                                           beta  * composite  +
                                           gamma * disease_n, 4)
            rec["scoring_method"]  = "D-MPNN"
        else:
            pchembl_n = min((rec.get("pchembl_max") or 0) / 12.0, 1.0)
            rec["chemprop_prob"]  = None
            rec["final_score"]    = round(0.6 * composite +
                                          0.3 * pchembl_n  +
                                          0.1 * disease_n, 4)
            rec["scoring_method"] = "fallback"

    filtered_targets.sort(key=lambda x: x["final_score"], reverse=True)

    # Assign rank
    for i, rec in enumerate(filtered_targets, start=1):
        rec["rank"] = i

    logger.info(f"[Stage 4] Top-5 targets: "
                + ", ".join(f"{r['gene_symbol']}({r['final_score']:.3f})"
                            for r in filtered_targets[:5]))
    return filtered_targets
