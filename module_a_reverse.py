"""
MIPTD Module A – Reverse Discovery
====================================
Two reverse-direction entry points:

  A1. Target → Compounds
      Input : gene symbol (e.g. "EGFR")
      Source: ChEMBL bioactivity API (full pagination)
              BindingDB REST
              Open Targets drug list
      Output: list of CompoundRecord (SMILES, activity, metadata)

  A2. Disease → Core Targets → Compounds
      Input : disease name (e.g. "breast cancer")
      Sources:
        - Open Targets /disease search  (association scores)
        - DisGeNET REST API             (gene-disease evidence)
        - OMIM concept search           (if available)
        - ChEMBL indication endpoint    (approved drugs)
      Pipeline:
        Disease → [target list + scores]
               → Core target selection (PageRank on PPI network)
               → Per-target compound collection (A1)
               → ADMET / QED / PAINS filter (module B)
               → Ranked compound output

All results checkpointed per-gene to allow resume.
"""
from __future__ import annotations

import time
import random
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    ACTIVITY_PCHEMBL_CUTOFF, ACTIVITY_RELATION_OK,
    MAX_RETRIES, RETRY_BACKOFF, RETRY_MAX_WAIT,
    logger,
)

# ─────────────────────────────────────────────
# Shared session / rate limiter helpers
# ─────────────────────────────────────────────
from stage2_targets import RateLimiter, _make_session, _get, _post

_RL = {
    "chembl":      RateLimiter(rate=2.0, burst=4),
    "bindingdb":   RateLimiter(rate=1.0, burst=2),
    "opentargets": RateLimiter(rate=3.0, burst=5),
    "disgenet":    RateLimiter(rate=1.0, burst=2),
    "uniprot":     RateLimiter(rate=3.0, burst=5),
}


# ══════════════════════════════════════════════
# Data Models
# ══════════════════════════════════════════════
@dataclass
class CompoundRecord:
    smiles:         str
    molecule_id:    str             = ""   # ChEMBL / BindingDB ID
    name:           str             = ""
    inchikey:       Optional[str]   = None
    source:         str             = ""
    target_gene:    str             = ""
    activity_type:  str             = ""   # IC50, Ki, Kd …
    activity_value: Optional[float] = None # nM
    pchembl:        Optional[float] = None
    mw:             Optional[float] = None
    xlogp:          Optional[float] = None
    # filled later by ADMET module
    admet_pass:     Optional[bool]  = None
    qed:            Optional[float] = None
    pains_alert:    Optional[bool]  = None
    final_rank:     Optional[int]   = None

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "CompoundRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class DiseaseTargetRecord:
    gene_symbol:    str
    uniprot_id:     Optional[str]   = None
    protein_name:   Optional[str]   = None
    disease_score:  float           = 0.0   # association confidence
    source:         str             = ""
    evidence_count: int             = 0
    pagerank:       float           = 0.0   # network centrality
    is_core:        bool            = False


# ══════════════════════════════════════════════
# A1 – Target → Compounds  (ChEMBL full-page)
# ══════════════════════════════════════════════
def target_to_compounds_chembl(
    gene_symbol: str,
    pchembl_cutoff: float = ACTIVITY_PCHEMBL_CUTOFF,
    max_compounds: int    = 500,
) -> List[CompoundRecord]:
    """
    ChEMBL REST:  /activity?target_gene_symbol=GENE&…
    Full pagination, returns CompoundRecord list.
    Only canonical SMILES with valid pChEMBL retained.
    """
    src   = "ChEMBL"
    api   = "https://www.ebi.ac.uk/chembl/api/data"
    sess  = _make_session(src, {"Accept": "application/json"})
    rl    = _RL["chembl"]
    records: List[CompoundRecord] = []
    seen_smiles = set()

    offset, limit = 0, 1000
    while len(records) < max_compounds:
        resp = _get(sess, f"{api}/activity.json", rl, params={
            "target_gene_symbol":  gene_symbol,
            "pchembl_value__gte":  pchembl_cutoff,
            "target_organism":     "Homo sapiens",
            "assay_type__in":      "B,F",
            "target_type":         "SINGLE PROTEIN",
            "limit":               limit,
            "offset":              offset,
        })
        if not resp:
            break
        try:
            payload    = resp.json()
            activities = payload.get("activities", [])
            total      = payload.get("page_meta", {}).get("total_count", 0)
        except (ValueError, KeyError):
            break

        for act in activities:
            smiles = act.get("canonical_smiles", "")
            if not smiles or smiles in seen_smiles:
                continue
            if act.get("standard_relation", "=") not in ACTIVITY_RELATION_OK:
                continue
            pchembl = act.get("pchembl_value")
            if pchembl is None:
                continue
            seen_smiles.add(smiles)
            records.append(CompoundRecord(
                smiles         = smiles,
                molecule_id    = act.get("molecule_chembl_id", ""),
                name           = act.get("molecule_pref_name", "") or "",
                inchikey       = act.get("standard_inchi_key", ""),
                source         = src,
                target_gene    = gene_symbol,
                activity_type  = act.get("standard_type", ""),
                activity_value = act.get("standard_value"),
                pchembl        = float(pchembl),
                mw             = act.get("mw_freebase"),
                xlogp          = act.get("cx_logp"),
            ))

        offset += limit
        if offset >= total:
            break

    logger.info(f"[A1-ChEMBL] {gene_symbol}: {len(records)} compounds")
    return records


def target_to_compounds_bindingdb(
    gene_symbol: str,
    ki_cutoff_nm: float = 1000.0,
    max_compounds: int  = 200,
) -> List[CompoundRecord]:
    """BindingDB target-centric lookup via gene name."""
    src  = "BindingDB"
    sess = _make_session(src)
    rl   = _RL["bindingdb"]
    url  = "https://bindingdb.org/axis2/services/BDBService/getLigandsByGene"
    resp = _get(sess, url, rl, params={"gene": gene_symbol, "response": "json"})
    if not resp:
        return []

    records: List[CompoundRecord] = []
    seen = set()
    try:
        root = resp.json()
        affs = root.get("getLigandsByGene", {}).get("affinities", [])
        if isinstance(affs, dict):
            affs = [affs]
        for aff in affs[:max_compounds]:
            smiles = aff.get("smiles", "").strip()
            if not smiles or smiles in seen:
                continue
            ki_raw = aff.get("ki_nm") or aff.get("ic50_nm") or aff.get("kd_nm")
            try:
                ki_val = float(ki_raw) if ki_raw else None
            except (TypeError, ValueError):
                ki_val = None
            if ki_val and ki_val > ki_cutoff_nm:
                continue
            seen.add(smiles)
            records.append(CompoundRecord(
                smiles         = smiles,
                molecule_id    = str(aff.get("monomerid", "")),
                name           = aff.get("ligand_name", "") or "",
                source         = src,
                target_gene    = gene_symbol,
                activity_type  = "Ki" if aff.get("ki_nm") else "IC50",
                activity_value = ki_val,
            ))
    except Exception as e:
        logger.error(f"[A1-BindingDB] {gene_symbol}: {e}")

    logger.info(f"[A1-BindingDB] {gene_symbol}: {len(records)} compounds")
    return records


def target_to_compounds_opentargets(gene_symbol: str) -> List[CompoundRecord]:
    """Open Targets: drugs linked to a target."""
    _OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"
    _QUERY  = """
    query TargetDrugs($symbol: String!) {
      target(ensemblId: $symbol) {
        id
        knownDrugs {
          rows {
            drug {
              id
              name
              canonicalSmiles
              maximumClinicalTrialPhase
            }
            mechanismOfAction
            phase
          }
        }
      }
    }
    """
    # First resolve gene symbol → Ensembl ID
    ENS_QUERY = """
    query GeneSearch($q: String!) {
      search(queryString: $q, entityNames: ["target"]) {
        hits {
          id
          entity
          object {
            ... on Target {
              id
              approvedSymbol
            }
          }
        }
      }
    }
    """
    src  = "OpenTargets"
    sess = _make_session(src, {"Content-Type": "application/json"})
    rl   = _RL["opentargets"]

    # Resolve ensembl
    resp = _post(sess, _OT_URL, rl,
                 json_body={"query": ENS_QUERY,
                            "variables": {"q": gene_symbol}})
    if not resp:
        return []
    ens_id = None
    try:
        hits = resp.json()["data"]["search"]["hits"]
        for h in hits:
            if h.get("object", {}).get("approvedSymbol", "").upper() == gene_symbol.upper():
                ens_id = h["id"]
                break
    except Exception:
        pass
    if not ens_id:
        return []

    resp2 = _post(sess, _OT_URL, rl,
                  json_body={"query": _QUERY,
                             "variables": {"symbol": ens_id}})
    if not resp2:
        return []

    records: List[CompoundRecord] = []
    try:
        rows = (resp2.json()["data"]["target"]["knownDrugs"]["rows"] or [])
        for row in rows:
            drug   = row.get("drug", {})
            smiles = drug.get("canonicalSmiles", "")
            if not smiles:
                continue
            records.append(CompoundRecord(
                smiles      = smiles,
                molecule_id = drug.get("id", ""),
                name        = drug.get("name", ""),
                source      = src,
                target_gene = gene_symbol,
                activity_type = row.get("mechanismOfAction", ""),
            ))
    except Exception as e:
        logger.error(f"[A1-OT] {gene_symbol}: {e}")

    logger.info(f"[A1-OT] {gene_symbol}: {len(records)} compounds")
    return records


def collect_compounds_for_target(
    gene_symbol: str,
    ckpt        = None,
    max_per_src: int = 500,
) -> List[CompoundRecord]:
    """Aggregate from all sources, checkpoint per-gene."""
    ck = f"moduleA_target_{gene_symbol}"
    if ckpt and ckpt.done(ck):
        return [CompoundRecord.from_dict(d) for d in ckpt.get(ck)]

    all_recs: List[CompoundRecord] = []
    for fn, kwargs in [
        (target_to_compounds_chembl,     {"gene_symbol": gene_symbol, "max_compounds": max_per_src}),
        (target_to_compounds_bindingdb,  {"gene_symbol": gene_symbol}),
        (target_to_compounds_opentargets,{"gene_symbol": gene_symbol}),
    ]:
        try:
            all_recs.extend(fn(**kwargs))
        except Exception as e:
            logger.error(f"[ModuleA] {fn.__name__} failed for {gene_symbol}: {e}")

    # Deduplicate by SMILES
    seen, deduped = set(), []
    for r in all_recs:
        if r.smiles not in seen:
            seen.add(r.smiles)
            deduped.append(r)

    if ckpt:
        ckpt.set(ck, [r.to_dict() for r in deduped])
    logger.info(f"[ModuleA] {gene_symbol}: {len(deduped)} unique compounds")
    return deduped


# ══════════════════════════════════════════════
# A2 – Disease → Core Targets
# ══════════════════════════════════════════════
_OT_DISEASE_QUERY = """
query DiseaseTargets($efoId: String!, $size: Int!) {
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(page: {index: 0, size: $size}) {
      rows {
        target {
          id
          approvedSymbol
          approvedName
        }
        score
        datatypeScores {
          id
          score
        }
      }
    }
  }
}
"""

_OT_DISEASE_SEARCH = """
query DiseaseSearch($q: String!) {
  search(queryString: $q, entityNames: ["disease"]) {
    hits {
      id
      name
      entity
    }
  }
}
"""


def disease_to_targets_opentargets(
    disease_name: str,
    max_targets: int = 200,
) -> List[DiseaseTargetRecord]:
    """
    Open Targets: disease name → EFO ID → associated targets with scores.
    Returns sorted by association score (descending).
    """
    src  = "OpenTargets"
    sess = _make_session(src, {"Content-Type": "application/json"})
    rl   = _RL["opentargets"]

    # Step 1: disease name → EFO ID
    resp = _post(sess, "https://api.platform.opentargets.org/api/v4/graphql",
                 rl, json_body={"query": _OT_DISEASE_SEARCH,
                                "variables": {"q": disease_name}})
    if not resp:
        return []
    efo_id = None
    try:
        for h in resp.json()["data"]["search"]["hits"]:
            if h.get("entity") == "disease":
                efo_id = h["id"]
                break
    except Exception:
        pass
    if not efo_id:
        logger.warning(f"[A2-OT] Cannot resolve disease: {disease_name}")
        return []

    # Step 2: EFO ID → targets
    resp2 = _post(sess, "https://api.platform.opentargets.org/api/v4/graphql",
                  rl, json_body={"query": _OT_DISEASE_QUERY,
                                 "variables": {"efoId": efo_id, "size": max_targets}})
    if not resp2:
        return []

    records: List[DiseaseTargetRecord] = []
    try:
        rows = (resp2.json()["data"]["disease"]["associatedTargets"]["rows"] or [])
        for row in rows:
            tgt = row.get("target", {})
            sym = tgt.get("approvedSymbol", "")
            if sym:
                records.append(DiseaseTargetRecord(
                    gene_symbol   = sym,
                    uniprot_id    = tgt.get("id"),
                    protein_name  = tgt.get("approvedName", ""),
                    disease_score = float(row.get("score", 0)),
                    source        = src,
                ))
    except Exception as e:
        logger.error(f"[A2-OT] {disease_name}: {e}")

    logger.info(f"[A2-OT] {disease_name} ({efo_id}): {len(records)} targets")
    return records


def disease_to_targets_disgenet(disease_name: str,
                                 max_targets: int = 200) -> List[DiseaseTargetRecord]:
    """
    DisGeNET REST API  https://www.disgenet.org/api/
    gene-disease associations with evidence scores.
    """
    src  = "DisGeNET"
    sess = _make_session(src, {"Accept": "application/json"})
    rl   = _RL.get("disgenet", RateLimiter(1.0, 2))

    # Search for disease
    resp = _get(sess, "https://www.disgenet.org/api/disease/search", rl,
                params={"q": disease_name, "limit": 5})
    if not resp:
        return []

    disease_id = None
    try:
        results = resp.json()
        if results:
            disease_id = results[0].get("diseaseId") or results[0].get("disease_id")
    except Exception:
        pass
    if not disease_id:
        return []

    # Get gene associations
    resp2 = _get(sess,
                 f"https://www.disgenet.org/api/gda/disease/{disease_id}",
                 rl, params={"limit": max_targets, "min_score": 0.1})
    if not resp2:
        return []

    records: List[DiseaseTargetRecord] = []
    try:
        for r in resp2.json():
            sym = r.get("gene_symbol", "")
            if sym:
                records.append(DiseaseTargetRecord(
                    gene_symbol    = sym,
                    disease_score  = float(r.get("score", 0)),
                    source         = src,
                    evidence_count = int(r.get("nof_pmids", 0)),
                ))
    except Exception as e:
        logger.error(f"[A2-DisGeNET] {disease_name}: {e}")

    logger.info(f"[A2-DisGeNET] {disease_name}: {len(records)} targets")
    return records


def select_core_targets(
    all_targets: List[DiseaseTargetRecord],
    top_n: int = 30,
) -> List[DiseaseTargetRecord]:
    """
    Core target selection via PageRank on STRING PPI sub-network.

    Algorithm:
    1. Collect gene list.
    2. Query STRING /network for PPI edges among these genes.
    3. Build networkx DiGraph with edge weights = combined_score.
    4. Run nx.pagerank(G, alpha=0.85).
    5. final_score = 0.5 * disease_score_norm + 0.5 * pagerank_norm
    6. Return top_n targets.
    """
    import networkx as nx

    if not all_targets:
        return []

    genes  = [t.gene_symbol for t in all_targets]
    gene_set = set(genes)

    # Query STRING PPI
    try:
        sess = _make_session("STRING")
        rl   = RateLimiter(1.0, 2)
        gene_str = "%0d".join(genes[:200])
        resp = _get(sess, "https://string-db.org/api/json/network", rl,
                    params={"identifiers": gene_str, "species": 9606,
                            "required_score": 400, "caller_identity": "MIPTD"})
        ppi_edges = resp.json() if resp else []
    except Exception:
        ppi_edges = []

    G = nx.DiGraph()
    for gene in genes:
        G.add_node(gene)

    for edge in ppi_edges:
        a = edge.get("preferredName_A", "")
        b = edge.get("preferredName_B", "")
        w = float(edge.get("score", 400)) / 1000.0
        if a in gene_set and b in gene_set:
            G.add_edge(a, b, weight=w)
            G.add_edge(b, a, weight=w)

    # PageRank with damping=0.85
    try:
        pr = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=200)
    except nx.PowerIterationFailedConvergence:
        pr = nx.pagerank(G, alpha=0.85, weight="weight", max_iter=1000, tol=1e-4)

    # Normalise scores
    max_ds = max((t.disease_score for t in all_targets), default=1) or 1
    max_pr = max(pr.values(), default=1) or 1

    gene_map = {t.gene_symbol: t for t in all_targets}
    for gene, rank_val in pr.items():
        if gene in gene_map:
            gene_map[gene].pagerank = rank_val

    # Compute final score and mark core
    for t in all_targets:
        ds_n = t.disease_score / max_ds
        pr_n = t.pagerank / max_pr
        t.disease_score = round(0.5 * ds_n + 0.5 * pr_n, 4)

    all_targets.sort(key=lambda x: x.disease_score, reverse=True)
    for i, t in enumerate(all_targets):
        t.is_core = (i < top_n)

    logger.info(f"[ModuleA] Core targets selected: {top_n} "
                f"(PPI edges used: {G.number_of_edges()})")
    return all_targets


def disease_to_compounds(
    disease_name: str,
    ckpt         = None,
    max_targets: int  = 30,
    max_compounds_per_target: int = 300,
    max_workers: int  = 4,
) -> Tuple[List[DiseaseTargetRecord], List[CompoundRecord]]:
    """
    Full pipeline: disease name → core targets → compounds.

    Returns (target_list, compound_list)
    """
    logger.info(f"[ModuleA] Disease pipeline: '{disease_name}'")

    # ── Collect disease-gene associations ─────────────────────────────
    ck_tgt = f"moduleA_disease_targets_{disease_name.replace(' ','_')}"
    if ckpt and ckpt.done(ck_tgt):
        raw = ckpt.get(ck_tgt)
        all_targets = [DiseaseTargetRecord(**r) for r in raw]
        logger.info(f"[ModuleA] {len(all_targets)} targets from checkpoint")
    else:
        t_ot = disease_to_targets_opentargets(disease_name, max_targets * 3)
        t_dg = disease_to_targets_disgenet(disease_name, max_targets * 3)

        # Merge two sources
        tgt_map: Dict[str, DiseaseTargetRecord] = {}
        for t in t_ot + t_dg:
            g = t.gene_symbol.upper()
            if g not in tgt_map:
                tgt_map[g] = t
            else:
                tgt_map[g].disease_score = max(tgt_map[g].disease_score,
                                                t.disease_score)
                tgt_map[g].evidence_count += t.evidence_count

        all_targets = list(tgt_map.values())
        if ckpt:
            ckpt.set(ck_tgt, [asdict(t) for t in all_targets])

    # ── PageRank core selection ────────────────────────────────────────
    all_targets = select_core_targets(all_targets, top_n=max_targets)
    core_genes  = [t.gene_symbol for t in all_targets if t.is_core]

    # ── Collect compounds per core target (parallel) ──────────────────
    all_compounds: List[CompoundRecord] = []

    def _get_cmpds(gene):
        return collect_compounds_for_target(
            gene, ckpt=ckpt, max_per_src=max_compounds_per_target)

    with ThreadPoolExecutor(max_workers=max_workers,
                            thread_name_prefix="revdisc") as pool:
        futs = {pool.submit(_get_cmpds, g): g for g in core_genes}
        for f in as_completed(futs):
            recs = f.result()
            all_compounds.extend(recs)

    # Deduplicate by SMILES
    seen, deduped = set(), []
    for r in all_compounds:
        if r.smiles not in seen:
            seen.add(r.smiles)
            deduped.append(r)

    logger.info(f"[ModuleA] Disease '{disease_name}': "
                f"{len(core_genes)} core targets, "
                f"{len(deduped)} unique compounds")
    return all_targets, deduped
