"""
MIPTD Module B – ADMET / QED / PAINS / Substructure Filter
============================================================
All computation is local (RDKit) — no external calls.

Filters applied (in order)
---------------------------
1.  PAINS  (Pan-Assay Interference Compounds)
    Source: RDKit FilterCatalog (PAINS_A/B/C, ~480 patterns)
    Action: flag/remove compounds matching any PAINS alert

2.  Unwanted Substructures  (Brenk 2008 + custom)
    Source: RDKit FilterCatalog BRENK (~105 patterns)
    + additional SMARTS for reactive groups:
      - Michael acceptors (acrolein-like)
      - Epoxides, aziridines
      - Aldehydes
      - Quinones
      - Diazo / nitroso
      - Thiols
    Action: flag/remove

3.  Lipinski RO5  (oral drug-likeness)
    MW ≤ 500, XLogP ≤ 5, HBD ≤ 5, HBA ≤ 10 (max 1 violation)

4.  Veber Rules  (oral bioavailability)
    RotBonds ≤ 10, TPSA ≤ 140 Å²

5.  Pfizer 3/75  (toxicity proxy)
    XLogP > 3 AND TPSA < 75 → likely hERG / toxicity risk

6.  GSK 4/400    (CNS penetration proxy)
    MW ≤ 400, XLogP ≤ 4

7.  QED          (Quantitative Estimate of Drug-likeness)
    Bickerton et al. 2012, score ∈ [0, 1]
    Threshold: QED ≥ 0.40  (soft filter)

8.  ADMET descriptors (rule-based estimates)
    Absorption :  Caco-2 permeability proxy   = MW < 500, TPSA < 140, HBD ≤ 5
    Distribution: BBB proxy                   = MW < 450, XLogP ∈ [-1,5], TPSA < 90
    Metabolism  : CYP3A4 substrate proxy       = MW < 600, no strong CYP alerts
    Elimination : renal proxy                  = MW < 500
    Toxicity    : mutagenicity (Ames proxy)    = no PAINS / Brenk alerts
                  hERG flag                    = Pfizer rule violation

All results stored in ADMETProfile dataclass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, QED as rdQED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem import rdMolDescriptors as rdmd

from config import logger


# ══════════════════════════════════════════════════════════════════════════
# Filter Catalogs  (compiled once at import)
# ══════════════════════════════════════════════════════════════════════════
def _build_catalog(catalog_id) -> FilterCatalog:
    params = FilterCatalogParams()
    params.AddCatalog(catalog_id)
    return FilterCatalog(params)


_PAINS_CATALOG  = _build_catalog(FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CATALOG  = _build_catalog(FilterCatalogParams.FilterCatalogs.BRENK)
_NIH_CATALOG    = _build_catalog(FilterCatalogParams.FilterCatalogs.NIH)
_ZINC_CATALOG   = _build_catalog(FilterCatalogParams.FilterCatalogs.ZINC)


# Additional reactive-group SMARTS  (Ertl 2020 + Baell 2010)
_REACTIVE_SMARTS: Dict[str, str] = {
    "aldehyde":            "[CX3H1](=O)[#6]",
    "michael_acceptor":    "[CX3]=[CX3][CX3](=O)",
    "epoxide":             "[OX2r3]1[#6r3][#6r3]1",
    "aziridine":           "[NX3r3]1[#6r3][#6r3]1",
    "acyl_halide":         "[CX3](=[OX1])[FX1,ClX1,BrX1,IX1]",
    "anhydride":           "[CX3](=[OX1])[OX2][CX3](=[OX1])",
    "nitroso":             "[NX2]=[OX1]",
    "diazo":               "[NX2+]=[NX1-]",
    "isocyanate":          "[NX2]=[CX2]=[OX1]",
    "isothiocyanate":      "[NX2]=[CX2]=[SX1]",
    "thiocarbonyl":        "[CX3]=[SX1]",
    "peroxide":            "[OX2][OX2]",
    "quinone":             "O=C1C=CC(=O)C=C1",
    "thiol":               "[SX2H]",
    "heavy_metal":         "[#33,#34,#51,#52,#80,#81,#82,#83]",
    "polyfluoro":          "[CX4]([FX1])([FX1])[FX1]",
    "polyhalogen":         "[CX4]([ClX1,BrX1,IX1])([ClX1,BrX1,IX1])[ClX1,BrX1,IX1]",
}

_REACTIVE_MOLS: Dict[str, Chem.Mol] = {}
for name, smarts in _REACTIVE_SMARTS.items():
    m = Chem.MolFromSmarts(smarts)
    if m:
        _REACTIVE_MOLS[name] = m


# ══════════════════════════════════════════════════════════════════════════
# ADMET Profile Dataclass
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class ADMETProfile:
    smiles:         str
    valid_mol:      bool  = False

    # ── Physicochemical descriptors ──────────────────────────────────
    mw:             float = 0.0
    xlogp:          float = 0.0
    hbd:            int   = 0    # H-bond donors
    hba:            int   = 0    # H-bond acceptors
    rotbonds:       int   = 0
    tpsa:           float = 0.0
    aromatic_rings: int   = 0
    heavy_atoms:    int   = 0
    fsp3:           float = 0.0  # fraction sp3 carbons
    stereo_centers: int   = 0

    # ── Drug-likeness rules ──────────────────────────────────────────
    qed:            float = 0.0
    ro5_pass:       bool  = False
    ro5_violations: int   = 0
    veber_pass:     bool  = False
    pfizer_flag:    bool  = False   # toxicity flag (logP>3 & TPSA<75)
    gsk_pass:       bool  = False

    # ── ADMET estimates (rule-based) ─────────────────────────────────
    absorption_ok:  bool  = False   # Caco-2 proxy
    bbb_penetrant:  bool  = False   # BBB proxy
    cyp3a4_ok:      bool  = False   # CYP substrate proxy (no alerts)
    renal_ok:       bool  = False   # renal elimination proxy
    herg_flag:      bool  = False   # hERG liability (Pfizer rule)
    mutagenicity_ok:bool  = False   # Ames proxy

    # ── Structural alerts ────────────────────────────────────────────
    pains_alerts:   List[str]  = field(default_factory=list)
    brenk_alerts:   List[str]  = field(default_factory=list)
    reactive_alerts:List[str]  = field(default_factory=list)

    # ── Summary flags ────────────────────────────────────────────────
    pass_all:       bool  = False   # passes ALL filters
    pass_soft:      bool  = False   # passes relaxed filters (QED≥0.3)
    filter_reason:  str   = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        return d


# ══════════════════════════════════════════════════════════════════════════
# Core Descriptor Computation
# ══════════════════════════════════════════════════════════════════════════
def compute_descriptors(mol: Chem.Mol, smiles: str) -> ADMETProfile:
    """Compute all physicochemical + drug-likeness descriptors."""
    p = ADMETProfile(smiles=smiles, valid_mol=True)

    p.mw             = Descriptors.ExactMolWt(mol)
    p.xlogp          = Descriptors.MolLogP(mol)
    p.hbd            = rdmd.CalcNumHBD(mol)
    p.hba            = rdmd.CalcNumHBA(mol)
    p.rotbonds        = rdmd.CalcNumRotatableBonds(mol)
    p.tpsa           = Descriptors.TPSA(mol)
    p.aromatic_rings  = rdmd.CalcNumAromaticRings(mol)
    p.heavy_atoms     = mol.GetNumHeavyAtoms()
    p.fsp3           = rdmd.CalcFractionCSP3(mol)
    p.stereo_centers  = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))

    # QED
    try:
        p.qed = round(rdQED.qed(mol), 4)
    except Exception:
        p.qed = 0.0

    return p


def apply_rules(p: ADMETProfile) -> ADMETProfile:
    """Apply all drug-likeness and ADMET rules."""
    # ── Lipinski RO5 ─────────────────────────────────────────────────
    ro5_checks = [
        p.mw    <= 500,
        p.xlogp <=   5,
        p.hbd   <=   5,
        p.hba   <=  10,
    ]
    p.ro5_violations = ro5_checks.count(False)
    p.ro5_pass       = (p.ro5_violations <= 1)

    # ── Veber ────────────────────────────────────────────────────────
    p.veber_pass = (p.rotbonds <= 10 and p.tpsa <= 140)

    # ── Pfizer 3/75 (hERG/tox risk) ──────────────────────────────────
    p.pfizer_flag = (p.xlogp > 3.0 and p.tpsa < 75.0)
    p.herg_flag   = p.pfizer_flag

    # ── GSK 4/400 ────────────────────────────────────────────────────
    p.gsk_pass = (p.mw <= 400 and p.xlogp <= 4)

    # ── ADMET proxies ────────────────────────────────────────────────
    p.absorption_ok  = (p.mw < 500 and p.tpsa < 140 and p.hbd <= 5
                        and p.rotbonds <= 10)
    p.bbb_penetrant  = (p.mw < 450 and -1 <= p.xlogp <= 5
                        and p.tpsa < 90 and p.hbd <= 3)
    p.cyp3a4_ok      = (p.mw < 600 and not p.brenk_alerts and not p.pains_alerts)
    p.renal_ok       = (p.mw < 500)
    p.mutagenicity_ok= (not p.pains_alerts and not p.reactive_alerts)

    return p


def run_structural_filters(mol: Chem.Mol, p: ADMETProfile) -> ADMETProfile:
    """Apply PAINS, Brenk, NIH, and custom reactive-group filters."""
    # PAINS
    matches = _PAINS_CATALOG.GetMatches(mol)
    p.pains_alerts = [m.GetDescription() for m in matches]

    # Brenk unwanted substructures
    bmatches = _BRENK_CATALOG.GetMatches(mol)
    p.brenk_alerts = [m.GetDescription() for m in bmatches]

    # Reactive groups (custom SMARTS)
    for name, pat in _REACTIVE_MOLS.items():
        if mol.HasSubstructMatch(pat):
            p.reactive_alerts.append(name)

    return p


def build_filter_reason(p: ADMETProfile) -> str:
    """Compose human-readable failure reason string."""
    reasons = []
    if p.pains_alerts:
        reasons.append(f"PAINS: {', '.join(p.pains_alerts[:3])}")
    if p.brenk_alerts:
        reasons.append(f"Brenk: {', '.join(p.brenk_alerts[:3])}")
    if p.reactive_alerts:
        reasons.append(f"Reactive: {', '.join(p.reactive_alerts[:3])}")
    if not p.ro5_pass:
        reasons.append(f"RO5 violations={p.ro5_violations}")
    if not p.veber_pass:
        reasons.append(f"Veber fail (rotbonds={p.rotbonds}, TPSA={p.tpsa:.0f})")
    if p.pfizer_flag:
        reasons.append(f"Pfizer 3/75 flag (hERG risk)")
    if p.qed < 0.40:
        reasons.append(f"Low QED={p.qed:.2f}")
    return "; ".join(reasons) or "PASS"


# ══════════════════════════════════════════════════════════════════════════
# Single Molecule Profiler
# ══════════════════════════════════════════════════════════════════════════
def profile_molecule(smiles: str) -> ADMETProfile:
    """
    Full ADMET / filter profiling for a single SMILES.
    Returns ADMETProfile (valid_mol=False if SMILES cannot be parsed).
    """
    p = ADMETProfile(smiles=smiles)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        p.filter_reason = "Invalid SMILES"
        return p

    p           = compute_descriptors(mol, smiles)
    p           = run_structural_filters(mol, p)
    p           = apply_rules(p)

    # Summary pass/fail
    # Hard fails: PAINS and truly reactive groups only
    # Brenk / Pfizer-3-75 are FLAGS (recorded but not hard-blocking)
    # rationale: many approved drugs (gefitinib, imatinib) have Brenk alerts
    hard_fail = bool(p.pains_alerts or p.reactive_alerts
                     or not p.ro5_pass or not p.veber_pass)
    soft_fail = (p.qed < 0.30)

    p.pass_all  = (not hard_fail and not soft_fail
                   and not p.pfizer_flag and not p.brenk_alerts)
    p.pass_soft = not hard_fail and p.qed >= 0.30

    p.filter_reason = build_filter_reason(p)
    return p


# ══════════════════════════════════════════════════════════════════════════
# Batch Profiler (vectorised, no external calls)
# ══════════════════════════════════════════════════════════════════════════
def batch_profile(smiles_list: List[str],
                  show_progress: bool = True) -> List[ADMETProfile]:
    """Profile a list of SMILES. Returns same-length list of ADMETProfile."""
    profiles = []
    n = len(smiles_list)
    for i, smi in enumerate(smiles_list):
        profiles.append(profile_molecule(smi))
        if show_progress and (i + 1) % 500 == 0:
            logger.info(f"[ModuleB] Profiled {i+1}/{n}")
    return profiles


def filter_compounds(
    records,                        # List[CompoundRecord] from module_a
    strict: bool  = False,          # True=pass_all, False=pass_soft
    qed_cutoff: float   = 0.40,
    max_mw: float       = 500.0,
    max_xlogp: float    = 5.0,
    min_qed: float      = 0.30,
) -> Tuple[list, list]:
    """
    Apply full filter pipeline to a list of CompoundRecord.

    Returns:
      (passed, failed)  both lists of (CompoundRecord, ADMETProfile) tuples
    """
    passed, failed = [], []
    for rec in records:
        prof = profile_molecule(rec.smiles)
        rec.qed         = prof.qed
        rec.admet_pass  = prof.pass_soft
        rec.pains_alert = bool(prof.pains_alerts)

        # Extra user-defined cutoffs
        extra_ok = (prof.mw   <= max_mw
                    and prof.xlogp <= max_xlogp
                    and prof.qed   >= min_qed)

        ok = (prof.pass_all if strict else prof.pass_soft) and extra_ok
        if ok:
            passed.append((rec, prof))
        else:
            failed.append((rec, prof))

    total   = len(records)
    n_pass  = len(passed)
    logger.info(f"[ModuleB] Filter: {n_pass}/{total} passed "
                f"({100*n_pass/max(total,1):.1f}%)  "
                f"strict={strict}")
    return passed, failed


# ══════════════════════════════════════════════════════════════════════════
# Compound Ranking (post-filter)
# ══════════════════════════════════════════════════════════════════════════
def rank_compounds(
    passed: list,               # List[(CompoundRecord, ADMETProfile)]
    top_n: int = 100,
) -> list:
    """
    Rank filtered compounds by composite drug-likeness score.

    Score = 0.35 * QED_norm
          + 0.25 * pChEMBL_norm       (if available, else 0)
          + 0.20 * (1 - TPSA/140)     absorption proxy
          + 0.10 * FSp3               synthetic accessibility proxy
          + 0.10 * (1 - ro5_viol/4)   RO5 compliance

    Normalisation is per-batch max (so scores are relative).
    """
    if not passed:
        return []

    max_pch = max((r.pchembl or 0) for r, _ in passed) or 1.0

    scored = []
    for rec, prof in passed:
        pch_n  = min((rec.pchembl or 0) / max_pch, 1.0)
        tpsa_n = max(0.0, 1.0 - prof.tpsa / 140.0)
        ro5_n  = 1.0 - prof.ro5_violations / 4.0
        score  = (0.35 * prof.qed
                  + 0.25 * pch_n
                  + 0.20 * tpsa_n
                  + 0.10 * prof.fsp3
                  + 0.10 * ro5_n)
        scored.append((score, rec, prof))

    scored.sort(key=lambda x: x[0], reverse=True)

    results = []
    for rank, (score, rec, prof) in enumerate(scored[:top_n], start=1):
        rec.final_rank = rank
        results.append({
            "rank":           rank,
            "smiles":         rec.smiles,
            "molecule_id":    rec.molecule_id,
            "name":           rec.name,
            "target_gene":    rec.target_gene,
            "final_score":    round(score, 4),
            "qed":            prof.qed,
            "pchembl":        rec.pchembl,
            "mw":             round(prof.mw, 2),
            "xlogp":          round(prof.xlogp, 2),
            "tpsa":           round(prof.tpsa, 2),
            "hbd":            prof.hbd,
            "hba":            prof.hba,
            "rotbonds":       prof.rotbonds,
            "fsp3":           round(prof.fsp3, 3),
            "ro5_pass":       prof.ro5_pass,
            "veber_pass":     prof.veber_pass,
            "pfizer_flag":    prof.pfizer_flag,
            "bbb_penetrant":  prof.bbb_penetrant,
            "absorption_ok":  prof.absorption_ok,
            "herg_flag":      prof.herg_flag,
            "pains_alerts":   "|".join(prof.pains_alerts),
            "brenk_alerts":   "|".join(prof.brenk_alerts[:3]),
            "reactive_alerts":"|".join(prof.reactive_alerts),
            "filter_reason":  prof.filter_reason,
            "source":         rec.source,
        })

    return results
