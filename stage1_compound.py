"""
MIPTD Stage 1 – Compound Identity Resolution
=============================================
Input  : CAS number (string)
Output : CompoundInfo dataclass with SMILES, InChIKey, synonyms,
         molecular descriptors, and PubChem CID.

Data flow
---------
CAS → PubChem PUG REST (CID lookup)
    → PubChem PUG REST (property fetch: SMILES, InChIKey, MW, formula, …)
    → PubChem PUG REST (synonym list)
    → OPTIONAL: UniChem cross-reference (ChEMBL ID, DrugBank ID, …)

All network calls go through `safe_get` (exponential back-off + retry).
Results are checkpointed so the stage can be skipped on resume.
"""

from __future__ import annotations

import re
import time
import json
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Any

from config import (
    SOURCES, SESSION_PAUSE,
    build_session, safe_get, safe_post,
    logger, normalise_gene,
)


# ─────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────
@dataclass
class CompoundInfo:
    cas:          str
    cid:          Optional[int]             = None   # PubChem CID
    smiles:       Optional[str]             = None   # canonical SMILES
    inchikey:     Optional[str]             = None
    inchi:        Optional[str]             = None
    iupac_name:   Optional[str]             = None
    mw:           Optional[float]           = None   # molecular weight (Da)
    formula:      Optional[str]             = None
    xlogp:        Optional[float]           = None
    hbd:          Optional[int]             = None   # H-bond donors
    hba:          Optional[int]             = None   # H-bond acceptors
    rotatable_bonds: Optional[int]          = None
    tpsa:         Optional[float]           = None   # topological polar surface area
    synonyms:     List[str]                 = field(default_factory=list)
    xrefs:        Dict[str, str]            = field(default_factory=dict)  # DB → ID
    ro5_pass:     Optional[bool]            = None   # Lipinski Rule-of-5
    raw:          Dict[str, Any]            = field(default_factory=dict)

    # ── Lipinski Rule-of-5 check ──────────────────────────────────────────
    def evaluate_ro5(self):
        """
        Lipinski's Rule of Five:
          MW ≤ 500 Da
          XLogP ≤ 5
          HBD ≤ 5
          HBA ≤ 10
        Oral drug-likeness heuristic; violations do not disqualify a compound
        but are flagged for awareness.
        """
        checks = []
        if self.mw      is not None: checks.append(self.mw      <= 500)
        if self.xlogp   is not None: checks.append(self.xlogp   <=   5)
        if self.hbd     is not None: checks.append(self.hbd     <=   5)
        if self.hba     is not None: checks.append(self.hba     <=  10)
        self.ro5_pass = (sum(checks) >= len(checks) - 1) if checks else None  # allow ≤1 violation

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "CompoundInfo":
        return cls(**d)

    def summary(self) -> str:
        lines = [
            f"CAS      : {self.cas}",
            f"CID      : {self.cid}",
            f"SMILES   : {self.smiles}",
            f"InChIKey : {self.inchikey}",
            f"Formula  : {self.formula}  MW={self.mw} Da",
            f"RO5 Pass : {self.ro5_pass}",
            f"XRefs    : {self.xrefs}",
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────
# PubChem PUG REST Helpers
# ─────────────────────────────────────────────
_BASE = SOURCES["pubchem"]

# All properties we want in a single PubChem call
_PROPS = ",".join([
    "CanonicalSMILES",
    "IsomericSMILES",
    "InChI",
    "InChIKey",
    "IUPACName",
    "MolecularFormula",
    "MolecularWeight",
    "XLogP",
    "HBondDonorCount",
    "HBondAcceptorCount",
    "RotatableBondCount",
    "TPSA",
])


def _cid_from_cas(session, cas: str) -> Optional[int]:
    """
    Look up PubChem CID from a CAS registry number.
    PubChem accepts CAS as a name synonym.
    Strategy:
      1. /compound/name/{cas}/cids/JSON  (fastest)
      2. /compound/xref/RN/{cas}/cids/JSON  (explicit RN look-up)
    """
    cas_enc = cas.replace(" ", "+")

    # Strategy 1 – name lookup
    url = f"{_BASE}/compound/name/{cas_enc}/cids/JSON"
    resp = safe_get(session, url)
    if resp:
        try:
            cids = resp.json()["IdentifierList"]["CID"]
            if cids:
                logger.info(f"[PubChem] CAS {cas} → CID {cids[0]} (name lookup)")
                return cids[0]
        except (KeyError, ValueError):
            pass

    time.sleep(SESSION_PAUSE)

    # Strategy 2 – RN cross-reference
    url2 = f"{_BASE}/compound/xref/RN/{cas_enc}/cids/JSON"
    resp2 = safe_get(session, url2)
    if resp2:
        try:
            cids = resp2.json()["IdentifierList"]["CID"]
            if cids:
                logger.info(f"[PubChem] CAS {cas} → CID {cids[0]} (xref RN)")
                return cids[0]
        except (KeyError, ValueError):
            pass

    logger.error(f"[PubChem] Cannot resolve CAS {cas} to CID")
    return None


def _fetch_properties(session, cid: int) -> Dict[str, Any]:
    url  = f"{_BASE}/compound/cid/{cid}/property/{_PROPS}/JSON"
    resp = safe_get(session, url)
    if not resp:
        return {}
    try:
        props = resp.json()["PropertyTable"]["Properties"][0]
        return props
    except (KeyError, IndexError, ValueError):
        return {}


def _fetch_synonyms(session, cid: int, max_syn: int = 50) -> List[str]:
    url  = f"{_BASE}/compound/cid/{cid}/synonyms/JSON"
    resp = safe_get(session, url)
    if not resp:
        return []
    try:
        syns = resp.json()["InformationList"]["Information"][0]["Synonym"]
        return syns[:max_syn]
    except (KeyError, IndexError):
        return []


# ─────────────────────────────────────────────
# UniChem Cross-Reference (ChEMBL ID, DrugBank …)
# ─────────────────────────────────────────────
_UNICHEM = "https://www.ebi.ac.uk/unichem/rest/inchikey"

# UniChem source IDs (partial list of the most relevant for drug discovery)
_UNICHEM_SOURCES = {
    "1":  "ChEMBL",
    "2":  "DrugBank",
    "7":  "PubChem",
    "14": "FDA SRS",
    "22": "BINDINGDB",
    "41": "ZINC",
}


def _fetch_unichem_xrefs(session, inchikey: str) -> Dict[str, str]:
    """Retrieve cross-database IDs via UniChem using InChIKey."""
    url  = f"{_UNICHEM}/{inchikey}"
    resp = safe_get(session, url)
    if not resp:
        return {}
    xrefs: Dict[str, str] = {}
    try:
        for item in resp.json():
            src_id = str(item.get("src_id", ""))
            db     = _UNICHEM_SOURCES.get(src_id, f"src{src_id}")
            xrefs[db] = item.get("src_compound_id", "")
    except (ValueError, TypeError):
        pass
    return xrefs


# ─────────────────────────────────────────────
# Main Resolver
# ─────────────────────────────────────────────
def resolve_compound(cas: str) -> CompoundInfo:
    """
    Full compound identity resolution pipeline.

    Returns a CompoundInfo object populated with all available data.
    Never raises – missing data is stored as None/empty so downstream
    stages can decide how to handle gaps.
    """
    logger.info(f"[Stage 1] Resolving compound CAS={cas}")
    session = build_session()
    info    = CompoundInfo(cas=cas)

    # ── Step 1.1: CAS → CID ───────────────────────────────────────────────
    cid = _cid_from_cas(session, cas)
    if cid is None:
        logger.error("[Stage 1] CID resolution failed – SMILES will be unavailable")
        return info
    info.cid = cid
    time.sleep(SESSION_PAUSE)

    # ── Step 1.2: Molecular Properties ───────────────────────────────────
    props = _fetch_properties(session, cid)
    info.raw["pubchem_props"] = props
    if props:
        info.smiles      = props.get("IsomericSMILES") or props.get("CanonicalSMILES")
        info.inchi       = props.get("InChI")
        info.inchikey    = props.get("InChIKey")
        info.iupac_name  = props.get("IUPACName")
        info.formula     = props.get("MolecularFormula")
        info.mw          = float(props.get("MolecularWeight", 0)) or None
        info.xlogp       = props.get("XLogP")
        info.hbd         = props.get("HBondDonorCount")
        info.hba         = props.get("HBondAcceptorCount")
        info.rotatable_bonds = props.get("RotatableBondCount")
        info.tpsa        = props.get("TPSA")
        info.evaluate_ro5()
        logger.info(f"[Stage 1] Properties: MW={info.mw}, SMILES={info.smiles[:40] if info.smiles else 'N/A'}…")
    time.sleep(SESSION_PAUSE)

    # ── Step 1.3: Synonyms ────────────────────────────────────────────────
    info.synonyms = _fetch_synonyms(session, cid)
    logger.info(f"[Stage 1] {len(info.synonyms)} synonyms retrieved")
    time.sleep(SESSION_PAUSE)

    # ── Step 1.4: Cross-DB references via UniChem ─────────────────────────
    if info.inchikey:
        info.xrefs = _fetch_unichem_xrefs(session, info.inchikey)
        logger.info(f"[Stage 1] XRefs: {info.xrefs}")
    time.sleep(SESSION_PAUSE)

    logger.info(f"[Stage 1] COMPLETE\n{info.summary()}")
    return info


# ─────────────────────────────────────────────
# Validate & Warn
# ─────────────────────────────────────────────
def validate_compound(info: CompoundInfo) -> List[str]:
    """Return list of warning messages for missing critical fields."""
    warnings = []
    if not info.smiles:
        warnings.append("SMILES unavailable – Chemprop scoring will be skipped")
    if not info.inchikey:
        warnings.append("InChIKey unavailable – UniChem xref lookup failed")
    if info.ro5_pass is False:
        warnings.append(f"Lipinski RO5 VIOLATION (MW={info.mw}, XLogP={info.xlogp}, "
                        f"HBD={info.hbd}, HBA={info.hba})")
    return warnings
