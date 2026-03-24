"""
MIPTD Configuration Module
===========================
Multi-source Integrative Progressive Target Discovery Framework
Central configuration, constants, and shared utilities.
"""

import os
import json
import logging
import time
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from datetime import datetime

# ─────────────────────────────────────────────
# Project Root & Directory Layout
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()

DIRS = {
    "outputs":     PROJECT_ROOT / "outputs",
    "checkpoints": PROJECT_ROOT / "checkpoints",
    "logs":        PROJECT_ROOT / "logs",
    "models":      PROJECT_ROOT / "models",
    "data":        PROJECT_ROOT / "data",
    "training":    PROJECT_ROOT / "data" / "training",
}

for _d in DIRS.values():
    _d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# Network & Retry Policy
# ─────────────────────────────────────────────
REQUEST_TIMEOUT   = 30          # seconds per request
MAX_RETRIES       = 5           # max attempts per request
RETRY_BACKOFF     = 2.0         # exponential base
RETRY_MAX_WAIT    = 120         # cap (seconds)
SESSION_PAUSE     = 1.5         # polite pause between API calls (seconds)
PLAYWRIGHT_TIMEOUT = 60_000     # ms, for JS-heavy pages


# ─────────────────────────────────────────────
# Data-Source Registry
# ─────────────────────────────────────────────
SOURCES = {
    "pubchem":               "https://pubchem.ncbi.nlm.nih.gov/rest/pug",
    "swisstargetprediction": "http://www.swisstargetprediction.ch",
    "sea":                   "https://sea.bkslab.org",
    "chembl":                "https://www.ebi.ac.uk/chembl/api/data",
    "ppb2":                  "http://ppb2.gdb.tools",
    "stitch":                "http://stitch.embl.de/api/json",
    "bindingdb":             "https://bindingdb.org/axis2/services/BDBService",
    "drugbank":              "https://go.drugbank.com",
}

# Species codes used across databases
SPECIES = {
    "human":  {"tax_id": 9606,  "name": "Homo sapiens",   "short": "Homo+sapiens"},
    "mouse":  {"tax_id": 10090, "name": "Mus musculus",   "short": "Mus+musculus"},
    "rat":    {"tax_id": 10116, "name": "Rattus norvegicus","short": "Rattus+norvegicus"},
}
DEFAULT_SPECIES = "human"


# ─────────────────────────────────────────────
# Chemprop / Deep-Learning Settings
# ─────────────────────────────────────────────
CHEMPROP_CONFIG = {
    "hidden_size":        300,
    "depth":              3,           # MPNN message-passing depth
    "dropout":            0.0,
    "ffn_num_layers":     2,
    "ffn_hidden_size":    300,
    "epochs":             30,
    "batch_size":         50,
    "init_lr":            1e-4,
    "max_lr":             1e-3,
    "final_lr":           1e-4,
    "warmup_epochs":      2.0,
    "dataset_type":       "classification",
    "metric":             "auc",
    "num_tasks":          1,
    "atom_messages":      False,       # bond-centric D-MPNN (default)
    "aggregation":        "mean",
    "activation":         "ReLU",
    "features_generator": [],          # no extra fingerprints by default
}

# Minimum activity threshold for positive label (nM, pChEMBL ≥ 6 → IC50 ≤ 1 µM)
ACTIVITY_PCHEMBL_CUTOFF = 6.0
ACTIVITY_RELATION_OK    = {"=", "<", "<="}

# ─────────────────────────────────────────────
# Enrichment Analysis Settings
# ─────────────────────────────────────────────
ENRICHMENT_CONFIG = {
    "pvalue_cutoff":    0.05,
    "qvalue_cutoff":    0.20,
    "min_gene_size":    5,
    "max_gene_size":    500,
    "ont":              "ALL",         # GO ontology: BP, MF, CC, or ALL
    "kegg_organism":    "hsa",
    "top_n_terms":      30,
}

# Disease keyword filter (expand for your research focus)
DISEASE_KEYWORDS: List[str] = [
    "cancer", "tumor", "carcinoma", "leukemia", "lymphoma",
    "inflammation", "inflammatory", "autoimmune",
    "diabetes", "obesity", "metabolic",
    "neurodegenerative", "alzheimer", "parkinson",
    "infection", "virus", "bacterial",
    "cardiovascular", "heart", "hypertension",
]


# ─────────────────────────────────────────────
# Run Configuration (per-analysis)
# ─────────────────────────────────────────────
@dataclass
class RunConfig:
    """Immutable per-run settings. Serialized into checkpoint."""
    cas:              str
    species:          str         = DEFAULT_SPECIES
    disease_keywords: List[str]   = field(default_factory=lambda: DISEASE_KEYWORDS.copy())
    sources:          List[str]   = field(default_factory=lambda: list(SOURCES.keys()))
    output_dir:       str         = ""
    run_id:           str         = ""
    created_at:       str         = ""

    def __post_init__(self):
        if not self.run_id:
            slug = self.cas.replace("-", "")
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_id = f"{slug}_{ts}"
        if not self.output_dir:
            self.output_dir = str(DIRS["outputs"] / self.run_id)
        if not self.created_at:
            self.created_at = datetime.now().isoformat()
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "RunConfig":
        return cls(**d)

    def save(self):
        path = Path(self.output_dir) / "run_config.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, output_dir: str) -> "RunConfig":
        path = Path(output_dir) / "run_config.json"
        return cls.from_dict(json.loads(path.read_text()))


# ─────────────────────────────────────────────
# Logging Setup
# ─────────────────────────────────────────────
def setup_logger(run_id: str = "miptd", log_dir: Optional[Path] = None) -> logging.Logger:
    log_dir = log_dir or DIRS["logs"]
    log_path = log_dir / f"{run_id}.log"

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger("MIPTD")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


logger = setup_logger()


# ─────────────────────────────────────────────
# Checkpoint Manager (断点续传核心)
# ─────────────────────────────────────────────
class CheckpointManager:
    """
    Persistent JSON-based checkpoint system.
    Keys are stage names; values are arbitrary JSON-serialisable results.
    Enables resume from any completed stage without re-running expensive queries.
    """

    def __init__(self, run_id: str, ckpt_dir: Optional[Path] = None):
        import threading as _threading
        self.run_id   = run_id
        self.ckpt_dir = ckpt_dir or DIRS["checkpoints"]
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.path     = self.ckpt_dir / f"{run_id}.json"
        self._data: Dict[str, Any] = {}
        self._lock    = _threading.Lock()   # thread-safe concurrent Stage-2 writes
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
                stages = [k for k in self._data if not k.startswith("_")]
                logger.info(f"[Checkpoint] Resumed '{self.run_id}' "
                            f"({len(stages)} stages done: {stages})")
            except json.JSONDecodeError:
                logger.warning("[Checkpoint] Corrupted file – starting fresh")
                self._data = {}

    def _save(self):
        """原子写入：先写 .tmp，再 rename，防止断电丢数据。"""
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(self.path)

    def done(self, stage: str) -> bool:
        with self._lock:
            return stage in self._data

    def get(self, stage: str) -> Any:
        with self._lock:
            return self._data.get(stage)

    def set(self, stage: str, result: Any):
        with self._lock:
            self._data[stage] = result
            self._data[f"_ts_{stage}"] = datetime.now().isoformat()
            self._save()
        logger.debug(f"[Checkpoint] Saved '{stage}'")

    def reset_stage(self, stage: str):
        self._data.pop(stage, None)
        self._data.pop(f"_ts_{stage}", None)
        self._save()

    def summary(self) -> Dict[str, str]:
        return {k: v for k, v in self._data.items() if k.startswith("_ts_")}

    def list_stages(self) -> List[str]:
        return [k for k in self._data if not k.startswith("_")]


# ─────────────────────────────────────────────
# Shared HTTP Utility with Exponential Back-off
# ─────────────────────────────────────────────
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def build_session(retries: int = MAX_RETRIES) -> requests.Session:
    """
    Build a requests.Session with automatic retry on transient errors.
    Covers connection drops, 429 rate-limit, 5xx server errors.
    """
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://",  adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "MIPTD/1.0 (Research; contact: researcher@lab.edu)",
        "Accept":     "application/json, text/html, */*",
    })
    return session


def safe_get(session: requests.Session, url: str, **kwargs) -> Optional[requests.Response]:
    """GET with logging, timeout, and graceful error handling."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, **kwargs)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                logger.warning(f"[HTTP 404] {url}")
                return None
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.warning(f"[HTTP {resp.status_code}] {url} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
        except requests.exceptions.ConnectionError as e:
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.error(f"[ConnectionError] {url} – {e} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
        except requests.exceptions.Timeout:
            logger.error(f"[Timeout] {url} – attempt {attempt}")
            time.sleep(RETRY_BACKOFF ** attempt)
    logger.error(f"[FAILED] Exhausted retries for {url}")
    return None


def safe_post(session: requests.Session, url: str, **kwargs) -> Optional[requests.Response]:
    """POST with identical retry logic."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.post(url, timeout=REQUEST_TIMEOUT, **kwargs)
            if resp.status_code in (200, 201):
                return resp
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.warning(f"[POST {resp.status_code}] {url} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
        except Exception as e:
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.error(f"[POST Error] {url} – {e} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
    return None


# ─────────────────────────────────────────────
# Canonical Gene-Symbol Normaliser
# ─────────────────────────────────────────────
def normalise_gene(gene: str) -> str:
    """Upper-case, strip whitespace; basic HGNC-style normalisation."""
    return gene.strip().upper()


def cas_hash(cas: str) -> str:
    return hashlib.md5(cas.encode()).hexdigest()[:8]
