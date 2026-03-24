"""
MIPTD Stage 2 – Multi-Source Target Collection  (v2 – Robust)
==============================================================
改进点
------
1. 全部使用官方 REST/JSON API，无 HTML 解析依赖
2. ThreadPoolExecutor 并发查询各数据源（每源独立限速）
3. 令牌桶 RateLimiter，精确防触发 429
4. 每源独立断点续传（网络中断 → 重启后跳过已完成源）
5. 自动全翻页（ChEMBL / PubChem BioAssay）
6. User-Agent 轮转 + 随机 jitter
7. HTTP 4xx/5xx 区分处理：404→跳过, 429→退避, 5xx→重试
8. 所有结果归一化为 TargetHit

官方 API 端点（均无需 API Key）
-------------------------------
- ChEMBL       : https://www.ebi.ac.uk/chembl/api/data
- PubChem      : https://pubchem.ncbi.nlm.nih.gov/rest/pug
- Open Targets : https://api.platform.opentargets.org/api/v4/graphql
- STITCH       : http://stitch.embl.de/api/json
- BindingDB    : https://bindingdb.org/axis2/services/BDBService
- SwissTargetPrediction : http://www.swisstargetprediction.ch
- SEA          : https://sea.bkslab.org
- PPB2         : http://ppb2.gdb.tools
- UniProt      : https://rest.uniprot.org
"""

from __future__ import annotations

import random
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Any, Callable, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    SOURCES, SPECIES, DEFAULT_SPECIES,
    ACTIVITY_PCHEMBL_CUTOFF, ACTIVITY_RELATION_OK,
    MAX_RETRIES, RETRY_BACKOFF, RETRY_MAX_WAIT,
    logger, normalise_gene,
)


# ══════════════════════════════════════════════════════════════════════════
# User-Agent Pool（轮转，降低被识别概率）
# ══════════════════════════════════════════════════════════════════════════
_UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.3 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "python-requests/2.31.0 (MIPTD research; contact: researcher@lab.edu)",
]
_ua_idx  = 0
_ua_lock = threading.Lock()


def _next_ua() -> str:
    global _ua_idx
    with _ua_lock:
        ua = _UA_POOL[_ua_idx % len(_UA_POOL)]
        _ua_idx += 1
    return ua


# ══════════════════════════════════════════════════════════════════════════
# Token-Bucket Rate Limiter（令牌桶，线程安全）
# ══════════════════════════════════════════════════════════════════════════
class RateLimiter:
    """
    令牌桶算法：
      - capacity : 桶容量（突发上限）
      - rate      : 令牌补充速率（个/秒）
    acquire() 线程安全，超出速率时自动阻塞 + 随机 jitter。
    """

    def __init__(self, rate: float = 1.0, burst: int = 3):
        self._rate   = rate
        self._burst  = float(burst)
        self._tokens = float(burst)
        self._last   = time.monotonic()
        self._lock   = threading.Lock()

    def acquire(self, n: float = 1.0):
        with self._lock:
            now           = time.monotonic()
            self._tokens  = min(self._burst,
                                self._tokens + (now - self._last) * self._rate)
            self._last    = now
            if self._tokens < n:
                wait = (n - self._tokens) / self._rate
                time.sleep(wait + random.uniform(0.05, 0.25))
                self._tokens = 0.0
            else:
                self._tokens -= n


# 每源独立限速配置（req/s, burst）
_RATE_LIMITERS: Dict[str, RateLimiter] = {
    "chembl":                RateLimiter(rate=2.0, burst=4),
    "pubchem_bioassay":      RateLimiter(rate=2.0, burst=3),
    "opentargets":           RateLimiter(rate=3.0, burst=5),
    "swisstargetprediction": RateLimiter(rate=0.5, burst=2),
    "sea":                   RateLimiter(rate=0.5, burst=1),
    "stitch":                RateLimiter(rate=1.0, burst=2),
    "bindingdb":             RateLimiter(rate=1.0, burst=2),
    "ppb2":                  RateLimiter(rate=0.5, burst=1),
    "uniprot":               RateLimiter(rate=3.0, burst=5),
}


# ══════════════════════════════════════════════════════════════════════════
# Session Builder（每源独立 Session）
# ══════════════════════════════════════════════════════════════════════════
def _make_session(source: str,
                  extra_headers: Optional[Dict] = None) -> requests.Session:
    """构建带自动重试的 Session，User-Agent 轮转。"""
    sess  = requests.Session()
    retry = Retry(
        total            = MAX_RETRIES,
        backoff_factor   = RETRY_BACKOFF,
        status_forcelist = [500, 502, 503, 504],
        allowed_methods  = ["GET", "POST"],
        raise_on_status  = False,
    )
    sess.mount("https://", HTTPAdapter(max_retries=retry))
    sess.mount("http://",  HTTPAdapter(max_retries=retry))
    headers = {
        "User-Agent":      _next_ua(),
        "Accept":          "application/json, text/plain, */*",
        "Accept-Encoding": "gzip, deflate",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra_headers:
        headers.update(extra_headers)
    sess.headers.update(headers)
    return sess


# ══════════════════════════════════════════════════════════════════════════
# Robust HTTP Wrappers（区分 429 / 5xx / 网络错误）
# ══════════════════════════════════════════════════════════════════════════
def _get(sess: requests.Session, url: str, rl: RateLimiter,
         params: Optional[Dict] = None,
         timeout: int = 45) -> Optional[requests.Response]:
    rl.acquire()
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            resp = sess.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                logger.debug(f"[HTTP 404] {url}")
                return None
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 60))
                wait = min(wait + random.uniform(1, 5), 300)
                logger.warning(f"[429] {url} – wait {wait:.0f}s (attempt {attempt})")
                time.sleep(wait)
                rl.acquire()
                continue
            if resp.status_code >= 500:
                wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
                logger.warning(f"[{resp.status_code}] {url} – retry {attempt} in {wait:.0f}s")
                time.sleep(wait)
                continue
            logger.warning(f"[HTTP {resp.status_code}] {url}")
            return None
        except requests.exceptions.ConnectionError as e:
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.warning(f"[ConnErr] {url} – retry {attempt} in {wait:.0f}s | {e}")
            time.sleep(wait + random.uniform(0, 2))
        except requests.exceptions.Timeout:
            wait = min(RETRY_BACKOFF ** attempt, 60)
            logger.warning(f"[Timeout] {url} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
        except Exception as e:
            logger.error(f"[GET Error] {url} – {e}")
            return None
    logger.error(f"[EXHAUSTED] {url}")
    return None


def _post(sess: requests.Session, url: str, rl: RateLimiter,
          json_body: Optional[Dict] = None,
          data: Optional[Dict] = None,
          timeout: int = 60) -> Optional[requests.Response]:
    rl.acquire()
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            resp = sess.post(url, json=json_body, data=data, timeout=timeout)
            if resp.status_code in (200, 201):
                return resp
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 60))
                logger.warning(f"[POST 429] {url} – wait {wait}s")
                time.sleep(wait + random.uniform(1, 5))
                rl.acquire()
                continue
            wait = min(RETRY_BACKOFF ** attempt, RETRY_MAX_WAIT)
            logger.warning(f"[POST {resp.status_code}] {url} – retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
        except Exception as e:
            wait = min(RETRY_BACKOFF ** attempt, 60)
            logger.warning(f"[POST Err] {url} – {e} – retry {attempt}")
            time.sleep(wait)
    return None


# ══════════════════════════════════════════════════════════════════════════
# Canonical Target Record
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class TargetHit:
    gene_symbol:    str
    uniprot_id:     Optional[str]   = None
    protein_name:   Optional[str]   = None
    source:         str             = ""
    score:          Optional[float] = None
    pchembl:        Optional[float] = None
    activity_type:  Optional[str]   = None
    activity_value: Optional[float] = None
    species:        str             = "Homo sapiens"
    evidence:       str             = ""

    def __post_init__(self):
        self.gene_symbol = normalise_gene(self.gene_symbol)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "TargetHit":
        return cls(**d)


TargetList = List[TargetHit]


def _dedup(hits: TargetList, src: str) -> TargetList:
    best: Dict[str, TargetHit] = {}
    for h in hits:
        k = h.gene_symbol
        if k not in best or (h.score or 0) > (best[k].score or 0):
            best[k] = h
    logger.info(f"[{src}] {len(hits)} raw -> {len(best)} unique targets")
    return list(best.values())


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 1 – ChEMBL  官方 REST API（全量翻页）
# ══════════════════════════════════════════════════════════════════════════
def query_chembl(smiles: str = "",
                 chembl_id: Optional[str] = None,
                 inchikey: Optional[str] = None,
                 pchembl_cutoff: float = ACTIVITY_PCHEMBL_CUTOFF) -> TargetList:
    """
    ChEMBL REST API v1  https://www.ebi.ac.uk/chembl/api/data/

    分子 ID 解析优先级：
      1. ChEMBL ID (来自 UniChem xref) — 精确
      2. InChIKey — 精确
      3. SMILES Tanimoto 相似性 >= 85% — 近似

    活性过滤：
      pChEMBL >= cutoff (default 6.0 = IC50 <= 1 uM)
      target_organism = Homo sapiens
      assay_type in B, F  (Binding / Functional)
      target_type = SINGLE PROTEIN
    """
    src  = "ChEMBL"
    rl   = _RATE_LIMITERS["chembl"]
    api  = "https://www.ebi.ac.uk/chembl/api/data"
    sess = _make_session(src, {"Accept": "application/json"})

    mol_ids: List[str] = []

    # Step 1: resolve molecule IDs
    if chembl_id:
        mol_ids = [chembl_id]
    elif inchikey:
        resp = _get(sess, f"{api}/molecule.json", rl,
                    params={"molecule_structures__standard_inchi_key": inchikey,
                            "limit": 5})
        if resp:
            try:
                mol_ids = [m["molecule_chembl_id"]
                           for m in resp.json().get("molecules", [])]
            except (KeyError, ValueError):
                pass

    if not mol_ids and smiles:
        enc  = urllib.parse.quote(smiles, safe="")
        resp = _get(sess, f"{api}/similarity/{enc}/85.json", rl,
                    params={"limit": 10})
        if resp:
            try:
                mol_ids = [m["molecule_chembl_id"]
                           for m in resp.json().get("molecules", [])]
            except (KeyError, ValueError):
                pass

    if not mol_ids:
        logger.warning(f"[{src}] No molecule IDs resolved")
        return []

    hits: TargetList = []

    for mol_id in mol_ids[:5]:
        offset, limit = 0, 1000
        while True:
            resp = _get(sess, f"{api}/activity.json", rl, params={
                "molecule_chembl_id":  mol_id,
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
                if act.get("standard_relation", "=") not in ACTIVITY_RELATION_OK:
                    continue
                gene = (act.get("target_gene_symbol") or
                        act.get("target_pref_name", "")).strip()
                if not gene or gene in ("N/A", "-", ""):
                    continue
                pchembl = act.get("pchembl_value")
                if pchembl is None:
                    continue
                hits.append(TargetHit(
                    gene_symbol    = gene,
                    uniprot_id     = act.get("target_accession"),
                    protein_name   = act.get("target_pref_name"),
                    source         = src,
                    score          = float(pchembl),
                    pchembl        = float(pchembl),
                    activity_type  = act.get("standard_type"),
                    activity_value = act.get("standard_value"),
                    evidence       = (f"assay={act.get('assay_chembl_id')} "
                                      f"mol={mol_id}"),
                ))

            offset += limit
            if offset >= total:
                break

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 2 – PubChem BioAssay  官方 PUG REST
# ══════════════════════════════════════════════════════════════════════════
def query_pubchem_bioassay(cid: int) -> TargetList:
    """
    PubChem PUG REST  https://pubchem.ncbi.nlm.nih.gov/rest/pug/
    /compound/cid/{CID}/assaysummary/JSON
    过滤：Activity Outcome == Active，提取 Gene Symbol
    """
    src  = "PubChem_BioAssay"
    rl   = _RATE_LIMITERS["pubchem_bioassay"]
    base = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    sess = _make_session(src)

    resp = _get(sess, f"{base}/compound/cid/{cid}/assaysummary/JSON",
                rl, timeout=90)
    if not resp:
        return []

    hits: TargetList = []
    try:
        table = resp.json()["Table"]
        cols  = table["Columns"]["Column"]
        rows  = table["Row"]
        idx   = {c: i for i, c in enumerate(cols)}

        i_outcome = idx.get("Activity Outcome", -1)
        i_gene    = idx.get("Gene Symbol",      -1)
        i_aid     = idx.get("AID",              -1)
        i_name    = idx.get("Target Name",      -1)

        for row in rows:
            cells   = row["Cell"]
            outcome = cells[i_outcome] if i_outcome >= 0 else ""
            if outcome != "Active":
                continue
            gene = cells[i_gene] if i_gene >= 0 else ""
            if not gene or gene in ("-", ""):
                continue
            aid  = cells[i_aid]  if i_aid  >= 0 else ""
            name = cells[i_name] if i_name >= 0 else ""
            hits.append(TargetHit(
                gene_symbol  = gene,
                protein_name = name,
                source       = src,
                score        = 1.0,
                evidence     = f"AID={aid}",
            ))
    except (KeyError, IndexError, ValueError, TypeError) as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 3 – Open Targets  官方 GraphQL API
# ══════════════════════════════════════════════════════════════════════════
_OT_URL = "https://api.platform.opentargets.org/api/v4/graphql"

_OT_QUERY = """
query DrugTargets($chemblId: String!) {
  drug(chemblId: $chemblId) {
    id
    name
    linkedTargets {
      count
      rows {
        id
        approvedSymbol
        approvedName
      }
    }
    mechanismsOfAction {
      rows {
        actionType
        targets {
          id
          approvedSymbol
        }
      }
    }
  }
}
"""


def query_opentargets(chembl_drug_id: str) -> TargetList:
    """
    Open Targets Platform GraphQL  https://api.platform.opentargets.org/
    无 API Key，完全开放。通过 ChEMBL ID 查询关联靶点和作用机制。
    """
    src  = "OpenTargets"
    rl   = _RATE_LIMITERS["opentargets"]
    sess = _make_session(src, {"Content-Type": "application/json"})

    resp = _post(sess, _OT_URL, rl,
                 json_body={"query": _OT_QUERY,
                            "variables": {"chemblId": chembl_drug_id}})
    if not resp:
        return []

    hits: TargetList = []
    try:
        drug = resp.json().get("data", {}).get("drug")
        if not drug:
            return []

        # Linked targets (association-based)
        for t in (drug.get("linkedTargets") or {}).get("rows", []):
            sym = t.get("approvedSymbol", "").strip()
            if sym:
                hits.append(TargetHit(
                    gene_symbol  = sym,
                    uniprot_id   = t.get("id"),
                    protein_name = t.get("approvedName"),
                    source       = src,
                    score        = 0.85,
                    evidence     = "OT_linkedTarget",
                ))

        # Mechanisms of action (higher confidence)
        for moa in (drug.get("mechanismsOfAction") or {}).get("rows", []):
            action = moa.get("actionType", "")
            for t in moa.get("targets", []):
                sym = t.get("approvedSymbol", "").strip()
                if sym:
                    hits.append(TargetHit(
                        gene_symbol = sym,
                        uniprot_id  = t.get("id"),
                        source      = src,
                        score       = 0.95,
                        evidence    = f"OT_MoA={action}",
                    ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 4 – SwissTargetPrediction  官方 POST API
# ══════════════════════════════════════════════════════════════════════════
def query_swisstargetprediction(smiles: str,
                                 species: str = DEFAULT_SPECIES) -> TargetList:
    """
    SwissTargetPrediction  http://www.swisstargetprediction.ch
    POST smiles + organism -> JSON 靶点概率
    """
    src      = "SwissTargetPrediction"
    rl       = _RATE_LIMITERS["swisstargetprediction"]
    organism = SPECIES[species]["name"]
    sess     = _make_session(src)

    resp = _post(sess,
                 "http://www.swisstargetprediction.ch/php/target_id.php",
                 rl, data={"smiles": smiles, "organism": organism})
    if not resp:
        return []

    hits: TargetList = []
    try:
        for r in resp.json():
            gene = (r.get("gene_name") or r.get("target_name", "")).strip()
            if not gene:
                continue
            prob = float(r.get("probability", 0))
            hits.append(TargetHit(
                gene_symbol  = gene,
                uniprot_id   = r.get("uniprot_id"),
                protein_name = r.get("target_name"),
                source       = src,
                score        = prob,
                species      = organism,
                evidence     = f"common_hits={r.get('common_hits','')}",
            ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 5 – SEA  官方 REST API
# ══════════════════════════════════════════════════════════════════════════
def query_sea(smiles: str) -> TargetList:
    """
    SEA Search Server  https://sea.bkslab.org/
    GET /search?smiles=... -> JSON
    p-value 越小 -> score 越高
    """
    src  = "SEA"
    rl   = _RATE_LIMITERS["sea"]
    sess = _make_session(src)

    resp = _get(sess, "https://sea.bkslab.org/search/", rl,
                params={"smiles": smiles, "type": "targets"}, timeout=120)
    if not resp:
        return []

    hits: TargetList = []
    try:
        data = resp.json()
        for entry in data.get("results", []):
            tgt  = entry.get("target", {})
            gene = (tgt.get("gene_id") or tgt.get("name", "")).strip()
            if not gene:
                continue
            pval  = float(entry.get("p_value", 1.0))
            # 转为 [0,1] 置信度：p=0 -> 1.0, p=0.05 -> 0.0
            score = max(0.0, 1.0 - pval / 0.05) if pval <= 0.05 else 0.0
            hits.append(TargetHit(
                gene_symbol  = gene,
                uniprot_id   = tgt.get("uniprot_id"),
                protein_name = tgt.get("name"),
                source       = src,
                score        = score,
                evidence     = f"p={pval:.2e} tc={entry.get('max_tc','')}",
            ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 6 – STITCH  官方 TSV/JSON API
# ══════════════════════════════════════════════════════════════════════════
def query_stitch(cas: str, species: str = DEFAULT_SPECIES,
                 score_threshold: int = 400) -> TargetList:
    """
    STITCH  http://stitch.embl.de/api/
    化学-蛋白质综合评分（0-1000），阈值 >= 400 medium confidence。
    """
    src    = "STITCH"
    rl     = _RATE_LIMITERS["stitch"]
    tax_id = SPECIES[species]["tax_id"]
    sess   = _make_session(src)

    identifiers = [cas, cas.replace("-", "")]
    resp = None
    for ident in identifiers:
        resp = _get(sess, "http://stitch.embl.de/api/json/interactors", rl,
                    params={"identifiers":    ident,
                            "species":        tax_id,
                            "limit":          500,
                            "required_score": score_threshold})
        if resp and resp.text.strip() and len(resp.text) > 10:
            break
    if not resp:
        return []

    hits: TargetList = []
    try:
        for line in resp.text.strip().split("\n")[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            partner = parts[1].strip()
            score   = float(parts[2]) / 1000.0
            gene    = partner.split(".", 1)[-1] if "." in partner else partner
            if gene:
                hits.append(TargetHit(
                    gene_symbol = gene,
                    source      = src,
                    score       = score,
                    evidence    = f"stitch_score={int(score * 1000)}",
                ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 7 – BindingDB  官方 REST API
# ══════════════════════════════════════════════════════════════════════════
def query_bindingdb(smiles: str, ki_cutoff_nm: float = 10000.0) -> TargetList:
    """
    BindingDB REST API  https://bindingdb.org/
    SMILES Tanimoto 相似性搜索（cutoff=0.80）
    Ki / IC50 <= ki_cutoff_nm (default 10 uM)
    """
    src  = "BindingDB"
    rl   = _RATE_LIMITERS["bindingdb"]
    sess = _make_session(src)

    resp = _get(sess,
                "https://bindingdb.org/axis2/services/BDBService/getLigandsBySmiles",
                rl, params={"smiles": smiles, "cutoff": "0.80",
                            "response": "json"}, timeout=90)
    if not resp:
        return []

    hits: TargetList = []
    try:
        root = resp.json()
        affs = root.get("getLigandsBySmiles", {}).get("affinities", [])
        if isinstance(affs, dict):
            affs = [affs]

        for aff in affs:
            gene = (aff.get("target_gene_name") or
                    aff.get("target_name", "")).strip()
            if not gene:
                continue
            ki_raw = (aff.get("ki_nm") or aff.get("ic50_nm") or
                      aff.get("kd_nm"))
            try:
                ki_val = float(ki_raw) if ki_raw else None
            except (TypeError, ValueError):
                ki_val = None
            if ki_val and ki_val > ki_cutoff_nm:
                continue
            score = max(0.0, 1.0 - ki_val / ki_cutoff_nm) if ki_val else 0.5
            hits.append(TargetHit(
                gene_symbol    = gene,
                uniprot_id     = aff.get("uniprot_id"),
                protein_name   = aff.get("target_name"),
                source         = src,
                score          = score,
                activity_type  = ("Ki"   if aff.get("ki_nm") else
                                  "IC50" if aff.get("ic50_nm") else "Kd"),
                activity_value = ki_val,
                evidence       = f"bdb={aff.get('monomerid','')}",
            ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# SOURCE 8 – PPB2  官方 POST API
# ══════════════════════════════════════════════════════════════════════════
def query_ppb2(smiles: str) -> TargetList:
    """
    PPB2 Polypharmacology Browser  http://ppb2.gdb.tools/
    随机森林多靶点预测，POST smiles -> JSON
    """
    src  = "PPB2"
    rl   = _RATE_LIMITERS["ppb2"]
    sess = _make_session(src)

    resp = _post(sess, "http://ppb2.gdb.tools/predict", rl,
                 json_body={"smiles": smiles}, timeout=120)
    if not resp:
        return []

    hits: TargetList = []
    try:
        for entry in resp.json():
            gene = (entry.get("gene_name") or
                    entry.get("target_name", "")).strip()
            if not gene:
                continue
            hits.append(TargetHit(
                gene_symbol  = gene,
                uniprot_id   = entry.get("uniprot"),
                protein_name = entry.get("target_name"),
                source       = src,
                score        = float(entry.get("probability", 0)),
                evidence     = "PPB2_RF",
            ))
    except Exception as e:
        logger.error(f"[{src}] Parse error: {e}")

    return _dedup(hits, src)


# ══════════════════════════════════════════════════════════════════════════
# UniProt 注释增强（并发补充 uniprot_id / protein_name）
# ══════════════════════════════════════════════════════════════════════════
def _enrich_one_uniprot(rec: Dict) -> Dict:
    rl   = _RATE_LIMITERS["uniprot"]
    sess = _make_session("UniProt", {"Accept": "application/json"})
    resp = _get(sess, "https://rest.uniprot.org/uniprotkb/search", rl,
                params={
                    "query":  f"gene_exact:{rec['gene_symbol']} "
                              f"AND organism_id:9606 AND reviewed:true",
                    "format": "json",
                    "fields": "accession,gene_names,protein_name",
                    "size":   1,
                })
    if resp:
        try:
            results = resp.json().get("results", [])
            if results:
                entry = results[0]
                if not rec.get("uniprot_id"):
                    rec["uniprot_id"] = entry.get("primaryAccession")
                if not rec.get("protein_name"):
                    rec["protein_name"] = (
                        entry.get("proteinDescription", {})
                             .get("recommendedName", {})
                             .get("fullName", {})
                             .get("value", ""))
        except Exception:
            pass
    return rec


def enrich_with_uniprot(merged: List[Dict],
                         max_workers: int = 4,
                         top_n: int = 100) -> List[Dict]:
    """对 top_n 靶点并发查询 UniProt，补充缺失注释。"""
    targets = [r for r in merged[:top_n] if not r.get("uniprot_id")]
    if not targets:
        return merged
    with ThreadPoolExecutor(max_workers=max_workers,
                            thread_name_prefix="uniprot") as pool:
        list(pool.map(_enrich_one_uniprot, targets))
    logger.info(f"[UniProt] Enriched {len(targets)} targets")
    return merged


# ══════════════════════════════════════════════════════════════════════════
# Source Registry Builder
# ══════════════════════════════════════════════════════════════════════════
def _build_registry(compound) -> Dict[str, Tuple[Callable, Dict]]:
    """根据化合物信息决定哪些源可查询及对应参数。"""
    chembl_id = (compound.xrefs or {}).get("ChEMBL")
    smiles    = compound.smiles or ""
    cas       = compound.cas
    cid       = compound.cid
    inchikey  = compound.inchikey

    reg: Dict[str, Tuple[Callable, Dict]] = {}

    # ChEMBL – 有任意一种 ID 均可查
    if smiles or chembl_id or inchikey:
        reg["chembl"] = (query_chembl,
                         {"smiles": smiles, "chembl_id": chembl_id,
                          "inchikey": inchikey})

    # PubChem BioAssay – 需要 CID
    if cid:
        reg["pubchem_bioassay"] = (query_pubchem_bioassay, {"cid": cid})

    # Open Targets – 需要 ChEMBL Drug ID
    if chembl_id:
        reg["opentargets"] = (query_opentargets,
                              {"chembl_drug_id": chembl_id})

    # SMILES-based sources
    if smiles:
        reg["swisstargetprediction"] = (query_swisstargetprediction,
                                        {"smiles": smiles})
        reg["sea"]      = (query_sea,      {"smiles": smiles})
        reg["bindingdb"] = (query_bindingdb, {"smiles": smiles})
        reg["ppb2"]     = (query_ppb2,     {"smiles": smiles})

    # CAS-based
    if cas:
        reg["stitch"] = (query_stitch, {"cas": cas})

    return reg


# ══════════════════════════════════════════════════════════════════════════
# Master Parallel Collector（断点续传 + 并发）
# ══════════════════════════════════════════════════════════════════════════
def collect_all_targets(
    compound,
    ckpt,
    enabled_sources: Optional[List[str]] = None,
    species: str = DEFAULT_SPECIES,
    max_workers: int = 4,
) -> Dict[str, TargetList]:
    """
    并发查询所有数据源，每源独立断点续传。

    并发架构
    --------
    ThreadPoolExecutor(max_workers=4)
      - IO 密集型，4 线程已饱和各源限速
      - 每源独立 RateLimiter（令牌桶），不互相干扰
      - 任意源抛出异常 -> 仅该源返回空列表，不影响其他源
      - 完成即写 checkpoint，下次启动跳过

    返回 dict: source_name -> List[TargetHit]
    """
    registry = _build_registry(compound)

    if enabled_sources:
        registry = {k: v for k, v in registry.items()
                    if k in enabled_sources}

    all_results: Dict[str, TargetList] = {}
    pending: Dict[str, Tuple[Callable, Dict]] = {}

    # 区分已完成 vs 待查询
    for src, (fn, kwargs) in registry.items():
        ck = f"stage2_{src}"
        if ckpt.done(ck):
            cached = ckpt.get(ck)
            all_results[src] = [TargetHit.from_dict(d) for d in cached]
            logger.info(f"[Stage 2] '{src}' <- checkpoint "
                        f"({len(all_results[src])} hits)")
        else:
            pending[src] = (fn, kwargs)

    if not pending:
        logger.info("[Stage 2] All sources loaded from checkpoint")
        return all_results

    logger.info(f"[Stage 2] Querying {len(pending)} sources "
                f"(threads={max_workers}): {list(pending.keys())}")

    def _run(src_name: str, fn: Callable, kwargs: Dict) -> Tuple[str, TargetList]:
        logger.info(f"[Thread] START  '{src_name}'")
        t0 = time.time()
        try:
            hits = fn(**kwargs)
            logger.info(f"[Thread] DONE   '{src_name}' "
                        f"-> {len(hits)} targets in {time.time()-t0:.1f}s")
            return src_name, hits
        except Exception as e:
            logger.error(f"[Thread] FAIL   '{src_name}': {e}", exc_info=True)
            return src_name, []

    futures: Dict[Future, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers,
                            thread_name_prefix="miptd") as pool:
        for src, (fn, kw) in pending.items():
            f = pool.submit(_run, src, fn, kw)
            futures[f] = src

        for f in as_completed(futures):
            src_name, hits = f.result()
            all_results[src_name] = hits
            # 立即写 checkpoint（原子写入）
            ckpt.set(f"stage2_{src_name}", [h.to_dict() for h in hits])

    total        = sum(len(v) for v in all_results.values())
    unique_genes = set(h.gene_symbol
                       for hits in all_results.values() for h in hits)
    logger.info(f"[Stage 2] COMPLETE | {total} hits | "
                f"{len(unique_genes)} unique genes | "
                f"{len(all_results)} sources")
    return all_results


# ══════════════════════════════════════════════════════════════════════════
# Merge & Composite Score
# ══════════════════════════════════════════════════════════════════════════
def merge_targets(all_results: Dict[str, TargetList],
                  min_sources: int = 1) -> List[Dict]:
    """
    多源结果合并 + 复合评分。

    composite_score 公式
    --------------------
    source_fraction = |distinct_sources(gene)| / total_sources
    max_score       = max(score) across all source hits
    composite       = 0.5 * source_fraction + 0.5 * max_score

    同时保留 pchembl_max（ChEMBL 最高 pChEMBL 值）供后续 D-MPNN 权重使用。
    """
    n_src = max(len(all_results), 1)
    gene_map: Dict[str, Dict] = {}

    for src, hits in all_results.items():
        for h in hits:
            g = h.gene_symbol
            if not g or len(g) < 2:
                continue
            if g not in gene_map:
                gene_map[g] = {
                    "gene_symbol":  g,
                    "uniprot_id":   None,
                    "protein_name": None,
                    "sources":      [],
                    "scores":       [],
                    "evidence":     [],
                    "pchembl_max":  None,
                }
            rec = gene_map[g]
            rec["sources"].append(src)
            if h.score is not None:
                rec["scores"].append(h.score)
            if h.evidence:
                rec["evidence"].append(f"{src}:{h.evidence}")
            if h.pchembl is not None:
                cur = rec["pchembl_max"]
                if cur is None or h.pchembl > cur:
                    rec["pchembl_max"] = h.pchembl
            if not rec["uniprot_id"] and h.uniprot_id:
                rec["uniprot_id"] = h.uniprot_id
            if not rec["protein_name"] and h.protein_name:
                rec["protein_name"] = h.protein_name

    merged = []
    for g, rec in gene_map.items():
        distinct = list(set(rec["sources"]))
        if len(distinct) < min_sources:
            continue
        scores    = rec["scores"]
        max_sc    = max(scores) if scores else 0.0
        src_frac  = len(distinct) / n_src
        composite = 0.5 * src_frac + 0.5 * max_sc
        mean_sc   = sum(scores) / len(scores) if scores else 0.0

        merged.append({
            "gene_symbol":     g,
            "uniprot_id":      rec["uniprot_id"],
            "protein_name":    rec["protein_name"],
            "source_count":    len(distinct),
            "sources":         distinct,
            "max_score":       round(max_sc,    4),
            "mean_score":      round(mean_sc,   4),
            "composite_score": round(composite, 4),
            "pchembl_max":     rec["pchembl_max"],
            "evidence":        "; ".join(rec["evidence"])[:600],
        })

    merged.sort(key=lambda x: x["composite_score"], reverse=True)
    logger.info(f"[Stage 2] Merged: {len(merged)} unique targets "
                f"(min_sources={min_sources})")
    return merged
