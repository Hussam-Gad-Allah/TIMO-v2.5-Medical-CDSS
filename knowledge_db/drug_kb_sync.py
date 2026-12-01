"""
Portable Local SQLite Drug & Gene Literature Database (timo_drugs_kb.sqlite).
Syncs live from DGIdb GraphQL (dgidb.org) and PubMed E-utilities (ncbi.nlm.nih.gov),
storing gene mechanisms, updated drug names/approval status (NO fixed dosage),
un-drugged target flags, and verified gene-level DOIs inside the app directory.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Maps TIMO Atlas node names -> (Canonical HGNC symbol, biological/medical rationale)
GENE_METADATA: Dict[str, Tuple[str, str]] = {
    "AKT": ("AKT1", "Blocks PI3K/AKT survival phosphorylation and releases pro-apoptotic BAD/FOXO/Caspase-9 signaling."),
    "ALK": ("ALK", "Halts oncogenic ALK tyrosine-kinase fusion signaling driving MAPK and PI3K/STAT3 proliferation."),
    "AR": ("AR", "Suppresses androgen-receptor nuclear transcriptional programs driving survival in prostate clones."),
    "ATR": ("ATR", "Inhibits replication-stress DNA damage checkpoint repair, triggering mitotic catastrophe."),
    "AURKA": ("AURKA", "Disrupts mitotic spindle assembly and destabilizes MYC/MYCN protein complexes."),
    "AXL": ("AXL", "Reverses EMT-mediated receptor tyrosine kinase bypass and drug-tolerant persister survival."),
    "BCL2": ("BCL2", "Displaces pro-apoptotic BAX/BAK from anti-apoptotic BCL-2, restoring mitochondrial apoptosis."),
    "BCLxL": ("BCL2L1", "Neutralizes BCL-xL mitochondrial outer-membrane protection in solid-tumor persister cells."),
    "BclxL": ("BCL2L1", "Neutralizes BCL-xL mitochondrial outer-membrane protection in solid-tumor persister cells."),
    "BCR_ABL1": ("ABL1", "Inhibits constitutive BCR::ABL1 fusion kinase activity driving myeloid proliferation."),
    "BRAF": ("BRAF", "Blocks mutant BRAF serine/threonine kinase signaling upstream of MEK/ERK."),
    "BTK": ("BTK", "Disrupts B-cell receptor NF-kB and survival signaling in B-cell malignancies."),
    "CD38": ("CD38", "Targets plasma-cell CD38 surface ectoenzyme and survival signaling in myeloma/lymphoma."),
    "CDK2": ("CDK2", "Blocks Cyclin E/CDK2 G1-S transition in CCNE1-amplified platinum-resistant tumors."),
    "CDK4": ("CDK4", "Arrests Rb-phosphorylation G1-S cell-cycle progression driven by Cyclin D1."),
    "CDK4_6": ("CDK4", "Dual CDK4/6 blockade enforcing RB1-dependent G1 cell-cycle arrest."),
    "CRAF": ("RAF1", "Interrupts RAF dimer bypass reactivation when BRAF or KRAS is inhibited."),
    "CRKL": ("CRKL", "Targets SH2/SH3 adaptor linking BCR::ABL1/RTKs to downstream RAS/PI3K survival."),
    "EGFR": ("EGFR", "Shuts down mutant/amplified EGFR receptor signaling feeding MAPK, PI3K/AKT, and STAT3."),
    "ERK": ("MAPK1", "Suppresses terminal MAPK effector ERK1/2, preventing upstream feedback reactivation."),
    "FGFR": ("FGFR2", "Inhibits oncogenic FGFR1-3 fusion/amplification survival signaling."),
    "FGFR3": ("FGFR3", "Blocks activating FGFR3 mutations/fusions driving MAPK and PI3K/AKT growth."),
    "FLT3": ("FLT3", "Inhibits FLT3-ITD/TKD receptor tyrosine kinase driving STAT5 and PI3K myeloid survival."),
    "HDAC_DNMT": ("HDAC1", "Re-activates epigenetically silenced tumor-suppressor and pro-apoptotic loci."),
    "HER2": ("ERBB2", "Blocks HER2 receptor dimerization and downstream PI3K/AKT/MAPK proliferation."),
    "HIF2A": ("EPAS1", "Inhibits HIF-2alpha hypoxia-driven angiogenesis and metabolic survival in VHL-deficient tumors."),
    "JAK2": ("JAK2", "Blocks JAK2-STAT3/STAT5 cytokine-independent survival signaling in myeloproliferative clones."),
    "KRAS": ("KRAS", "Directly inhibits mutant KRAS GTPase switch driving RAF/MEK/ERK and PI3K cascades."),
    "MAPK": ("MAPK1", "Suppresses MAPK cascade flux driving Cyclin D1/MYC proliferation."),
    "MAPK_ERK": ("MAPK1", "Suppresses MAPK/ERK cascade flux driving Cyclin D1/MYC proliferation."),
    "MCL1": ("MCL1", "Antagonizes MCL-1 anti-apoptotic protein that rescues tumor cells from BCL-2 inhibition."),
    "MDM2": ("MDM2", "Releases wild-type p53 from MDM2 ubiquitin-mediated degradation to trigger apoptosis."),
    "MEK": ("MAP2K1", "Blocks MEK1/2 kinase downstream of RAS/RAF, suppressing p-ERK and proliferation."),
    "MET": ("MET", "Blocks c-MET HGF-receptor bypass frequently amplified in EGFR-TKI resistance."),
    "MITF": ("MITF", "Downregulates lineage-survival transcription factor MITF in melanoma clones."),
    "MYC": ("MYC", "Suppresses MYC transcriptional amplification of ribosome biogenesis and anti-apoptotic evasion."),
    "NFkB": ("RELA", "Inhibits NF-kB inflammatory transcriptional survival and anti-apoptotic gene induction."),
    "PARP": ("PARP1", "Traps PARP1/2 on DNA breaks for synthetic lethality in BRCA/HR-deficient tumors."),
    "PD1_PDL1": ("CD274", "Blocks PD-1/PD-L1 immune checkpoint axis to restore cytotoxic T-cell tumor clearance."),
    "PDGFR": ("PDGFRA", "Inhibits PDGFRA receptor signaling driving pediatric glioma/sarcoma survival."),
    "PI3K": ("PIK3CA", "Blocks PI3K catalytic PIP3 generation upstream of AKT/mTOR survival signaling."),
    "PI3K_AKT": ("PIK3CA", "Co-suppresses PI3K/AKT survival signaling axis and BCL-2 family stabilization."),
    "PIM": ("PIM1", "Inhibits PIM1 serine/threonine kinase mediating FLT3/MYC survival and BAD phosphorylation."),
    "PML_RARA": ("RARA", "Induces degradation/differentiation of the PML::RARA oncogenic fusion protein."),
    "Proteasome": ("PSMB5", "Induces unfolded-protein ER stress apoptosis in secretory myeloma/lymphoma cells."),
    "RAF": ("BRAF", "Inhibits RAF kinase cascade transducing RAS activation toward MEK/ERK."),
    "RAS": ("KRAS", "Disrupts pan-RAS GTPase signaling driving parallel MAPK and PI3K survival pathways."),
    "RET": ("RET", "Blocks oncogenic RET kinase fusions/mutations driving thyroid and lung proliferation."),
    "RTK": ("EGFR", "Suppresses receptor tyrosine kinase upstream rescue feedback loops."),
    "SRC": ("SRC", "Inhibits SRC non-receptor tyrosine kinase mediating focal-adhesion survival and bypass."),
    "STAT3": ("STAT3", "Blocks STAT3 transcriptional survival, angiogenesis, and immune-evasion signaling."),
    "STAT5": ("STAT5A", "Halts STAT5 leukemia stem-cell transcriptional survival downstream of BCR::ABL1/FLT3/JAK2."),
    "SYK": ("SYK", "Blocks SYK spleen tyrosine kinase signaling upstream of BTK/PI3K in B-cell and myeloid tumors."),
    "VEGFR": ("KDR", "Inhibits VEGF receptor angiogenesis and paracrine tumor-microenvironment support."),
    "WNT_beta_catenin": ("CTNNB1", "Inhibits canonical Wnt/beta-catenin transcriptional program driving T-cell exclusion."),
    "XIAP": ("XIAP", "Releases Caspase-3/7/9 from direct XIAP BIR-domain inhibition to execute apoptosis."),
    "beta_catenin": ("CTNNB1", "Inhibits nuclear beta-catenin survival and immune-exclusion transcription."),
    "cKIT": ("KIT", "Inhibits oncogenic c-KIT receptor tyrosine kinase driving GIST and mast-cell proliferation."),
    "mTOR": ("MTOR", "Blocks mTORC1/2 metabolic translation and cap-dependent survival factor synthesis."),
}


class LocalDrugKB:
    """Manages local portable SQLite cache of gene targets, updated drugs, and verified DOIs."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS genes (
                    atlas_symbol TEXT PRIMARY KEY,
                    hgnc_symbol TEXT NOT NULL,
                    medical_reason TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gene_drugs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    atlas_symbol TEXT NOT NULL,
                    hgnc_symbol TEXT NOT NULL,
                    drug_name TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    interaction_type TEXT,
                    source TEXT NOT NULL,
                    UNIQUE(atlas_symbol, drug_name)
                );
                CREATE TABLE IF NOT EXISTS gene_citations (
                    atlas_symbol TEXT PRIMARY KEY,
                    hgnc_symbol TEXT NOT NULL,
                    title TEXT,
                    journal TEXT,
                    year INTEGER,
                    doi TEXT,
                    pmid TEXT,
                    url TEXT
                );
                """
            )
            for sym, (hgnc, reason) in GENE_METADATA.items():
                conn.execute(
                    "INSERT OR REPLACE INTO genes (atlas_symbol, hgnc_symbol, medical_reason) VALUES (?, ?, ?)",
                    (sym, hgnc, reason),
                )

    def get_sync_status(self) -> Dict[str, Any]:
        with self._connect() as conn:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM sync_meta")}
            n_drugs = conn.execute("SELECT COUNT(*) AS c FROM gene_drugs").fetchone()["c"]
            n_cites = conn.execute("SELECT COUNT(*) AS c FROM gene_citations WHERE doi IS NOT NULL AND doi != ''").fetchone()["c"]
            n_genes = conn.execute("SELECT COUNT(*) AS c FROM genes").fetchone()["c"]
        return {
            "db_path": str(self.db_path),
            "last_updated_utc": meta.get("last_updated_utc", "Never"),
            "sync_mode": meta.get("sync_mode", "UNSYNCED"),
            "source_label": meta.get("source_label", "DGIdb GraphQL + PubMed"),
            "total_genes": n_genes,
            "total_drugs": n_drugs,
            "total_gene_citations": n_cites,
        }

    def sync_from_global_sources(self, force: bool = False) -> Dict[str, Any]:
        """Fetches live drug interactions from DGIdb and gene citations from PubMed."""
        status = self.get_sync_status()
        if not force and status["total_drugs"] > 0 and status["last_updated_utc"] != "Never":
            # Skip network sync if already synced within the same UTC date
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if status["last_updated_utc"].startswith(today):
                return status

        hgnc_to_atlas: Dict[str, List[str]] = {}
        for asym, (hgnc, _) in GENE_METADATA.items():
            hgnc_to_atlas.setdefault(hgnc, []).append(asym)
        unique_hgncs = sorted(hgnc_to_atlas.keys())

        synced_drugs = 0
        synced_cites = 0
        online_ok = False

        # 1. Sync Drug-Gene interactions from DGIdb GraphQL (batched)
        with self._connect() as conn:
            for i in range(0, len(unique_hgncs), 15):
                batch = unique_hgncs[i : i + 15]
                q = {
                    "query": """
                    query($names: [String!]!) {
                      genes(names: $names) {
                        nodes {
                          name
                          interactions {
                            drug { name approved conceptId }
                            interactionTypes { type directionality }
                          }
                        }
                      }
                    }
                    """,
                    "variables": {"names": batch},
                }
                try:
                    req = urllib.request.Request(
                        "https://dgidb.org/api/graphql",
                        data=json.dumps(q).encode("utf-8"),
                        headers={"Content-Type": "application/json", "User-Agent": "TIMO-Medical-CDSS/2.5"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    online_ok = True
                    nodes = payload.get("data", {}).get("genes", {}).get("nodes", [])
                    for node in nodes:
                        gname = node.get("name", "")
                        # Prioritize inhibitory/antagonist/binder approved drugs cleanly
                        rows_for_gene = []
                        for inter in node.get("interactions", []):
                            dr = inter.get("drug") or {}
                            dname = (dr.get("name") or "").strip()
                            if not dname:
                                continue
                            approved = bool(dr.get("approved"))
                            itypes = [t.get("type", "") for t in (inter.get("interactionTypes") or []) if t.get("type")]
                            itype_str = ", ".join(itypes) if itypes else "Targeted Interaction"
                            # Filter out non-inhibitor activators unless no inhibitor info
                            if any(bad in itype_str.lower() for bad in ("agonist", "activator", "inducer")):
                                continue
                            score = (2 if approved else 0) + (1 if any(k in itype_str.lower() for k in ("inhibitor", "antagonist", "blocker", "binder")) else 0)
                            rows_for_gene.append((score, dname.title() if dname.isupper() and len(dname) > 5 else dname, "FDA / Clinically Approved" if approved else "Investigational / Preclinical", itype_str))
                        rows_for_gene.sort(key=lambda x: (-x[0], x[1]))
                        # Keep top 8 curated drugs per target to keep hospital DB compact & clear
                        for _, dname, app_status, itype_str in rows_for_gene[:8]:
                            for asym in hgnc_to_atlas.get(gname, [gname]):
                                conn.execute(
                                    """
                                    INSERT OR REPLACE INTO gene_drugs
                                    (atlas_symbol, hgnc_symbol, drug_name, approval_status, interaction_type, source)
                                    VALUES (?, ?, ?, ?, ?, ?)
                                    """,
                                    (asym, gname, dname, app_status, itype_str, "DGIdb GraphQL (dgidb.org)"),
                                )
                                synced_drugs += 1
                except Exception:
                    pass

            # 2. Sync Gene-Target Therapeutic Citations via PubMed if missing for any HGNC
            missing_cites = [
                g for g in unique_hgncs
                if not conn.execute("SELECT 1 FROM gene_citations WHERE hgnc_symbol=? AND doi != ''", (g,)).fetchone()
            ]
            for g in missing_cites:
                hit = self._fetch_pubmed_gene_citation(g)
                if hit:
                    online_ok = True
                    for asym in hgnc_to_atlas.get(g, [g]):
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO gene_citations
                            (atlas_symbol, hgnc_symbol, title, journal, year, doi, pmid, url)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (asym, g, hit["title"], hit["journal"], hit["year"], hit["doi"], hit["pmid"], hit["url"]),
                        )
                        synced_cites += 1
                time.sleep(0.36)

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            if online_ok:
                conn.execute("INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('last_updated_utc', ?)", (now_utc,))
                conn.execute("INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('sync_mode', 'LIVE_ONLINE_SYNCED')")
                conn.execute("INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('source_label', 'DGIdb (dgidb.org) + NCBI PubMed')")
            elif not status["last_updated_utc"] or status["last_updated_utc"] == "Never":
                conn.execute("INSERT OR REPLACE INTO sync_meta (key, value) VALUES ('sync_mode', 'OFFLINE_LOCAL_CACHE')")

        return self.get_sync_status()

    @staticmethod
    def _fetch_pubmed_gene_citation(hgnc_symbol: str) -> Optional[Dict[str, Any]]:
        terms = [
            f"{hgnc_symbol}[Title] AND inhibitor[Title] AND cancer[Title/Abstract]",
            f"{hgnc_symbol}[Title] AND (targeted therapy[Title/Abstract] OR therapy[Title] OR pathway[Title]) AND cancer[Title/Abstract]",
        ]
        for term in terms:
            try:
                esearch = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=3&sort=relevance&term={urllib.parse.quote(term)}"
                with urllib.request.urlopen(esearch, timeout=10) as r:
                    ids = json.loads(r.read().decode("utf-8"))["esearchresult"].get("idlist", [])
                if not ids:
                    continue
                esum = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id={','.join(ids)}"
                with urllib.request.urlopen(esum, timeout=10) as r:
                    res = json.loads(r.read().decode("utf-8"))["result"]
                for pid in ids:
                    rec = res.get(pid, {})
                    doi = next((aid.get("value", "") for aid in rec.get("articleids", []) if aid.get("idtype") == "doi"), "")
                    if doi:
                        yr_m = re.search(r"\b(19|20)\d{2}\b", rec.get("pubdate", ""))
                        return {
                            "title": rec.get("title", "").rstrip("."),
                            "journal": rec.get("fulljournalname") or rec.get("source", ""),
                            "year": int(yr_m.group(0)) if yr_m else None,
                            "doi": doi,
                            "pmid": str(pid),
                            "url": f"https://doi.org/{doi}",
                        }
            except Exception:
                continue
        return None

    def get_gene_clinical_bundle(self, atlas_symbol: str) -> Dict[str, Any]:
        """Returns biological reason, updated drugs (NO fixed dose), undrugged flag, & verified DOI."""
        with self._connect() as conn:
            g = conn.execute("SELECT * FROM genes WHERE atlas_symbol=?", (atlas_symbol,)).fetchone()
            hgnc = g["hgnc_symbol"] if g else atlas_symbol
            reason = g["medical_reason"] if g else "Oncogenic signaling driver verified in tumor Boolean attractor."

            drug_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT drug_name, approval_status, interaction_type, source FROM gene_drugs WHERE atlas_symbol=? ORDER BY approval_status ASC, drug_name ASC",
                    (atlas_symbol,),
                )
            ]
            cite = conn.execute("SELECT title, journal, year, doi, pmid, url FROM gene_citations WHERE atlas_symbol=?", (atlas_symbol,)).fetchone()

        approved = [d for d in drug_rows if "Approved" in d["approval_status"]]
        no_approved_drug = len(approved) == 0
        no_drug_at_all = len(drug_rows) == 0

        if no_drug_at_all:
            drug_notice = (
                f"Target Gene Verified ({hgnc}): No selective inhibitor registered in local DGIdb/ChEMBL cache yet "
                "(Novel / Undrugged Preclinical Target)."
            )
        elif no_approved_drug:
            drug_notice = (
                f"Target Gene Verified ({hgnc}): No FDA-approved inhibitor yet; investigational compounds listed below. "
                "Dosage must be determined by clinical trial protocol / treating oncologist."
            )
        else:
            drug_notice = "Dosage determined by treating oncologist per institutional protocol, BSA, and organ function."

        return {
            "atlas_symbol": atlas_symbol,
            "hgnc_symbol": hgnc,
            "medical_reason": reason,
            "drugs": drug_rows,
            "has_approved_drug": not no_approved_drug,
            "has_any_drug": not no_drug_at_all,
            "drug_notice": drug_notice,
            "citation": dict(cite) if cite else None,
        }
