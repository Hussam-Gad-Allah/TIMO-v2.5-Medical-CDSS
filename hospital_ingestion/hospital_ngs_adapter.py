"""
Universal Hospital NGS, Blood Lab, and Transcriptomic Ingestion Bridge.
Converts clinical VCF, MAF, RNA-seq TPM CSV/TSV, HL7-style FHIR JSON, and
LOINC blood-analyzer CSV exports into Boolean GRN pinned states and 3-CNF inputs.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from clinical_lab_parser import ClinicalLabParser
from engine.tseitin_cnf_encoder import TseitinCNFEncoder


# Canonical mapping from clinical HGNC/variant markers to Boolean GRN stimulus/mutation pins ONLY
# (Never pin druggable downstream target proteins themselves, so TIMO-v2.5 drugs can inhibit them!)
GENE_TO_PIN_RULES: Dict[str, List[str]] = {
    "EGFR": ["EGFR_mut", "EGFRvIII"],
    "KRAS": ["KRAS_mut", "KRAS_G12D"],
    "BRAF": ["BRAF_mut", "BRAF_V600E"],
    "PIK3CA": ["PIK3CA_mut"],
    "TP53": ["TP53_mut", "P53_mut", "TP53_loss"],
    "PTEN": ["PTEN_loss", "PTEN_null"],
    "STK11": ["STK11_loss"],
    "KEAP1": ["KEAP1_mut"],
    "ALK": ["ALK_fusion"],
    "MET": ["MET_amp"],
    "ERBB2": ["HER2_amp"],
    "FGFR2": ["FGFR2_fusion"],
    "FGFR3": ["FGFR3_mut"],
    "FLT3": ["FLT3_ITD"],
    "NPM1": ["NPM1_mut"],
    "BCR": ["BCR_ABL1_mut"],
    "ABL1": ["T315I"],
    "MYC": ["MYC_amp"],
    "MYCN": ["MYCN_amp"],
    "PDGFRA": ["PDGFRA_amp"],
    "CTNNB1": ["CTNNB1_mut"],
    "CDH1": ["CDH1_loss"],
    "CD274": ["PDL1_high"],
    "BRCA1": ["BRCA_loss", "BRCA1_mut"],
    "BRCA2": ["BRCA_loss", "BRCA2_mut"],
    "BCL2": ["BCL2_high"],
    "AR": ["AR_amp"],
}

# Variant annotation hints used for clinical subtype matching
VARIANT_HINTS = {
    "T790M": "UNRESOLVED_NSCLC_EGFR_T790M_C797S_Resistant",
    "C797S": "UNRESOLVED_NSCLC_EGFR_T790M_C797S_Resistant",
    "L858R": "SOLVED_NSCLC_EGFR_L858R_Osimertinib_Sensitive",
    "T315I": "UNRESOLVED_CML_Blast_Crisis_T315I_Ponatinib_Resistant",
    "H3K27M": "UNRESOLVED_DIPG_H3K27M_Pediatric_Refractory",
    "K27M": "UNRESOLVED_DIPG_H3K27M_Pediatric_Refractory",
    "G12D": "UNRESOLVED_PDAC_KRAS_G12D_Gemcitabine_Resistant",
    "G12C": "UNRESOLVED_NSCLC_KRAS_G12C_STK11_KEAP1_Refractory",
    "G12V": "UNRESOLVED_CRC_MSS_KRAS_G12V_Cetuximab_Resistant",
    "V600E": "SOLVED_Melanoma_BRAF_V600E_Dabrafenib_Trametinib_Sensitive",
    "F691L": "UNRESOLVED_AML_FLT3_ITD_Gilteritinib_Resistant",
    "R132H": "SOLVED_Glioma_IDH1_R132H_Vorasidenib_Sensitive",
}


class HospitalNGSAdapter:
    """Normalizes hospital lab CSV, MAF, VCF, RNA-seq TPM, and FHIR JSON inputs."""

    @classmethod
    def parse_content(cls, filename: str, raw_text: str) -> Dict[str, Any]:
        """Auto-detects format by extension and header and extracts markers + derived pins."""
        ext = Path(filename).suffix.lower()
        lines = [ln for ln in raw_text.splitlines() if ln.strip()]

        if ext == ".vcf" or any(ln.startswith("##fileformat=VCF") for ln in lines[:10]):
            return cls._parse_vcf(lines, filename)
        if ext == ".json" or raw_text.lstrip().startswith("{"):
            return cls._parse_json_or_fhir(raw_text, filename)
        if ext in (".maf", ".tsv") or cls._looks_like_maf(lines):
            return cls._parse_maf(raw_text, filename)
        if cls._looks_like_rnaseq(lines):
            return cls._parse_rnaseq(raw_text, filename)
        return cls._parse_blood_lab_csv(raw_text, filename)

    @staticmethod
    def _looks_like_maf(lines: List[str]) -> bool:
        for ln in lines[:5]:
            if not ln.startswith("#") and ("Hugo_Symbol" in ln or "Tumor_Sample_Barcode" in ln):
                return True
        return False

    @staticmethod
    def _looks_like_rnaseq(lines: List[str]) -> bool:
        for ln in lines[:3]:
            low = ln.lower()
            if any(k in low for k in ("tpm", "fpkm", "log2fc", "z_score", "zscore")):
                return True
        return False

    @classmethod
    def _parse_maf(cls, raw_text: str, filename: str) -> Dict[str, Any]:
        filtered = "\n".join(ln for ln in raw_text.splitlines() if ln.strip() and not ln.startswith("#"))
        delim = "\t" if "\t" in filtered.splitlines()[0] else ","
        reader = csv.DictReader(io.StringIO(filtered), delimiter=delim)
        mutations: List[Dict[str, Any]] = []
        raw_pins: Dict[str, int] = {}
        subtype_hints: List[str] = []

        for row in reader:
            gene = (row.get("Hugo_Symbol") or row.get("Gene") or "").strip().upper()
            vclass = (row.get("Variant_Classification") or row.get("Consequence") or "").strip()
            hgvs = (row.get("HGVSp_Short") or row.get("HGVS") or "").strip()
            try:
                vaf = float(row.get("VAF") or (float(row["t_alt_count"]) / max(1.0, float(row["t_depth"]))) if "t_alt_count" in row else 1.0)
            except Exception:
                vaf = 1.0

            is_wt = vclass.lower() in ("wild_type", "wt", "silent") or hgvs.upper() == "WT" or vaf <= 0.0
            mutations.append({"gene": gene, "variant_class": vclass, "hgvs": hgvs, "vaf": round(vaf, 4), "active": not is_wt})

            for h_key, sub_hint in VARIANT_HINTS.items():
                if not is_wt and h_key in hgvs.upper():
                    subtype_hints.append(sub_hint)

            if gene in GENE_TO_PIN_RULES:
                val = 0 if is_wt else 1
                for candidate_pin in GENE_TO_PIN_RULES[gene]:
                    raw_pins[candidate_pin] = max(raw_pins.get(candidate_pin, 0), val) if val else raw_pins.get(candidate_pin, 0)

        prioritized_hint = next((s for s in subtype_hints if s.startswith("UNRESOLVED_")), subtype_hints[0] if subtype_hints else None)
        return {
            "detected_format": "MAF / Somatic Panel Table",
            "source_file": filename,
            "extracted_markers": mutations,
            "derived_pins": raw_pins,
            "subtype_hint": prioritized_hint,
        }

    @classmethod
    def _parse_vcf(cls, lines: List[str], filename: str) -> Dict[str, Any]:
        """Parses standard VCFv4.x including Illumina DRAGEN, GATK Mutect2, SnpEff ANN, and VEP CSQ."""
        aa3_to_1 = {
            "LEU858ARG": "L858R", "THR790MET": "T790M", "CYS797SER": "C797S",
            "VAL600GLU": "V600E", "GLY12ASP": "G12D", "GLY12CYS": "G12C",
            "GLY12VAL": "G12V", "THR315ILE": "T315I", "LYS27MET": "K27M",
            "PHE691LEU": "F691L", "ARG132HIS": "R132H",
        }
        mutations: List[Dict[str, Any]] = []
        raw_pins: Dict[str, int] = {}
        subtype_hints: List[str] = []
        for ln in lines:
            if ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) < 8:
                continue
            flt = cols[6].strip().upper()
            if flt not in ("PASS", ".", ""):
                continue  # Skip low-quality / sequencing-artifact calls
            info = cols[7]
            gene = ""
            hgvs = ""

            # 1. Explicit GENE=/SYMBOL=/GENEINFO= tags
            gene_m = re.search(r"(?:^|;)(?:GENE|SYMBOL)=([A-Za-z0-9_-]+)", info, re.IGNORECASE)
            if gene_m:
                gene = gene_m.group(1).upper()
            elif re.search(r"(?:^|;)GENEINFO=([A-Za-z0-9_-]+):", info, re.IGNORECASE):
                gene = re.search(r"(?:^|;)GENEINFO=([A-Za-z0-9_-]+):", info, re.IGNORECASE).group(1).upper()

            hgvs_m = re.search(r"(?:^|;)(?:HGVSP|AA|MUT)=([A-Za-z0-9.*_>:-]+)", info, re.IGNORECASE)
            if hgvs_m:
                hgvs = hgvs_m.group(1)

            # 2. SnpEff ANN=Allele|Effect|Impact|Gene_Name|...|HGVS.p|...
            if (not gene or not hgvs) and "ANN=" in info:
                ann_m = re.search(r"ANN=([^;]+)", info)
                if ann_m:
                    first_ann = ann_m.group(1).split(",")[0].split("|")
                    if len(first_ann) > 3 and not gene and first_ann[3]:
                        gene = first_ann[3].strip().upper()
                    if len(first_ann) > 10 and not hgvs and first_ann[10]:
                        hgvs = first_ann[10].strip()

            # 3. Ensembl VEP CSQ=Allele|Consequence|IMPACT|SYMBOL|...|HGVSp
            if (not gene or not hgvs) and "CSQ=" in info:
                csq_m = re.search(r"CSQ=([^;]+)", info)
                if csq_m:
                    first_csq = csq_m.group(1).split(",")[0].split("|")
                    if len(first_csq) > 3 and not gene and first_csq[3]:
                        gene = first_csq[3].strip().upper()
                    for tok in first_csq:
                        if "p." in tok and not hgvs:
                            hgvs = tok.strip().split(":")[-1]
                            break

            if not gene:
                gene = cols[2].upper()
            if not hgvs:
                hgvs = f"{cols[3]}>{cols[4]}"

            # 4. VAF from INFO (AF=/VAF=) or FORMAT/SAMPLE columns (e.g. GT:AD:AF:DP)
            vaf_m = re.search(r"(?:^|;)(?:AF|VAF)=([0-9.]+)", info, re.IGNORECASE)
            vaf = None
            if vaf_m:
                vaf = float(vaf_m.group(1))
            elif len(cols) >= 10:
                fmt_keys = cols[8].split(":")
                smp_vals = cols[9].split(":")
                kv = dict(zip(fmt_keys, smp_vals))
                if "AF" in kv:
                    try:
                        vaf = float(kv["AF"].split(",")[0])
                    except Exception:
                        pass
                elif "AD" in kv and "," in kv["AD"]:
                    try:
                        ref_c, alt_c = [float(x) for x in kv["AD"].split(",")[:2]]
                        if ref_c + alt_c > 0:
                            vaf = alt_c / (ref_c + alt_c)
                    except Exception:
                        pass
            if vaf is None:
                vaf = 0.5

            norm_hgvs = hgvs.upper()
            for k3, k1 in aa3_to_1.items():
                norm_hgvs = norm_hgvs.replace(k3, k1)
            mutations.append({"gene": gene, "chrom": cols[0], "pos": cols[1], "hgvs": hgvs, "vaf": round(vaf, 4), "active": True})
            for h_key, sub_hint in VARIANT_HINTS.items():
                if h_key in norm_hgvs or h_key in info.upper():
                    subtype_hints.append(sub_hint)
            if gene == "FLT3" and ("ITD" in info.upper() or "F691L" in norm_hgvs or len(cols[4]) - len(cols[3]) >= 9):
                subtype_hints.append("UNRESOLVED_AML_FLT3_ITD_Gilteritinib_Resistant")
                raw_pins["FLT3_ITD"] = 1
            if gene in GENE_TO_PIN_RULES:
                for pin in GENE_TO_PIN_RULES[gene]:
                    raw_pins[pin] = 1
        prioritized_hint = next((s for s in subtype_hints if s.startswith("UNRESOLVED_")), subtype_hints[0] if subtype_hints else None)
        return {
            "detected_format": "VCF (Variant Call Format v4.x)",
            "source_file": filename,
            "extracted_markers": mutations,
            "derived_pins": raw_pins,
            "subtype_hint": prioritized_hint,
        }

    @classmethod
    def _parse_rnaseq(cls, raw_text: str, filename: str) -> Dict[str, Any]:
        filtered = "\n".join(ln for ln in raw_text.splitlines() if ln.strip() and not ln.startswith("#"))
        delim = "\t" if "\t" in filtered.splitlines()[0] else ","
        reader = csv.DictReader(io.StringIO(filtered), delimiter=delim)
        markers: List[Dict[str, Any]] = []
        raw_pins: Dict[str, int] = {}
        for row in reader:
            gene = (row.get("Gene") or row.get("Hugo_Symbol") or row.get("gene") or "").strip().upper()
            val_str = row.get("z_score") or row.get("Log2FC") or row.get("TPM") or row.get("tpm") or "0"
            try:
                score = float(val_str)
            except Exception:
                score = 0.0
            high = score >= (2.0 if "z" in "".join(row.keys()).lower() or "log" in "".join(row.keys()).lower() else 50.0)
            markers.append({"gene": gene, "expression": score, "overexpressed": high})
            if high and gene in GENE_TO_PIN_RULES:
                for pin in GENE_TO_PIN_RULES[gene]:
                    raw_pins[pin] = 1
        return {
            "detected_format": "RNA-seq Expression Matrix (TPM / z-score)",
            "source_file": filename,
            "extracted_markers": markers,
            "derived_pins": raw_pins,
            "subtype_hint": None,
        }

    @classmethod
    def _parse_json_or_fhir(cls, raw_text: str, filename: str) -> Dict[str, Any]:
        obj = json.loads(raw_text)
        # Support native raw patient JSON or simplified HL7 FHIR Genomics bundle
        if "pinned_states" in obj:
            return {
                "detected_format": "TIMO Clinical Patient JSON",
                "source_file": filename,
                "extracted_markers": obj.get("pinned_states", {}),
                "derived_pins": dict(obj.get("pinned_states", {})),
                "subtype_hint": None,
            }
        raw_pins: Dict[str, int] = {}
        markers: List[Dict[str, Any]] = []
        subtype_hints: List[str] = []
        entries = obj.get("entry", [obj]) if isinstance(obj, dict) else []
        for ent in entries:
            res = ent.get("resource", ent) if isinstance(ent, dict) else {}
            text_blob = json.dumps(res).upper()
            for h_key, sub_hint in VARIANT_HINTS.items():
                if h_key in text_blob:
                    subtype_hints.append(sub_hint)
            for gene, pins in GENE_TO_PIN_RULES.items():
                if re.search(rf"\b{re.escape(gene)}\b", text_blob):
                    markers.append({"gene": gene, "source": res.get("resourceType", "FHIR")})
                    for p in pins:
                        raw_pins[p] = 1
        prioritized_hint = next((s for s in subtype_hints if s.startswith("UNRESOLVED_")), subtype_hints[0] if subtype_hints else None)
        return {
            "detected_format": "HL7 FHIR Genomics JSON",
            "source_file": filename,
            "extracted_markers": markers,
            "derived_pins": raw_pins,
            "subtype_hint": prioritized_hint,
        }

    @classmethod
    def _parse_blood_lab_csv(cls, raw_text: str, filename: str) -> Dict[str, Any]:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tf:
            tf.write(raw_text)
            tmp_p = Path(tf.name)
        try:
            extracted = ClinicalLabParser.parse_file(tmp_p)
            pins = ClinicalLabParser.derive_patient_pins(extracted)
        finally:
            tmp_p.unlink(missing_ok=True)
        return {
            "detected_format": "Hospital Blood / LOINC Lab CSV",
            "source_file": filename,
            "extracted_markers": extracted,
            "derived_pins": pins,
            "subtype_hint": None,
        }

    @staticmethod
    def build_conditioned_cnf(
        patient_raw_json_path: Path,
        derived_pins: Dict[str, int],
        out_dir: Path,
    ) -> Tuple[Path, Path, Dict[str, Any], Dict[str, int]]:
        """Overlays derived hospital pins onto a subtype Boolean model and encodes 3-CNF."""
        base_obj = json.loads(patient_raw_json_path.read_text(encoding="utf-8"))
        model = dict(base_obj["boolean_network_model"])
        valid_nodes = set(model.get("rules", {}).keys()) | set(model.get("stimuli", []))

        merged_pins = dict(base_obj.get("pinned_states", {}))
        for k, v in derived_pins.items():
            if k in valid_nodes:
                merged_pins[k] = int(v)
        merged_pins["Apoptosis"] = 1
        merged_pins["Proliferation"] = 0

        m_copy = dict(model)
        pos_pins = [k for k, v in merged_pins.items() if v == 1 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
        neg_pins = [k for k, v in merged_pins.items() if v == 0 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
        m_copy["stimuli"] = pos_pins if pos_pins else list(m_copy.get("stimuli", []))
        m_copy["negative_stimuli"] = neg_pins
        m_copy["phenotypes"] = {
            "cancer_state": {"Proliferation": 1, "Apoptosis": 0},
            "curative_state": {"Apoptosis": 1, "Proliferation": 0},
        }

        cnf_p = out_dir / "custom_patient.cnf"
        map_p = out_dir / "custom_patient.mapping.json"
        TseitinCNFEncoder(m_copy).export_dimacs(cnf_p, map_p)
        mapping = json.loads(map_p.read_text(encoding="utf-8"))
        return cnf_p, map_p, model, mapping["pinned_variables"]
