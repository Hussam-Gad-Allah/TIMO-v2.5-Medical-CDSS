"""
Universal Hospital Clinical Laboratory & Blood Test Ingestion Engine.
Supports Sysmex, Beckman Coulter, Abbott, Mindray, Roche, and standard HL7/CSV exports.
Features LOINC-aligned fuzzy column matching and automated Boolean state mapping.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd


class ClinicalLabParser:
    """Universal parser transforming clinical lab exports into patient GRN states."""

    # International alias registry (LOINC codes, manufacturer headers, and clinical abbreviations)
    BIOMARKER_ALIASES = {
        "WBC": ["wbc", "white blood cell", "leukocyte", "leucocyte", "wbc count", "6690-2"],
        "NEUTROPHILS_ABS": ["anc", "neutrophils abs", "neutrophil absolute", "neut#", "751-8"],
        "LYMPHOCYTES_ABS": ["alc", "lymphocytes abs", "lymphocyte absolute", "lymph#", "731-0"],
        "BLASTS_PERCENT": ["blasts", "blast cell", "blasts %", "myeloblasts", "11145-0"],
        "PLATELETS": ["plt", "platelets", "platelet count", "thrombocytes", "777-3"],
        "HEMOGLOBIN": ["hgb", "hb", "hemoglobin", "718-7"],
        "IL15": ["il15", "il-15", "interleukin-15", "interleukin 15"],
        "IL6": ["il6", "il-6", "interleukin-6", "interleukin 6", "26881-3"],
        "LDH": ["ldh", "lactate dehydrogenase", "lactate dehy", "2532-0"],
        "FERRITIN": ["ferritin", "serum ferritin", "2276-4"],
        "S1P": ["s1p", "sphingosine-1-phosphate", "sphingosine 1 phosphate"],
        "FLT3_MUT": ["flt3", "flt3-itd", "flt3 itd", "flt3 mutation", "flt3_itd"],
        "KRAS_MUT": ["kras", "kras mutation", "kras codon 12", "kras_g12d"],
        "TP53_MUT": ["tp53", "p53", "tp53 mutation", "tp53 loss"],
        "BRAF_MUT": ["braf", "braf v600e", "braf_v600e"],
        "EGFR_MUT": ["egfr", "egfr mutation", "egfr_t790m", "egfrviii"]
    }

    # Standard clinical decision cutoffs (normal reference ranges)
    CLINICAL_THRESHOLDS = {
        "BLASTS_PERCENT": {"high": 5.0, "pin_target": "Proliferation"},
        "IL15": {"high": 10.0, "pin_target": "IL15"},
        "S1P": {"high": 1.2, "pin_target": "S1P"},
        "LDH": {"high": 250.0, "pin_target": "Metabolic_Stress"},
        "FERRITIN": {"high": 400.0, "pin_target": "Inflammatory_Drive"}
    }

    @classmethod
    def parse_file(cls, file_path: Union[str, Path]) -> Dict[str, float]:
        """Parses CSV, Excel, or delimited text files with automatic encoding detection."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"Clinical file not found: {p}")

        df = None
        for encoding in ["utf-8", "latin1", "cp1252"]:
            try:
                if p.suffix in [".xlsx", ".xls"]:
                    df = pd.read_excel(p)
                else:
                    df = pd.read_csv(p, sep=None, engine="python", encoding=encoding)
                break
            except Exception:
                continue

        if df is None:
            raise ValueError(f"Unable to decode clinical file: {p.name}")

        return cls._extract_biomarkers(df)

    @classmethod
    def _extract_biomarkers(cls, df: pd.DataFrame) -> Dict[str, float]:
        """Matches clinical columns or rows against the international alias registry (supports Wide & Long formats)."""
        results: Dict[str, float] = {}

        # 1. Check if DataFrame is in Long Format (e.g. Test_Name, Result)
        name_cols = [c for c in df.columns if any(k in str(c).lower() for k in ["test", "param", "analyte", "marker", "name"])]
        val_cols = [c for c in df.columns if any(k in str(c).lower() for k in ["result", "val", "level", "meas"])]

        if name_cols and val_cols:
            n_col = name_cols[0]
            v_col = val_cols[0]
            for _, row in df.iterrows():
                raw_name = str(row[n_col]).strip()
                name_norm = re.sub(r"[^a-zA-Z0-9]", "", raw_name).lower()
                matched = False
                for canonical_name, aliases in cls.BIOMARKER_ALIASES.items():
                    for alias in aliases:
                        alias_norm = re.sub(r"[^a-zA-Z0-9]", "", alias).lower()
                        if alias_norm == name_norm or (len(alias_norm) > 2 and alias_norm in name_norm) or (len(name_norm) > 2 and name_norm in alias_norm):
                            try:
                                v_raw = str(row[v_col]).strip()
                                num = float(re.findall(r"[-+]?\d*\.?\d+", v_raw)[0])
                                results[canonical_name] = num
                                matched = True
                                break
                            except Exception:
                                pass
                    if matched:
                        break

        # 2. Check Wide Format (each column is a biomarker)
        normalized_cols = {col: re.sub(r"[^a-zA-Z0-9]", "", str(col)).lower() for col in df.columns}
        for canonical_name, aliases in cls.BIOMARKER_ALIASES.items():
            if canonical_name in results:
                continue
            matched_col = None
            for col_orig, col_norm in normalized_cols.items():
                for alias in aliases:
                    alias_norm = re.sub(r"[^a-zA-Z0-9]", "", alias).lower()
                    if alias_norm in col_norm:
                        matched_col = col_orig
                        break
                if matched_col:
                    break

            if matched_col:
                val_series = pd.to_numeric(df[matched_col], errors="coerce").dropna()
                if not val_series.empty:
                    results[canonical_name] = float(val_series.iloc[-1])

        return results

    @classmethod
    def derive_patient_pins(cls, extracted_values: Dict[str, float]) -> Dict[str, int]:
        """Converts numerical blood metrics into pinned Boolean network states."""
        patient_pins: Dict[str, int] = {}

        # 1. Evaluate Quantitative Continuous Biomarkers
        for metric, val in extracted_values.items():
            if metric in cls.CLINICAL_THRESHOLDS:
                threshold_info = cls.CLINICAL_THRESHOLDS[metric]
                target_node = threshold_info["pin_target"]
                if val >= threshold_info["high"]:
                    patient_pins[target_node] = 1

        # 2. Evaluate Binary Somatic Mutations / Molecular Markers (mutation pins only, never druggable target proteins)
        mut_pin_map = {
            "FLT3_MUT": ["FLT3_ITD"],
            "KRAS_MUT": ["KRAS_mut", "KRAS_G12D"],
            "TP53_MUT": ["TP53_mut", "P53_mut", "TP53_loss"],
            "BRAF_MUT": ["BRAF_mut", "BRAF_V600E"],
            "EGFR_MUT": ["EGFR_mut"],
        }
        for mut_marker, target_pins in mut_pin_map.items():
            if mut_marker in extracted_values and extracted_values[mut_marker] > 0:
                for tp in target_pins:
                    patient_pins[tp] = 1

        return patient_pins
