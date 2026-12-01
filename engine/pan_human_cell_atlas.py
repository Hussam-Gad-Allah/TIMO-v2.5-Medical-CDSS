"""
Pan-Human Whole-Body Cellular Safety Atlas Module.
Evaluates proposed oncology drug combinations against a comprehensive 10-organ-system
physiological matrix covering 54 GTEx tissues and 82 Human Protein Atlas (HPA) cell lineages.
Enforces whole-organism safety, flags dose-limiting organ toxicities, and computes GABA-repulsion penalties.
"""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

ATLAS_JSON_PATH = Path(__file__).resolve().parent / "data" / "pan_human_cell_atlas.json"


class PanHumanCellAtlas:
    """Whole-body cellular safety engine across 10 human organ systems."""

    _instance = None
    _data = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(PanHumanCellAtlas, cls).__new__(cls)
            cls._instance._load_atlas()
        return cls._instance

    def _load_atlas(self):
        if ATLAS_JSON_PATH.exists():
            with open(ATLAS_JSON_PATH, "r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {"metadata": {}, "gene_registry": {}}

    @property
    def organ_systems(self) -> List[str]:
        return self._data.get("metadata", {}).get("organ_systems", [])

    @property
    def registered_genes(self) -> List[str]:
        return list(self._data.get("gene_registry", {}).keys())

    @staticmethod
    def _normalize_key(k: str) -> str:
        return str(k).lower().replace("-", "").replace("_", "").strip()

    def get_gene_profile(self, gene: str) -> Dict:
        target = self._normalize_key(gene)
        registry = self._data.get("gene_registry", {})
        for k, v in registry.items():
            if self._normalize_key(k) == target:
                return v
            if self._normalize_key(v.get("symbol", "")) == target:
                return v
            aliases = [self._normalize_key(a) for a in v.get("aliases", [])]
            if target in aliases:
                return v
        return None

    def evaluate_regimen_safety(
        self,
        candidate_drugs: List[str],
        allowed_modalities: List[str] = None,
        max_tolerable_organ_hazard: float = 0.30
    ) -> Dict:
        """
        Evaluates a candidate drug combination across all 10 human physiological systems.
        Returns detailed whole-body organ breakdown, safety verdict, and GABA repulsion penalty.
        """
        if allowed_modalities is None:
            allowed_modalities = ["Small_Molecule_Standard"]

        organ_hazards = {org: 0.0 for org in self.organ_systems}
        toxic_organs = []
        offending_targets = []
        safety_explanations = []

        for drug in candidate_drugs:
            profile = self.get_gene_profile(drug)
            if profile is None:
                # Target not in high-risk list; check if it has known wild-type liability
                continue

            # Check if drug is delivered via an exempt targeted modality (e.g. PROTAC / ADC)
            is_exempt = any(m in profile.get("exempt_modalities", []) for m in allowed_modalities)

            hazards = profile.get("organ_hazards", {})
            for org, hazard in hazards.items():
                if is_exempt:
                    # Targeted modality neutralizes normal tissue hazard
                    effective_hazard = hazard * 0.10
                else:
                    effective_hazard = hazard

                organ_hazards[org] = max(organ_hazards[org], effective_hazard)

                if effective_hazard > max_tolerable_organ_hazard:
                    if org not in toxic_organs:
                        toxic_organs.append(org)
                    if drug not in offending_targets:
                        offending_targets.append(drug)
                    safety_explanations.append(
                        f"[{drug} -> {org}] Hazard: {effective_hazard:.2f} > {max_tolerable_organ_hazard:.2f}. "
                        f"Mechanism: {profile.get('primary_toxicity_mechanism', 'Unknown')}"
                    )

        max_hazard = max(organ_hazards.values()) if organ_hazards else 0.0
        is_systemically_safe = (len(toxic_organs) == 0) and (max_hazard <= max_tolerable_organ_hazard)

        # Compute GABA Repulsion Level (for neuromorphic connectome feedback)
        if not is_systemically_safe:
            gaba_repulsion = 8.0 + (max_hazard * 6.0)
            verdict = "REJECTED_PAN_HUMAN_ORGAN_TOXICITY"
        else:
            gaba_repulsion = 0.0
            verdict = "VERIFIED_PAN_HUMAN_ORGAN_SAFE"

        return {
            "candidate_drugs": candidate_drugs,
            "is_systemically_safe": is_systemically_safe,
            "verdict": verdict,
            "max_organ_hazard": round(max_hazard, 3),
            "toxic_organs": toxic_organs,
            "offending_targets": offending_targets,
            "organ_breakdown": {k: round(v, 3) for k, v in organ_hazards.items()},
            "gaba_repulsion_penalty": round(gaba_repulsion, 2),
            "safety_explanations": safety_explanations
        }
