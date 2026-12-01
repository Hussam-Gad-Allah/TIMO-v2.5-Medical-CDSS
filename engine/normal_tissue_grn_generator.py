"""
Normal-Tissue Counterpart GRN Auto-Generator.
Derives physiological wild-type Boolean networks from cancer patient models
by reverting somatic driver mutations, restoring functional tumor suppressors,
and calibrating basal homeostatic microenvironmental inputs.
"""

import copy
from typing import Dict, List, Set


class NormalTissueGRNGenerator:
    """Derives physiological wild-type Boolean networks from cancer patient models."""

    # Somatic mutation identifiers that revert to 0 in healthy tissue
    ONCOGENIC_MUTATION_SUFFIXES = (
        "_mut", "_fus", "_amp", "_loss", "_del", "_null", "_ITD", "vIII"
    )

    # Core oncogenes and aberrant decoy factors that must revert to physiological basal regulation (0 pin)
    CONSTITUTIVE_ONCOGENES = {
        "KRAS", "BRAF", "FLT3", "EGFR", "EGFRvIII", "MET", "MYC", "SRC",
        "beta_catenin", "sFas", "H3K27M_mut", "SMARCB1_loss", "EWSR1_FLI1_fus",
        "PAX3_FOXO1_fus", "DNAJB1_PRKACA_fus", "MYB_NFIB_fus", "BRD4_NUTM1_fus",
        "NF1_PRC2_loss", "GNAQ_Q209L_mut", "BAP1_NF2_loss", "EWSR1_WT1_fus",
        "TBXT_amp", "TP53_mut", "CDKN2A_loss", "TAX"
    }

    # Tumor suppressors that must remain active and functional in healthy tissue
    TUMOR_SUPPRESSORS = {
        "P53", "TP53", "PTEN", "CDKN2A", "RB1", "SMAD4", "NF1", "BAP1", "SMARCB1"
    }

    @classmethod
    def generate_wildtype_counterpart(cls, cancer_model: Dict) -> Dict:
        """
        Creates a complete wild-type counterpart model dict.
        Guarantees that downstream apoptotic machinery remains responsive
        to severe pharmacological stress, allowing accurate toxicity detection.
        """
        normal_model = copy.deepcopy(cancer_model)
        normal_model["name"] = f"WildType_Normal_{cancer_model.get('name', 'Tissue')}"
        normal_model["is_normal_tissue"] = True

        cancer_stimuli = set(cancer_model.get("stimuli", []))
        cancer_rules = copy.deepcopy(cancer_model.get("rules", {}))

        normal_stimuli: List[str] = []
        normal_pinned: Dict[str, int] = {}

        # 1. Neutralize all somatic driver mutations and constitutive oncogenes across the network
        all_nodes = set(list(cancer_rules.keys()) + list(cancer_stimuli))
        for gene in all_nodes:
            is_mutation = any(gene.endswith(sfx) for sfx in cls.ONCOGENIC_MUTATION_SUFFIXES)
            is_oncogene = gene in cls.CONSTITUTIVE_ONCOGENES

            if is_mutation or is_oncogene:
                # Pinned to 0: unmutated baseline in healthy tissue
                normal_pinned[gene] = 0
            elif gene in cancer_stimuli:
                # Basal environmental cytokines remain physiologically active
                normal_stimuli.append(gene)
                normal_pinned[gene] = 1

        # 2. Re-anchor tumor suppressors to functional wild-type state
        for ts in cls.TUMOR_SUPPRESSORS:
            mut_key = f"{ts}_mut"
            loss_key = f"{ts}_loss"
            if mut_key in cancer_rules:
                normal_pinned[mut_key] = 0
            if loss_key in cancer_rules:
                normal_pinned[loss_key] = 0
            if ts in cancer_rules and ts not in normal_pinned:
                normal_pinned[ts] = 1

        # 3. Healthy tissue physiology: death ligands remain resting without clonal chronic activation
        if "sFas" in all_nodes:
            normal_pinned["sFas"] = 0
        if "FasL" in all_nodes:
            normal_pinned["FasL"] = 0

        normal_model["rules"] = cancer_rules
        normal_model["stimuli"] = normal_stimuli
        normal_model["pinned_variables"] = normal_pinned

        return normal_model
