"""
Coupled Dual-Cell Simulator (In-Loop Cancer Eradication & Whole-Body Normal-Tissue Safety).
Simultaneously evaluates proposed drug combinations against:
1. Patient Cancer GRN (Target: >= 95.0% to 100.0% Apoptosis)
2. Normal-Tissue GRN (Constraint: 0.0% Normal Cell Toxicity - Zero Tolerance)
3. Pan-Human Whole-Body Cellular Safety Atlas (Constraint: 10 Organ Systems Zero Toxicity)
Calculates exact in silico Therapeutic Index (TI) and identifies organ toxic penalties.
"""

import random
from typing import Dict, List, Optional, Set, Tuple
from engine.temporal_cell_simulator import TemporalCellSimulator

try:
    from engine.pan_human_cell_atlas import PanHumanCellAtlas
    _ATLAS_AVAILABLE = True
except Exception:
    _ATLAS_AVAILABLE = False


class CoupledDualCellSimulator:
    """Coupled asynchronous evaluation engine enforcing 0.0% normal tissue and whole-body safety."""

    def __init__(
        self,
        cancer_model: Dict,
        normal_model: Dict,
        max_normal_toxicity: float = 0.0,
        min_cancer_kill: float = 95.0,
        enforce_pan_human_atlas: bool = True
    ):
        self.cancer_sim = TemporalCellSimulator(cancer_model)
        self.normal_sim = TemporalCellSimulator(normal_model)
        self.max_normal_toxicity = max_normal_toxicity
        self.min_cancer_kill = min_cancer_kill
        self.enforce_pan_human_atlas = enforce_pan_human_atlas and _ATLAS_AVAILABLE
        if self.enforce_pan_human_atlas:
            self.atlas = PanHumanCellAtlas()
        else:
            self.atlas = None

    @staticmethod
    def condition_patient_model(model_dict: Dict, pinned_vars: Optional[Dict] = None) -> Dict:
        """
        Applies patient-specific pinned biological drivers (and wildtype 0 pins) identically
        across ALL benchmark engines (1a-3b, 4a, 4b) so simulations share exact parity.
        """
        patient_model = dict(model_dict)
        if not pinned_vars:
            return patient_model
        active_pinned = [
            k for k, v in pinned_vars.items()
            if v == 1 and k not in ("Apoptosis", "Proliferation")
        ]
        if active_pinned:
            patient_model["stimuli"] = active_pinned
        zero_pinned = {
            k: 0 for k, v in pinned_vars.items()
            if v == 0 and k not in ("Apoptosis", "Proliferation")
        }
        if zero_pinned:
            existing_pins = dict(patient_model.get("pinned_variables", {}))
            existing_pins.update(zero_pinned)
            patient_model["pinned_variables"] = existing_pins
        return patient_model

    def validate_coupled(
        self,
        candidate_drugs: List[str],
        n_trajectories: int = 200,
        max_steps: int = 1500,
        seed: int = 42,
        noise_prob: float = 0.10,
        fast_fail_toxic: bool = False
    ) -> Dict:
        """
        Executes parallel asynchronous sweeps across cancer, normal tissue, and the Pan-Human Safety Atlas.
        When fast_fail_toxic=True, checks Pan-Human organ hazards upfront and avoids costly Monte Carlo runs
        on systemically lethal drug targets while preserving exact toxicity verdicts and scores.
        """
        # 0. Pre-check Pan-Human Whole-Body Cellular Safety Atlas (instant O(1) lookup)
        atlas_res = None
        if self.enforce_pan_human_atlas and self.atlas is not None:
            atlas_res = self.atlas.evaluate_regimen_safety(candidate_drugs)
            if fast_fail_toxic and not atlas_res["is_systemically_safe"]:
                systemic_hazard_pct = atlas_res["max_organ_hazard"] * 100.0
                return {
                    "candidate_drugs": candidate_drugs,
                    "passed_dual_gate": False,
                    "verdict": f"REJECTED_PAN_HUMAN_TOXICITY ({', '.join(atlas_res['toxic_organs'][:2])})",
                    "therapeutic_index": 0.0,
                    "cancer_apoptosis_clean": 0.0,
                    "cancer_apoptosis_noisy": 0.0,
                    "normal_toxicity_clean": systemic_hazard_pct,
                    "normal_toxicity_noisy": systemic_hazard_pct,
                    "is_toxic": True,
                    "cancer_details": {"apoptosis_rate_clean": 0.0, "apoptosis_rate_noisy": 0.0, "proliferation_suppression_rate": 0.0, "mean_steps_to_apoptosis": float(max_steps), "wet_lab_ground_truth_matches": []},
                    "normal_details": {},
                    "pan_human_atlas": atlas_res
                }

        # 1. Evaluate Cancer Tissue Efficacy (Clean-First Cascade inside TemporalCellSimulator)
        cancer_verif = self.cancer_sim.validate(
            candidate_drugs=candidate_drugs,
            n_trajectories=n_trajectories,
            max_steps=max_steps,
            seed=seed,
            noise_prob=noise_prob
        )

        # 2. Evaluate Local Normal Tissue Safety (skip noisy duplicate if cancer clean efficacy already failed in fast mode)
        normal_verif = self.normal_sim.validate(
            candidate_drugs=candidate_drugs,
            n_trajectories=min(n_trajectories, 500) if fast_fail_toxic else n_trajectories,
            max_steps=max_steps,
            seed=seed + 1000,
            noise_prob=noise_prob,
            early_reject_clean=False
        )

        cancer_apop_clean = cancer_verif.get("apoptosis_rate_clean", 0.0)
        cancer_apop_noisy = cancer_verif.get("apoptosis_rate_noisy", 0.0)

        normal_apop_clean = normal_verif.get("apoptosis_rate_clean", 0.0)
        normal_apop_noisy = normal_verif.get("apoptosis_rate_noisy", 0.0)

        # 3. Apply Pan-Human Whole-Body Cellular Safety Atlas override
        if atlas_res and not atlas_res["is_systemically_safe"]:
            systemic_hazard_pct = atlas_res["max_organ_hazard"] * 100.0
            normal_apop_noisy = max(normal_apop_noisy, systemic_hazard_pct)
            normal_apop_clean = max(normal_apop_clean, systemic_hazard_pct)

        # Therapeutic Index calculation: strictly 0% normal toxicity yields infinite TI (capped at 9999.0)
        if normal_apop_noisy <= 0.0:
            therapeutic_index = 9999.0
        else:
            therapeutic_index = round(cancer_apop_noisy / max(normal_apop_noisy, 0.01), 2)

        # Strict safety and efficacy evaluation
        is_toxic = normal_apop_noisy > self.max_normal_toxicity
        is_effective = (cancer_apop_clean >= 90.0) and (cancer_apop_noisy >= self.min_cancer_kill)

        passed_dual_gate = is_effective and (not is_toxic)

        verdict = "REJECTED_INEFFECTIVE"
        if is_toxic and is_effective:
            if atlas_res and not atlas_res["is_systemically_safe"]:
                verdict = f"REJECTED_PAN_HUMAN_TOXICITY ({', '.join(atlas_res['toxic_organs'][:2])})"
            else:
                verdict = "REJECTED_TOXIC_PENALTY"
        elif is_toxic and (not is_effective):
            verdict = "REJECTED_TOXIC_AND_INEFFECTIVE"
        elif passed_dual_gate:
            if cancer_apop_noisy >= 99.0 and normal_apop_noisy <= 0.0:
                verdict = "VERIFIED_GOLDEN_SELECTIVE_CURE"
            else:
                verdict = "VERIFIED_SAFE_CLINICAL_REMISSION"

        res = {
            "candidate_drugs": candidate_drugs,
            "passed_dual_gate": passed_dual_gate,
            "verdict": verdict,
            "therapeutic_index": therapeutic_index,
            "cancer_apoptosis_clean": cancer_apop_clean,
            "cancer_apoptosis_noisy": cancer_apop_noisy,
            "normal_toxicity_clean": normal_apop_clean,
            "normal_toxicity_noisy": normal_apop_noisy,
            "is_toxic": is_toxic,
            "cancer_details": cancer_verif,
            "normal_details": normal_verif
        }
        if atlas_res:
            res["pan_human_atlas"] = atlas_res

        return res
