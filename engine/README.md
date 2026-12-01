# engine/
Core `TIMO-v2.5` neuromorphic and cellular simulation modules (all comparison baselines omitted for lightweight portable deployment):
- **`compute_selector.py`:** Startup micro-benchmark comparing CPU vs CUDA GPU execution latency (`ms/step`) and selecting the faster device automatically.
- **`fly_oncology_solver.py`:** `TIMO-v2.5` Drosophila connectome 8-skill SNN solver (`preferred_device` auto-selected).
- **`coupled_dual_simulator.py` & `temporal_cell_simulator.py`:** Asynchronous cancer eradication (`>= 95%` noisy apoptosis) + healthy-tissue (`0.0%` toxicity) + 10-organ `PanHumanCellAtlas` safety gate.
- **`tseitin_cnf_encoder.py`:** Converts patient-conditioned Boolean networks (`PROFILE` binarization + Tseitin 1968 transformation) into DIMACS 3-CNF clauses.
- **`resistance_immunity.py`:** Multi-axis relapse immunity scorer (`TIER_1` Doublet / `TIER_2` Triplet).
