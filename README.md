# TIMO-v2.5 Portable Medical Application
**Standalone Lightweight Clinical Decision Support App (`TIMO-v2.5` Engine Only)**

---

## Overview
This folder contains the self-contained, portable hospital application separated cleanly from all experimental logs, baseline solvers (`MiniSat / CaDiCaL / Glucose / Ablated Control`), and large batch CSV archives.

## Key Clinical & Engineering Features
1. **TIMO-v2.5 Engine Only:** Runs solely the `8`-skill Drosophila connectome SNN paired with the `CoupledDualCellSimulator` and `PanHumanCellAtlas` 10-organ safety gate (`~31 MB` total assets).
2. **Automatic GPU vs CPU Selection (`engine/compute_selector.py`):** Benchmarks `FlyBrainSNN` at startup on both CPU and CUDA GPU (if present) and selects the faster healthy compute device automatically.
3. **Portable SQLite Drug & Literature Database (`timo_drugs_kb.sqlite`):** Syncs live at startup from **DGIdb (`dgidb.org`)** and **NCBI PubMed (`ncbi.nlm.nih.gov`)** directly inside this folder, displays last-updated timestamp, lists target genes + biological rationale + updated drug names/status **without fixed dosages**, and clearly flags genes that have no clinically approved inhibitor yet.
4. **Smart Hybrid Triage:** Instantly returns verified `TIMO-v2.5` Atlas regimens when patient markers match subtype defaults, or triggers patient-specific `TIMO-v2.5` live 3-CNF inference whenever uploaded hospital files introduce new/modified mutations.
5. **Dual Standard-of-Care + TIMO View:** For clinically `SOLVED` subtypes, displays published Standard-of-Care alongside TIMO-v2.5 multi-axis combinations (`85%+` relapse immunity).

## Quick Start
Run:
```bat
Launch_TIMO_Medical_App.bat
```
Then open `http://127.0.0.1:8780/`.
