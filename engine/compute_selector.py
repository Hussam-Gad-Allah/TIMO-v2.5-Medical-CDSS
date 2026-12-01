"""
Automatic Compute Hardware Selector (Real TIMO-v2.5 CPU vs CUDA GPU Benchmark).
Benchmarks the actual FlyOncologySolver loop (FlyBrainSNN + OncologyClauseEvaluator +
greedy descent + sensory diffusion) on CPU vs CUDA GPU at startup and selects the faster device.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import torch

from engine.fly_oncology_solver import FlyOncologySolver, OncologySolverConfig
from engine.telemetry_logger import OncologyTelemetryLogger
from engine.tseitin_cnf_encoder import TseitinCNFEncoder


def benchmark_and_select_device(graph_path: Path, n_bench_steps: int = 300) -> Dict[str, Any]:
    """Benchmarks real FlyOncologySolver execution on CPU vs CUDA GPU and picks the faster one."""
    atlas_path = graph_path.parent / "cancer_subtypes_atlas.json"
    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    # Use a standard NSCLC model for a realistic 108-var / 263-clause benchmark
    sample = atlas.get("UNRESOLVED_NSCLC_EGFR_T790M_C797S_Resistant") or next(iter(atlas.values()))
    model = dict(sample["boolean_network_model"])
    pins = sample.get("pinned_states", {})
    valid_nodes = set(model.get("rules", {}).keys()) | set(model.get("stimuli", []))
    pos = [k for k, v in pins.items() if v == 1 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
    neg = [k for k, v in pins.items() if v == 0 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
    m_copy = dict(model)
    m_copy["stimuli"] = pos if pos else list(m_copy.get("stimuli", []))
    m_copy["negative_stimuli"] = neg
    m_copy["phenotypes"] = {"cancer_state": {"Proliferation": 1, "Apoptosis": 0}, "curative_state": {"Apoptosis": 1, "Proliferation": 0}}

    def _bench_solver(dev: str) -> float:
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            cnf_p, map_p = tp / "bench.cnf", tp / "bench.mapping.json"
            TseitinCNFEncoder(m_copy).export_dimacs(cnf_p, map_p)
            pvars = json.loads(map_p.read_text(encoding="utf-8"))["pinned_variables"]
            cfg = OncologySolverConfig(
                max_steps=n_bench_steps,
                seed=42,
                preferred_device=dev,
                validation_trajectories=50,
                validation_noise=0.10,
                enable_gaba=True,
                enable_synergy_flips=True,
                enable_octopamine=True,
                enable_clause_weights=True,
                enable_food_patch=True,
                enable_saccades=True,
                enable_blocking_clauses=True,
                enable_sensory_diffusion=True,
            )
            lg = OncologyTelemetryLogger(base_log_dir=tp, run_name=f"bench_{dev}", noise_percent=10.0)
            with contextlib.redirect_stdout(io.StringIO()):
                solver = FlyOncologySolver(cnf_p, map_p, model_dict=None, graph_path=graph_path, cfg=cfg, logger=lg, pinned_vars=pvars)
                t0 = time.perf_counter()
                solver.solve()
                if dev == "cuda":
                    torch.cuda.synchronize()
                return time.perf_counter() - t0

    cpu_s = round(_bench_solver("cpu"), 3)
    gpu_s = None
    gpu_name = None
    selected = "cpu"
    reason = f"CPU selected ({cpu_s}s for {n_bench_steps} TIMO steps; no CUDA GPU detected)"

    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            gpu_s = round(_bench_solver("cuda"), 3)
            if gpu_s < cpu_s:
                selected = "cuda"
                speedup = round(cpu_s / max(1e-6, gpu_s), 2)
                reason = f"GPU selected ({gpu_name}, {speedup}x faster: {gpu_s}s vs CPU {cpu_s}s)"
            else:
                selected = "cpu"
                reason = f"CPU selected ({cpu_s}s faster than GPU {gpu_s}s for single-patient sparse SNN)"
        except Exception as e:
            selected = "cpu"
            reason = f"CPU fallback ({cpu_s}s; GPU bench failed: {e})"

    return {
        "selected_device": selected,
        "gpu_name": gpu_name,
        "cpu_bench_s": cpu_s,
        "gpu_bench_s": gpu_s,
        "bench_steps": n_bench_steps,
        "reason": reason,
    }
