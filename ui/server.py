"""
Portable TIMO-v2.5 Standalone Medical App Server.
Runs strictly TIMO-v2.5 (Drosophila Connectome 8-Skill SNN + Dual-Cell Safety Gate),
maintains a local SQLite drug & gene-citation KB in the app directory, and auto-selects
the fastest healthy compute hardware (CPU vs CUDA GPU) at startup.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

UI_DIR = Path(__file__).resolve().parent
APP_ROOT = UI_DIR.parent
for p in (APP_ROOT, APP_ROOT / "hospital_ingestion"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from engine.compute_selector import benchmark_and_select_device
from engine.fly_oncology_solver import FlyOncologySolver, OncologySolverConfig
from engine.pan_human_cell_atlas import PanHumanCellAtlas
from engine.resistance_immunity import calculate_resistance_immunity
from engine.telemetry_logger import OncologyTelemetryLogger
from engine.tseitin_cnf_encoder import TseitinCNFEncoder
from hospital_ingestion.hospital_ngs_adapter import HospitalNGSAdapter
from knowledge_db.drug_kb_sync import LocalDrugKB


class PortableMedicalBackend:
    """Self-contained medical decision support engine for TIMO-v2.5."""

    def __init__(self) -> None:
        self.atlas_path = APP_ROOT / "assets" / "cancer_subtypes_atlas.json"
        self.graph_path = APP_ROOT / "assets" / "graph_core.pt"
        self.db_path = APP_ROOT / "timo_drugs_kb.sqlite"

        self.subtypes: Dict[str, Dict[str, Any]] = json.loads(self.atlas_path.read_text(encoding="utf-8"))
        self.phca = PanHumanCellAtlas()
        self.kb = LocalDrugKB(self.db_path)
        self.cancel_event = threading.Event()
        self.live_status: Dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "step": 0,
            "max_steps": 0,
            "elapsed_sec": 0.0,
            "device": "",
            "message": "Idle",
        }

        print("[TIMO-Medical] Benchmarking TIMO-v2.5 solver speed on CPU vs GPU...")
        self.compute_profile = benchmark_and_select_device(self.graph_path, n_bench_steps=300)
        print(f"[TIMO-Medical] {self.compute_profile['reason']}")

        print("[TIMO-Medical] Checking live Drug & Gene Literature KB (DGIdb + PubMed)...")
        self.kb_status = self.kb.sync_from_global_sources(force=False)
        print(f"[TIMO-Medical] SQLite KB ready ({self.kb_status['sync_mode']} | Last Updated: {self.kb_status['last_updated_utc']} | Drugs: {self.kb_status['total_drugs']})")

    def list_subtypes(self) -> List[Dict[str, Any]]:
        out = []
        for k, v in self.subtypes.items():
            regs = v.get("timo_v25_regimens", [])
            # Clean programmer prefixes ("01_Lung_Cancer_NSCLC" -> "Lung Cancer (NSCLC)")
            raw_pc = v["primary_cancer"]
            pc_clean = raw_pc.split("_", 1)[1].replace("_", " ") if "_" in raw_pc and raw_pc[:2].isdigit() else raw_pc.replace("_", " ")
            status_medical = "Treatment-Refractory" if v["clinical_status"] == "UNRESOLVED" else "Standard-Responsive"
            out.append({
                "subtype_key": k,
                "primary_cancer": raw_pc,
                "primary_cancer_label": pc_clean,
                "cancer_display": v["cancer_display"],
                "genetic_mutation": v["genetic_mutation"],
                "clinical_subtype_label": f"{v['genetic_mutation']} [{status_medical}]",
                "clinical_status": v["clinical_status"],
                "status_medical": status_medical,
                "unique_safe_regimens": v.get("unique_safe_regimens", len(regs)),
                "top_regimen": regs[0]["active_drugs_str"] if regs else "N/A",
                "recommended_config": v.get("recommended_config", {}),
            })
        return out

    def _enrich_regimen(self, reg: Dict[str, Any]) -> Dict[str, Any]:
        drugs = reg.get("active_drugs", [])
        gene_bundles = [self.kb.get_gene_clinical_bundle(g) for g in drugs]
        organ_audit = self.phca.evaluate_regimen_safety(drugs)
        enriched = dict(reg)
        enriched["gene_details"] = gene_bundles
        enriched["organ_safety_audit"] = organ_audit
        enriched["dosage_policy"] = "Determined by treating oncologist per institutional protocol, BSA, and organ reserve."
        return enriched

    def get_triage_report(
        self,
        subtype_key: str,
        custom_pins: Optional[Dict[str, int]] = None,
        preferred_device: str = "auto",
        max_steps: Optional[int] = None,
        trajectories: Optional[int] = None,
    ) -> Dict[str, Any]:
        if subtype_key not in self.subtypes:
            raise KeyError(f"Unknown subtype: {subtype_key}")
        st = dict(self.subtypes[subtype_key])
        default_pins = st.get("pinned_states", {})

        # Smart Hybrid Check: did uploaded patient markers introduce any pin different from the Atlas subtype baseline?
        model = st.get("boolean_network_model", {})
        valid_nodes = set(model.get("rules", {}).keys()) | set(model.get("stimuli", []))
        changed_pins = {}
        if custom_pins:
            for k, v in custom_pins.items():
                if k in valid_nodes and k not in ("Apoptosis", "Proliferation") and default_pins.get(k, 0) != int(v):
                    changed_pins[k] = int(v)

        # If patient markers differ from Atlas defaults, run TIMO-v2.5 live on the patient-conditioned network!
        if changed_pins:
            return self.run_timo_v25_live(
                subtype_key,
                custom_pins=custom_pins,
                max_steps=max_steps,
                trajectories=trajectories,
                auto_triggered_by_diff=changed_pins,
                preferred_device=preferred_device,
            )

        enriched_regs = [self._enrich_regimen(r) for r in st.get("timo_v25_regimens", [])]
        return {
            "mode": "VERIFIED_ATLAS_TRIAGE",
            "engine_used": "TIMO-v2.5 (4B Full Connectome + Dual-Cell Safety Gate)",
            "patient_pins_diff": {},
            "subtype": {**st, "timo_v25_regimens": enriched_regs},
            "compute_profile": self.compute_profile,
            "kb_status": self.kb.get_sync_status(),
            "investigational_notice": (
                "TIMO-v2.5 Clinical Decision Support: Displays target genes, biological rationale, and "
                "updated drug status without fixed dosages. Requires physician PK/PD review prior to treatment."
            ),
        }

    def ingest_file(self, filename: str, content: str) -> Dict[str, Any]:
        parsed = HospitalNGSAdapter.parse_content(filename, content)
        hint = parsed.get("subtype_hint")
        if not hint:
            pins = parsed.get("derived_pins", {})
            if pins.get("FLT3_ITD") == 1:
                hint = "UNRESOLVED_AML_FLT3_ITD_Gilteritinib_Resistant"
            elif pins.get("KRAS_mut") == 1 or pins.get("KRAS_G12D") == 1:
                hint = "UNRESOLVED_PDAC_KRAS_G12D_Gemcitabine_Resistant"
            elif pins.get("EGFR_mut") == 1:
                hint = "SOLVED_NSCLC_EGFR_L858R_Osimertinib_Sensitive"
            elif pins.get("BRAF_mut") == 1:
                hint = "SOLVED_Melanoma_BRAF_V600E_Dabrafenib_Trametinib_Sensitive"
        parsed["recommended_subtype"] = hint if hint in self.subtypes else None
        return parsed

    def run_timo_v25_live(
        self,
        subtype_key: str,
        custom_pins: Optional[Dict[str, int]] = None,
        max_steps: Optional[int] = None,
        trajectories: Optional[int] = None,
        seed: int = 42,
        auto_triggered_by_diff: Optional[Dict[str, int]] = None,
        preferred_device: str = "auto",
    ) -> Dict[str, Any]:
        if subtype_key not in self.subtypes:
            raise KeyError(f"Unknown subtype: {subtype_key}")
        st = dict(self.subtypes[subtype_key])
        rc = st.get("recommended_config", {})
        eff_steps = int(max_steps) if max_steps else int(rc.get("recommended_max_steps", 25000))
        eff_traj = int(trajectories) if trajectories else int(rc.get("recommended_trajectories", 2000))
        eff_esc = int(rc.get("recommended_escalation_step", min(15000, eff_steps // 2)))
        model = dict(st["boolean_network_model"])
        valid_nodes = set(model.get("rules", {}).keys()) | set(model.get("stimuli", []))

        merged_pins = dict(st.get("pinned_states", {}))
        for k, v in (custom_pins or {}).items():
            if k in valid_nodes:
                merged_pins[k] = int(v)
        merged_pins["Apoptosis"] = 1
        merged_pins["Proliferation"] = 0

        m_copy = dict(model)
        pos_pins = [k for k, v in merged_pins.items() if v == 1 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
        neg_pins = [k for k, v in merged_pins.items() if v == 0 and k not in ("Apoptosis", "Proliferation") and k in valid_nodes]
        m_copy["stimuli"] = pos_pins if pos_pins else list(m_copy.get("stimuli", []))
        m_copy["negative_stimuli"] = neg_pins
        m_copy["phenotypes"] = {"cancer_state": {"Proliferation": 1, "Apoptosis": 0}, "curative_state": {"Apoptosis": 1, "Proliferation": 0}}

        t0 = time.perf_counter()
        self.cancel_event.clear()
        req_dev = (preferred_device or "auto").lower()
        if req_dev == "cpu":
            eff_device = "cpu"
        elif req_dev == "cuda":
            eff_device = "cuda" if self.compute_profile.get("gpu_name") else "cpu"
        else:
            eff_device = self.compute_profile["selected_device"]
        dev_label = eff_device.upper()
        self.live_status = {
            "active": True,
            "phase": "encoding",
            "step": 0,
            "max_steps": eff_steps,
            "elapsed_sec": 0.0,
            "device": dev_label,
            "message": f"Encoding patient 3-CNF GRN & initializing TIMO-v2.5 on {dev_label}...",
        }

        backend_ref = self
        class _LiveStdoutCapture(io.StringIO):
            def write(self, s: str) -> int:
                for raw_line in s.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    backend_ref.live_status["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                    if "[Step" in line:
                        backend_ref.live_status["phase"] = "searching"
                        backend_ref.live_status["message"] = line
                        try:
                            after_step = line.split("[Step", 1)[1].split("/", 1)[0].strip().replace(",", "")
                            backend_ref.live_status["step"] = int(after_step)
                        except Exception:
                            pass
                    elif "VERIF" in line or "Monte Carlo" in line or "Trajectories" in line:
                        backend_ref.live_status["phase"] = "verifying"
                        backend_ref.live_status["message"] = line[:140]
                    elif "SUCCESS" in line or "SOLVED" in line:
                        backend_ref.live_status["phase"] = "finalizing"
                        backend_ref.live_status["message"] = line[:140]
                return super().write(s)

        tmp_path = Path(tempfile.mkdtemp(prefix="timo_live_"))
        try:
            cnf_p = tmp_path / "patient.cnf"
            map_p = tmp_path / "patient.mapping.json"
            TseitinCNFEncoder(m_copy).export_dimacs(cnf_p, map_p)
            pinned_vars = json.loads(map_p.read_text(encoding="utf-8"))["pinned_variables"]

            cfg = OncologySolverConfig(
                max_steps=eff_steps,
                seed=seed,
                max_allowed_drugs=3,
                adaptive_ladder=True,
                escalation_step=eff_esc,
                validation_noise=0.10,
                validation_trajectories=eff_traj,
                preferred_device=eff_device,
                enable_gaba=True,
                enable_synergy_flips=True,
                enable_octopamine=True,
                enable_clause_weights=True,
                enable_food_patch=True,
                enable_saccades=True,
                enable_blocking_clauses=True,
                enable_sensory_diffusion=True,
            )
            logger = OncologyTelemetryLogger(base_log_dir=tmp_path, run_name=f"timo_live_{subtype_key}", noise_percent=10.0)
            self.live_status["phase"] = "searching"
            self.live_status["message"] = f"Running TIMO-v2.5 on {dev_label} (0 / {eff_steps:,} steps)..."
            try:
                with contextlib.redirect_stdout(_LiveStdoutCapture()):
                    solver = FlyOncologySolver(
                        cnf_p, map_p, model_dict=model, graph_path=self.graph_path, cfg=cfg, logger=logger, pinned_vars=pinned_vars, cancel_event=self.cancel_event
                    )
                    res = solver.solve()
            finally:
                for attr in list(vars(logger).values()):
                    if hasattr(attr, "close"):
                        try:
                            attr.close()
                        except Exception:
                            pass
        finally:
            self.live_status["active"] = False
            self.live_status["phase"] = "done"
            self.live_status["elapsed_sec"] = round(time.perf_counter() - t0, 1)
            shutil.rmtree(tmp_path, ignore_errors=True)

        dt = round(time.perf_counter() - t0, 2)
        drugs = res.get("active_drugs", [])
        imm, tier, _ = calculate_resistance_immunity(drugs)
        live_reg = self._enrich_regimen({
            "rank": 1,
            "active_drugs": drugs,
            "active_drugs_str": " + ".join(drugs) or "None",
            "frequency": 1,
            "cohort_pct": 100.0,
            "drug_count": len(drugs),
            "inhibited_genes": " + ".join(drugs),
            "clinical_drug_regimen_nodose": "See SQLite Drug Matches Below (Dosage Determined by Physician)",
            "regimen_tier": tier,
            "resistance_immunity_pct": imm,
            "cancer_kill_clean": res.get("apoptosis_rate_clean", 0.0),
            "cancer_kill_noisy": res.get("apoptosis_rate_noisy", 0.0),
            "normal_toxicity": res.get("normal_toxicity", 0.0),
            "median_steps": res.get("steps_taken", 0),
            "elapsed_seconds": dt,
            "status": res.get("status"),
        })

        atlas_regs = [self._enrich_regimen(r) for r in st.get("timo_v25_regimens", [])[:2]]
        return {
            "mode": "LIVE_PATIENT_SPECIFIC_TIMO_V25",
            "engine_used": f"TIMO-v2.5 Live ({dev_label})",
            "patient_pins_diff": auto_triggered_by_diff or {},
            "conditioned_pins_used": pinned_vars,
            "live_result": live_reg,
            "subtype": {**st, "timo_v25_regimens": atlas_regs},
            "compute_profile": self.compute_profile,
            "kb_status": self.kb.get_sync_status(),
            "investigational_notice": (
                "TIMO-v2.5 Patient-Specific Live Inference: Executed on conditioned 3-CNF derived from uploaded patient data. "
                "Dosages are omitted intentionally and must be set by the treating physician."
            ),
        }


class PortableHandler(BaseHTTPRequestHandler):
    backend: PortableMedicalBackend = None

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_html(UI_DIR / "index.html")
            return
        if parsed.path == "/api/health":
            self._send_json({
                "status": "ok",
                "engine": "TIMO-v2.5",
                "compute_profile": self.backend.compute_profile,
                "kb_status": self.backend.kb.get_sync_status(),
                "subtypes_count": len(self.backend.subtypes),
            })
            return
        if parsed.path == "/api/live_status":
            self._send_json(self.backend.live_status)
            return
        if parsed.path == "/api/subtypes":
            self._send_json({"subtypes": self.backend.list_subtypes()})
            return
        if parsed.path == "/api/samples":
            samples = {}
            for fn in ("sample_patient_nsclc_ngs.maf", "sample_patient_blood_test.csv"):
                p = APP_ROOT / "hospital_ingestion" / fn
                if p.exists():
                    samples[fn] = p.read_text(encoding="utf-8")
            self._send_json({"samples": samples})
            return
        if parsed.path == "/api/triage":
            sub = parse_qs(parsed.query).get("subtype", [""])[0]
            try:
                self._send_json(self.backend.get_triage_report(sub))
            except KeyError as e:
                self._send_json({"error": str(e)}, 404)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, 400)
            return

        if parsed.path == "/api/sync_kb":
            st = self.backend.kb.sync_from_global_sources(force=True)
            self._send_json({"kb_status": st})
            return

        if parsed.path == "/api/stop_solve":
            self.backend.cancel_event.set()
            self.backend.live_status["active"] = False
            self.backend.live_status["phase"] = "stopped"
            self.backend.live_status["message"] = "Stopped by user."
            self._send_json({"stopped": True})
            return

        if parsed.path == "/api/ingest":
            try:
                res = self.backend.ingest_file(body.get("filename", "upload.csv"), body.get("content", ""))
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 400)
            return

        if parsed.path == "/api/triage":
            try:
                res = self.backend.get_triage_report(
                    body.get("subtype", ""),
                    custom_pins=body.get("derived_pins"),
                    preferred_device=body.get("preferred_device", "auto"),
                    max_steps=body.get("max_steps"),
                    trajectories=body.get("trajectories"),
                )
                self._send_json(res)
            except KeyError as e:
                self._send_json({"error": str(e)}, 404)
            return

        if parsed.path == "/api/live_solve":
            try:
                res = self.backend.run_timo_v25_live(
                    body.get("subtype", ""),
                    custom_pins=body.get("derived_pins"),
                    max_steps=body.get("max_steps"),
                    trajectories=body.get("trajectories"),
                    seed=int(body.get("seed", 42)),
                    preferred_device=body.get("preferred_device", "auto"),
                )
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def log_message(self, fmt: str, *args) -> None:
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="TIMO-v2.5 Portable Medical CDSS")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    PortableHandler.backend = PortableMedicalBackend()
    ThreadingHTTPServer.daemon_threads = True
    try:
        server = ThreadingHTTPServer((args.host, args.port), PortableHandler)
    except OSError as e:
        print(f"[TIMO-Medical] Port {args.port} is already in use ({e}). Open http://{args.host}:{args.port}/ or stop the existing server.")
        return
    url = f"http://{args.host}:{args.port}/"
    print(f"[TIMO-Medical] Portable CDSS running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
