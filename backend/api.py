"""FastAPI server for the AeroTwin Physics-Informed Neural Network Digital Twin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.meshing.turbine_blade import parse_uploaded_cad
from backend.models.losses import compute_heat_pinn_losses
from backend.models.pinn import AeroTwinPINN, DataOnlyBaselineMLP, chunked_accelerated_inference, get_optimal_device
from backend.physics.pde import DEFAULT_CONFIG, heat_pde_residual_torch, thermal_stress_mpa

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"

app = FastAPI(
    title="AeroTwin SciML Digital Twin API",
    version="1.0.0",
    description="Physics-Informed Neural Network inference, Physics Audit, Inverse Discovery & 3D Turbine Blade API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AppState:
    def __init__(self):
        self.device = get_optimal_device()
        self.loaded = False
        self.blade_mesh: Dict[str, Any] = {}
        self.timeline: Dict[str, np.ndarray] = {}
        self.collocation: Dict[str, np.ndarray] = {}
        self.audit: Dict[str, Any] = {}
        self.inverse: Dict[str, Any] = {}
        self.benchmarks: Dict[str, Any] = {}
        self.forward_model: Optional[AeroTwinPINN] = None
        self.baseline_model: Optional[DataOnlyBaselineMLP] = None
        self.inverse_model: Optional[AeroTwinPINN] = None

    def load(self):
        if self.loaded:
            return
        mesh_path = ARTIFACTS_DIR / "blade_mesh.json"
        if not mesh_path.exists():
            raise RuntimeError(f"Artifacts not found in {ARTIFACTS_DIR}. Run 'python -m backend.train' first.")

        self.blade_mesh = json.loads(mesh_path.read_text())
        self.audit = json.loads((ARTIFACTS_DIR / "physics_audit.json").read_text())
        self.inverse = json.loads((ARTIFACTS_DIR / "inverse_results.json").read_text())
        self.benchmarks = json.loads((ARTIFACTS_DIR / "benchmarks.json").read_text())

        tl = np.load(ARTIFACTS_DIR / "timeline.npz")
        self.timeline = {k: tl[k] for k in tl.files}

        cl = np.load(ARTIFACTS_DIR / "collocation.npz")
        self.collocation = {k: cl[k] for k in cl.files}

        # Load Forward PINN
        fwd_ckpt = torch.load(ARTIFACTS_DIR / "forward_pinn.pt", map_location=self.device, weights_only=False)
        fwd = AeroTwinPINN(
            hidden_width=fwd_ckpt["hidden_width"],
            num_layers=fwd_ckpt["num_layers"],
            use_residual=True,
            hard_ic=fwd_ckpt["hard_ic"],
            ic_gamma=fwd_ckpt["ic_gamma"],
            inverse_k=False,
            cfg=DEFAULT_CONFIG,
        ).to(self.device)
        fwd.load_state_dict(fwd_ckpt["state_dict"])
        fwd.eval()
        self.forward_model = fwd

        # Load Baseline MLP
        b_ckpt = torch.load(ARTIFACTS_DIR / "baseline_mlp.pt", map_location=self.device, weights_only=False)
        base = DataOnlyBaselineMLP(hidden_width=b_ckpt["hidden_width"], num_layers=b_ckpt["num_layers"], cfg=DEFAULT_CONFIG).to(self.device)
        base.load_state_dict(b_ckpt["state_dict"])
        base.eval()
        self.baseline_model = base

        # Load Inverse PINN
        inv_ckpt = torch.load(ARTIFACTS_DIR / "inverse_pinn.pt", map_location=self.device, weights_only=False)
        inv = AeroTwinPINN(
            hidden_width=inv_ckpt["hidden_width"],
            num_layers=inv_ckpt["num_layers"],
            use_residual=True,
            hard_ic=inv_ckpt["hard_ic"],
            ic_gamma=inv_ckpt["ic_gamma"],
            inverse_k=True,
            k_init=float(inv_ckpt["k_init"]),
            cfg=DEFAULT_CONFIG,
        ).to(self.device)
        inv.load_state_dict(inv_ckpt["state_dict"])
        inv.eval()
        self.inverse_model = inv

        self.loaded = True


state = AppState()


@app.on_event("startup")
def _startup():
    try:
        state.load()
    except RuntimeError as exc:
        print(f"[API Startup Warning] {exc}")


def _ensure_loaded():
    if not state.loaded:
        state.load()


class PointQueryRequest(BaseModel):
    x: float = Field(..., description="Dimensionless chordwise coordinate x* = x/L_ref")
    y: float = Field(..., description="Dimensionless thickness coordinate y* = y/L_ref")
    z: float = Field(..., ge=0.0, le=1.0, description="Dimensionless span z* = z/L_ref in [0,1]")
    t_s: float = Field(..., ge=0.0, le=10.0, description="Physical time in seconds [0,10]")


class LiveInverseRequest(BaseModel):
    k_init: float = Field(8.0, ge=2.0, le=50.0, description="Initial guess for k [W/(m*K)]")
    epochs: int = Field(22, ge=8, le=40, description="Number of PDE-constrained inverse iterations")
    noise_std_K: float = Field(4.5, ge=0.0, le=25.0, description="Thermocouple noise std [K]")


@app.get("/api/health")
def health():
    _ensure_loaded()
    return {
        "status": "ok",
        "device": str(state.device),
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "model_loaded": state.loaded,
        "forward_pinn_params": state.forward_model.count_parameters() if state.forward_model else 0,
        "discovered_k": state.inverse.get("k_discovered"),
        "true_k": DEFAULT_CONFIG.k_true,
    }


@app.get("/api/blade/mesh")
def get_blade_mesh():
    _ensure_loaded()
    return state.blade_mesh


@app.get("/api/collocation/sample")
def get_collocation_sample(max_interior: int = Query(1500, ge=100, le=2500)):
    _ensure_loaded()
    return {
        "interior": state.collocation["interior"][:max_interior, :3].tolist(),
        "boundary": state.collocation["boundary"][:700, :3].tolist(),
        "root": state.collocation["root"][:200, :3].tolist(),
        "tip": state.collocation["tip"][:150, :3].tolist(),
    }


def _compute_field_for_mode(frame_idx: int, mode: str) -> np.ndarray:
    pinn = state.timeline["pinn_K"][frame_idx]
    ref = state.timeline["reference_K"][frame_idx]
    base = state.timeline["baseline_K"][frame_idx]
    stress = state.timeline["stress_MPa"][frame_idx]
    res = state.timeline["residual"][frame_idx]

    if mode == "pinn":
        return pinn
    if mode == "baseline":
        return base
    if mode == "reference":
        return ref
    if mode == "error":
        return np.abs(pinn - ref)
    if mode == "baseline_error":
        return np.abs(base - ref)
    if mode == "stress":
        return stress
    if mode == "residual":
        return res
    raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")


@app.get("/api/simulation/frame")
def get_simulation_frame(
    t: float = Query(10.0, ge=0.0, le=10.0),
    mode: str = Query("pinn"),
):
    _ensure_loaded()
    times = state.timeline["times_s"]
    idx = int(np.argmin(np.abs(times - t)))
    vals = _compute_field_for_mode(idx, mode)
    pinn_k = state.timeline["pinn_K"][idx]
    ref_k = state.timeline["reference_K"][idx]
    stress_v = state.timeline["stress_MPa"][idx]
    res_v = state.timeline["residual"][idx]

    return {
        "time_s": float(times[idx]),
        "frame_index": idx,
        "mode": mode,
        "values": np.round(vals, 3).tolist(),
        "stats": {
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "pinn_max_K": float(np.max(pinn_k)),
            "pinn_min_K": float(np.min(pinn_k)),
            "pinn_mean_K": float(np.mean(pinn_k)),
            "peak_stress_MPa": float(np.max(stress_v)),
            "mean_residual": float(np.mean(res_v)),
            "mae_vs_fvm_K": float(np.mean(np.abs(pinn_k - ref_k))),
        },
    }


@app.get("/api/simulation/timeline")
def get_simulation_timeline():
    """Return full 41-frame 10-second dataset for ultra-smooth 60 FPS browser playback."""
    _ensure_loaded()
    times = state.timeline["times_s"].tolist()
    return {
        "times_s": [round(t, 2) for t in times],
        "num_frames": len(times),
        "modes": {
            "pinn": np.round(state.timeline["pinn_K"], 1).tolist(),
            "baseline": np.round(state.timeline["baseline_K"], 1).tolist(),
            "reference": np.round(state.timeline["reference_K"], 1).tolist(),
            "error": np.round(np.abs(state.timeline["pinn_K"] - state.timeline["reference_K"]), 1).tolist(),
            "stress": np.round(state.timeline["stress_MPa"], 1).tolist(),
            "residual": np.round(state.timeline["residual"], 4).tolist(),
        },
        "global_ranges": {
            "pinn": [420.0, float(np.max(state.timeline["pinn_K"]))],
            "baseline": [float(np.min(state.timeline["baseline_K"])), float(np.max(state.timeline["baseline_K"]))],
            "reference": [420.0, float(np.max(state.timeline["reference_K"]))],
            "error": [0.0, float(np.percentile(np.abs(state.timeline["pinn_K"] - state.timeline["reference_K"]), 99))],
            "stress": [0.0, float(np.max(state.timeline["stress_MPa"]))],
            "residual": [0.0, float(np.percentile(state.timeline["residual"], 98))],
        },
    }


@app.post("/api/inference/query")
def query_point_inference(req: PointQueryRequest):
    """Live PyTorch PINN autograd point probe returning T, stress, derivatives, and PDE residual."""
    _ensure_loaded()
    tau = req.t_s / DEFAULT_CONFIG.t_max
    coords = torch.tensor([[req.x, req.y, req.z, tau]], dtype=torch.float32, device=state.device, requires_grad=True)

    theta = state.forward_model(coords)
    pde = heat_pde_residual_torch(theta, coords, DEFAULT_CONFIG.k_true, cfg=DEFAULT_CONFIG, create_graph=False)

    T_pinn = float(DEFAULT_CONFIG.T_ref + DEFAULT_CONFIG.dT_ref * theta.item())
    with torch.inference_mode():
        b_theta = state.baseline_model(coords.detach()).item()
        inv_theta = state.inverse_model(coords.detach()).item()
    T_base = float(DEFAULT_CONFIG.T_ref + DEFAULT_CONFIG.dT_ref * b_theta)
    T_inv = float(DEFAULT_CONFIG.T_ref + DEFAULT_CONFIG.dT_ref * inv_theta)

    times = state.timeline["times_s"]
    idx = int(np.argmin(np.abs(times - req.t_s)))
    mean_T = float(np.mean(state.timeline["pinn_K"][idx]))
    stress_val = float(thermal_stress_mpa(np.array([T_pinn]), mean_T, cfg=DEFAULT_CONFIG)[0])

    # Physical unit conversions
    dT_dt_K_s = float(pde["d_t"].item() * DEFAULT_CONFIG.dT_ref / DEFAULT_CONFIG.t_max)
    grad_mag_K_mm = float(
        np.sqrt(pde["d_x"].item() ** 2 + pde["d_y"].item() ** 2 + pde["d_z"].item() ** 2)
        * DEFAULT_CONFIG.dT_ref
        / (DEFAULT_CONFIG.blade_span * 1000.0)
    )

    return {
        "input": {"x": req.x, "y": req.y, "z": req.z, "t_s": req.t_s},
        "physical_mm": {
            "x_mm": round(req.x * DEFAULT_CONFIG.blade_span * 1000.0, 2),
            "y_mm": round(req.y * DEFAULT_CONFIG.blade_span * 1000.0, 2),
            "z_mm": round(req.z * DEFAULT_CONFIG.blade_span * 1000.0, 2),
        },
        "temperature_K": round(T_pinn, 2),
        "temperature_C": round(T_pinn - 273.15, 2),
        "baseline_temperature_K": round(T_base, 2),
        "inverse_temperature_K": round(T_inv, 2),
        "thermal_stress_MPa": round(stress_val, 1),
        "dT_dt_K_per_s": round(dT_dt_K_s, 2),
        "grad_T_K_per_mm": round(grad_mag_K_mm, 2),
        "laplacian_dimless": round(float(pde["laplacian"].item()), 4),
        "pde_residual_abs": round(abs(float(pde["residual"].item())), 5),
        "cooling_sink_term": round(float(pde["cooling_term"].item()), 5),
    }


@app.get("/api/audit/physics")
def get_physics_audit():
    _ensure_loaded()
    return state.audit


@app.get("/api/inverse/results")
def get_inverse_results():
    _ensure_loaded()
    return state.inverse


@app.post("/api/inverse/run")
def run_live_inverse_discovery(req: LiveInverseRequest):
    """Run an interactive live PDE-constrained Inverse Discovery session from k_init."""
    _ensure_loaded()
    from backend.models.inverse_solver import discover_thermal_conductivity_bilevel
    from backend.simulation.reference_solver import interpolate_fvm_surface_at_points, solve_blade_fvm_3d

    rng = np.random.default_rng(2026)
    fvm_true = solve_blade_fvm_3d(nx=28, ny=18, nz=22, n_steps=25, use_splu=True, cfg=DEFAULT_CONFIG)
    sensors = state.blade_mesh["sensors"]
    sens_xyz = np.asarray([s["position"] for s in sensors], dtype=np.float32)
    t_idxs = np.linspace(3, fvm_true["n_steps"], 9, dtype=int)
    sens_clean = interpolate_fvm_surface_at_points(fvm_true, sens_xyz, tau_indices=t_idxs)
    sens_noisy = sens_clean + rng.normal(0.0, req.noise_std_K / DEFAULT_CONFIG.dT_ref, size=sens_clean.shape)

    int_idxs = np.argwhere(~fvm_true["is_boundary"]).reshape(-1)
    chosen = int_idxs[np.linspace(0, len(int_idxs) - 1, 16, dtype=int)]
    int_noisy = fvm_true["snapshots"][t_idxs][:, chosen] + rng.normal(
        0.0, req.noise_std_K / DEFAULT_CONFIG.dT_ref, size=(len(t_idxs), len(chosen))
    )

    res = discover_thermal_conductivity_bilevel(
        sensor_xyz=sens_xyz,
        sensor_t_idxs=t_idxs,
        sensor_theta_noisy=sens_noisy,
        interior_cell_idxs=chosen,
        interior_t_idxs=t_idxs,
        interior_theta_noisy=int_noisy,
        k_init=req.k_init,
        max_iters=req.epochs,
        grid_shape=(28, 18, 22),
        n_steps=25,
        cfg=DEFAULT_CONFIG,
    )
    res["noise_std_K"] = req.noise_std_K
    res["epochs"] = req.epochs
    return res


@app.get("/api/benchmarks")
def get_benchmarks():
    _ensure_loaded()
    return state.benchmarks


@app.post("/api/mesh/upload")
async def upload_custom_cad(file: UploadFile = File(...), t_s: float = Query(10.0, ge=0.0, le=10.0)):
    """Ingest a custom .stl or .obj CAD mesh and return PINN thermal predictions across its nodes."""
    _ensure_loaded()
    content = await file.read()
    try:
        parsed = parse_uploaded_cad(content, file.filename or "blade.obj", max_sample_pts=4000)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    grid_pts = parsed["sample_grid"]
    tau = t_s / DEFAULT_CONFIG.t_max
    coords = np.concatenate([grid_pts, np.full((len(grid_pts), 1), tau, dtype=np.float32)], axis=-1)
    theta_pred, perf = chunked_accelerated_inference(state.forward_model, coords, device=state.device)
    temps_K = DEFAULT_CONFIG.T_ref + DEFAULT_CONFIG.dT_ref * theta_pred

    return {
        "filename": parsed["filename"],
        "num_vertices": parsed["num_vertices"],
        "num_faces": parsed["num_faces"],
        "sampled_nodes": len(grid_pts),
        "time_s": t_s,
        "original_bbox_min": parsed["original_bbox_min"],
        "original_bbox_max": parsed["original_bbox_max"],
        "inference_stats": perf,
        "temperature_stats_K": {
            "min": round(float(np.min(temps_K)), 2),
            "mean": round(float(np.mean(temps_K)), 2),
            "max": round(float(np.max(temps_K)), 2),
        },
        "preview_vertices": grid_pts[:1500].tolist(),
        "preview_temps_K": np.round(temps_K[:1500], 1).tolist(),
    }
