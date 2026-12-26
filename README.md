# AeroTwin — Physics-Informed Neural Network (PINN) Turbine Blade Digital Twin

**AeroTwin** is a full-stack Scientific Machine Learning (SciML) digital twin that predicts the transient 3D thermal distribution and thermo-elastic stress across a **CMSX-4 single-crystal Ni-superalloy High-Pressure Turbine (HPT) rotor blade** over a 10-second startup thermal shock window.

Instead of relying purely on large failure datasets, AeroTwin embeds the governing **3D transient heat conduction PDE**, **Robin convective boundary conditions**, **internal serpentine cooling sinks**, and a **hard initial-condition ansatz** directly inside the PyTorch automatic-differentiation loss function — plus an independent **DeepXDE** verification module, a **2D Navier-Stokes + Energy** gas-flow residual audit, **Inverse Discovery** of unknown alloy thermal conductivity, and an interactive **React + Three.js** 3D WebGL Digital Twin dashboard.

---

## Key Verified Results

All numbers below are measured directly on the saved checkpoints in `backend/artifacts/`:

| Metric | AeroTwin PINN | Data-Only MLP (Same 6 Sensors) | Improvement |
|---|---|---|---|
| Volumetric MAE vs 3D FVM Reference | **39.50 K** | 232.12 K | **5.88× lower error** |
| Volumetric Relative $L_2(T)$ Error | **5.55%** | 35.24% | **6.35× lower error** |
| Unseen Collocation Mean \|PDE Residual\| (3,000 pts) | **0.1062** | 0.9030 | **8.5× better physics** |
| DeepXDE 2D Cross-Section Analytical $L_2$ Error | **0.93%** | — | Adam + L-BFGS verified |
| Inverse Discovery $k$ ($k_0 = 6.0$ or $32.0 \to$ true $15.0$) | **15.067 W/(m·K)** | — | **0.45% error** (4.21 K noise floor) |
| Peak Chunked Inference Throughput | **1,023,645 pts/s** | — | **4.9× faster** than Fine 3D FVM (CPU) |

> **Hardware acceleration ready**: `backend/models/pinn.py` automatically selects `CUDA > MPS > CPU` and supports AMP mixed-precision (`torch.amp.autocast`) chunked inference for millions of collocation points.

---

## Architecture

```text
d:\projects\AeroTwin
├── backend/
│   ├── physics/pde.py               # CMSX-4 material constants, 3D Heat PDE, linear-flux Robin BC,
│   │                                # internal serpentine cooling sink, & 2D Navier-Stokes + Energy PDEs
│   ├── meshing/turbine_blade.py     # Parametric twisted/tapered NACA airfoil CAD mesh, Sobol collocation
│   │                                # sampler, 16-station thermocouples, & .OBJ/.STL CAD upload parser
│   ├── models/
│   │   ├── pinn.py                  # Residual Tanh PINN (hard IC ansatz), Data-Only MLP, NS-Energy PINN,
│   │   │                            # GPU/AMP chunked inference engine
│   │   ├── losses.py                # Autograd PDE + linear-flux Robin BC + root/tip + energy conservation loss
│   │   ├── deepxde_pinn.py          # Independent DeepXDE 1.15 (PyTorch backend) Adam + L-BFGS verifier
│   │   └── inverse_solver.py        # Bi-level PDE-constrained log-k discovery from noisy sensor data
│   ├── simulation/
│   │   └── reference_solver.py      # Conservative 3D Finite-Volume (SuperLU) transient heat solver & benchmarks
│   ├── train.py                     # End-to-end training, audit, & artifact export pipeline
│   ├── api.py                       # FastAPI server (timeline, live autograd probe, inverse lab, CAD upload)
│   ├── artifacts/                   # Trained .pt checkpoints, 41-frame timeline.npz, mesh & JSON reports
│   └── tests/test_aerotwin.py       # Automated pytest scientific & quality audit suite
├── frontend/                        # React 18 + Vite + TypeScript + Three.js + Recharts dashboard
│   └── src/
│       ├── App.tsx                  # Cockpit layout, live telemetry KPI strip & 10s playback scrubber
│       └── components/
│           ├── TurbineViewport3D.tsx    # Interactive Three.js thermal heatmap, X-ray cooling, clip plane, probe
│           ├── PhysicsAuditView.tsx     # PDE residual histogram, energy curve, NS & DeepXDE audits
│           ├── InverseDiscoveryView.tsx # k convergence trajectory & live interactive discovery lab
│           └── BenchmarksView.tsx       # FVM vs PINN scaling, 1M-pt throughput & .OBJ/.STL CAD uploader
├── requirements.txt
└── start_aerotwin.bat               # One-click Windows launcher for backend + dashboard
```

---

## Quick Start

### 1. Launch Both Backend & Dashboard
Double-click `start_aerotwin.bat`, or run in two terminals:

```powershell
# Terminal 1 — FastAPI + PyTorch SciML Backend
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Three.js Digital Twin Dashboard
cd frontend
npm run dev
```

Then open **http://127.0.0.1:5173** in your browser.

### 2. Re-run Full Training & Physics Audit (optional)
Pre-trained checkpoints and reports are already saved in `backend/artifacts/`. To retrain everything from scratch:

```powershell
python -m backend.train
```

### 3. Run Automated Scientific Tests
```powershell
python -m pytest backend/tests/test_aerotwin.py -v
```

---

## Dashboard Features

- **3D Digital Twin**: Real-time Three.js turbine blade rendered with scientific thermal colormaps (`Inferno`, `Turbo`, `Plasma`, `Viridis`, `Coolwarm`), 6 field modes (`PINN Thermal`, `3D FVM Ref`, `Data-Only MLP`, `|PINN − FVM|`, `Thermal Stress`, `|PDE Residual|`), 10-second time-series playback scrubber (`0.5× / 1× / 2×`), spanwise cross-section clipping slider, internal serpentine cooling channel X-ray cutaway, Sobol collocation cloud overlay, camera presets, and **click-anywhere live PyTorch autograd point probing** ($T$, $\sigma_{\text{th}}$, $\partial T/\partial t$, $|\nabla T|$, $|R_{\text{PDE}}|$).
- **Physics Audit**: Unseen 3,000-point PDE residual log-histogram comparing AeroTwin PINN vs Data-Only MLP, global thermal energy conservation curve, per-region error table, multi-objective loss convergence, 2D Navier-Stokes + Energy gas-flow residual audit, and independent DeepXDE analytical verification.
- **Inverse Discovery**: Thermal conductivity convergence plot ($k$ discovered from noisy thermocouples), 16-station `Train` vs `Held-Out` sensor validation matrix, and an **interactive Live Discovery Lab** where you choose any initial guess $k_0$, noise level $\sigma$, and iterations to run live PDE-constrained optimization on the backend.
- **Benchmarks & CAD**: Measured multi-resolution 3D FVM solve times vs vectorized PINN inference, chunked throughput scaling up to 1,000,000 collocation points, and a live **`.OBJ` / `.STL` CAD file uploader**.
