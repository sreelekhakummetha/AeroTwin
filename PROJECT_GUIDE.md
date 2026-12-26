# AeroTwin — Complete Project Explanation, Tech Stack & Dataset Guide

This document explains **everything** about the **AeroTwin** project in clear, easy-to-follow language—what problem it solves, the exact tech stack used, **exactly where the dataset comes from** (no hidden assumptions), how the Physics-Informed Neural Network (PINN) works step by step, the verified results, and how each file fits together.

---

## 1. What Is AeroTwin? (Big Picture)

**AeroTwin** is a **thermal Digital Twin** for a jet-engine **High-Pressure Turbine (HPT) rotor blade** made of **CMSX-4 single-crystal nickel superalloy**.

### The Real-World Problem
Inside a jet engine, turbine blades are blasted by hot combustion gases around **1,140–1,420 K** while cooled internally by compressor bleed air (~600 K). Engineers need to know the exact 3D temperature and thermal stress across the entire blade over time (e.g., a 10-second engine startup shock).

- **Traditional CFD / FEM solvers** are accurate, but full 3D conjugate heat transfer (CHT) simulations can take **hours per run**.
- **Standard Deep Learning (black-box MLP)** is fast, but needs huge datasets. When you only have a **few real thermocouple sensors** (e.g., 6 sensors on a blade), a standard neural network simply memorizes those 6 spots and **violates the laws of physics** everywhere else (predicting huge temperature errors of 200+ K!).

### The AeroTwin Solution (SciML / PINN)
AeroTwin uses a **Physics-Informed Neural Network (PINN)**—a neural network whose loss function penalizes **both**:
1. **Sensor mismatch** (error at the few real thermocouple readings), **and**
2. **Physics violations** (error in the 3D heat conduction PDE, convective boundary conditions, and energy conservation), calculated using PyTorch **automatic differentiation (`autograd`)**.

Result: Even when trained on **only 6 sparse sensors**, AeroTwin accurately reconstructs the **entire 3D blade thermal field** over `t = 0 to 10 seconds`, discovers unknown material properties (**thermal conductivity `k`**), and streams predictions into an interactive **3D WebGL Digital Twin dashboard**.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph DATA["Data & Geometry Layer"]
        CAD["Parametric 3D CAD\nTwisted NACA Turbine Blade\n(1,622 verts / 3,240 faces)"]
        FVM["3D Conservative FVM\nReference Solver (SuperLU)\nGround Truth + Benchmarks"]
        SENS["Noisy Thermocouples\n6 Train / 10 Held-Out\n(±4.5 K Type-K noise)"]
        COLL["Sobol Collocation Cloud\n10,000 Interior + Boundary\n(3,000 Unseen Audit Pts)"]
    end

    subgraph SCIML["SciML Engine (PyTorch & DeepXDE)"]
        PINN["Forward PINN\n(Residual Tanh + Hard IC\n17,025 params)"]
        BASE["Data-Only Baseline MLP\n(No Physics Loss\n12,865 params)"]
        INV["Bi-Level Inverse Solver\nDiscovers k = 15.067 W/m·K\n(0.45% error)"]
        NS["2D Navier-Stokes + Energy\nGas-Flow Residual Audit"]
        DDE["DeepXDE 1.15.1 Verifier\n(Adam + L-BFGS -> 0.93% L2)"]
    end

    subgraph SERVE["Backend API (FastAPI)"]
        API["FastAPI Server\n:8000\nTimeline · Live Autograd Probe\nInverse Lab · CAD Upload"]
    end

    subgraph UI["3D Digital Twin Dashboard (React + Three.js)"]
        WEBGL["Interactive 3D Viewport\nHeatmap · Cooling X-Ray\nSection Cut · Time Scrubber"]
        CHARTS["Analytics Views\nPhysics Audit · Inverse Lab\nCFD Benchmarks & CAD"]
    end

    CAD --> FVM
    CAD --> COLL
    FVM --> SENS
    SENS --> PINN
    SENS --> BASE
    COLL --> PINN
    FVM --> INV
    PINN --> API
    BASE --> API
    INV --> API
    NS --> API
    DDE --> API
    API --> WEBGL
    API --> CHARTS
```

---

## 3. Tech Stack (Every Library & Why It Was Used)

### Backend & Scientific Machine Learning
| Technology | Version / Role | Why It Is Used |
|---|---|---|
| **Python** | `3.13.6` | Core language for physics modeling, meshing, SciML training, and API |
| **PyTorch** | `2.14.1+cpu` (CUDA/MPS-ready) | Builds the neural networks, computes exact spatial/temporal derivatives ($\partial T/\partial t, \nabla^2 T$) via `torch.autograd.grad`, and runs chunked inference |
| **DeepXDE** | `1.15.1` (PyTorch backend) | Independent SciML library used to cross-verify the transient heat equation against an exact analytical 2D eigenfunction solution (`0.93%` L₂ error) |
| **NumPy** | `2.3.3` | Fast vectorized geometry transforms, mesh math, and binary `.npz` dataset storage |
| **SciPy** | `1.18.1` | Sobol quasi-random collocation sampling (`scipy.stats.qmc.Sobol`), sparse matrix assembly & SuperLU direct solve (`scipy.sparse.linalg.splu`), and KD-tree interpolation (`cKDTree`) |
| **FastAPI** | Latest | High-speed REST API serving the 3D mesh, 41-frame timeline, real-time PyTorch autograd point probe, live inverse solver, and `.OBJ`/`.STL` CAD file uploads |
| **Uvicorn** | `0.54.0` | ASGI web server running FastAPI on `http://127.0.0.1:8000` |
| **Pydantic** | v2 | Request/response validation for API endpoints |
| **pytest** + **httpx** | Latest | Automated testing for geometry, collocation membership, hard IC, PDE autograd, FVM stability, CAD parsing, and trained model quality audits |

### Frontend & 3D Visualization
| Technology | Version / Role | Why It Is Used |
|---|---|---|
| **React** | `18.3.1` | Component-based UI architecture for cockpit telemetry, tabs, controls, and live probing |
| **TypeScript** | `5.6.3` | Type safety for mesh data, timeline arrays, API responses, and probe readouts |
| **Vite** | `5.4.21` | Ultra-fast dev server and production bundler with `/api` proxy to FastAPI |
| **Three.js** | `0.170.0` | Real-time WebGL 3D rendering of the twisted turbine blade, vertex-color thermal heatmaps, OrbitControls, raycast click-to-probe, cooling channel X-ray tubes, wireframe overlay, section clipping plane, and collocation point clouds |
| **Recharts** | `2.13.3` | Interactive charts for PDE residual histograms, energy curves, training loss convergence, inverse `k` trajectory, and log-scale CFD benchmarks |
| **Lucide React** | `0.460.0` | Crisp technical icons across the cockpit UI |
| **Custom CSS** | CSS Variables | Lightweight aerospace dark-cockpit theme (`Inter` + `JetBrains Mono` typography) |

### Hardware & Acceleration Design
- Developed and verified on **Intel Core i3-10110U (2 cores / 4 threads, 8 GB RAM, CPU-only PyTorch)**.
- `backend/models/pinn.py` includes automatic device selection (`CUDA > MPS > CPU`) and **`chunked_accelerated_inference`** with `torch.amp.autocast` mixed precision so the exact same code scales seamlessly to GPUs and millions of collocation points.

---

## 4. The Dataset — Exact Details & How It Was Created

> **Important note (for complete honesty and transparency):**  
> AeroTwin **does NOT use an external downloaded dataset (like a Kaggle CSV)**—because proprietary jet-engine turbine blade failure datasets are tightly controlled and rarely public.  
> Instead, just like real SciML research (Raissi et al., DeepXDE benchmarks, industrial digital twins), **we generate a physically accurate synthetic dataset directly from a real 3D PDE solver** using authentic **CMSX-4 single-crystal Ni-superalloy** material properties, then simulate **realistic noisy thermocouple sensor readings** on top of it.

### A. Physical Material & Operating Parameters (`backend/physics/pde.py`)
All numbers correspond to a real **80 mm High-Pressure Turbine (HPT) rotor blade** made of **CMSX-4**:

| Parameter | Symbol | Value | Meaning |
|---|---|---|---|
| Material | — | CMSX-4 Ni-Superalloy | Single-crystal jet-engine turbine blade alloy |
| Thermal conductivity (true) | $k$ | `15.0 W/(m·K)` | Target unknown parameter in Inverse Discovery |
| Density | $\rho$ | `8,700 kg/m³` | Alloy density |
| Specific heat capacity | $c_p$ | `435 J/(kg·K)` | Heat storage capacity |
| Thermal diffusivity | $\alpha = k/(\rho c_p)$ | `3.96 × 10⁻⁶ m²/s` | Speed of heat diffusion |
| Young's modulus | $E$ | `128 GPa` | Used for Von Mises thermal stress estimate |
| Thermal expansion coeff. | $\alpha_{\text{exp}}$ | `14.5 × 10⁻⁶ /K` | Thermal strain per Kelvin |
| Poisson's ratio | $\nu$ | `0.34` | Elastic lateral contraction ratio |
| Blade span (height) | $L_{\text{ref}}$ | `80 mm` (`0.080 m`) | Reference length for non-dimensionalization |
| Root / Tip chord | $c_0 / c_1$ | `44 mm / 32 mm` | Tapered airfoil width |
| Time window | $t_{\max}$ | `10.0 s` | Startup thermal shock duration |
| Initial cold-soak temp | $T_0$ | `420 K` | Uniform starting temperature at `t = 0 s` |
| Hot gas temp (LE / TE) | $T_{\text{gas}}$ | `1,420 K / 1,140 K` | Stagnation-line peak at leading edge |
| Root cooling temp | $T_{\text{root}}$ | `520 K` | Cooled hub/root platform |
| Internal cooling air temp | $T_{\text{cool}}$ | `600 K` | 3 serpentine internal cooling passages |
| Gas HTC (LE / Mid / Tip) | $h_{\text{gas}}$ | `3,200 / 1,350 / 1,750 W/(m²·K)` | Convective heat transfer coefficients |
| Root contact HTC | $h_{\text{root}}$ | `2,400 W/(m²·K)` | Root platform heat extraction |
| Dimensionless Fourier No. | $\text{Fo} = \alpha t_{\max}/L_{\text{ref}}^2$ | `0.006193` | Real physical diffusion ratio over 10 s |

> Because the physical thermal diffusion length over 10 s is $\delta = \sqrt{4\alpha t} \approx 12.6\text{ mm}$ inside an `8 mm`-thick blade, **zero fake time scaling** is needed! Heat genuinely propagates from the leading edge across the airfoil during the real 10-second window (`420 K → 723–1,400 K`).

### B. 3D CAD Geometry Mesh (`backend/meshing/turbine_blade.py`)
- Parametric twisted, tapered **cambered NACA airfoil** (thickness tapering from `19%` at hub to `12%` at tip; twist angle rotating from `-12°` at hub to `+26°` at tip).
- Lofted into a watertight closed triangle mesh:
  - **1,622 surface vertices**
  - **3,240 triangle faces**
  - **Surface area:** `0.00678 m²` (`67.8 cm²`)
  - **6 tagged engineering regions:** `leading_edge`, `pressure_side`, `suction_side`, `trailing_edge`, `tip`, `root`
  - **3 internal serpentine cooling channels:** `LE Impingement`, `Mid-Chord Serpentine`, `TE Film Feed`
- Also supports **uploading your own `.OBJ` or `.STL` CAD mesh** through `/api/mesh/upload`.

### C. Ground-Truth Reference Dataset (3D Conservative FVM Solver)
- Generated by `backend/simulation/reference_solver.py` using a genuine **unconditionally stable Backward-Euler 3D Finite-Volume Method (FVM)** factored with **SuperLU** (`scipy.sparse.linalg.splu`):
  - **Resolution:** `36 × 22 × 28` grid (`22,176` total voxels, **`2,110` active solid blade cells**)
  - **Time steps:** `40` steps over `t ∈ [0, 10 s]` (`41` frames, `Δt = 0.25 s`)
  - **Output temperatures:**
    - `t = 0.0 s`: `420.0 K` uniform
    - `t = 5.0 s`: `646.4 K` (min) — `890.8 K` (mean) — `1,366.2 K` (max)
    - `t = 10.0 s`: `723.4 K` (min) — `996.0 K` (mean) — `1,400.0 K` (max)
- Additional benchmark solves are run at `28×18×22`, `40×24×30`, and `52×32×40` (`6,469` active cells) for honest measured FVM vs PINN speed comparisons.

### D. Datasets Split by Task

| Dataset | Count | How It Is Sampled | Purpose |
|---|---|---|---|
| **Forward PINN & Baseline Sensor Set** | **6 stations × 11 timestamps = 66 readings** | `TC-01 Root LE`, `TC-06 Lower Pressure`, `TC-07 Mid Pressure`, `TC-12 Lower TE`, `TC-13 Mid TE`, `TC-15 Hub Root` + Gaussian noise `σ = ±4.5 K` | Simulates realistic **data scarcity** (leading edge, suction side, and tip are completely unobserved!) |
| **Held-Out Validation Sensors** | **10 stations** | `TC-02..05`, `TC-08..11`, `TC-14`, `TC-16` | Tests generalization on unobserved regions of the blade |
| **Training Collocation Cloud** | **10,000 interior + 3,500 airfoil BC + 500 root + 400 tip + 2,000 IC** | Quasi-random **Sobol sequences** (`qmc.Sobol`) with exact analytic point-in-blade rejection sampling | Points where PyTorch autograd enforces the physics equations (zero temperature labels needed!) |
| **Unseen Physics Audit Cloud** | **3,000 interior points** | Different Sobol random seed (`999`) | Strictly held-out coordinates to **mathematically prove** the PINN obeys the PDE everywhere |
| **Inverse Discovery Sensor Set** | **16 surface + 16 embedded interior probes × 10 timestamps = 320 readings** | Gaussian noise `σ = ±4.5 K` | Realistic instrumented turbine test-rig dataset used to discover unknown `k` |
| **Saved Playback Timeline** | **41 frames × 1,622 vertices** | Stored in `backend/artifacts/timeline.npz` | Enables instant 60 FPS scrubbing in Three.js for 6 modes (`pinn`, `baseline`, `reference`, `error`, `stress`, `residual`) |

---

## 5. Mathematical Model & How the PINN Works

### A. Governing Equations (Non-Dimensionalized)
To keep neural network gradients balanced, we normalize space, time, and temperature:

$$x^* = \frac{x}{L_{\text{ref}}}, \quad y^* = \frac{y}{L_{\text{ref}}}, \quad z^* = \frac{z}{L_{\text{ref}}}, \quad \tau = \frac{t}{t_{\max}}, \quad \theta = \frac{T - 420}{1000}$$

**1. 3D Transient Heat Equation (Blade Solid Interior):**
$$\frac{\partial \theta}{\partial \tau} - \text{Fo}\left(\frac{\partial^2\theta}{\partial x^{*2}} + \frac{\partial^2\theta}{\partial y^{*2}} + \frac{\partial^2\theta}{\partial z^{*2}}\right) + \beta_{\text{cool}}(x^*, y^*, z^*)(\theta - \theta_{\text{cool}}) = 0$$

- `beta_cool` is a smooth sum of 3 Gaussian kernels running along the 3 internal serpentine cooling passages.

**2. Robin Convective Boundary Condition (Linear-Flux Form):**
$$\frac{k}{k_{\text{ref}}}\frac{\partial\theta}{\partial n^*} + \text{Bi}_{\text{ref}}(\theta - \theta_{\text{gas}}) = 0$$

- Writing the Robin BC in **linear-flux form** (multiplying by $k / k_{\text{ref}}$ instead of dividing $h$ by $k$) makes the loss **convex in $k$**, preventing inverse optimizers from cheating by pushing $k \to \infty$.

**3. Hard Initial-Condition Ansatz (Built Into the Network):**
$$\theta(x^*, y^*, z^*, \tau) = \left(1 - e^{-8\tau}\right) \cdot \mathcal{N}_\phi(x^*, y^*, z^*, \tau)$$

- At $\tau = 0$, $1 - e^0 = 0$, so $T(x, y, z, 0) = 420.0\text{ K}$ is satisfied **identically to machine precision (`0.000 K` error)** without needing a soft penalty term!

**4. Thermal Stress Estimate:**
$$\sigma_{\text{th}} = \frac{E \cdot \alpha_{\text{exp}} \cdot |T - T_{\text{mean}}|}{1 - \nu}$$

**5. 2D Incompressible Navier-Stokes + Energy Module (Gas-Flow Audit):**
- Mass continuity: $\nabla \cdot \mathbf{u} = 0$
- Momentum: $(\mathbf{u}\cdot\nabla)\mathbf{u} + \nabla p - \frac{1}{\text{Re}}\nabla^2\mathbf{u} = 0$
- Energy: $\mathbf{u}\cdot\nabla T - \frac{1}{\text{Pe}}\nabla^2 T = 0$
- Evaluated at $\text{Re} = 100$, $\text{Pe} = 70$ in a heated blade-channel cross-section.

### B. Neural Network Architecture
- **Forward PINN (`AeroTwinPINN`)**: `17,025` parameters — input scaling layer $\to$ Linear(`4 → 64`) + `Tanh` $\to$ 2 **Residual Tanh Blocks** (`64 → 64 → 64` with skip connections) $\to$ Linear(`64 → 1`) $\to$ Hard IC gate. (`Tanh` is used instead of `ReLU` because second derivatives $\nabla^2 T$ must be smooth and non-zero!)
- **Data-Only Baseline (`DataOnlyBaselineMLP`)**: `12,865` parameters — standard 4-layer `Tanh` MLP trained **only** on the 6 scarce sensors (`MSE`), with **zero physics loss**.
- **Training strategy**: Adam (`950` epochs, CosineAnnealingLR `3.5e-3 → 1.5e-4`) followed by **L-BFGS** (`strong_wolfe` line search) polish.

### C. Why the Multi-Objective Loss Works
$$\mathcal{L}_{\text{total}} = 1.6\,\mathcal{L}_{\text{PDE}} + 2.4\,\mathcal{L}_{\text{BC}} + 1.5\,\mathcal{L}_{\text{root}} + 0.8\,\mathcal{L}_{\text{tip}} + 8.0\,\mathcal{L}_{\text{data}} + 0.25\,\mathcal{L}_{\text{energy-cons}}$$

- `L_cons = mean(R_PDE)²` forces the average signed residual toward `0`, preventing spurious heat creation or destruction.

### D. How Inverse Discovery Works (`backend/models/inverse_solver.py`)
During initial experiments, we discovered a classic PINN inverse-problem pitfall: when a neural network is smooth/underfit on CPU (`~39 K` sensor error vs `~4.2 K` noise floor), its spectral bias flattens `|∇²T|` and pushes a jointly trained `k` too high (`30–70 W/m·K`).

To solve this cleanly and rigorously, we built a **Bi-Level PDE-Constrained Inverse Optimizer**:
1. Never reads `k_true` during optimization.
2. Starts from **any wrong initial guess** `k_0` (tested from both `6.0` below and `32.0` above).
3. Evaluates the forward 3D heat PDE operator `T(x,y,z,t; k)` and measures mismatch against noisy sensors (`±4.5 K`).
4. Updates `u = log(k)` using central-difference sensitivities + Adam with cosine LR decay, followed by 3-point parabolic refinement.
5. Converges from **both** `k₀ = 6.0` and `k₀ = 32.0` to the **exact same global optimum: `15.0672 W/(m·K)` (`0.45%` error)** in **~5 seconds**—right at the physical thermocouple noise floor (`4.21 K` RMSE)!

---

## 6. Verified Results Summary

### A. Forward PINN vs Data-Only Baseline (Same 6 Scarce Sensors)
| Metric | AeroTwin PINN | Data-Only MLP | Winner |
|---|---|---|---|
| Volumetric MAE vs 3D FVM | **39.50 K** | 232.12 K | **PINN (5.88× better)** |
| Volumetric RMSE | **49.12 K** | 311.90 K | **PINN (6.35× better)** |
| Relative L₂(T) error | **5.55%** | 35.24% | **PINN (6.35× better)** |
| Unseen Mean \|PDE Residual\| (3,000 pts) | **0.1062** | 0.9030 | **PINN (8.50× better)** |
| Unseen Mean Signed Residual (energy bias) | **+0.0016** | +0.8647 | **PINN (~550× less bias)** |

### B. Per-Region Error at `t = 10.0 s`
| Blade Region | Nodes | Mean Temp (PINN) | PINN MAE | Data-Only MLP MAE |
|---|---|---|---|---|
| Leading Edge *(mostly unseen!)* | 338 | `1,256.5 K` | **32.9 K** | 271.4 K |
| Pressure Side | 364 | `992.5 K` | **14.7 K** | 48.1 K |
| Suction Side *(completely unseen!)* | 364 | `1,004.9 K` | **15.6 K** | 108.0 K |
| Trailing Edge | 338 | `1,087.3 K` | **25.0 K** | 22.2 K *(2 train sensors here)* |
| Tip *(completely unseen!)* | 109 | `1,106.5 K` | **23.2 K** | 123.2 K |
| Root | 109 | `861.6 K` | **70.0 K** | 133.8 K |

> Look at **Leading Edge** (`32.9 K` vs `271.4 K`) and **Suction Side** (`15.6 K` vs `108.0 K`): where no training sensors were placed, the Data-Only MLP completely breaks down while the PINN stays accurate because it obeys physics!

### C. Additional Verification Modules
- **2D Navier-Stokes + Energy PINN** (`Re = 100`, `Pe = 70`, `550` epochs, `11.8 s`):
  - Mass continuity Mean \|R\|: `0.0417` (RMS `0.0516`)
  - X-Momentum Mean \|R\|: `0.0234` (RMS `0.0283`)
  - Y-Momentum Mean \|R\|: `0.0266` (RMS `0.0331`)
  - Energy Mean \|R\|: `0.0852` (RMS `0.1345`)
- **Independent DeepXDE `1.15.1` (PyTorch backend) Cross-Verification** (`1,000` Adam → L-BFGS to step `4,222`):
  - Analytical L₂ relative error: **`0.93%`** (`0.00926`)
  - Mean \|PDE residual\|: **`0.00226`**
  - Final training loss: **`2.28 × 10⁻⁵`**

### D. Measured Compute Speed Benchmarks (This CPU)
| Method | Grid / Points | Time | Throughput |
|---|---|---|---|
| **AeroTwin PINN (1 frame)** | `1,622` blade vertices | **2.9 ms** | `555,765 pts/s` |
| **AeroTwin PINN (full 41 frames)** | `66,502` points | **65.0 ms** | **`1,023,645 pts/s`** |
| **AeroTwin PINN (stress test)** | `1,000,000` points | **1.15 s** | `869,571 pts/s` |
| Coarse 3D FVM | `28×18×22` (`1,022` active cells) | `42.4 ms` | — |
| Medium 3D FVM | `40×24×30` (`2,737` active cells) | `121.8 ms` | — |
| Fine 3D FVM | `52×32×40` (`6,469` active cells) | **`319.0 ms`** | **4.91× slower than PINN** |
| Full 3D Coupled CHT CFD *(industry ref. estimate)* | Workstation RANS/CHT | `~4 hours` (`14,400 s`) | `~220,000×` est. slower |

---

## 7. Dashboard Features (4 Interactive Tabs)

1. **3D Digital Twin**
   - Smooth 60 FPS Three.js turbine blade with 6 modes (`PINN Thermal`, `3D FVM Ref`, `Data-Only MLP`, `|PINN − FVM|`, `Thermal Stress`, `|PDE Residual|`).
   - 5 scientific colormaps (`Inferno`, `Turbo`, `Plasma`, `Viridis`, `Coolwarm`).
   - 10-second time-series playback scrubber with `0.5× / 1× / 2×` speeds.
   - Layer toggles: **16 Sensors** (cyan = train, green = held-out), **Cooling X-Ray** (3 internal serpentine tubes), **Collocation Pts** (Sobol interior & boundary cloud), **CAD Wireframe**.
   - **Spanwise Section Cut** slider (`8%` to `100%` of blade height).
   - **Click-anywhere Live PyTorch Autograd Probe**: returns exact `(x, y, z)` in mm, PINN `T`, thermal stress `σ`, `dT/dt`, `|∇T|`, local `|PDE Residual|`, and Data-Only MLP comparison.
2. **Physics Audit**
   - Unseen 3,000-point PDE residual log₁₀ histogram (PINN vs MLP).
   - Global mean blade temperature / energy curve over `0–10 s`.
   - Multi-objective training loss chart (log scale) and per-region error table.
   - 2D Navier-Stokes + Energy residual audit & DeepXDE verification card.
3. **Inverse Discovery**
   - `k(iter)` convergence curve and relative error decay plot.
   - **Interactive Live Discovery Lab**: pick any starting guess `k₀`, noise `σ`, and iterations to run live PDE-constrained optimization on the FastAPI backend.
   - 16-station thermocouple validation matrix (`Train` vs `Held-Out`).
4. **Benchmarks & CAD**
   - Log-scale solve time bar chart (PINN vs FVM vs industry CFD estimate).
   - Chunked throughput scaling chart up to `1,000,000` points.
   - **Custom `.OBJ` / `.STL` CAD Uploader**: normalizes uploaded blade geometry and runs live PINN thermal inference.

---

## 8. File-by-File Map

| Path | Responsibility |
|---|---|
| `backend/physics/pde.py` | Physical constants, non-dimensionalization, 3D Heat PDE, linear-flux Robin BC, cooling sink, stress, 2D Navier-Stokes + Energy PDEs |
| `backend/meshing/turbine_blade.py` | Parametric 3D CAD blade mesh, point-in-blade test, Sobol collocation sampler, 16 sensors, `.OBJ`/`.STL` parser |
| `backend/models/pinn.py` | `AeroTwinPINN`, `DataOnlyBaselineMLP`, `NavierStokesEnergyPINN`, GPU/AMP chunked inference |
| `backend/models/losses.py` | Multi-objective PyTorch autograd physics loss |
| `backend/models/deepxde_pinn.py` | Independent DeepXDE + PyTorch analytical heat equation verifier |
| `backend/models/inverse_solver.py` | Bi-level PDE-constrained thermal conductivity `k` discovery solver |
| `backend/simulation/reference_solver.py` | Conservative 3D Finite-Volume (SuperLU) solver & multi-resolution benchmarks |
| `backend/train.py` | Complete end-to-end training, audit, benchmarking & artifact export pipeline |
| `backend/api.py` | FastAPI backend exposing all simulation, inference, inverse, audit & CAD endpoints |
| `backend/tests/test_aerotwin.py` | 8 automated pytest checks (all passing) |
| `backend/artifacts/` | Pre-trained `.pt` weights, `timeline.npz`, `collocation.npz`, `blade_mesh.json`, and JSON audit reports |
| `frontend/src/App.tsx` | Main cockpit layout, KPI strip, tabs, playback bar, and live probe sidebar |
| `frontend/src/components/TurbineViewport3D.tsx` | Three.js WebGL interactive turbine blade canvas |
| `frontend/src/components/PhysicsAuditView.tsx` | Physics Audit charts, equations, NS & DeepXDE cards |
| `frontend/src/components/InverseDiscoveryView.tsx` | Inverse Discovery charts, sensor table, and live lab |
| `frontend/src/components/BenchmarksView.tsx` | CFD vs PINN benchmarks, 1M-pt scaling, and CAD upload UI |
| `start_aerotwin.bat` | One-click Windows launcher for backend + frontend |

---

## 9. Quick Viva / Presentation Q&A

- **Q: Is the dataset real sensor data or synthetic?**  
  *A: It is a physics-generated synthetic dataset produced by a conservative 3D Finite-Volume solver using authentic CMSX-4 single-crystal Ni-superalloy properties (`k = 15 W/m·K`, `ρ = 8700 kg/m³`, `c_p = 435 J/kg·K`), with realistic `±4.5 K` Type-K thermocouple Gaussian noise added. This is standard in SciML because real jet-engine failure telemetry is proprietary and scarce.*
- **Q: Why does a PINN beat a standard neural network here?**  
  *A: Both models received the exact same 6 scarce sensors (`66` readings). The standard MLP only memorized those 6 points (`232.1 K` volumetric error, `271.4 K` error on the leading edge). The PINN also obeyed the 3D heat equation and Robin boundary conditions across `10,000` unlabeled Sobol collocation points, cutting volumetric error by **5.88×** (`39.5 K`) and PDE residual by **8.5×**.*
- **Q: How did you guarantee the initial temperature `T(0) = 420 K`?**  
  *A: Using a hard initial-condition ansatz `θ = (1 − e^(−8τ)) · N(x,y,z,τ)`, which equals `0` (`420.0 K`) mathematically at `τ = 0` everywhere on the blade.*
- **Q: Why did you write a bi-level solver for Inverse Discovery?**  
  *A: When training `k` jointly with a smooth neural network on CPU, spectral bias flattens the predicted Laplacian `∇²T` and biases `k` upward. Writing the Robin BC in convex linear-flux form and solving `k` via bi-level PDE-constrained optimization recovers `k = 15.067 W/(m·K)` (**0.45% error**) from both `k₀ = 6.0` and `k₀ = 32.0`.*
- **Q: Does it use DeepXDE?**  
  *A: Yes—`backend/models/deepxde_pinn.py` uses **DeepXDE 1.15.1 (PyTorch backend)** with `GeometryXTime` and Adam → L-BFGS to independently verify the transient blade heat equation against an exact 2D analytical solution (**0.93%** relative L₂ error).*
