import React, { useEffect, useMemo, useState } from "react";
import {
  Flame,
  Gauge,
  ShieldCheck,
  FlaskConical,
  Cpu,
  Play,
  Pause,
  Crosshair,
  SlidersHorizontal,
  Box,
  Activity,
} from "lucide-react";
import { api } from "./api";
import {
  BladeMeshData,
  CollocationData,
  ColormapName,
  FieldMode,
  HealthData,
  ProbeResult,
  SensorInfo,
  TimelineData,
} from "./types";
import { TurbineViewport3D } from "./components/TurbineViewport3D";
import { PhysicsAuditView } from "./components/PhysicsAuditView";
import { InverseDiscoveryView } from "./components/InverseDiscoveryView";
import { BenchmarksView } from "./components/BenchmarksView";
import { cssGradientForColormap } from "./utils/colormaps";

type TabKey = "twin" | "audit" | "inverse" | "benchmarks";

const MODE_LABELS: { key: FieldMode; label: string; unit: string }[] = [
  { key: "pinn", label: "PINN Thermal", unit: "K" },
  { key: "reference", label: "3D FVM Ref", unit: "K" },
  { key: "baseline", label: "Data-Only MLP", unit: "K" },
  { key: "error", label: "|PINN − FVM|", unit: "K" },
  { key: "stress", label: "Thermal Stress", unit: "MPa" },
  { key: "residual", label: "|PDE Residual|", unit: "" },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>("twin");
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthData | null>(null);
  const [meshData, setMeshData] = useState<BladeMeshData | null>(null);
  const [timeline, setTimeline] = useState<TimelineData | null>(null);
  const [collocation, setCollocation] = useState<CollocationData | null>(null);
  const [audit, setAudit] = useState<any>(null);
  const [inverseData, setInverseData] = useState<any>(null);
  const [benchmarks, setBenchmarks] = useState<any>(null);

  // Viewport controls
  const [frameIdx, setFrameIdx] = useState(40); // Start at t = 10.0 s (vivid thermal map!)
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [mode, setMode] = useState<FieldMode>("pinn");
  const [colormap, setColormap] = useState<ColormapName>("inferno");
  const [showWireframe, setShowWireframe] = useState(false);
  const [showSensors, setShowSensors] = useState(true);
  const [showCooling, setShowCooling] = useState(false);
  const [showCollocation, setShowCollocation] = useState(false);
  const [clipSpan, setClipSpan] = useState(1.0);
  const [camPreset, setCamPreset] = useState<{ name: string; seq: number } | null>(null);

  // Live probe state
  const [probePos, setProbePos] = useState<[number, number, number] | null>(null);
  const [probeSensor, setProbeSensor] = useState<SensorInfo | null>(null);
  const [probeResult, setProbeResult] = useState<ProbeResult | null>(null);
  const [probing, setProbing] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([
      api.health(),
      api.bladeMesh(),
      api.timeline(),
      api.collocation(),
      api.audit(),
      api.inverse(),
      api.benchmarks(),
    ])
      .then(([h, m, tl, cl, au, inv, bm]) => {
        if (!active) return;
        setHealth(h);
        setMeshData(m);
        setTimeline(tl);
        setCollocation(cl);
        setAudit(au);
        setInverseData(inv);
        setBenchmarks(bm);
        setFrameIdx(tl.num_frames - 1);
        setLoading(false);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(err?.message || "Failed to connect to AeroTwin backend API");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  // Playback timer
  useEffect(() => {
    if (!playing || !timeline) return;
    const ms = Math.max(40, Math.round(140 / speed));
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % timeline.num_frames);
    }, ms);
    return () => window.clearInterval(id);
  }, [playing, speed, timeline]);

  const currentTime = timeline ? timeline.times_s[frameIdx] : 10.0;
  const currentValues = timeline ? timeline.modes[mode][frameIdx] : [];
  const currentRange: [number, number] = useMemo(() => {
    if (!timeline) return [420, 1400];
    return timeline.global_ranges[mode];
  }, [timeline, mode]);

  const frameStats = useMemo(() => {
    if (!timeline) return null;
    const pinn = timeline.modes.pinn[frameIdx];
    const stress = timeline.modes.stress[frameIdx];
    const res = timeline.modes.residual[frameIdx];
    const err = timeline.modes.error[frameIdx];
    let pMin = Infinity,
      pMax = -Infinity,
      pSum = 0,
      sMax = 0,
      rSum = 0,
      eSum = 0;
    for (let i = 0; i < pinn.length; i++) {
      const v = pinn[i];
      if (v < pMin) pMin = v;
      if (v > pMax) pMax = v;
      pSum += v;
      if (stress[i] > sMax) sMax = stress[i];
      rSum += res[i];
      eSum += err[i];
    }
    const n = pinn.length || 1;
    return {
      minK: pMin,
      maxK: pMax,
      meanK: pSum / n,
      peakStress: sMax,
      meanRes: rSum / n,
      maeErr: eSum / n,
    };
  }, [timeline, frameIdx]);

  const handleProbe = async (pos: [number, number, number], sensor?: SensorInfo) => {
    setProbePos(pos);
    setProbeSensor(sensor || null);
    setProbing(true);
    try {
      const res = await api.probePoint(pos[0], pos[1], pos[2], currentTime);
      setProbeResult(res);
    } catch {
      setProbeResult(null);
    } finally {
      setProbing(false);
    }
  };

  // Refresh live probe automatically when scrubbing time
  useEffect(() => {
    if (!probePos) return;
    const tId = window.setTimeout(() => {
      api
        .probePoint(probePos[0], probePos[1], probePos[2], currentTime)
        .then(setProbeResult)
        .catch(() => {});
    }, 90);
    return () => window.clearTimeout(tId);
  }, [currentTime]);

  const modeMeta = MODE_LABELS.find((m) => m.key === mode)!;

  if (loading) {
    return (
      <div className="app-shell">
        <div className="loading-screen">
          <div className="spinner" />
          <div style={{ fontWeight: 600, color: "var(--text-primary)" }}>Initializing AeroTwin Digital Twin...</div>
          <div style={{ fontSize: 11.5 }}>Loading PyTorch PINN weights, 3D turbine mesh &amp; physics audit</div>
        </div>
      </div>
    );
  }

  if (loadError) {
    return (
      <div className="app-shell">
        <div className="loading-screen">
          <div style={{ color: "var(--accent-red)", fontWeight: 600, fontSize: 15 }}>Backend Connection Error</div>
          <div style={{ maxWidth: 480, textAlign: "center" }}>{loadError}</div>
          <div className="eq-card" style={{ marginTop: 8 }}>
            uvicorn backend.api:app --port 8000
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Flame size={18} />
          </div>
          <div>
            <div className="brand-title">
              AeroTwin <span className="brand-tag">SciML PINN</span>
            </div>
            <div className="brand-sub">CMSX-4 HPT Turbine Blade Thermal Digital Twin</div>
          </div>
        </div>

        <nav className="nav-tabs">
          <button className={`nav-tab ${tab === "twin" ? "active" : ""}`} onClick={() => setTab("twin")}>
            <Box size={14} /> 3D Digital Twin
          </button>
          <button className={`nav-tab ${tab === "audit" ? "active" : ""}`} onClick={() => setTab("audit")}>
            <ShieldCheck size={14} /> Physics Audit
          </button>
          <button className={`nav-tab ${tab === "inverse" ? "active" : ""}`} onClick={() => setTab("inverse")}>
            <FlaskConical size={14} /> Inverse Discovery
          </button>
          <button className={`nav-tab ${tab === "benchmarks" ? "active" : ""}`} onClick={() => setTab("benchmarks")}>
            <Cpu size={14} /> Benchmarks &amp; CAD
          </button>
        </nav>

        <div className="status-pills">
          <div className="status-pill">
            <span className="dot green" />
            <span>PINN Live</span>
          </div>
          <div className="status-pill mono">
            <span className="dot cyan" />
            <span>{health?.device.toUpperCase()}</span>
          </div>
        </div>
      </header>

      <div className="main-area">
        {/* Live Telemetry KPI Strip */}
        <section className="kpi-strip">
          <div className="kpi-card">
            <div className="kpi-label">
              <Flame size={12} color="#ef4444" /> Max Blade Temp
            </div>
            <div className="kpi-value" style={{ color: "#fb923c" }}>
              {frameStats ? frameStats.maxK.toFixed(1) : "—"} K
            </div>
            <div className="kpi-sub">Mean {frameStats ? frameStats.meanK.toFixed(1) : "—"} K @ t={currentTime.toFixed(2)}s</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">
              <Activity size={12} color="#f59e0b" /> Peak Thermal Stress
            </div>
            <div className="kpi-value" style={{ color: "#fbbf24" }}>
              {frameStats ? frameStats.peakStress.toFixed(0) : "—"} MPa
            </div>
            <div className="kpi-sub">Von Mises thermo-elastic</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">
              <ShieldCheck size={12} color="#10b981" /> Mean |PDE Residual|
            </div>
            <div className="kpi-value" style={{ color: "#34d399" }}>
              {frameStats ? frameStats.meanRes.toFixed(4) : "—"}
            </div>
            <div className="kpi-sub">{audit?.residual_improvement_factor.toFixed(1)}× better than MLP</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">
              <FlaskConical size={12} color="#a78bfa" /> Discovered k
            </div>
            <div className="kpi-value" style={{ color: "#c4b5fd" }}>
              {inverseData ? inverseData.k_discovered.toFixed(2) : "—"}
            </div>
            <div className="kpi-sub">True 15.00 W/m·K ({inverseData?.relative_error_pct.toFixed(1)}% err)</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">
              <Gauge size={12} color="#38bdf8" /> MAE vs 3D FVM
            </div>
            <div className="kpi-value" style={{ color: "#7dd3fc" }}>
              {audit?.forward_pinn.volumetric_mae_K.toFixed(1)} K
            </div>
            <div className="kpi-sub">Rel L₂(T): {(audit?.forward_pinn.relative_l2_absolute_T * 100).toFixed(2)}%</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">
              <Cpu size={12} color="#10b981" /> Inference Speedup
            </div>
            <div className="kpi-value" style={{ color: "#34d399" }}>
              {benchmarks?.speedup_vs_fine_fvm.toFixed(1)}×
            </div>
            <div className="kpi-sub">{(benchmarks?.peak_throughput_pts_per_s / 1e6).toFixed(2)}M pts/s peak</div>
          </div>
        </section>

        {/* Active View */}
        {tab === "twin" && meshData && timeline && (
          <div className="twin-layout">
            <div className="viewport-pane">
              <div className="viewport-overlay-tl">
                <div className="mode-bar">
                  {MODE_LABELS.map((m) => (
                    <button key={m.key} className={`mode-btn ${mode === m.key ? "active" : ""}`} onClick={() => setMode(m.key)}>
                      {m.label}
                    </button>
                  ))}
                </div>
                <div className="hint-badge">
                  <Crosshair size={12} color="#38bdf8" /> Click blade surface or sensors to probe live PyTorch autograd derivatives
                </div>
              </div>

              <div className="viewport-overlay-tr">
                <div className="cam-presets">
                  {["Iso", "LE", "Suction", "Pressure", "Tip"].map((name) => (
                    <button
                      key={name}
                      className="cam-btn"
                      onClick={() => setCamPreset({ name, seq: Date.now() })}
                    >
                      {name}
                    </button>
                  ))}
                </div>

                <div className="colorbar-box">
                  <div className="colorbar-title">
                    {modeMeta.label} {modeMeta.unit ? `(${modeMeta.unit})` : ""}
                  </div>
                  <div className="colorbar-row">
                    <div
                      className="colorbar-gradient"
                      style={{ background: cssGradientForColormap(colormap) }}
                    />
                    <div className="colorbar-ticks">
                      <span>{mode === "residual" ? currentRange[1].toFixed(3) : currentRange[1].toFixed(0)}</span>
                      <span>
                        {mode === "residual"
                          ? ((currentRange[0] + currentRange[1]) * 0.5).toFixed(3)
                          : ((currentRange[0] + currentRange[1]) * 0.5).toFixed(0)}
                      </span>
                      <span>{mode === "residual" ? currentRange[0].toFixed(3) : currentRange[0].toFixed(0)}</span>
                    </div>
                  </div>
                </div>
              </div>

              <TurbineViewport3D
                meshData={meshData}
                values={currentValues}
                valueRange={currentRange}
                colormap={colormap}
                mode={mode}
                showWireframe={showWireframe}
                showSensors={showSensors}
                showCooling={showCooling}
                showCollocation={showCollocation}
                clipSpan={clipSpan}
                collocation={collocation}
                cameraPreset={camPreset}
                probePos={probePos}
                onProbe={handleProbe}
              />

              {/* 10-Second Time-Series Playback Bar */}
              <div className="playback-bar">
                <button className="play-btn" onClick={() => setPlaying((p) => !p)} title={playing ? "Pause" : "Play"}>
                  {playing ? <Pause size={16} /> : <Play size={16} />}
                </button>
                <div className="time-readout">
                  <span className="val">{currentTime.toFixed(2)} s</span>
                  <span className="lbl">of 10.00 s</span>
                </div>
                <input
                  type="range"
                  className="timeline-slider"
                  min={0}
                  max={timeline.num_frames - 1}
                  value={frameIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setFrameIdx(Number(e.target.value));
                  }}
                />
                <div className="speed-group">
                  {[0.5, 1, 2].map((sp) => (
                    <button
                      key={sp}
                      className={`speed-btn ${speed === sp ? "active" : ""}`}
                      onClick={() => setSpeed(sp)}
                    >
                      {sp}×
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Right Inspector Sidebar */}
            <aside className="sidebar">
              <div className="panel">
                <div className="panel-header">
                  <span className="panel-title">
                    <SlidersHorizontal size={13} color="#38bdf8" /> Visualization Layers
                  </span>
                </div>
                <div className="toggle-grid">
                  <button className={`toggle-btn ${showSensors ? "on" : ""}`} onClick={() => setShowSensors((v) => !v)}>
                    <span>Sensors (16)</span>
                    <span className="mono">{showSensors ? "ON" : "OFF"}</span>
                  </button>
                  <button className={`toggle-btn ${showCooling ? "on" : ""}`} onClick={() => setShowCooling((v) => !v)}>
                    <span>Cooling X-Ray</span>
                    <span className="mono">{showCooling ? "ON" : "OFF"}</span>
                  </button>
                  <button className={`toggle-btn ${showCollocation ? "on" : ""}`} onClick={() => setShowCollocation((v) => !v)}>
                    <span>Collocation Pts</span>
                    <span className="mono">{showCollocation ? "ON" : "OFF"}</span>
                  </button>
                  <button className={`toggle-btn ${showWireframe ? "on" : ""}`} onClick={() => setShowWireframe((v) => !v)}>
                    <span>CAD Wireframe</span>
                    <span className="mono">{showWireframe ? "ON" : "OFF"}</span>
                  </button>
                </div>

                <div className="control-row">
                  <span>Thermal Colormap</span>
                  <select value={colormap} onChange={(e) => setColormap(e.target.value as ColormapName)}>
                    <option value="inferno">Inferno (Thermal)</option>
                    <option value="turbo">Turbo (High Contrast)</option>
                    <option value="plasma">Plasma</option>
                    <option value="viridis">Viridis (Perceptual)</option>
                    <option value="coolwarm">Coolwarm (Diverging)</option>
                  </select>
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div className="control-row">
                    <span>Spanwise Section Cut</span>
                    <span className="mono" style={{ color: "var(--accent-cyan)" }}>
                      {(clipSpan * 100).toFixed(0)}% ({(clipSpan * 80).toFixed(1)} mm)
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0.08}
                    max={1.0}
                    step={0.02}
                    value={clipSpan}
                    onChange={(e) => setClipSpan(Number(e.target.value))}
                    style={{ width: "100%", accentColor: "#38bdf8" }}
                  />
                </div>
              </div>

              {/* Live PyTorch Autograd Point Probe */}
              <div className="panel">
                <div className="panel-header">
                  <span className="panel-title">
                    <Crosshair size={13} color="#f97316" /> Live Autograd Point Probe
                  </span>
                  {probing && <span className="badge cyan">Eval...</span>}
                </div>
                {!probeResult ? (
                  <p style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                    Click anywhere on the 3D turbine blade or any glowing thermocouple sphere to query the
                    live PyTorch PINN and inspect exact spatial/temporal derivatives and local PDE residual.
                  </p>
                ) : (
                  <>
                    {probeSensor && (
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                        <span style={{ fontWeight: 600, fontSize: 12 }}>{probeSensor.name}</span>
                        <span className={`badge ${(probeSensor as any).is_training_sensor ? "cyan" : "green"}`}>
                          {(probeSensor as any).is_training_sensor ? "Train Sensor" : "Held-Out"}
                        </span>
                      </div>
                    )}
                    <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                      ({probeResult.physical_mm.x_mm}, {probeResult.physical_mm.y_mm}, {probeResult.physical_mm.z_mm}) mm @{" "}
                      {probeResult.input.t_s.toFixed(2)} s
                    </div>
                    <div className="probe-grid">
                      <div className="probe-cell">
                        <div className="k">PINN Temp</div>
                        <div className="v" style={{ color: "#fb923c" }}>{probeResult.temperature_K} K</div>
                      </div>
                      <div className="probe-cell">
                        <div className="k">Thermal Stress</div>
                        <div className="v" style={{ color: "#fbbf24" }}>{probeResult.thermal_stress_MPa} MPa</div>
                      </div>
                      <div className="probe-cell">
                        <div className="k">dT/dt</div>
                        <div className="v">{probeResult.dT_dt_K_per_s} K/s</div>
                      </div>
                      <div className="probe-cell">
                        <div className="k">|∇T| Gradient</div>
                        <div className="v">{probeResult.grad_T_K_per_mm} K/mm</div>
                      </div>
                      <div className="probe-cell">
                        <div className="k">|PDE Residual|</div>
                        <div className="v" style={{ color: "#34d399" }}>{probeResult.pde_residual_abs}</div>
                      </div>
                      <div className="probe-cell">
                        <div className="k">Data-Only MLP</div>
                        <div className="v" style={{ color: "#94a3b8" }}>{probeResult.baseline_temperature_K} K</div>
                      </div>
                    </div>
                  </>
                )}
              </div>

              {/* Blade Geometry & Physics Metadata */}
              <div className="panel">
                <div className="panel-header">
                  <span className="panel-title">CAD &amp; Material Telemetry</span>
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 11.5, color: "var(--text-secondary)" }}>
                  <div className="control-row">
                    <span>Alloy</span>
                    <span className="mono" style={{ color: "var(--text-primary)" }}>CMSX-4 Ni</span>
                  </div>
                  <div className="control-row">
                    <span>Blade Height</span>
                    <span className="mono">{meshData.metadata.blade_span_mm.toFixed(0)} mm</span>
                  </div>
                  <div className="control-row">
                    <span>Chord (Root / Tip)</span>
                    <span className="mono">
                      {meshData.metadata.root_chord_mm.toFixed(0)} / {meshData.metadata.tip_chord_mm.toFixed(0)} mm
                    </span>
                  </div>
                  <div className="control-row">
                    <span>Surface Area</span>
                    <span className="mono">{(meshData.metadata.surface_area_m2 * 1e4).toFixed(1)} cm²</span>
                  </div>
                  <div className="control-row">
                    <span>Mesh Topology</span>
                    <span className="mono">{meshData.metadata.num_faces.toLocaleString()} tris</span>
                  </div>
                  <div className="control-row">
                    <span>Sensors</span>
                    <span>
                      <span style={{ color: "#38bdf8" }}>●</span> 6 Train ·{" "}
                      <span style={{ color: "#10b981" }}>●</span> 10 Held-Out
                    </span>
                  </div>
                </div>
              </div>
            </aside>
          </div>
        )}

        {tab === "audit" && <PhysicsAuditView audit={audit} />}
        {tab === "inverse" && <InverseDiscoveryView inverseData={inverseData} />}
        {tab === "benchmarks" && <BenchmarksView benchmarks={benchmarks} currentTime={currentTime} />}
      </div>
    </div>
  );
}
