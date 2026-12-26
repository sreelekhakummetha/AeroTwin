import React from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  Legend,
} from "recharts";
import { ShieldCheck, Activity, Wind, Layers } from "lucide-react";

interface Props {
  audit: any;
}

export const PhysicsAuditView: React.FC<Props> = ({ audit }) => {
  if (!audit) return <div className="loading-screen">Loading Physics Audit...</div>;

  const fwd = audit.forward_pinn;
  const base = audit.data_only_baseline;
  const ns = audit.navier_stokes_audit;
  const dde = audit.deepxde_audit;
  const lossHistory = (fwd.training_history?.epoch || []).map((ep: number, i: number) => ({
    epoch: ep,
    total: Number(fwd.training_history.total[i]?.toFixed(5)),
    pde: Number(fwd.training_history.pde[i]?.toFixed(5)),
    bc: Number(fwd.training_history.bc[i]?.toFixed(5)),
    data: Number(fwd.training_history.data[i]?.toFixed(5)),
  }));

  const regionRows = Object.entries(audit.region_stats || {}).map(([reg, stats]: [string, any]) => ({
    region: reg.replace("_", " ").toUpperCase(),
    ...stats,
  }));

  return (
    <div className="lab-scroll">
      <div className="grid-4">
        <div className="metric-tile">
          <div className="label">PDE Residual Reduction</div>
          <div className="num" style={{ color: "var(--accent-emerald)" }}>
            {audit.residual_improvement_factor.toFixed(1)}×
          </div>
          <div className="desc">
            PINN {fwd.pde_residual_mean_abs.toFixed(4)} vs MLP {base.pde_residual_mean_abs.toFixed(4)}
          </div>
        </div>
        <div className="metric-tile">
          <div className="label">Forward PINN Volumetric MAE</div>
          <div className="num" style={{ color: "var(--accent-cyan)" }}>
            {fwd.volumetric_mae_K.toFixed(1)} K
          </div>
          <div className="desc">
            Rel L2(T): {(fwd.relative_l2_absolute_T * 100).toFixed(2)}% on unseen volume
          </div>
        </div>
        <div className="metric-tile">
          <div className="label">Data-Only MLP MAE (Same Data)</div>
          <div className="num" style={{ color: "var(--accent-coral)" }}>
            {base.volumetric_mae_K.toFixed(1)} K
          </div>
          <div className="desc">
            Trained on same {audit.training_sensors_count} scarce sensors (no physics)
          </div>
        </div>
        <div className="metric-tile">
          <div className="label">Mean Signed Energy Bias</div>
          <div className="num" style={{ color: "var(--accent-violet)" }}>
            {fwd.mean_signed_residual >= 0 ? "+" : ""}
            {fwd.mean_signed_residual.toFixed(4)}
          </div>
          <div className="desc">
            Near-zero ⇒ no spurious heat creation ({audit.unseen_collocation_count.toLocaleString()} pts)
          </div>
        </div>
      </div>

      {/* Governing PDEs */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <ShieldCheck size={14} color="#38bdf8" /> Governing Conservation Equations Embedded in Autograd Loss
          </span>
          <span className="badge green">CMSX-4 Single-Crystal Ni-Superalloy</span>
        </div>
        <div className="grid-2">
          <div className="eq-card">
            <div style={{ color: "var(--text-muted)", fontSize: 10, marginBottom: 4 }}>
              3D TRANSIENT HEAT CONDUCTION + INTERNAL COOLING SINK
            </div>
            ∂θ/∂τ − Fo · (∂²θ/∂x*² + ∂²θ/∂y*² + ∂²θ/∂z*²) + β_cool(x*,y*,z*)(θ − θ_cool) = 0
            <div style={{ color: "var(--text-secondary)", fontSize: 10.5, marginTop: 6 }}>
              k = {audit.physics_config.k_true} W/(m·K) · ρ = {audit.physics_config.rho} kg/m³ · cp ={" "}
              {audit.physics_config.cp} J/(kg·K) · Fo = {Number(audit.physics_config.fourier_number).toFixed(5)}
            </div>
          </div>
          <div className="eq-card" style={{ borderLeftColor: "#f59e0b" }}>
            <div style={{ color: "var(--text-muted)", fontSize: 10, marginBottom: 4 }}>
              ROBIN CONVECTIVE BOUNDARY &amp; HARD INITIAL CONDITION ANSATZ
            </div>
            ∂θ/∂n* + Bi_gas(x*,y*,z*) · (θ − θ_gas) = 0 &nbsp;|&nbsp; θ(x*,y*,z*,τ) = (1 − e^(−8τ)) · N(x*,y*,z*,τ)
            <div style={{ color: "var(--text-secondary)", fontSize: 10.5, marginTop: 6 }}>
              Guarantees T(x,y,z,0) = 420.0 K cold-soak identically to machine precision (0.000 K IC drift)
            </div>
          </div>
        </div>
      </div>

      {/* Histogram & Energy Conservation */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Activity size={14} color="#10b981" /> Unseen Collocation PDE Residual Distribution (log₁₀ |R|)
            </span>
            <span className="badge cyan">3,000 Held-Out Points</span>
          </div>
          <div style={{ width: "100%", height: 245 }}>
            <ResponsiveContainer>
              <BarChart data={audit.residual_histogram}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="log_center" tickFormatter={(v) => `1e${Number(v).toFixed(1)}`} stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }}
                  labelFormatter={(v) => `Residual ≈ 10^${Number(v).toFixed(2)}`}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="pinn" name="AeroTwin PINN" fill="#10b981" radius={[2, 2, 0, 0]} />
                <Bar dataKey="baseline" name="Data-Only MLP" fill="#f97316" radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Activity size={14} color="#38bdf8" /> Global Thermal Energy Trajectory (Mean Bulk Blade Temp)
            </span>
            <span className="badge green">t ∈ [0, 10 s]</span>
          </div>
          <div style={{ width: "100%", height: 245 }}>
            <ResponsiveContainer>
              <LineChart data={audit.energy_conservation_curve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="t_s" tickFormatter={(v) => `${v}s`} stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} domain={["auto", "auto"]} unit="K" />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="fvm_mean_K" name="3D FVM Reference" stroke="#eef2f7" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="pinn_mean_K" name="Forward PINN" stroke="#38bdf8" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="baseline_mean_K" name="Data-Only MLP" stroke="#f97316" strokeWidth={1.8} strokeDasharray="5 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Training Loss + Region Table */}
      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Layers size={14} color="#a78bfa" /> Multi-Objective PINN Training Loss Convergence
            </span>
            <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
              {fwd.params.toLocaleString()} params · {fwd.train_time_s.toFixed(1)}s
            </span>
          </div>
          <div style={{ width: "100%", height: 230 }}>
            <ResponsiveContainer>
              <LineChart data={lossHistory}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                <YAxis scale="log" domain={["auto", "auto"]} stroke="#64748b" fontSize={10} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="total" name="Total Loss" stroke="#e2e8f0" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="pde" name="PDE Residual" stroke="#10b981" strokeWidth={1.6} dot={false} />
                <Line type="monotone" dataKey="bc" name="Robin BC" stroke="#38bdf8" strokeWidth={1.6} dot={false} />
                <Line type="monotone" dataKey="data" name="Sensor Data" stroke="#f59e0b" strokeWidth={1.6} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Per-Region Thermal &amp; Physics Audit (t = 10.0 s)</span>
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Blade Region</th>
                  <th>Nodes</th>
                  <th>Mean T</th>
                  <th>PINN MAE</th>
                  <th>MLP MAE</th>
                  <th>|R_pde|</th>
                </tr>
              </thead>
              <tbody>
                {regionRows.map((r) => (
                  <tr key={r.region}>
                    <td style={{ color: "var(--text-primary)", fontWeight: 500 }}>{r.region}</td>
                    <td className="mono">{r.count}</td>
                    <td className="mono">{r.mean_temp_K.toFixed(1)} K</td>
                    <td className="mono" style={{ color: "var(--accent-emerald)" }}>{r.pinn_mae_K.toFixed(1)} K</td>
                    <td className="mono" style={{ color: "var(--accent-coral)" }}>{r.baseline_mae_K.toFixed(1)} K</td>
                    <td className="mono">{r.mean_residual.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Navier-Stokes + DeepXDE Cross-Verification */}
      <div className="grid-2">
        {ns && (
          <div className="panel">
            <div className="panel-header">
              <span className="panel-title">
                <Wind size={14} color="#38bdf8" /> 2D Navier-Stokes + Energy Gas-Flow Residual Audit
              </span>
              <span className="badge cyan">Re={ns.reynolds} · Pe={ns.peclet}</span>
            </div>
            <div className="eq-card" style={{ marginBottom: 4 }}>
              ∇·u = 0 &nbsp;|&nbsp; (u·∇)u + ∇p − (1/Re)∇²u = 0 &nbsp;|&nbsp; u·∇T − (1/Pe)∇²T = 0
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Conservation Law</th>
                  <th>Mean |R|</th>
                  <th>RMS |R|</th>
                  <th>Max |R|</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(ns.residuals || {}).map(([name, val]: [string, any]) => (
                  <tr key={name}>
                    <td style={{ color: "var(--text-primary)", textTransform: "capitalize" }}>
                      {name.replace("_", " ")}
                    </td>
                    <td className="mono" style={{ color: "var(--accent-emerald)" }}>{val.mean_abs.toFixed(5)}</td>
                    <td className="mono">{val.rms.toFixed(5)}</td>
                    <td className="mono">{val.max_abs.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {dde && !dde.error && (
          <div className="panel">
            <div className="panel-header">
              <span className="panel-title">
                <ShieldCheck size={14} color="#10b981" /> Independent DeepXDE Verification (PyTorch Backend)
              </span>
              <span className="badge green">DeepXDE v{dde.deepxde_version}</span>
            </div>
            <div className="grid-2" style={{ gap: 8 }}>
              <div className="probe-cell">
                <div className="k">Analytical L₂ Rel Error</div>
                <div className="v" style={{ color: "var(--accent-emerald)", fontSize: 18 }}>
                  {(dde.l2_relative_error * 100).toFixed(2)}%
                </div>
              </div>
              <div className="probe-cell">
                <div className="k">Mean |PDE Residual|</div>
                <div className="v" style={{ color: "var(--accent-cyan)", fontSize: 18 }}>
                  {dde.mean_abs_pde_residual.toFixed(5)}
                </div>
              </div>
              <div className="probe-cell">
                <div className="k">Dimensionless MAE</div>
                <div className="v">{dde.mae_dimensionless.toFixed(5)}</div>
              </div>
              <div className="probe-cell">
                <div className="k">Final Training Loss</div>
                <div className="v">{dde.final_loss.toExponential(2)}</div>
              </div>
            </div>
            <p style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
              Cross-validated the blade mid-chord transient heat PDE against its exact analytical 2D
              eigenfunction solution using DeepXDE <code>GeometryXTime</code> + Adam → L-BFGS two-stage
              optimization on PyTorch {dde.torch_version}.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
