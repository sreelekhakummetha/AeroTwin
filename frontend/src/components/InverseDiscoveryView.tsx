import React, { useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Legend,
} from "recharts";
import { FlaskConical, Play, CheckCircle2 } from "lucide-react";
import { api } from "../api";

interface Props {
  inverseData: any;
}

export const InverseDiscoveryView: React.FC<Props> = ({ inverseData }) => {
  const [kInit, setKInit] = useState(6.0);
  const [noiseK, setNoiseK] = useState(4.5);
  const [epochs, setEpochs] = useState(22);
  const [running, setRunning] = useState(false);
  const [liveResult, setLiveResult] = useState<any>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!inverseData) return <div className="loading-screen">Loading Inverse Discovery data...</div>;

  const mainCurve = (inverseData.history?.epoch || []).map((ep: number, i: number) => ({
    epoch: ep,
    k_pred: Number(inverseData.history.k_pred[i]),
    err_pct: Number(inverseData.history.k_error_pct[i]),
    pde: Number(inverseData.history.pde[i]),
    data: Number(inverseData.history.data[i]),
  }));

  const liveCurve = (liveResult?.history?.epoch || []).map((ep: number, i: number) => ({
    epoch: ep,
    k_pred: Number(liveResult.history.k_pred[i]),
    err_pct: Number(liveResult.history.k_error_pct[i]),
  }));

  const handleRunLive = async () => {
    setRunning(true);
    setErrorMsg(null);
    try {
      const res = await api.runLiveInverse(kInit, epochs, noiseK);
      setLiveResult(res);
    } catch (err: any) {
      setErrorMsg(err?.message || "Live discovery failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="lab-scroll">
      <div className="grid-4">
        <div className="metric-tile">
          <div className="label">Initial Wrong Guess (k₀)</div>
          <div className="num" style={{ color: "var(--accent-coral)" }}>
            {inverseData.k_init.toFixed(2)} <span style={{ fontSize: 12 }}>W/m·K</span>
          </div>
          <div className="desc">
            {(Math.abs(inverseData.k_init - inverseData.k_true) / inverseData.k_true * 100).toFixed(0)}% away from truth
          </div>
        </div>
        <div className="metric-tile">
          <div className="label">PINN Discovered k</div>
          <div className="num" style={{ color: "var(--accent-emerald)" }}>
            {inverseData.k_discovered.toFixed(3)} <span style={{ fontSize: 12 }}>W/m·K</span>
          </div>
          <div className="desc">Recovered from noisy sensors + heat PDE</div>
        </div>
        <div className="metric-tile">
          <div className="label">True CMSX-4 Value</div>
          <div className="num" style={{ color: "var(--accent-cyan)" }}>
            {inverseData.k_true.toFixed(2)} <span style={{ fontSize: 12 }}>W/m·K</span>
          </div>
          <div className="desc">Single-crystal Ni-superalloy (~900 K)</div>
        </div>
        <div className="metric-tile">
          <div className="label">Discovery Relative Error</div>
          <div className="num" style={{ color: inverseData.relative_error_pct < 8 ? "var(--accent-emerald)" : "var(--accent-amber)" }}>
            {inverseData.relative_error_pct.toFixed(2)}%
          </div>
          <div className="desc">
            ±{inverseData.noise_std_K} K sensor noise · {inverseData.num_sensor_readings} readings
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <FlaskConical size={14} color="#10b981" /> Thermal Conductivity Discovery Trajectory k(iter)
            </span>
            <span className="badge green">{inverseData.method ? "Bi-Level PDE-Constrained" : "Two-Stage PINN"}</span>
          </div>
          <div style={{ width: "100%", height: 260 }}>
            <ResponsiveContainer>
              <LineChart data={mainCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} unit=" W/mK" domain={["auto", "auto"]} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine
                  y={inverseData.k_true}
                  stroke="#38bdf8"
                  strokeDasharray="6 4"
                  label={{ value: `True k = ${inverseData.k_true}`, fill: "#38bdf8", fontSize: 10, position: "insideTopRight" }}
                />
                {inverseData.warmup_epochs > 0 && (
                  <ReferenceLine
                    x={inverseData.warmup_epochs}
                    stroke="#64748b"
                    strokeDasharray="3 3"
                    label={{ value: "Unfreeze k", fill: "#94a3b8", fontSize: 10, position: "insideTopLeft" }}
                  />
                )}
                <Line type="monotone" dataKey="k_pred" name="Discovered k" stroke="#10b981" strokeWidth={2.5} dot={{ r: 2.5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">Parameter Estimation Relative Error (%)</span>
          </div>
          <div style={{ width: "100%", height: 260 }}>
            <ResponsiveContainer>
              <LineChart data={mainCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} unit="%" />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }} />
                <Line type="monotone" dataKey="err_pct" name="Relative Error (%)" stroke="#f59e0b" strokeWidth={2.2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Interactive Live Lab */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <Play size={14} color="#38bdf8" /> Interactive Live Inverse Discovery Lab (Runs on PyTorch Backend)
          </span>
          <span className="badge cyan">Real Autograd Optimization</span>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 16 }}>
          <label className="control-row">
            <span>Initial Guess k₀ (W/m·K)</span>
            <input type="number" className="input-num" value={kInit} step={0.5} min={2} max={45} onChange={(e) => setKInit(Number(e.target.value))} />
          </label>
          <label className="control-row">
            <span>Sensor Noise σ (K)</span>
            <input type="number" className="input-num" value={noiseK} step={0.5} min={0} max={20} onChange={(e) => setNoiseK(Number(e.target.value))} />
          </label>
          <label className="control-row">
            <span>Iterations</span>
            <input type="number" className="input-num" value={epochs} step={2} min={8} max={40} onChange={(e) => setEpochs(Number(e.target.value))} />
          </label>
          <button className="btn-primary" onClick={handleRunLive} disabled={running}>
            <Play size={13} /> {running ? "Optimizing PINN..." : "Run Live Discovery"}
          </button>
          {liveResult && (
            <span className="badge green" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <CheckCircle2 size={12} /> Discovered k = {liveResult.k_discovered} W/m·K ({liveResult.relative_error_pct}% err)
            </span>
          )}
        </div>
        {errorMsg && <div style={{ color: "var(--accent-red)", fontSize: 12 }}>{errorMsg}</div>}
        {liveResult && (
          <div style={{ width: "100%", height: 210, marginTop: 8 }}>
            <ResponsiveContainer>
              <LineChart data={liveCurve}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="epoch" stroke="#64748b" fontSize={10} />
                <YAxis stroke="#64748b" fontSize={10} unit=" W/mK" domain={["auto", "auto"]} />
                <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }} />
                <ReferenceLine y={liveResult.k_true} stroke="#38bdf8" strokeDasharray="5 4" />
                <Line type="monotone" dataKey="k_pred" name="Live Discovered k" stroke="#a78bfa" strokeWidth={2.4} dot={{ r: 2 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {/* Sensor Validation Table */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">16-Station Thermocouple Validation Matrix (t = 10.0 s)</span>
          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
            Forward PINN vs Data-Only MLP trained on ONLY 6 "Train" stations
          </span>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Sensor</th>
                <th>Region</th>
                <th>Split</th>
                <th>Reference T</th>
                <th>PINN T</th>
                <th>Inverse PINN T</th>
                <th>MLP T</th>
                <th>PINN Err</th>
                <th>MLP Err</th>
              </tr>
            </thead>
            <tbody>
              {(inverseData.sensor_fit || []).map((s: any) => (
                <tr key={s.id}>
                  <td style={{ color: "var(--text-primary)", fontWeight: 500 }}>{s.name}</td>
                  <td style={{ textTransform: "capitalize" }}>{s.region.replace("_", " ")}</td>
                  <td>
                    <span className={`badge ${s.split === "Train" ? "cyan" : "green"}`}>{s.split}</span>
                  </td>
                  <td className="mono">{s.true_K.toFixed(1)} K</td>
                  <td className="mono">{s.pinn_K.toFixed(1)} K</td>
                  <td className="mono">{s.inverse_pinn_K.toFixed(1)} K</td>
                  <td className="mono">{s.baseline_K.toFixed(1)} K</td>
                  <td className="mono" style={{ color: "var(--accent-emerald)" }}>{s.pinn_err_K.toFixed(1)} K</td>
                  <td className="mono" style={{ color: "var(--accent-coral)" }}>{(s.baseline_err_K ?? Math.abs(s.baseline_K - s.true_K)).toFixed(1)} K</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
