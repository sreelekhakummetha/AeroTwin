import React, { useState } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { Cpu, Zap, UploadCloud, FileBox } from "lucide-react";
import { api } from "../api";

interface Props {
  benchmarks: any;
  currentTime: number;
}

export const BenchmarksView: React.FC<Props> = ({ benchmarks, currentTime }) => {
  const [uploadRes, setUploadRes] = useState<any>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);

  if (!benchmarks) return <div className="loading-screen">Loading Benchmarks...</div>;

  const speedBars = [
    {
      name: "PINN 41-Frame (66.5k pts)",
      time_s: Number(benchmarks.pinn_full_41_frame_s.toFixed(4)),
      color: "#10b981",
      tag: "Measured",
    },
    ...(benchmarks.fvm_measured || []).map((f: any) => ({
      name: f.name,
      time_s: Number(f.total_s.toFixed(3)),
      color: "#38bdf8",
      tag: "Measured",
    })),
    {
      name: "Full 3D CHT CFD (Ref Est.)",
      time_s: benchmarks.industry_cht_cfd_reference_s,
      color: "#f97316",
      tag: "Industry Ref.",
    },
  ];

  const throughputData = (benchmarks.pinn_inference_measured || []).map((b: any) => ({
    label: b.num_points >= 1000000 ? "1.0M pts" : b.num_points >= 1000 ? `${(b.num_points / 1000).toFixed(0)}k pts` : `${b.num_points} pts`,
    pts_per_s: Math.round(b.throughput_pts_per_s),
    elapsed_ms: Number((b.elapsed_s * 1000).toFixed(1)),
  }));

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadErr(null);
    try {
      const res = await api.uploadCad(file, currentTime);
      setUploadRes(res);
    } catch (err: any) {
      setUploadErr(err?.message || "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="lab-scroll">
      <div className="grid-4">
        <div className="metric-tile">
          <div className="label">Measured Speedup vs Fine FVM</div>
          <div className="num" style={{ color: "var(--accent-emerald)" }}>
            {benchmarks.speedup_vs_fine_fvm.toFixed(1)}×
          </div>
          <div className="desc">
            41 frames in {(benchmarks.pinn_full_41_frame_s * 1000).toFixed(1)} ms ({benchmarks.device.toUpperCase()})
          </div>
        </div>
        <div className="metric-tile">
          <div className="label">Peak Inference Throughput</div>
          <div className="num" style={{ color: "var(--accent-cyan)" }}>
            {(benchmarks.peak_throughput_pts_per_s / 1e6).toFixed(2)}M
          </div>
          <div className="desc">Collocation points / sec (chunked PyTorch)</div>
        </div>
        <div className="metric-tile">
          <div className="label">Compute Device</div>
          <div className="num" style={{ color: benchmarks.cuda_available ? "var(--accent-emerald)" : "var(--accent-amber)", fontSize: 18 }}>
            {benchmarks.cuda_available ? "CUDA GPU + AMP" : "CPU Optimized"}
          </div>
          <div className="desc">PyTorch {benchmarks.torch_version} (auto CUDA/MPS/CPU)</div>
        </div>
        <div className="metric-tile">
          <div className="label">Est. vs 3D CHT CFD (4 hr)</div>
          <div className="num" style={{ color: "var(--accent-violet)" }}>
            {Math.round(benchmarks.speedup_vs_industry_cfd_est / 1000)}k×
          </div>
          <div className="desc">Reference workstation RANS/CHT estimate</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Zap size={14} color="#10b981" /> Solve Time Comparison (Log Scale, Seconds)
            </span>
            <span className="badge green">Lower is Faster</span>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <BarChart data={speedBars} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  type="number"
                  scale="log"
                  domain={[0.01, 25000]}
                  stroke="#64748b"
                  fontSize={10}
                  tickFormatter={(v) => (v >= 60 ? `${(v / 60).toFixed(0)}m` : `${v}s`)}
                />
                <YAxis type="category" dataKey="name" width={165} stroke="#94a3b8" fontSize={10.5} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }}
                  formatter={(v: any) => [`${v} s`, "Wall Time"]}
                />
                <Bar dataKey="time_s" radius={[0, 4, 4, 0]}>
                  {speedBars.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <span className="panel-title">
              <Cpu size={14} color="#38bdf8" /> Chunked Inference Scaling (up to 1,000,000 Points)
            </span>
            <span className="badge cyan">AMP/VRAM Safe</span>
          </div>
          <div style={{ width: "100%", height: 270 }}>
            <ResponsiveContainer>
              <BarChart data={throughputData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" stroke="#94a3b8" fontSize={10.5} />
                <YAxis stroke="#64748b" fontSize={10} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k/s`} />
                <Tooltip
                  contentStyle={{ background: "#0f172a", border: "1px solid #334155", fontSize: 11 }}
                  formatter={(v: any, _n, p: any) => [`${Number(v).toLocaleString()} pts/s (${p.payload.elapsed_ms} ms)`, "Throughput"]}
                />
                <Bar dataKey="pts_per_s" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Measured FVM Table */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">Measured Multi-Resolution 3D Conservative FVM Benchmarks (This Machine)</span>
          <span className="badge cyan">SuperLU Sparse Direct Solver</span>
        </div>
        <table className="data-table">
          <thead>
            <tr>
              <th>Solver Configuration</th>
              <th>Grid Size</th>
              <th>Active Blade Cells</th>
              <th>Time Steps</th>
              <th>Assemble (s)</th>
              <th>Solve (s)</th>
              <th>Total (s)</th>
              <th>Final Mean T</th>
            </tr>
          </thead>
          <tbody>
            {(benchmarks.fvm_measured || []).map((f: any) => (
              <tr key={f.name}>
                <td style={{ color: "var(--text-primary)", fontWeight: 500 }}>{f.name}</td>
                <td className="mono">{f.grid}</td>
                <td className="mono">{f.active_cells.toLocaleString()}</td>
                <td className="mono">{f.time_steps}</td>
                <td className="mono">{f.assemble_s.toFixed(3)}</td>
                <td className="mono">{f.solve_s.toFixed(3)}</td>
                <td className="mono" style={{ color: "var(--accent-cyan)", fontWeight: 600 }}>
                  {f.total_s.toFixed(3)}
                </td>
                <td className="mono">{f.mean_final_temp_K.toFixed(1)} K</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* CAD Upload & Meshing Ingestion */}
      <div className="panel">
        <div className="panel-header">
          <span className="panel-title">
            <FileBox size={14} color="#f59e0b" /> Data Ingestion &amp; CAD Meshing (.OBJ / .STL → Spatial Coordinate Grid)
          </span>
          <span className="badge amber">Live PyTorch Inference</span>
        </div>
        <label className="dropzone">
          <input type="file" accept=".obj,.stl" style={{ display: "none" }} onChange={handleFile} />
          <UploadCloud size={26} color="#38bdf8" style={{ marginBottom: 6 }} />
          <div style={{ fontWeight: 600, color: "var(--text-primary)" }}>
            {uploading ? "Parsing CAD mesh & running PINN inference..." : "Click to upload a custom .OBJ or .STL turbine blade CAD file"}
          </div>
          <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
            Automatically normalizes geometry to blade coordinates (x*, y*, z*) and evaluates thermal distribution at t = {currentTime.toFixed(2)} s
          </div>
        </label>
        {uploadErr && <div style={{ color: "var(--accent-red)", fontSize: 12 }}>{uploadErr}</div>}
        {uploadRes && (
          <div className="grid-4">
            <div className="probe-cell">
              <div className="k">Uploaded CAD</div>
              <div className="v" style={{ fontSize: 12 }}>{uploadRes.filename}</div>
            </div>
            <div className="probe-cell">
              <div className="k">Mesh Size</div>
              <div className="v">{uploadRes.num_faces.toLocaleString()} tris</div>
            </div>
            <div className="probe-cell">
              <div className="k">Predicted Temp Range</div>
              <div className="v" style={{ color: "var(--accent-coral)" }}>
                {uploadRes.temperature_stats_K.min}–{uploadRes.temperature_stats_K.max} K
              </div>
            </div>
            <div className="probe-cell">
              <div className="k">PINN Eval Time</div>
              <div className="v" style={{ color: "var(--accent-emerald)" }}>
                {(uploadRes.inference_stats.elapsed_s * 1000).toFixed(2)} ms
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
