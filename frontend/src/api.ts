import { BladeMeshData, CollocationData, HealthData, ProbeResult, TimelineData } from "./types";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json();
}

export const api = {
  health: () => fetchJson<HealthData>("/api/health"),
  bladeMesh: () => fetchJson<BladeMeshData>("/api/blade/mesh"),
  timeline: () => fetchJson<TimelineData>("/api/simulation/timeline"),
  collocation: () => fetchJson<CollocationData>("/api/collocation/sample?max_interior=1600"),
  audit: () => fetchJson<any>("/api/audit/physics"),
  inverse: () => fetchJson<any>("/api/inverse/results"),
  benchmarks: () => fetchJson<any>("/api/benchmarks"),
  probePoint: (x: number, y: number, z: number, t_s: number) =>
    fetchJson<ProbeResult>("/api/inference/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x, y, z, t_s }),
    }),
  runLiveInverse: (k_init: number, epochs: number, noise_std_K: number) =>
    fetchJson<any>("/api/inverse/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ k_init, epochs, noise_std_K }),
    }),
  uploadCad: async (file: File, t_s: number) => {
    const fd = new FormData();
    fd.append("file", file);
    return fetchJson<any>(`/api/mesh/upload?t_s=${encodeURIComponent(t_s)}`, {
      method: "POST",
      body: fd,
    });
  },
};
