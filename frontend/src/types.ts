export type ColormapName = "inferno" | "turbo" | "plasma" | "viridis" | "coolwarm";

export type FieldMode = "pinn" | "reference" | "baseline" | "error" | "stress" | "residual";

export interface SensorInfo {
  id: number;
  name: string;
  vertex_index: number;
  position: [number, number, number];
  position_mm: [number, number, number];
  region: string;
  u_chord: number;
  span_frac: number;
}

export interface CoolingChannel {
  id: number;
  name: string;
  points: [number, number, number][];
  radius: number;
}

export interface BladeMeshData {
  vertices: [number, number, number][];
  normals: [number, number, number][];
  faces: [number, number, number][];
  u_coords: number[];
  region_tags: string[];
  cooling_channels: CoolingChannel[];
  sensors: SensorInfo[];
  metadata: {
    num_vertices: number;
    num_faces: number;
    surface_area_m2: number;
    bbox_min: [number, number, number];
    bbox_max: [number, number, number];
    blade_span_mm: number;
    root_chord_mm: number;
    tip_chord_mm: number;
  };
  physics: Record<string, number | string>;
}

export interface TimelineData {
  times_s: number[];
  num_frames: number;
  modes: Record<FieldMode, number[][]>;
  global_ranges: Record<FieldMode, [number, number]>;
}

export interface CollocationData {
  interior: [number, number, number][];
  boundary: [number, number, number][];
  root: [number, number, number][];
  tip: [number, number, number][];
}

export interface ProbeResult {
  input: { x: number; y: number; z: number; t_s: number };
  physical_mm: { x_mm: number; y_mm: number; z_mm: number };
  temperature_K: number;
  temperature_C: number;
  baseline_temperature_K: number;
  inverse_temperature_K: number;
  thermal_stress_MPa: number;
  dT_dt_K_per_s: number;
  grad_T_K_per_mm: number;
  laplacian_dimless: number;
  pde_residual_abs: number;
  cooling_sink_term: number;
}

export interface HealthData {
  status: string;
  device: string;
  cuda_available: boolean;
  torch_version: string;
  model_loaded: boolean;
  forward_pinn_params: number;
  discovered_k: number;
  true_k: number;
}
