import { ColormapName } from "./types";

type RGB = [number, number, number];

const STOPS: Record<ColormapName, RGB[]> = {
  inferno: [
    [0.0, 0.0, 0.016],
    [0.18, 0.05, 0.34],
    [0.44, 0.09, 0.43],
    [0.72, 0.21, 0.33],
    [0.93, 0.42, 0.14],
    [0.99, 0.72, 0.11],
    [0.99, 0.99, 0.64],
  ],
  turbo: [
    [0.19, 0.07, 0.23],
    [0.15, 0.35, 0.89],
    [0.09, 0.74, 0.76],
    [0.49, 0.94, 0.35],
    [0.95, 0.81, 0.14],
    [0.95, 0.34, 0.09],
    [0.48, 0.02, 0.01],
  ],
  plasma: [
    [0.05, 0.03, 0.53],
    [0.32, 0.01, 0.64],
    [0.57, 0.06, 0.60],
    [0.78, 0.25, 0.46],
    [0.93, 0.47, 0.30],
    [0.99, 0.74, 0.17],
    [0.94, 0.97, 0.13],
  ],
  viridis: [
    [0.27, 0.0, 0.33],
    [0.28, 0.18, 0.48],
    [0.21, 0.36, 0.55],
    [0.14, 0.53, 0.55],
    [0.20, 0.70, 0.47],
    [0.55, 0.84, 0.27],
    [0.99, 0.91, 0.14],
  ],
  coolwarm: [
    [0.23, 0.30, 0.75],
    [0.38, 0.53, 0.92],
    [0.64, 0.75, 0.96],
    [0.87, 0.87, 0.87],
    [0.96, 0.66, 0.53],
    [0.89, 0.38, 0.29],
    [0.71, 0.02, 0.15],
  ],
};

export function sampleColormap(t: number, map: ColormapName): RGB {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  const stops = STOPS[map] || STOPS.inferno;
  const scaled = x * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const c0 = stops[Math.min(idx, stops.length - 1)];
  const c1 = stops[Math.min(idx + 1, stops.length - 1)];
  return [
    c0[0] + (c1[0] - c0[0]) * frac,
    c0[1] + (c1[1] - c0[1]) * frac,
    c0[2] + (c1[2] - c0[2]) * frac,
  ];
}

export function cssGradientForColormap(map: ColormapName): string {
  const stops = STOPS[map] || STOPS.inferno;
  const entries = stops.map((rgb, i) => {
    const pct = Math.round((i / (stops.length - 1)) * 100);
    return `rgb(${Math.round(rgb[0] * 255)}, ${Math.round(rgb[1] * 255)}, ${Math.round(rgb[2] * 255)}) ${pct}%`;
  });
  return `linear-gradient(to top, ${entries.join(", ")})`;
}
