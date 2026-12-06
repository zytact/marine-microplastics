import type { Archive, Family } from "../data/schema.ts";

export type Rgb = readonly [number, number, number];

export interface Ramp {
  stops: readonly Rgb[];
}

export function hex(value: string): Rgb {
  const n = Number.parseInt(value.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

const ramp = (...colors: string[]): Ramp => ({ stops: colors.map(hex) });

export const CONCENTRATION_RAMP = ramp(
  "#3f4b63",
  "#2f6fd6",
  "#3291ff",
  "#b7d7ff",
  "#f5a623",
  "#ff4d4d",
);
export const FLOW_SPEED_MAX = 0.5;
export const FLOW_RAMP = ramp("#64748b", "#e4e4e7", "#3291ff", "#f5a623");
export const ACCUMULATION_RAMP = ramp(
  "#0a1a33",
  "#0f3b73",
  "#1f6fd1",
  "#3291ff",
  "#9ccbff",
  "#f4f8ff",
);

export const FAMILY_COLORS: Record<Family, Rgb> = {
  "surface net": hex("#3291ff"),
  pump: hex("#e4e4e7"),
  "bulk water": hex("#f5a623"),
};

export const ARCHIVE_COLORS: Record<Archive, Rgb> = {
  "NOAA NCEI": hex("#a1a1aa"),
  "AOMI v4.0": hex("#3291ff"),
  PANGAEA: hex("#f5a623"),
  "Zhao et al. 2025": hex("#ff4d4d"),
};

export const TRAIN_COLOR = hex("#3291ff");
export const TEST_COLOR = hex("#f5a623");
export const MUTED_COLOR = hex("#3f3f46");

export function sampleRamp({ stops }: Ramp, t: number): Rgb {
  const scaled = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const index = Math.min(Math.floor(scaled), stops.length - 2);
  const from = stops[index] ?? [0, 0, 0];
  const to = stops[index + 1] ?? from;
  const mix = scaled - index;
  return [
    from[0] + (to[0] - from[0]) * mix,
    from[1] + (to[1] - from[1]) * mix,
    from[2] + (to[2] - from[2]) * mix,
  ];
}

export function cssColor([r, g, b]: Rgb): string {
  return `rgb(${Math.round(r * 255)} ${Math.round(g * 255)} ${Math.round(b * 255)})`;
}

export function cssGradient({ stops }: Ramp): string {
  return `linear-gradient(to right, ${stops.map(cssColor).join(", ")})`;
}
