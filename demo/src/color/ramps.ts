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
  "#1d1147",
  "#2c3f8f",
  "#1f78a8",
  "#22a884",
  "#7ad151",
  "#fde725",
);
export const FLOW_SPEED_MAX = 0.5;
export const FLOW_RAMP = ramp("#0f766e", "#14b8a6", "#5eead4", "#fde68a", "#fbbf24", "#f59e0b");
export const ACCUMULATION_RAMP = ramp(
  "#0b2545",
  "#3b2f7a",
  "#8c2981",
  "#de4968",
  "#fe9f6d",
  "#fcfdbf",
);

export const FAMILY_COLORS: Record<Family, Rgb> = {
  "surface net": hex("#38bdf8"),
  pump: hex("#f472b6"),
  "bulk water": hex("#fbbf24"),
};

export const ARCHIVE_COLORS: Record<Archive, Rgb> = {
  "NOAA NCEI": hex("#7dd3fc"),
  "AOMI v4.0": hex("#fb923c"),
  PANGAEA: hex("#a78bfa"),
  "Zhao et al. 2025": hex("#f43f5e"),
};

export const TRAIN_COLOR = hex("#3b82f6");
export const TEST_COLOR = hex("#f59e0b");
export const MUTED_COLOR = hex("#475569");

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
