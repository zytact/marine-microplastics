import type { ReactNode } from "react";
import { cssColor, cssGradient, type Ramp, type Rgb } from "../color/ramps.ts";

export function LegendCard({ children }: { children: ReactNode }) {
  return (
    <div className="shrink-0 space-y-3 rounded-lg border border-edge bg-surface/90 px-3.5 py-3 backdrop-blur-md">
      {children}
    </div>
  );
}

export function Colorbar({
  ramp,
  min,
  max,
  ticks,
  label,
}: {
  ramp: Ramp;
  min: number;
  max: number;
  ticks: readonly { value: number; label: string }[];
  label: string;
}) {
  return (
    <div className="w-60">
      <div className="mb-2 text-[11px] text-fg-dim">{label}</div>
      <div className="h-1.5 rounded-full" style={{ background: cssGradient(ramp) }} />
      <div className="relative mt-1.5 h-3.5 text-[10px] text-fg-mute tabular-nums">
        {ticks.map((tick) => (
          <span
            key={tick.value}
            className="absolute -translate-x-1/2"
            style={{ left: `${((tick.value - min) / (max - min)) * 100}%` }}
          >
            {tick.label}
          </span>
        ))}
      </div>
    </div>
  );
}

export function CategoryLegend({
  items,
}: {
  items: readonly { label: string; color: Rgb; ring?: boolean }[];
}) {
  return (
    <ul className="flex max-w-md flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-fg-dim">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <span
            className={`size-2 rounded-full ${item.ring ? "ring-[1.5px] ring-fg" : ""}`}
            style={{ background: item.ring ? "transparent" : cssColor(item.color) }}
          />
          {item.label}
        </li>
      ))}
    </ul>
  );
}
