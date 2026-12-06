import { cssColor, cssGradient, type Ramp, type Rgb } from "../color/ramps.ts";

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
    <div className="w-80 max-w-full">
      <div className="mb-1.5 text-[11px] text-slate-300">{label}</div>
      <div
        className="h-2.5 rounded-full ring-1 ring-white/10"
        style={{ background: cssGradient(ramp) }}
      />
      <div className="relative mt-1 h-4 text-[10px] text-slate-400 tabular-nums">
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
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-slate-300">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <span
            className={`size-2.5 rounded-full ${item.ring ? "ring-2 ring-amber-100" : ""}`}
            style={{ background: item.ring ? "transparent" : cssColor(item.color) }}
          />
          {item.label}
        </li>
      ))}
    </ul>
  );
}
