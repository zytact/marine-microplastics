import { useDataset } from "../data/runtime.ts";
import type { BootstrapGain } from "../data/schema.ts";
import { Caption } from "../ui/controls.tsx";
import { fixed, signed } from "../ui/format.ts";

function axisBounds(values: readonly number[]): { min: number; max: number } {
  return {
    min: Math.min(-0.1, Math.floor(Math.min(...values) * 10) / 10),
    max: Math.max(0.7, Math.ceil(Math.max(...values) * 10) / 10),
  };
}

export function BenchmarkChart() {
  const { benchmark, bootstrapR2VsBaseline, splits } = useDataset().benchmarks;
  const bounds = axisBounds(
    benchmark.flatMap((row) => [row.r2Mean, row.r2Min ?? row.r2Mean, row.r2Max ?? row.r2Mean]),
  );
  const at = (value: number) => ((value - bounds.min) / (bounds.max - bounds.min)) * 100;
  const zero = at(0);
  return (
    <>
      <ul className="space-y-2.5" aria-label="Study-grouped R² by model">
        {benchmark.map((row) => {
          const isOracle = row.r2Min === null;
          const negative = row.r2Mean < 0;
          return (
            <li key={row.model} className="text-xs">
              <div className="flex items-baseline justify-between gap-3">
                <span className={`truncate ${isOracle ? "text-fg-mute" : "text-fg-dim"}`}>
                  {row.model}
                </span>
                <span className={`tabular-nums ${negative ? "text-red" : "text-fg"}`}>
                  {fixed(row.r2Mean)}
                </span>
              </div>
              <div className="relative mt-1 h-1.5">
                <div className="absolute inset-y-0 w-px bg-strong" style={{ left: `${zero}%` }} />
                <div
                  className={`absolute inset-y-0 rounded-[1px] ${
                    isOracle
                      ? "border border-dashed border-fg-mute"
                      : negative
                        ? "bg-red/80"
                        : "bg-blue/80"
                  }`}
                  style={{
                    left: `${Math.min(zero, at(row.r2Mean))}%`,
                    width: `${Math.abs(at(row.r2Mean) - zero)}%`,
                  }}
                />
                {row.r2Min !== null && row.r2Max !== null && (
                  <div
                    className="absolute top-1/2 h-px -translate-y-1/2 bg-fg"
                    style={{
                      left: `${at(row.r2Min)}%`,
                      width: `${at(row.r2Max) - at(row.r2Min)}%`,
                    }}
                  />
                )}
              </div>
            </li>
          );
        })}
      </ul>
      <Caption>
        Bars show the mean over 10 study-fold assignments, whiskers the range. A bootstrap over the{" "}
        {splits.studies} studies gives these R² gains over the baseline.
      </Caption>
      <ul className="space-y-1.5 text-xs tabular-nums">
        <BootstrapLine label="Constrained protocol" gain={bootstrapR2VsBaseline.constrained} />
        <BootstrapLine label="Within-Between Physics" gain={bootstrapR2VsBaseline.physics} />
      </ul>
    </>
  );
}

function BootstrapLine({ label, gain }: { label: string; gain: BootstrapGain }) {
  const separated = gain.ciLow > 0 || gain.ciHigh < 0;
  return (
    <li>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-fg-dim">{label}</span>
        <span className="text-fg">{signed(gain.delta)}</span>
      </div>
      <div className="text-[11px] text-fg-mute">
        95% interval {signed(gain.ciLow)} to {signed(gain.ciHigh)},{" "}
        <span className={separated ? "text-blue" : "text-amber"}>
          {separated ? "separated from zero" : "not separated from zero"}
        </span>
      </div>
    </li>
  );
}
