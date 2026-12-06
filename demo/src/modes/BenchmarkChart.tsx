import { useState } from "react";
import { useDataset } from "../data/runtime.ts";
import { Panel } from "../ui/controls.tsx";
import type { BootstrapGain } from "../data/schema.ts";
import { fixed, signed } from "../ui/format.ts";

const ROW_HEIGHT = 22;
const LABEL_WIDTH = 236;
const PLOT_WIDTH = 140;
const TICK_STEP = 0.2;

function axisBounds(values: readonly number[]): { min: number; max: number; ticks: number[] } {
  const min = Math.min(-0.1, Math.floor(Math.min(...values) * 10) / 10);
  const max = Math.max(0.7, Math.ceil(Math.max(...values) * 10) / 10);
  const start = Math.ceil(min / TICK_STEP) * TICK_STEP;
  const ticks: number[] = [];
  for (let tick = start; tick <= max + 1e-6; tick += TICK_STEP) {
    ticks.push(Math.round(tick * 10) / 10);
  }
  return { min, max, ticks };
}

export function BenchmarkChart() {
  const { benchmark, bootstrapR2VsBaseline, splits } = useDataset().benchmarks;
  const [open, setOpen] = useState(false);
  const height = benchmark.length * ROW_HEIGHT + 24;
  const bounds = axisBounds(
    benchmark.flatMap((row) => [row.r2Mean, row.r2Min ?? row.r2Mean, row.r2Max ?? row.r2Mean]),
  );
  const x = (value: number) =>
    LABEL_WIDTH + ((value - bounds.min) / (bounds.max - bounds.min)) * PLOT_WIDTH;
  return (
    <Panel>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full items-center justify-between text-[13px] font-semibold text-slate-100"
      >
        Model benchmark, study-grouped R²
        <span className="text-xs font-normal text-slate-400">{open ? "Hide" : "Show"}</span>
      </button>
      {open && (
        <div className="mt-3 space-y-2">
          <svg
            viewBox={`0 0 ${LABEL_WIDTH + PLOT_WIDTH + 40} ${height}`}
            className="w-full"
            role="img"
            aria-label="Study-grouped R² by model"
          >
            {bounds.ticks.map((tick) => (
              <g key={tick}>
                <line
                  x1={x(tick)}
                  x2={x(tick)}
                  y1={0}
                  y2={height - 18}
                  stroke="#334155"
                  strokeDasharray={tick === 0 ? "" : "2 3"}
                />
                <text x={x(tick)} y={height - 4} fill="#94a3b8" fontSize={9} textAnchor="middle">
                  {fixed(tick, 1)}
                </text>
              </g>
            ))}
            {benchmark.map((row, index) => {
              const y = index * ROW_HEIGHT + 12;
              const isOracle = row.r2Min === null;
              return (
                <g key={row.model}>
                  <text
                    x={LABEL_WIDTH - 8}
                    y={y + 3}
                    fill={isOracle ? "#94a3b8" : "#cbd5e1"}
                    fontSize={9}
                    textAnchor="end"
                  >
                    {row.model}
                  </text>
                  <rect
                    x={Math.min(x(0), x(row.r2Mean))}
                    y={y - 5}
                    width={Math.abs(x(row.r2Mean) - x(0))}
                    height={10}
                    rx={2}
                    fill={isOracle ? "none" : row.r2Mean < 0 ? "#fb7185" : "#2dd4bf"}
                    fillOpacity={0.75}
                    stroke={isOracle ? "#94a3b8" : "none"}
                    strokeDasharray="3 2"
                  />
                  {row.r2Min !== null && row.r2Max !== null && (
                    <line
                      x1={x(row.r2Min)}
                      x2={x(row.r2Max)}
                      y1={y}
                      y2={y}
                      stroke="#f8fafc"
                      strokeWidth={1.2}
                    />
                  )}
                  <text
                    x={LABEL_WIDTH + PLOT_WIDTH + 36}
                    y={y + 3}
                    fill="#e2e8f0"
                    fontSize={9.5}
                    textAnchor="end"
                  >
                    {fixed(row.r2Mean)}
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="text-[11px] leading-relaxed text-slate-400">
            Bars show the mean over 10 study-fold assignments, whiskers the range. A bootstrap over
            the {splits.studies} studies gives these R² gains over the baseline:
          </p>
          <ul className="space-y-1 text-[11px] text-slate-300 tabular-nums">
            <BootstrapLine label="Constrained protocol" gain={bootstrapR2VsBaseline.constrained} />
            <BootstrapLine label="Within-Between Physics" gain={bootstrapR2VsBaseline.physics} />
          </ul>
        </div>
      )}
    </Panel>
  );
}

function BootstrapLine({ label, gain }: { label: string; gain: BootstrapGain }) {
  const separated = gain.ciLow > 0 || gain.ciHigh < 0;
  return (
    <li>
      {label}: {signed(gain.delta)}, 95% interval {signed(gain.ciLow)} to {signed(gain.ciHigh)}.{" "}
      <span className={separated ? "text-teal-300" : "text-amber-300"}>
        {separated ? "Separated from zero." : "Not separated from zero."}
      </span>
    </li>
  );
}
