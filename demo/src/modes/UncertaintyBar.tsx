import type { Benchmarks } from "../data/schema.ts";
import type { Band } from "../model/estimate.ts";
import { factor, fixed, percent } from "../ui/format.ts";

const WIDTH = 300;
const PAD = 8;
const TRACK_TOP = 6;
const TRACK_GAP = 14;
const TRACK_HEIGHT = 6;
const AXIS_Y = TRACK_TOP + 2 * TRACK_GAP;

const ROWS = [
  { key: "ensemble", label: "Naive 10-run ensemble", color: "#3291ff" },
  { key: "cqr", label: "Study-grouped CQR, 90%", color: "#f5a623" },
] as const;

export function UncertaintyBar({
  point,
  ensemble,
  cqr,
  intervals: { ncei, external },
}: {
  point: number;
  ensemble: Band;
  cqr: Band;
  intervals: Benchmarks["intervals"];
}) {
  const bands = { ensemble, cqr };
  const coverage = {
    ensemble: `Covers ${percent(ncei.ensembleCoverage)} NCEI, ${percent(external.ensembleCoverage)} external`,
    cqr: `Covers ${percent(ncei.cqrCoverage)} NCEI, ${percent(external.cqrCoverage)} external`,
  };
  const halfWidth = `Median half-width ${factor(ncei.cqrHalfWidthFactor)} NCEI, ${factor(external.cqrHalfWidthFactor)} external, in concentration`;
  const min = Math.floor(Math.min(cqr.lo, ensemble.lo, point) - 0.5);
  const max = Math.ceil(Math.max(cqr.hi, ensemble.hi, point) + 0.5);
  const x = (value: number) => PAD + ((value - min) / (max - min)) * (WIDTH - 2 * PAD);
  const ticks = Array.from({ length: max - min + 1 }, (_, i) => min + i).filter((tick) =>
    max - min > 8 ? tick % 2 === 0 : true,
  );
  return (
    <div className="space-y-3">
      <ul className="space-y-1.5">
        {ROWS.map((row) => {
          const band = bands[row.key];
          return (
            <li key={row.key} className="text-xs" title={row.key === "cqr" ? halfWidth : undefined}>
              <div className="flex items-baseline justify-between gap-3">
                <span className="flex items-center gap-2 text-fg-dim">
                  <span className="h-1.5 w-3 rounded-full" style={{ background: row.color }} />
                  {row.label}
                </span>
                <span className="text-fg tabular-nums">
                  {fixed(band.lo, 2)} to {fixed(band.hi, 2)}
                </span>
              </div>
              <div className="mt-0.5 pl-5 text-[11px] text-fg-mute tabular-nums">
                {coverage[row.key]}
              </div>
            </li>
          );
        })}
      </ul>
      <svg
        viewBox={`0 0 ${WIDTH} ${AXIS_Y + 24}`}
        className="w-full"
        role="img"
        aria-label={`Prediction intervals on a log10 scale, point prediction ${fixed(point, 2)}`}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={x(tick)} x2={x(tick)} y1={0} y2={AXIS_Y} stroke="#1f1f1f" />
            <text x={x(tick)} y={AXIS_Y + 11} fill="#71717a" fontSize={9} textAnchor="middle">
              {fixed(tick, 0)}
            </text>
          </g>
        ))}
        {ROWS.map((row, index) => {
          const band = bands[row.key];
          return (
            <rect
              key={row.key}
              x={x(band.lo)}
              y={TRACK_TOP + index * TRACK_GAP}
              width={Math.max(x(band.hi) - x(band.lo), 2)}
              height={TRACK_HEIGHT}
              rx={TRACK_HEIGHT / 2}
              fill={row.color}
              fillOpacity={0.3}
              stroke={row.color}
              strokeWidth={1}
              className="transition-all duration-300"
            />
          );
        })}
        <line
          x1={x(point)}
          x2={x(point)}
          y1={0}
          y2={AXIS_Y}
          stroke="#fafafa"
          strokeWidth={1.25}
          strokeDasharray="2 2"
        />
        <text x={WIDTH / 2} y={AXIS_Y + 23} fill="#71717a" fontSize={9} textAnchor="middle">
          dashed line is the baseline point
        </text>
      </svg>
    </div>
  );
}
