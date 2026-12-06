import type { Band } from "../model/estimate.ts";
import { fixed } from "../ui/format.ts";

const WIDTH = 330;
const PAD = 14;
const ROWS = [
  { key: "ensemble", label: "Naive 10-run ensemble", color: "#38bdf8" },
  { key: "cqr", label: "Study-grouped CQR, 90%", color: "#fbbf24" },
] as const;

export function UncertaintyBar({
  point,
  ensemble,
  cqr,
}: {
  point: number;
  ensemble: Band;
  cqr: Band;
}) {
  const bands = { ensemble, cqr };
  const min = Math.floor(Math.min(cqr.lo, ensemble.lo, point) - 0.5);
  const max = Math.ceil(Math.max(cqr.hi, ensemble.hi, point) + 0.5);
  const x = (value: number) => PAD + ((value - min) / (max - min)) * (WIDTH - 2 * PAD);
  const ticks = Array.from({ length: max - min + 1 }, (_, i) => min + i).filter((tick) =>
    max - min > 8 ? tick % 2 === 0 : true,
  );
  return (
    <svg
      viewBox={`0 0 ${WIDTH} 112`}
      className="w-full"
      role="img"
      aria-label="Prediction intervals on a log10 scale"
    >
      {ticks.map((tick) => (
        <g key={tick}>
          <line x1={x(tick)} x2={x(tick)} y1={6} y2={86} stroke="#1e293b" />
          <text x={x(tick)} y={98} fill="#94a3b8" fontSize={9} textAnchor="middle">
            {fixed(tick, 0)}
          </text>
        </g>
      ))}
      <text x={WIDTH / 2} y={110} fill="#64748b" fontSize={8.5} textAnchor="middle">
        log10(c + 0.001), c in pieces/m³
      </text>
      {ROWS.map((row, index) => {
        const band = bands[row.key];
        const y = 22 + index * 34;
        return (
          <g key={row.key}>
            <text x={PAD} y={y - 8} fill="#cbd5e1" fontSize={9.5}>
              {row.label}: {fixed(band.lo, 2)} to {fixed(band.hi, 2)}
            </text>
            <rect
              x={x(band.lo)}
              y={y - 3}
              width={Math.max(x(band.hi) - x(band.lo), 2)}
              height={12}
              rx={6}
              fill={row.color}
              fillOpacity={0.35}
              stroke={row.color}
              className="transition-all duration-300"
            />
          </g>
        );
      })}
      <line
        x1={x(point)}
        x2={x(point)}
        y1={8}
        y2={86}
        stroke="#f8fafc"
        strokeWidth={1.5}
        strokeDasharray="3 2"
      />
    </svg>
  );
}
