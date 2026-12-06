import { useMemo } from "react";
import { reliabilityFlags, FAR_FROM_FAMILY_KM, type ReliabilityFlags } from "../audit/flags.ts";
import { FAMILY_COLORS } from "../color/ramps.ts";
import { useDataset } from "../data/runtime.ts";
import { FAMILIES, type FlagKey, type ProtocolInput, type ScoredModel } from "../data/schema.ts";
import { GYRES } from "../globe/gyres.ts";
import { estimate, piecesPerCubicMetre } from "../model/estimate.ts";
import { nearestOceanCell } from "../sim/grid.ts";
import { flyTo, patch, useWorkbench, type ProbeSettings } from "../state/store.ts";
import { Field, Note, Panel, Segmented } from "../ui/controls.tsx";
import { count, factor, fixed, formatConcentration, formatLatLon, percent } from "../ui/format.ts";
import { CategoryLegend } from "../ui/Legend.tsx";
import { UncertaintyBar } from "./UncertaintyBar.tsx";

const NORTH_PACIFIC = GYRES[0];

const PRESETS = [
  { name: "North Pacific gyre", lat: NORTH_PACIFIC.lat, lon: NORTH_PACIFIC.lon },
  { name: "North Atlantic", lat: 42, lon: -35 },
  { name: "Coastal shelf, North Sea", lat: 56.5, lon: 3.5 },
  { name: "Southern Ocean", lat: -58, lon: 20 },
] as const;

const MESH_RANGE = { min: Math.log10(0.01), max: Math.log10(5) } as const;
const MESH_TICKS = [0.02, 0.1, 0.335, 1] as const;
const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;
const YEARS = { min: 1972, max: 2024 } as const;

function useProbeLocation() {
  const { grid } = useDataset();
  const probe = useWorkbench((state) => state.probe);
  const lagAcc = useMemo(
    () => grid.lagAcc[nearestOceanCell(grid, { lat: probe.lat, lon: probe.lon })] ?? 0,
    [grid, probe.lat, probe.lon],
  );
  return { probe, lagAcc };
}

function useProbeEstimate() {
  const { models, familyPoints } = useDataset();
  const { probe, lagAcc } = useProbeLocation();
  const { result, flags } = useMemo(() => {
    const input: ProtocolInput = {
      lat: probe.lat,
      lon: probe.lon,
      year: probe.year,
      month: probe.month,
      meshMm: probe.meshMm,
      depthM: probe.depthM,
      family: probe.family,
      lagAcc,
    };
    const estimated = estimate(models, input);
    return {
      result: estimated,
      flags: reliabilityFlags(input, estimated.cqr, models, familyPoints),
    };
  }, [models, familyPoints, probe, lagAcc]);
  return { probe, lagAcc, result, flags };
}

function Slider({
  label,
  value,
  display,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <Field label={label} value={display}>
      <input
        type="range"
        className="w-full"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </Field>
  );
}

const updateProbe = (changes: Partial<ProbeSettings>) => patch("probe", changes);

export function ProbeControls() {
  const { probe, lagAcc } = useProbeLocation();
  return (
    <>
      <Panel title="Pick an ocean location">
        <p className="mb-2 text-xs text-slate-400">Click the globe or choose a preset.</p>
        <div className="grid grid-cols-2 gap-1.5">
          {PRESETS.map((preset) => (
            <button
              key={preset.name}
              type="button"
              onClick={() => {
                updateProbe({ lat: preset.lat, lon: preset.lon });
                flyTo({ lat: preset.lat, lon: preset.lon, distance: 2.5 });
              }}
              className="rounded-lg bg-slate-900/60 px-2.5 py-1.5 text-left text-xs text-slate-200 ring-1 ring-white/5 hover:bg-amber-400/10 hover:ring-amber-300/30"
            >
              {preset.name}
            </button>
          ))}
        </div>
        <dl className="mt-3 grid grid-cols-2 gap-2 text-xs tabular-nums">
          <div>
            <dt className="text-slate-400">Position</dt>
            <dd className="text-slate-100">{formatLatLon(probe)}</dd>
          </div>
          <div>
            <dt className="text-slate-400">lag_acc, nearest ocean cell</dt>
            <dd className="text-slate-100">{fixed(lagAcc)}</dd>
          </div>
        </dl>
      </Panel>
      <Panel title="Sampling protocol">
        <div className="space-y-3">
          <Segmented
            label="Sampler family"
            options={FAMILIES.map((value) => ({ value, label: value }))}
            value={probe.family}
            onChange={(family) => updateProbe({ family })}
          />
          <div>
            <Slider
              label="Mesh size"
              value={Math.log10(probe.meshMm)}
              display={`${Number(probe.meshMm.toPrecision(3))} mm`}
              min={MESH_RANGE.min}
              max={MESH_RANGE.max}
              step={0.005}
              onChange={(value) => updateProbe({ meshMm: 10 ** value })}
            />
            <div className="mt-1 flex gap-1">
              {MESH_TICKS.map((mesh) => (
                <button
                  key={mesh}
                  type="button"
                  onClick={() => updateProbe({ meshMm: mesh })}
                  className="flex-1 rounded-md bg-slate-900/60 py-1 text-[10px] text-slate-300 ring-1 ring-white/5 hover:text-slate-50"
                >
                  {mesh} mm{mesh === 0.335 ? ", manta" : ""}
                </button>
              ))}
            </div>
          </div>
          <Slider
            label="Sample depth"
            value={probe.depthM}
            display={`${probe.depthM} m`}
            min={0}
            max={50}
            step={0.5}
            onChange={(depthM) => updateProbe({ depthM })}
          />
          <Slider
            label="Year"
            value={probe.year}
            display={String(probe.year)}
            min={YEARS.min}
            max={YEARS.max}
            step={1}
            onChange={(year) => updateProbe({ year })}
          />
          <Slider
            label="Month"
            value={probe.month}
            display={MONTHS[probe.month - 1] ?? ""}
            min={1}
            max={12}
            step={1}
            onChange={(month) => updateProbe({ month })}
          />
        </div>
      </Panel>
    </>
  );
}

function PredictionRow({
  label,
  value,
  offset,
  emphasis,
}: {
  label: string;
  value: number;
  offset: number;
  emphasis?: boolean;
}) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1 text-xs">
      <span className={emphasis ? "text-slate-100" : "text-slate-300"}>{label}</span>
      <span className="text-right tabular-nums">
        <span className="font-semibold text-slate-50">{fixed(value, 2)}</span>
        <span className="ml-2 text-slate-400">
          {formatConcentration(piecesPerCubicMetre(value, offset))} /m³
        </span>
      </span>
    </div>
  );
}

const FLAG_LABELS: Record<FlagKey, (flags: ReliabilityFlags) => string> = {
  bulkOrPump: () => "Bulk water or pump sampler",
  meshOutsideRange: () => "Mesh outside the NCEI training range",
  farFromFamily: (flags) =>
    `${Number.isFinite(flags.nearestFamilyKm) ? count(Math.round(flags.nearestFamilyKm)) : "No"} km to the nearest same-family NCEI sample, limit ${FAR_FROM_FAMILY_KM} km`,
  wideInterval: () => "Wide CQR interval, widest 25% of out-of-fold NCEI intervals",
};

function ProtocolCaveat({ scores }: { scores: readonly ScoredModel[] }) {
  const mae = (key: ScoredModel["key"]) =>
    fixed(scores.find((score) => score.key === key)?.mae ?? Number.NaN);
  return (
    <Note tone="warning">
      Diagnostic values, not field forecasts. On external AOMI surface nets the constrained and
      physics models score MAE {mae("constrained")} and {mae("physics")}, against{" "}
      {mae("familyMeanPerStudy")} for the study-weighted NCEI family mean.
    </Note>
  );
}

export function ProbeContext() {
  const { models, benchmarks } = useDataset();
  const { result, flags, probe, lagAcc } = useProbeEstimate();
  const offset = models.preprocessing.offset;
  const { ncei, external } = benchmarks.intervals;
  return (
    <>
      <ProtocolCaveat scores={benchmarks.external.aomi.scores} />
      <Panel title="Predicted log10(c + 0.001)">
        <div className="divide-y divide-white/5">
          <PredictionRow
            label="Baseline LightGBM"
            value={result.baseline}
            offset={offset}
            emphasis
          />
          <PredictionRow label="Constrained protocol" value={result.constrained} offset={offset} />
          <PredictionRow label="Within-Between Physics" value={result.physics} offset={offset} />
          <div className="flex items-baseline justify-between py-1 text-xs">
            <span className="text-slate-400">Drift offset, β × lag_acc</span>
            <span className="text-slate-200 tabular-nums">
              {probe.family === "surface net"
                ? `${fixed(models.physicsBeta, 3)} × ${fixed(lagAcc, 2)} = ${fixed(result.driftOffset, 3)}`
                : "0, nets only"}
            </span>
          </div>
        </div>
      </Panel>
      <Panel title="Honest uncertainty">
        <UncertaintyBar point={result.baseline} ensemble={result.ensemble} cqr={result.cqr} />
        <ul className="mt-2 space-y-1 text-[11px] leading-snug text-slate-400">
          <li>
            <span className="text-sky-300">Ensemble</span> spread covers{" "}
            {percent(ncei.ensembleCoverage)} of NCEI and {percent(external.ensembleCoverage)} of
            external samples at a nominal 90%.
          </li>
          <li>
            <span className="text-amber-300">Study-grouped CQR</span> covers{" "}
            {percent(ncei.cqrCoverage)} of NCEI and {percent(external.cqrCoverage)} of external
            samples. Its median half-width is a factor of {factor(ncei.cqrHalfWidthFactor)} to{" "}
            {factor(external.cqrHalfWidthFactor)} in concentration.
          </li>
        </ul>
      </Panel>
      <Panel title="Reliability flags">
        <ul className="space-y-1.5">
          {benchmarks.flags.map((flag) => (
            <li key={flag.key} className="flex gap-2 text-xs">
              <span
                className={`mt-1 size-2 shrink-0 rounded-full ${flags[flag.key] ? "bg-rose-400 shadow-[0_0_8px] shadow-rose-400" : "bg-slate-600"}`}
              />
              <span>
                <span className={flags[flag.key] ? "text-rose-100" : "text-slate-400"}>
                  {FLAG_LABELS[flag.key](flags)}
                </span>
                <span className="block text-[11px] text-slate-500 tabular-nums">
                  Flagged NCEI rows: MAE {fixed(flag.flaggedMae, 2)} against{" "}
                  {fixed(flag.unflaggedMae, 2)}, {percent(flag.share)} of rows
                </span>
              </span>
            </li>
          ))}
        </ul>
      </Panel>
    </>
  );
}

export function ProbeDock() {
  const family = useWorkbench((state) => state.probe.family);
  return (
    <div className="glass rounded-2xl px-4 py-3">
      <CategoryLegend
        items={[
          { label: `NCEI ${family} samples`, color: FAMILY_COLORS[family] },
          {
            label: `${FAR_FROM_FAMILY_KM} km ring around the probe`,
            color: FAMILY_COLORS["bulk water"],
            ring: true,
          },
        ]}
      />
    </div>
  );
}
