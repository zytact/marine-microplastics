import { useMemo } from "react";
import { reliabilityFlags, FAR_FROM_FAMILY_KM, type ReliabilityFlags } from "../audit/flags.ts";
import { FAMILY_COLORS } from "../color/ramps.ts";
import { useDataset } from "../data/runtime.ts";
import { FAMILIES, type FlagKey, type ProtocolInput, type ScoredModel } from "../data/schema.ts";
import { GYRES } from "../globe/gyres.ts";
import { estimate, piecesPerCubicMetre } from "../model/estimate.ts";
import { nearestOceanCell } from "../sim/grid.ts";
import { flyTo, patch, useWorkbench, type ProbeSettings } from "../state/store.ts";
import { Callout, Disclosure, ListButton, Section, Segmented, Slider } from "../ui/controls.tsx";
import {
  capitalize,
  count,
  fixed,
  formatConcentration,
  formatLatLon,
  percent,
} from "../ui/format.ts";
import { CategoryLegend, LegendCard } from "../ui/Legend.tsx";
import { UncertaintyBar } from "./UncertaintyBar.tsx";

const NORTH_PACIFIC = GYRES[0];

const PRESETS = [
  { name: "North Pacific gyre", lat: NORTH_PACIFIC.lat, lon: NORTH_PACIFIC.lon },
  { name: "North Atlantic", lat: 42, lon: -35 },
  { name: "North Sea shelf", lat: 56.5, lon: 3.5 },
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

const updateProbe = (changes: Partial<ProbeSettings>) => patch("probe", changes);

const MESH_SPAN = MESH_RANGE.max - MESH_RANGE.min;

function Protocol() {
  const probe = useWorkbench((state) => state.probe);
  return (
    <Section>
      <div className="space-y-3">
        <div className="flex items-center gap-3">
          <span className="text-[13px] text-fg-dim">Sampler</span>
          <div className="flex-1">
            <Segmented
              label="Sampler family"
              options={FAMILIES.map((value) => ({ value, label: capitalize(value) }))}
              value={probe.family}
              onChange={(family) => updateProbe({ family })}
            />
          </div>
        </div>
        <Slider
          label="Mesh size"
          display={`${Number(probe.meshMm.toPrecision(3))} mm`}
          value={Math.log10(probe.meshMm)}
          min={MESH_RANGE.min}
          max={MESH_RANGE.max}
          step={0.005}
          onChange={(value) => updateProbe({ meshMm: 10 ** value })}
        >
          <div className="relative mt-0.5 h-4">
            {MESH_TICKS.map((mesh) => (
              <button
                key={mesh}
                type="button"
                onClick={() => updateProbe({ meshMm: mesh })}
                title={mesh === 0.335 ? "Standard manta net" : undefined}
                className="absolute -translate-x-1/2 text-[11px] text-fg-mute tabular-nums transition-colors hover:text-fg"
                style={{ left: `${((Math.log10(mesh) - MESH_RANGE.min) / MESH_SPAN) * 100}%` }}
              >
                {mesh}
              </button>
            ))}
          </div>
        </Slider>
        <Slider
          label="Depth"
          display={`${probe.depthM} m`}
          value={probe.depthM}
          min={0}
          max={50}
          step={0.5}
          onChange={(depthM) => updateProbe({ depthM })}
        />
      </div>
    </Section>
  );
}

function LocationAndDate() {
  const { probe, lagAcc } = useProbeLocation();
  return (
    <Disclosure title="Location and date">
      <dl className="grid grid-cols-2 gap-3 text-[13px] tabular-nums">
        <div>
          <dt className="text-xs text-fg-mute">Position</dt>
          <dd className="text-fg">{formatLatLon(probe, 1)}</dd>
        </div>
        <div>
          <dt className="text-xs text-fg-mute">lag_acc, nearest cell</dt>
          <dd className="text-fg">{fixed(lagAcc)}</dd>
        </div>
      </dl>
      <div>
        {PRESETS.map((preset) => (
          <ListButton
            key={preset.name}
            active={probe.lat === preset.lat && probe.lon === preset.lon}
            onClick={() => {
              updateProbe({ lat: preset.lat, lon: preset.lon });
              flyTo({ lat: preset.lat, lon: preset.lon, distance: 2.5 });
            }}
          >
            {preset.name}
          </ListButton>
        ))}
      </div>
      <Slider
        label="Year"
        display={String(probe.year)}
        value={probe.year}
        min={YEARS.min}
        max={YEARS.max}
        step={1}
        onChange={(year) => updateProbe({ year })}
      />
      <Slider
        label="Month"
        display={MONTHS[probe.month - 1] ?? ""}
        value={probe.month}
        min={1}
        max={12}
        step={1}
        onChange={(month) => updateProbe({ month })}
      />
    </Disclosure>
  );
}

function PredictionRow({
  label,
  value,
  offset,
  emphasis = false,
}: {
  label: string;
  value: number;
  offset: number;
  emphasis?: boolean;
}) {
  return (
    <tr>
      <th
        scope="row"
        className={`py-px text-left font-normal ${emphasis ? "text-fg" : "text-fg-dim"}`}
      >
        {label}
      </th>
      <td className="py-px text-right font-medium text-fg">{fixed(value, 2)}</td>
      <td className="py-px text-right text-fg-mute">
        {formatConcentration(piecesPerCubicMetre(value, offset))}
      </td>
    </tr>
  );
}

const FLAG_LABELS: Record<FlagKey, (flags: ReliabilityFlags) => string> = {
  bulkOrPump: () => "Bulk water or pump",
  meshOutsideRange: () => "Mesh out of range",
  farFromFamily: (flags) =>
    `${Number.isFinite(flags.nearestFamilyKm) ? count(Math.round(flags.nearestFamilyKm)) : "No"} km to same family`,
  wideInterval: () => "Widest 25% interval",
};

function ProtocolCaveat({ scores }: { scores: readonly ScoredModel[] }) {
  const mae = (key: ScoredModel["key"]) =>
    fixed(scores.find((score) => score.key === key)?.mae ?? Number.NaN);
  return (
    <Callout tone="warning">
      Diagnostic, not a forecast. AOMI net MAE: {mae("constrained")} constrained, {mae("physics")}{" "}
      physics, {mae("familyMeanPerStudy")} family mean.
    </Callout>
  );
}

function Prediction() {
  const { models, benchmarks } = useDataset();
  const { result, probe, lagAcc } = useProbeEstimate();
  const offset = models.preprocessing.offset;
  return (
    <Section
      title="Prediction"
      aside={<span className="text-xs text-fg-mute">log10(c + 0.001), pieces/m³</span>}
    >
      <table className="w-full text-[13px] tabular-nums">
        <thead className="sr-only">
          <tr>
            <th scope="col" className="pb-1 text-left font-normal">
              Model
            </th>
            <th scope="col" className="pb-1 text-right font-normal">
              log10
            </th>
            <th scope="col" className="pb-1 text-right font-normal">
              pieces/m³
            </th>
          </tr>
        </thead>
        <tbody>
          <PredictionRow label="Baseline" value={result.baseline} offset={offset} emphasis />
          <PredictionRow label="Constrained" value={result.constrained} offset={offset} />
          <PredictionRow label="Physics" value={result.physics} offset={offset} />
          <tr>
            <th scope="row" className="py-px text-left font-normal text-fg-mute">
              Drift offset
            </th>
            <td colSpan={2} className="py-px text-right text-fg-mute">
              {probe.family === "surface net"
                ? `${fixed(models.physicsBeta, 3)} × ${fixed(lagAcc, 2)} = ${fixed(result.driftOffset, 3)}`
                : "0, nets only"}
            </td>
          </tr>
        </tbody>
      </table>
      <div className="mt-4">
        <UncertaintyBar
          point={result.baseline}
          ensemble={result.ensemble}
          cqr={result.cqr}
          intervals={benchmarks.intervals}
        />
      </div>
    </Section>
  );
}

const FLAG_DETAILS: Record<FlagKey, string> = {
  bulkOrPump: "Bulk water or pump sampler",
  meshOutsideRange: "Mesh size outside the NCEI training range",
  farFromFamily: `Nearest NCEI sample of the same family is more than ${FAR_FROM_FAMILY_KM} km away`,
  wideInterval: "Study-grouped CQR interval in the widest 25% of out-of-fold NCEI intervals",
};

function Flags() {
  const { benchmarks } = useDataset();
  const { flags } = useProbeEstimate();
  return (
    <Section
      title="Reliability flags"
      aside={<span className="text-xs text-fg-mute">MAE flagged vs not</span>}
    >
      <ul className="grid grid-cols-2 gap-x-4 gap-y-3">
        {benchmarks.flags.map((flag) => {
          const tripped = flags[flag.key];
          return (
            <li
              key={flag.key}
              className="flex min-w-0 gap-2"
              title={`${FLAG_DETAILS[flag.key]}. Flags ${percent(flag.share)} of NCEI rows.`}
            >
              <span
                className={`mt-[7px] size-1.5 shrink-0 rounded-full ${tripped ? "bg-red" : "bg-[#3f3f46]"}`}
              />
              <span className="min-w-0">
                <span
                  className={`block truncate text-[13px] ${tripped ? "text-fg" : "text-fg-dim"}`}
                >
                  {FLAG_LABELS[flag.key](flags)}
                </span>
                <span className="block text-[11px] text-fg-mute tabular-nums">
                  {fixed(flag.flaggedMae, 2)} vs {fixed(flag.unflaggedMae, 2)}
                </span>
              </span>
            </li>
          );
        })}
      </ul>
    </Section>
  );
}

export function ProbeRail() {
  const { benchmarks } = useDataset();
  return (
    <>
      <div className="px-5 py-3.5">
        <ProtocolCaveat scores={benchmarks.external.aomi.scores} />
      </div>
      <Prediction />
      <Flags />
      <Protocol />
      <LocationAndDate />
    </>
  );
}

export function ProbeStage() {
  const family = useWorkbench((state) => state.probe.family);
  return (
    <LegendCard>
      <CategoryLegend
        items={[
          { label: `NCEI ${family} samples`, color: FAMILY_COLORS[family] },
          {
            label: `${FAR_FROM_FAMILY_KM} km ring around the probe`,
            color: FAMILY_COLORS[family],
            ring: true,
          },
        ]}
      />
    </LegendCard>
  );
}
