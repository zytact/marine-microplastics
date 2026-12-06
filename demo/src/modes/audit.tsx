import { useMemo } from "react";
import { FOCUS_CHIPS, focusIndices, isUnitFixAffected } from "../audit/focus.ts";
import { ARCHIVE_COLORS, CONCENTRATION_RAMP, FAMILY_COLORS } from "../color/ramps.ts";
import { archiveOf, categoryName, familyOf } from "../data/load.ts";
import { useDataset } from "../data/runtime.ts";
import { ARCHIVES, FAMILIES, type Samples } from "../data/schema.ts";
import { latLonFromVector, vectorFromLatLon } from "../globe/coords.ts";
import { CONCENTRATION_DOMAIN, displayedY } from "../globe/sampleStyle.ts";
import { piecesPerCubicMetre } from "../model/estimate.ts";
import {
  ALL,
  flyTo,
  HOME_VIEW,
  patch,
  useWorkbench,
  type ColorBy,
  type FocusId,
  type UnitView,
} from "../state/store.ts";
import { Note, Panel, Segmented, Select, Stat } from "../ui/controls.tsx";
import { count, fixed, formatConcentration, formatLatLon } from "../ui/format.ts";
import { CategoryLegend, Colorbar } from "../ui/Legend.tsx";

const UNIT_OPTIONS: readonly { value: UnitView; label: string }[] = [
  { value: "corrected", label: "Corrected" },
  { value: "archived", label: "As archived" },
];

const COLOR_OPTIONS: readonly { value: ColorBy; label: string }[] = [
  { value: "concentration", label: "Concentration" },
  { value: "family", label: "Sampler" },
  { value: "archive", label: "Archive" },
];

function focusOn(samples: Samples, focus: FocusId): void {
  patch("audit", { focus });
  if (focus === "all") {
    flyTo(HOME_VIEW);
    return;
  }
  const centroid = focusIndices(samples, focus).reduce(
    (sum, index) =>
      sum.add(vectorFromLatLon({ lat: samples.lat[index] ?? 0, lon: samples.lon[index] ?? 0 }, 1)),
    vectorFromLatLon({ lat: 0, lon: 0 }, 0),
  );
  flyTo({ ...latLonFromVector(centroid), distance: 2.6 });
}

export function AuditControls() {
  const { samples } = useDataset();
  const audit = useWorkbench((state) => state.audit);
  const focusCounts = useMemo(
    () =>
      Object.fromEntries(
        FOCUS_CHIPS.map((chip) => [chip.id, focusIndices(samples, chip.id).length]),
      ),
    [samples],
  );
  const oceans = samples.ocean.names;
  return (
    <>
      <Panel title="NCEI archive unit fix">
        <Segmented
          label="Unit fix"
          options={UNIT_OPTIONS}
          value={audit.units}
          onChange={(units) => patch("audit", { units })}
        />
        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          Barrows et al. 2018 and Dehm et al. 2020 sit in the NCEI archive 10⁶ times too low. Switch
          to the archived values to see those rows drop and the scores change.
        </p>
      </Panel>
      <Panel title="Color samples by">
        <Segmented
          label="Color by"
          options={COLOR_OPTIONS}
          value={audit.colorBy}
          onChange={(colorBy) => patch("audit", { colorBy })}
        />
      </Panel>
      <Panel title="Quick focus">
        <div className="grid grid-cols-2 gap-1.5">
          {FOCUS_CHIPS.map((chip) => (
            <button
              key={chip.id}
              type="button"
              onClick={() => focusOn(samples, chip.id)}
              className={`rounded-lg px-2.5 py-1.5 text-left text-xs ring-1 transition ${
                audit.focus === chip.id
                  ? "bg-amber-400/15 text-amber-50 ring-amber-300/40"
                  : "bg-slate-900/60 text-slate-200 ring-white/5 hover:bg-white/5"
              }`}
            >
              <div className="font-medium">{chip.label}</div>
              <div className="text-[11px] text-slate-400 tabular-nums">
                {count(focusCounts[chip.id] ?? 0)} {chip.detail}
              </div>
            </button>
          ))}
        </div>
      </Panel>
      <Panel title="Filters">
        <div className="space-y-2.5">
          <Select
            label="Archive"
            value={audit.archive}
            options={[
              { value: ALL, label: "All archives" },
              ...ARCHIVES.map((value) => ({ value, label: value })),
            ]}
            onChange={(archive) => patch("audit", { archive })}
          />
          <Select
            label="Sampler family"
            value={audit.family}
            options={[
              { value: ALL, label: "All families" },
              ...FAMILIES.map((value) => ({ value, label: value })),
            ]}
            onChange={(family) => patch("audit", { family })}
          />
          <Select
            label="Ocean basin"
            value={audit.ocean}
            options={[
              { value: ALL, label: "All basins" },
              ...oceans.map((value) => ({ value, label: value })),
            ]}
            onChange={(ocean) => patch("audit", { ocean })}
          />
        </div>
      </Panel>
    </>
  );
}

function Scorecard() {
  const { unitFix } = useDataset().benchmarks;
  const units = useWorkbench((state) => state.audit.units);
  const scores = unitFix[units];
  const tone = (value: number) => (value < 0 ? "bad" : "good");
  return (
    <Panel title={units === "corrected" ? "Scorecard, corrected units" : "Scorecard, as archived"}>
      <div className="grid grid-cols-2 gap-2">
        <Stat
          label="Baseline, study-grouped R²"
          value={fixed(scores.baselineR2)}
          tone={tone(scores.baselineR2)}
        />
        <Stat
          label="Constrained protocol R²"
          value={fixed(scores.constrainedR2)}
          tone={tone(scores.constrainedR2)}
        />
        <Stat label="Target variance Var(y)" value={fixed(scores.yVariance, 2)} />
        <Stat label="Baseline MAE (log10)" value={fixed(scores.baselineMae)} />
      </div>
      <div className="mt-2">
        <Note>
          The fix raises Var(y) from {fixed(unitFix.archived.yVariance, 2)} to{" "}
          {fixed(unitFix.corrected.yVariance, 2)}, while baseline MAE barely moves (
          {fixed(unitFix.archived.baselineMae)} archived, {fixed(unitFix.corrected.baselineMae)}{" "}
          corrected). R² values from the two versions are not directly comparable.
        </Note>
      </div>
    </Panel>
  );
}

function Inspector({ index }: { index: number }) {
  const { samples, models } = useDataset();
  const units = useWorkbench((state) => state.audit.units);
  const affected = isUnitFixAffected(samples, index);
  const y = displayedY(samples, units, index);
  const mesh = samples.mesh[index];
  const depth = samples.depth[index];
  const rows: readonly [string, string][] = [
    ["Location", formatLatLon({ lat: samples.lat[index] ?? 0, lon: samples.lon[index] ?? 0 })],
    ["Year", String(samples.year[index] ?? "")],
    ["Archive", archiveOf(samples, index) ?? ""],
    ["Organization", categoryName(samples.organization, index) ?? ""],
    ["Study", categoryName(samples.study, index) ?? ""],
    ["Method", categoryName(samples.method, index) ?? ""],
    ["Sampler family", familyOf(samples, index) ?? ""],
    ["Mesh size", mesh == null ? "Not recorded" : `${mesh} mm`],
    ["Depth", depth == null ? "Not recorded" : `${depth} m`],
    [
      "Concentration",
      `${formatConcentration(piecesPerCubicMetre(y, models.preprocessing.offset))} pieces/m³`,
    ],
    ["log10(c + 0.001)", fixed(y)],
    ["lag_acc", fixed(samples.lagAcc[index] ?? Number.NaN)],
    [
      "Unit fix",
      affected ? `Affected, ${categoryName(samples.unitFixStudy, index)}` : "Not affected",
    ],
  ];
  return (
    <Panel title="Sample inspector">
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-slate-400">{label}</dt>
            <dd className="break-all text-slate-100 tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {affected && (
        <div className="mt-2">
          <Note tone="warning">
            {units === "archived"
              ? "Showing the archived value, 10⁶ times lower than the source paper."
              : "Showing the corrected value."}
          </Note>
        </div>
      )}
      <button
        type="button"
        onClick={() => useWorkbench.setState({ selectedSample: null })}
        className="mt-2 text-[11px] text-slate-400 hover:text-slate-100"
      >
        Close inspector (Esc)
      </button>
    </Panel>
  );
}

export function AuditContext() {
  const selected = useWorkbench((state) => state.selectedSample);
  return (
    <>
      <Scorecard />
      {selected === null ? (
        <Panel>
          <p className="text-xs text-slate-400">Click any sample on the globe to inspect it.</p>
        </Panel>
      ) : (
        <Inspector index={selected} />
      )}
    </>
  );
}

export function AuditDock() {
  const { colorBy, units } = useWorkbench((state) => state.audit);
  const ring =
    units === "archived"
      ? [
          {
            label: "Unit fix rows, shown as archived",
            color: ARCHIVE_COLORS["NOAA NCEI"],
            ring: true,
          },
        ]
      : [];
  return (
    <div className="glass flex flex-wrap items-center gap-6 rounded-2xl px-4 py-3">
      {colorBy === "concentration" && (
        <Colorbar
          ramp={CONCENTRATION_RAMP}
          min={CONCENTRATION_DOMAIN.min}
          max={CONCENTRATION_DOMAIN.max}
          label="log10(c + 0.001), c in pieces/m³"
          ticks={[-3, -1, 1, 3, 5].map((value) => ({ value, label: fixed(value, 0) }))}
        />
      )}
      {colorBy === "family" && (
        <CategoryLegend
          items={FAMILIES.map((family) => ({ label: family, color: FAMILY_COLORS[family] }))}
        />
      )}
      {colorBy === "archive" && (
        <CategoryLegend
          items={ARCHIVES.map((archive) => ({ label: archive, color: ARCHIVE_COLORS[archive] }))}
        />
      )}
      {ring.length > 0 && <CategoryLegend items={ring} />}
    </div>
  );
}
