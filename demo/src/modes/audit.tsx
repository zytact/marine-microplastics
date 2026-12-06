import { useMemo } from "react";
import { FOCUS_CHIPS, focusIndices, isUnitFixAffected } from "../audit/focus.ts";
import { ARCHIVE_COLORS, CONCENTRATION_RAMP, FAMILY_COLORS } from "../color/ramps.ts";
import { archiveOf, categoryName, familyOf, sampleLatLon } from "../data/load.ts";
import { useDataset } from "../data/runtime.ts";
import { ARCHIVES, FAMILIES, type Samples } from "../data/schema.ts";
import { latLonFromVector, vectorFromLatLon } from "../globe/coords.ts";
import { CONCENTRATION_DOMAIN, displayedY } from "../globe/sampleStyle.ts";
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
import {
  Callout,
  Caption,
  Disclosure,
  ListButton,
  Metric,
  MetricGrid,
  MetricRow,
  Section,
  Segmented,
  Select,
} from "../ui/controls.tsx";
import { count, fixed, formatConcentration, formatLatLon } from "../ui/format.ts";
import { CategoryLegend, Colorbar, LegendCard } from "../ui/Legend.tsx";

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
    (sum, index) => sum.add(vectorFromLatLon(sampleLatLon(samples, index), 1)),
    vectorFromLatLon({ lat: 0, lon: 0 }, 0),
  );
  flyTo({ ...latLonFromVector(centroid), distance: 2.6 });
}

function useFocusCounts(): Record<FocusId, number> {
  const { samples } = useDataset();
  return useMemo(() => {
    const counts: Record<FocusId, number> = {
      all: 0,
      barrows: 0,
      dehm: 0,
      arteaga: 0,
      aomi: 0,
      outsidePumps: 0,
    };
    for (const chip of FOCUS_CHIPS) counts[chip.id] = focusIndices(samples, chip.id).length;
    return counts;
  }, [samples]);
}

function UnitFix() {
  const { unitFix } = useDataset().benchmarks;
  const units = useWorkbench((state) => state.audit.units);
  const counts = useFocusCounts();
  const scores = unitFix[units];
  const tone = (value: number) => (value < 0 ? "bad" : "neutral");
  return (
    <Section title="NCEI archive units">
      <Segmented
        size="lg"
        label="Unit fix"
        options={UNIT_OPTIONS}
        value={units}
        onChange={(value) => patch("audit", { units: value })}
      />
      <div className="mt-4">
        <MetricGrid>
          <MetricRow>
            <Metric
              label="Baseline R²"
              value={fixed(scores.baselineR2)}
              tone={tone(scores.baselineR2)}
            />
            <Metric
              label="Constrained R²"
              value={fixed(scores.constrainedR2)}
              tone={tone(scores.constrainedR2)}
            />
          </MetricRow>
          <MetricRow>
            <Metric label="Var(y)" value={fixed(scores.yVariance, 2)} />
            <Metric label="Baseline MAE" value={fixed(scores.baselineMae)} />
          </MetricRow>
        </MetricGrid>
      </div>
      <div className="mt-4">
        <Caption>
          Barrows 2018 ({count(counts.barrows)} rows) and Dehm 2020 ({count(counts.dehm)}) sit in
          NCEI 10⁶ times too low. The fix raises Var(y) from {fixed(unitFix.archived.yVariance, 2)}{" "}
          to {fixed(unitFix.corrected.yVariance, 2)}, so R² across versions is not comparable.
        </Caption>
      </div>
    </Section>
  );
}

function Focus() {
  const { samples } = useDataset();
  const focus = useWorkbench((state) => state.audit.focus);
  const counts = useFocusCounts();
  return (
    <Section title="Focus" aside={<span className="text-xs text-fg-mute">Click a sample</span>}>
      {FOCUS_CHIPS.map((chip) => (
        <div key={chip.id} title={chip.detail}>
          <ListButton
            active={focus === chip.id}
            onClick={() => focusOn(samples, chip.id)}
            aside={count(counts[chip.id])}
          >
            {chip.label}
          </ListButton>
        </div>
      ))}
    </Section>
  );
}

function FiltersAndDisplay() {
  const { samples } = useDataset();
  const audit = useWorkbench((state) => state.audit);
  return (
    <Disclosure title="Filters and display">
      <div className="space-y-2">
        <div className="text-[13px] text-fg-dim">Color by</div>
        <Segmented
          label="Color by"
          options={COLOR_OPTIONS}
          value={audit.colorBy}
          onChange={(colorBy) => patch("audit", { colorBy })}
        />
      </div>
      <div className="space-y-2">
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
          label="Family"
          value={audit.family}
          options={[
            { value: ALL, label: "All families" },
            ...FAMILIES.map((value) => ({ value, label: value })),
          ]}
          onChange={(family) => patch("audit", { family })}
        />
        <Select
          label="Ocean"
          value={audit.ocean}
          options={[
            { value: ALL, label: "All basins" },
            ...samples.ocean.names.map((value) => ({ value, label: value })),
          ]}
          onChange={(ocean) => patch("audit", { ocean })}
        />
      </div>
    </Disclosure>
  );
}

function Inspector({ index }: { index: number }) {
  const { samples } = useDataset();
  const units = useWorkbench((state) => state.audit.units);
  const affected = isUnitFixAffected(samples, index);
  const y = displayedY(samples, units, index);
  const rawConc = samples.conc[index] ?? Number.NaN;
  const conc = affected && units === "archived" ? rawConc / 1e6 : rawConc;
  const mesh = samples.mesh[index];
  const depth = samples.depth[index];
  const rows: readonly [string, string][] = [
    ["Location", formatLatLon(sampleLatLon(samples, index))],
    ["Year", String(samples.year[index] ?? "")],
    ["Archive", archiveOf(samples, index) ?? ""],
    ["Organization", categoryName(samples.organization, index) ?? ""],
    ["Study", categoryName(samples.study, index) ?? ""],
    ["Method", categoryName(samples.method, index) ?? ""],
    ["Sampler family", familyOf(samples, index) ?? ""],
    ["Mesh size", mesh == null ? "Not recorded" : `${mesh} mm`],
    ["Depth", depth == null ? "Not recorded" : `${depth} m`],
    ["Concentration", `${formatConcentration(conc)} pieces/m³`],
    ["log10(c + 0.001)", fixed(y)],
    ["lag_acc", fixed(samples.lagAcc[index] ?? Number.NaN)],
    [
      "Unit fix",
      affected ? `Affected, ${categoryName(samples.unitFixStudy, index)}` : "Not affected",
    ],
  ];
  return (
    <Section
      title="Sample"
      aside={
        <button
          type="button"
          onClick={() => useWorkbench.setState({ selectedSample: null })}
          title="Close (Esc)"
          className="rounded-md px-2 py-0.5 text-xs text-fg-dim transition-colors hover:bg-hover hover:text-fg"
        >
          Close
        </button>
      }
    >
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[13px]">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-fg-mute">{label}</dt>
            <dd className="text-right break-words text-fg tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {affected && (
        <div className="mt-4">
          <Callout tone="warning">
            {units === "archived"
              ? "Archived value, 10⁶ times lower than the source paper."
              : "Corrected value, matching the source paper."}
          </Callout>
        </div>
      )}
    </Section>
  );
}

export function AuditRail() {
  const selected = useWorkbench((state) => state.selectedSample);
  return (
    <>
      <UnitFix />
      {selected === null ? (
        <>
          <Focus />
          <FiltersAndDisplay />
        </>
      ) : (
        <Inspector index={selected} />
      )}
    </>
  );
}

export function AuditStage() {
  const { colorBy, units } = useWorkbench((state) => state.audit);
  return (
    <LegendCard>
      {colorBy === "concentration" && (
        <Colorbar
          ramp={CONCENTRATION_RAMP}
          min={CONCENTRATION_DOMAIN.min}
          max={CONCENTRATION_DOMAIN.max}
          label="log10(c + 0.001), c in pieces/m³"
          ticks={[-3, 0, 3, 6].map((value) => ({ value, label: fixed(value, 0) }))}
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
      {units === "archived" && (
        <CategoryLegend
          items={[
            { label: "Unit fix rows, as archived", color: ARCHIVE_COLORS["NOAA NCEI"], ring: true },
          ]}
        />
      )}
    </LegendCard>
  );
}
