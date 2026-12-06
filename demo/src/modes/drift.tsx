import { ACCUMULATION_RAMP, FLOW_RAMP, FLOW_SPEED_MAX } from "../color/ramps.ts";
import {
  useDataset,
  useDriftReseed,
  useDriftSeek,
  useDriftTogglePlay,
  useSimulation,
} from "../data/runtime.ts";
import { flyToGyre, GYRES } from "../globe/gyres.ts";
import { DRIFT, elapsedYears } from "../sim/drift.ts";
import { DRIFT_SPEEDS, patch, toggleLayer, useWorkbench, type DriftLayer } from "../state/store.ts";
import {
  Caption,
  ListButton,
  Metric,
  MetricGrid,
  MetricRow,
  RangeInput,
  Section,
  Toggle,
} from "../ui/controls.tsx";
import { count, fixed, formatLatLon, percent, signed } from "../ui/format.ts";
import { Colorbar, LegendCard } from "../ui/Legend.tsx";

const LAYERS: readonly { id: DriftLayer; label: string }[] = [
  { id: "particles", label: "Particles" },
  { id: "accumulation", label: "Accumulation (lag_acc)" },
  { id: "currents", label: "Currents" },
  { id: "gyres", label: "Gyre pins" },
];

export function DriftRail() {
  const { grid, benchmarks } = useDataset();
  const { drift } = benchmarks;
  const simulation = useSimulation();
  const { step, concentratedShare, layers } = useWorkbench((state) => state.drift);
  return (
    <>
      <Section>
        <MetricGrid>
          <MetricRow>
            <Metric
              size="lg"
              label="Year"
              value={fixed(elapsedYears(step), 2)}
              hint={`Step ${step} / ${DRIFT.steps}`}
            />
            <Metric
              size="lg"
              label="In top 10% cells"
              value={percent(concentratedShare)}
              hint="10% at an even start"
            />
          </MetricRow>
        </MetricGrid>
        <div className="mt-4">
          <Caption>
            {count(simulation.particles.x.length)} particles over {count(grid.oceanCells.length)}{" "}
            ocean cells ride the 1° NOAA drifter climatology, {DRIFT.daysPerStep} days per step.
          </Caption>
        </div>
      </Section>
      <Section title="Layers">
        {LAYERS.map((layer) => (
          <Toggle key={layer.id} checked={layers[layer.id]} onChange={() => toggleLayer(layer.id)}>
            {layer.label}
          </Toggle>
        ))}
      </Section>
      <Section title="Fly to a gyre">
        {GYRES.map((gyre) => (
          <ListButton key={gyre.name} onClick={() => flyToGyre(gyre)} aside={formatLatLon(gyre, 0)}>
            {gyre.name}
          </ListButton>
        ))}
      </Section>
      <Section title="What drift explains">
        <dl className="space-y-2 text-[13px]">
          <div className="flex items-baseline justify-between gap-3">
            <dt className="text-fg-dim">Global R² gain</dt>
            <dd className="font-medium text-blue tabular-nums">
              {signed(drift.physicsR2 - drift.constrainedR2)}
            </dd>
          </div>
          <div className="flex items-baseline justify-between gap-3">
            <dt className="text-fg-dim">
              Median Spearman ρ, {drift.surfaceNetStudies} surface-net studies
            </dt>
            <dd className="font-medium text-blue tabular-nums">
              {signed(drift.lagAccMedianSpearman)}
            </dd>
          </div>
        </dl>
        <div className="mt-3">
          <Caption>
            Transport ranks samples within a survey. It cannot close gaps between surveys.
          </Caption>
        </div>
      </Section>
    </>
  );
}

function DriftLegend() {
  const { grid } = useDataset();
  const layers = useWorkbench((state) => state.drift.layers);
  if (!layers.particles && !layers.accumulation) return null;
  return (
    <LegendCard>
      {layers.particles && (
        <Colorbar
          ramp={FLOW_RAMP}
          min={0}
          max={FLOW_SPEED_MAX}
          label="Current speed, m/s"
          ticks={[0, 0.25, 0.5].map((value) => ({
            value,
            label: value === FLOW_SPEED_MAX ? "0.5+" : fixed(value, 2),
          }))}
        />
      )}
      {layers.accumulation && (
        <Colorbar
          ramp={ACCUMULATION_RAMP}
          min={0}
          max={grid.maxLagAcc}
          label="lag_acc after 5 years"
          ticks={[0, 1, 2, 3, 4]
            .filter((value) => value <= grid.maxLagAcc)
            .map((value) => ({ value, label: String(value) }))}
        />
      )}
    </LegendCard>
  );
}

function Playback() {
  const seek = useDriftSeek();
  const reseed = useDriftReseed();
  const togglePlay = useDriftTogglePlay();
  const { step, playing, speed } = useWorkbench((state) => state.drift);
  const finished = step >= DRIFT.steps;
  const quiet =
    "h-8 rounded-full px-3 text-[13px] text-fg-dim transition-colors hover:bg-hover hover:text-fg";
  return (
    <div className="mx-auto flex w-full max-w-[600px] min-w-0 items-center gap-3 rounded-full border border-edge bg-surface/95 p-1.5 backdrop-blur-md">
      <button
        type="button"
        onClick={togglePlay}
        title="Play or pause (Space)"
        className="h-8 w-[74px] shrink-0 rounded-full bg-fg text-[13px] font-medium text-canvas transition-colors hover:bg-[#d4d4d8]"
      >
        {playing ? "Pause" : finished ? "Replay" : "Play"}
      </button>
      <div className="min-w-24 flex-1">
        <RangeInput
          label="Simulation step"
          value={step}
          min={0}
          max={DRIFT.steps}
          step={1}
          onChange={seek}
        />
      </div>
      <span className="w-[66px] shrink-0 text-[13px] text-fg tabular-nums">
        Year {fixed(elapsedYears(step), 1)}
      </span>
      <div role="radiogroup" aria-label="Playback speed" className="flex shrink-0">
        {DRIFT_SPEEDS.map((value) => (
          <button
            key={value}
            type="button"
            role="radio"
            aria-checked={value === speed}
            onClick={() => patch("drift", { speed: value })}
            className={`h-8 w-9 rounded-full text-[13px] tabular-nums transition-colors ${
              value === speed ? "bg-active text-fg" : "text-fg-mute hover:text-fg"
            }`}
          >
            {value}x
          </button>
        ))}
      </div>
      <div className="flex shrink-0">
        <button
          type="button"
          className={quiet}
          onClick={() => {
            patch("drift", { playing: false });
            seek(0);
          }}
        >
          Reset
        </button>
        <button type="button" className={quiet} onClick={reseed}>
          Re-seed
        </button>
      </div>
    </div>
  );
}

export function DriftStage() {
  return (
    <>
      <DriftLegend />
      <Playback />
    </>
  );
}
