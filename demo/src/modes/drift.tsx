import { ACCUMULATION_RAMP, FLOW_RAMP, FLOW_SPEED_MAX } from "../color/ramps.ts";
import { useDataset, useDriftReseed, useDriftSeek, useSimulation } from "../data/runtime.ts";
import { flyToGyre, GYRES } from "../globe/gyres.ts";
import { DRIFT, elapsedYears } from "../sim/drift.ts";
import { DRIFT_SPEEDS, patch, toggleLayer, useWorkbench, type DriftLayer } from "../state/store.ts";
import { Note, Panel, Segmented, Stat, Toggle } from "../ui/controls.tsx";
import { count, fixed, percent, signed } from "../ui/format.ts";
import { Colorbar } from "../ui/Legend.tsx";

const LAYERS: readonly { id: DriftLayer; label: string }[] = [
  { id: "particles", label: "Animated particles" },
  { id: "accumulation", label: "Five-year accumulation field (lag_acc)" },
  { id: "currents", label: "Surface current vectors" },
  { id: "gyres", label: "Subtropical gyre pins" },
];

export function DriftControls() {
  const { grid } = useDataset();
  const simulation = useSimulation();
  const layers = useWorkbench((state) => state.drift.layers);
  return (
    <>
      <Panel title="Five-year Lagrangian drift">
        <p className="text-xs leading-relaxed text-slate-300">
          {count(simulation.particles.x.length)} particles start spread evenly over{" "}
          {count(grid.oceanCells.length)} ocean cells and ride the 1° NOAA drifter current
          climatology. Each step covers {DRIFT.daysPerStep} days and adds {DRIFT.diffusionCells}° of
          random diffusion. A particle that would cross onto land stays where it was.
        </p>
      </Panel>
      <Panel title="Layers">
        <div className="-mx-2 space-y-0.5">
          {LAYERS.map((layer) => (
            <Toggle
              key={layer.id}
              checked={layers[layer.id]}
              onChange={() => toggleLayer(layer.id)}
            >
              {layer.label}
            </Toggle>
          ))}
        </div>
      </Panel>
      <Panel title="Fly to a gyre">
        <div className="grid grid-cols-2 gap-1.5">
          {GYRES.map((gyre) => (
            <button
              key={gyre.name}
              type="button"
              onClick={() => flyToGyre(gyre)}
              className="rounded-lg bg-slate-900/60 px-2.5 py-1.5 text-left text-xs text-slate-200 ring-1 ring-white/5 hover:bg-amber-400/10 hover:ring-amber-300/30"
            >
              {gyre.name}
            </button>
          ))}
        </div>
      </Panel>
    </>
  );
}

export function DriftContext() {
  const { drift } = useDataset().benchmarks;
  const simulation = useSimulation();
  const step = useWorkbench((state) => state.drift.step);
  const share = useWorkbench((state) => state.drift.concentratedShare);
  return (
    <>
      <Panel title="Live telemetry">
        <div className="grid grid-cols-2 gap-2">
          <Stat label="Active particles" value={count(simulation.particles.x.length)} />
          <Stat
            label="Simulation year"
            value={fixed(elapsedYears(step), 2)}
            hint={`Step ${step} of ${DRIFT.steps}`}
          />
          <Stat
            label="In top 10% accumulation cells"
            value={percent(share)}
            tone="accent"
            hint="About 10% at an even release"
          />
          <Stat label="Elapsed days" value={count(step * DRIFT.daysPerStep)} />
        </div>
      </Panel>
      <Panel title="What drift explains">
        <div className="space-y-2">
          <Note>
            Adding this drift field to the constrained protocol model moves study-grouped R² by{" "}
            <b className="text-teal-300">{signed(drift.physicsR2 - drift.constrainedR2)}</b> (
            {fixed(drift.constrainedR2)} to {fixed(drift.physicsR2)}).
          </Note>
          <Note>
            Across {drift.surfaceNetStudies} surface-net studies, lag_acc ranks samples with a
            median Spearman ρ of{" "}
            <b className="text-teal-300">{signed(drift.lagAccMedianSpearman)}</b>. Transport tracks
            gradients within a survey. It cannot close the protocol gaps between surveys.
          </Note>
        </div>
      </Panel>
    </>
  );
}

export function DriftDock() {
  const seek = useDriftSeek();
  const reseed = useDriftReseed();
  const { step, playing, speed, layers } = useWorkbench((state) => state.drift);
  const { grid } = useDataset();
  const finished = step >= DRIFT.steps;
  return (
    <div className="glass flex w-[min(880px,calc(100vw-2rem))] flex-col gap-3 rounded-2xl px-4 py-3">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => {
            if (finished) seek(0);
            patch("drift", { playing: !playing || finished });
          }}
          className="flex h-9 w-20 items-center justify-center rounded-lg bg-teal-400/20 text-sm font-semibold text-teal-100 ring-1 ring-teal-300/40 hover:bg-teal-400/30"
        >
          {playing ? "Pause" : finished ? "Replay" : "Play"}
        </button>
        <button
          type="button"
          onClick={() => {
            patch("drift", { playing: false });
            seek(0);
          }}
          className="h-9 rounded-lg px-3 text-xs text-slate-300 ring-1 ring-white/10 hover:bg-white/5"
        >
          Reset
        </button>
        <button
          type="button"
          onClick={reseed}
          className="h-9 rounded-lg px-3 text-xs text-slate-300 ring-1 ring-white/10 hover:bg-white/5"
        >
          Re-seed
        </button>
        <div className="w-36">
          <Segmented
            label="Playback speed"
            options={DRIFT_SPEEDS.map((value) => ({ value, label: `${value}x` }))}
            value={speed}
            onChange={(value) => patch("drift", { speed: value })}
          />
        </div>
        <input
          type="range"
          aria-label="Simulation step"
          min={0}
          max={DRIFT.steps}
          value={step}
          onChange={(event) => seek(Number(event.target.value))}
          className="flex-1"
        />
        <div className="w-44 text-right text-xs text-slate-300 tabular-nums">
          <div className="text-sm font-semibold text-slate-50">
            Year {fixed(elapsedYears(step), 1)}
          </div>
          <div>
            Step {step} / {DRIFT.steps}, day {count(step * DRIFT.daysPerStep)}
          </div>
        </div>
      </div>
      <div className="flex flex-wrap gap-6">
        {layers.particles && (
          <Colorbar
            ramp={FLOW_RAMP}
            min={0}
            max={FLOW_SPEED_MAX}
            label="Particle color, local current speed (m/s)"
            ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5].map((value) => ({
              value,
              label: value === FLOW_SPEED_MAX ? "0.5+" : fixed(value, 1),
            }))}
          />
        )}
        {layers.accumulation && (
          <Colorbar
            ramp={ACCUMULATION_RAMP}
            min={0}
            max={grid.maxLagAcc}
            label="lag_acc, log(1 + smoothed particle count after 5 years)"
            ticks={[0, 1, 2, 3, 4]
              .filter((value) => value <= grid.maxLagAcc)
              .map((value) => ({ value, label: String(value) }))}
          />
        )}
      </div>
    </div>
  );
}
