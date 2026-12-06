import { useMemo } from "react";
import { FAR_FROM_FAMILY_KM } from "../audit/flags.ts";
import { archiveOf, categoryName, sampleLatLon } from "../data/load.ts";
import { useDataset } from "../data/runtime.ts";
import { piecesPerCubicMetre } from "../model/estimate.ts";
import { useWorkbench } from "../state/store.ts";
import { formatConcentration, formatLatLon } from "../ui/format.ts";
import { flyToGyre, GYRES } from "./gyres.ts";
import { displayedY } from "./sampleStyle.ts";
import { SurfaceLabel } from "./SurfaceLabel.tsx";

const CHIP =
  "rounded-md border border-edge bg-surface/90 px-2 py-1 text-[11px] whitespace-nowrap backdrop-blur-sm";

export function GlobeLabels() {
  const mode = useWorkbench((state) => state.mode);
  const gyres = useWorkbench((state) => state.drift.layers.gyres);
  return (
    <div className="pointer-events-none absolute inset-0 z-[5] overflow-hidden">
      {mode === "drift" && gyres && <GyrePins />}
      {mode === "probe" && <ProbeLabel />}
      <SampleTooltip />
    </div>
  );
}

function GyrePins() {
  return GYRES.map((gyre) => (
    <SurfaceLabel key={gyre.name} at={gyre} interactive>
      <button
        type="button"
        onClick={() => flyToGyre(gyre)}
        className="group flex -translate-x-[4px] -translate-y-1/2 items-center gap-2"
      >
        <span className="size-2 rounded-full bg-fg ring-4 ring-fg/15" />
        <span
          className={`${CHIP} text-fg-dim transition-colors group-hover:border-strong group-hover:text-fg`}
        >
          {gyre.name}
        </span>
      </button>
    </SurfaceLabel>
  ));
}

function ProbeLabel() {
  const lat = useWorkbench((state) => state.probe.lat);
  const lon = useWorkbench((state) => state.probe.lon);
  const at = useMemo(() => ({ lat, lon }), [lat, lon]);
  return (
    <SurfaceLabel at={at}>
      <div className={`${CHIP} ml-4 -translate-y-[170%] text-fg tabular-nums`}>
        {formatLatLon(at)}
        <span className="ml-2 text-fg-mute">{FAR_FROM_FAMILY_KM} km ring</span>
      </div>
    </SurfaceLabel>
  );
}

function SampleTooltip() {
  const { samples, models } = useDataset();
  const hovered = useWorkbench((state) => state.hoveredSample);
  const selected = useWorkbench((state) => state.selectedSample);
  const units = useWorkbench((state) => (state.mode === "audit" ? state.audit.units : "corrected"));
  if (hovered === null || hovered === selected) return null;
  const y = displayedY(samples, units, hovered);
  return (
    <SurfaceLabel at={sampleLatLon(samples, hovered)}>
      <div className={`${CHIP} ml-3 -translate-y-1/2 space-y-0.5 px-2.5 py-1.5`}>
        <div className="font-medium text-fg">{archiveOf(samples, hovered)}</div>
        <div className="text-fg-mute">{categoryName(samples.method, hovered)}</div>
        <div className="text-fg-dim tabular-nums">
          {formatConcentration(piecesPerCubicMetre(y, models.preprocessing.offset))} pieces/m³
        </div>
      </div>
    </SurfaceLabel>
  );
}
