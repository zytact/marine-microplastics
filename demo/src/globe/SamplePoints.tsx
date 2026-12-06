import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useEffectEvent, useMemo, useState } from "react";
import { Vector3, type Camera } from "three";
import { archiveOf, categoryName, sampleLatLon } from "../data/load.ts";
import { useDataset } from "../data/runtime.ts";
import { useWorkbench } from "../state/store.ts";
import { piecesPerCubicMetre } from "../model/estimate.ts";
import { formatConcentration } from "../ui/format.ts";
import { isFacingCamera, RADIUS, writeLatLon } from "./coords.ts";
import { PointLayer } from "./pointLayer.ts";
import { screenPoint, useGlobeClick, type ScreenPoint } from "./pointer.ts";
import { displayedY, writeSampleStyle } from "./sampleStyle.ts";
import { SurfaceLabel } from "./SurfaceLabel.tsx";

const PICK_RADIUS_PX = 9;

export function SamplePoints() {
  const { samples } = useDataset();
  const mode = useWorkbench((state) => state.mode);
  const audit = useWorkbench((state) => state.audit);
  const split = useWorkbench((state) => state.split);
  const probeFamily = useWorkbench((state) => state.probe.family);
  const selected = useWorkbench((state) => state.selectedSample);
  const selectable = mode === "audit";
  const hoverable = mode === "audit" || mode === "splits";

  const layer = useMemo(() => {
    const created = new PointLayer(samples.count, RADIUS.samples, false);
    samples.lat.forEach((lat, i) =>
      writeLatLon(created.arrays.position, i * 3, lat, samples.lon[i] ?? 0, 1),
    );
    created.arrays.aFrom.set(created.arrays.position);
    created.upload("position", "aFrom");
    return created;
  }, [samples]);

  useEffect(() => () => layer.dispose(), [layer]);

  useEffect(() => {
    writeSampleStyle(samples, { mode, audit, split, probeFamily, selected }, layer.arrays);
    layer.upload("aColor", "aSize", "aRing");
    if (selected !== null && (layer.arrays.aSize[selected] ?? 0) <= 0) {
      useWorkbench.setState({ selectedSample: null });
    }
  }, [samples, layer, mode, audit, split, probeFamily, selected]);

  useFrame(({ gl }) => {
    layer.setFrame(gl.getPixelRatio());
  });

  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  const pick = (point: ScreenPoint) => pickSample(layer, camera, point, size);
  useGlobeClick((point) => {
    if (selectable) useWorkbench.setState({ selectedSample: pick(point) });
  });
  const hovered = useHoveredSample(hoverable, pick);
  const visibleHover =
    hovered !== null && hovered !== selected && (layer.arrays.aSize[hovered] ?? 0) > 0
      ? hovered
      : null;

  return (
    <>
      <points geometry={layer.geometry} material={layer.material} frustumCulled={false} />
      {visibleHover !== null && <SampleTooltip index={visibleHover} />}
    </>
  );
}

function useHoveredSample(
  enabled: boolean,
  pick: (point: ScreenPoint) => number | null,
): number | null {
  const element = useThree((state) => state.gl.domElement);
  const [hovered, setHovered] = useState<number | null>(null);
  const pickUnderPointer = useEffectEvent((event: PointerEvent) =>
    event.buttons === 0 ? pick(screenPoint(event, element)) : null,
  );

  useEffect(() => {
    if (!enabled) return;
    let frame = 0;
    const move = (event: PointerEvent) => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const index = pickUnderPointer(event);
        setHovered(index);
        element.style.cursor = index === null ? "" : "pointer";
      });
    };
    const leave = () => {
      cancelAnimationFrame(frame);
      setHovered(null);
      element.style.cursor = "";
    };
    element.addEventListener("pointermove", move);
    element.addEventListener("pointerleave", leave);
    return () => {
      cancelAnimationFrame(frame);
      element.removeEventListener("pointermove", move);
      element.removeEventListener("pointerleave", leave);
      element.style.cursor = "";
    };
  }, [enabled, element]);

  return enabled ? hovered : null;
}

const projected = new Vector3();

function pickSample(
  layer: PointLayer,
  camera: Camera,
  point: ScreenPoint,
  size: { width: number; height: number },
): number | null {
  const { position, aSize } = layer.arrays;
  let best: number | null = null;
  let bestDistance = PICK_RADIUS_PX;
  for (let i = 0; i < aSize.length; i += 1) {
    if ((aSize[i] ?? 0) <= 0) continue;
    projected.set(position[i * 3] ?? 0, position[i * 3 + 1] ?? 0, position[i * 3 + 2] ?? 0);
    if (!isFacingCamera(projected, camera.position)) continue;
    projected.project(camera);
    const distance = Math.hypot(
      ((projected.x + 1) / 2) * size.width - point.x,
      ((1 - projected.y) / 2) * size.height - point.y,
    );
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best;
}

function SampleTooltip({ index }: { index: number }) {
  const { samples, models } = useDataset();
  const units = useWorkbench((state) => (state.mode === "audit" ? state.audit.units : "corrected"));
  const y = displayedY(samples, units, index);
  return (
    <SurfaceLabel at={sampleLatLon(samples, index)}>
      <div className="pointer-events-none ml-3 -translate-y-1/2 rounded-lg bg-slate-950/85 px-2.5 py-1.5 text-[11px] whitespace-nowrap text-slate-200 ring-1 ring-sky-300/25 backdrop-blur">
        <div className="font-medium text-sky-100">{archiveOf(samples, index)}</div>
        <div className="text-slate-400">{categoryName(samples.method, index)}</div>
        <div className="tabular-nums">
          {formatConcentration(piecesPerCubicMetre(y, models.preprocessing.offset))} pieces/m³
        </div>
      </div>
    </SurfaceLabel>
  );
}
