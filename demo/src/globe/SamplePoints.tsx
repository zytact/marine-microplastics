import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useEffectEvent, useMemo } from "react";
import { Vector3, type Camera } from "three";
import { useDataset } from "../data/runtime.ts";
import { useWorkbench } from "../state/store.ts";
import { isFacingCamera, RADIUS, writeLatLon } from "./coords.ts";
import { PointLayer } from "./pointLayer.ts";
import { screenPoint, useGlobeClick, type ScreenPoint } from "./pointer.ts";
import { writeSampleStyle } from "./sampleStyle.ts";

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
    const created = new PointLayer(samples.count, RADIUS.samples, { additive: false, opacity: 1 });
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
    const visible = (index: number | null) =>
      index === null || (layer.arrays.aSize[index] ?? 0) > 0 ? index : null;
    const { hoveredSample } = useWorkbench.getState();
    if (visible(selected) !== selected || visible(hoveredSample) !== hoveredSample) {
      useWorkbench.setState({
        selectedSample: visible(selected),
        hoveredSample: visible(hoveredSample),
      });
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
  useHoveredSample(hoverable, pick);

  return <points geometry={layer.geometry} material={layer.material} frustumCulled={false} />;
}

function setHovered(hoveredSample: number | null): void {
  if (useWorkbench.getState().hoveredSample !== hoveredSample) {
    useWorkbench.setState({ hoveredSample });
  }
}

function useHoveredSample(enabled: boolean, pick: (point: ScreenPoint) => number | null): void {
  const element = useThree((state) => state.gl.domElement);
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
      setHovered(null);
    };
  }, [enabled, element]);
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
