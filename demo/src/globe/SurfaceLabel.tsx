import { useFrame } from "@react-three/fiber";
import { useEffect, useRef, type ReactNode } from "react";
import { Vector3, type Camera } from "three";
import type { LatLon } from "../geo.ts";
import { isFacingCamera, vectorFromLatLon } from "./coords.ts";

const LABEL_RADIUS = 1.02;

interface LabelFrame {
  camera: Camera;
  width: number;
  height: number;
}

type Placer = (frame: LabelFrame) => void;

const placers = new Set<Placer>();
const projected = new Vector3();

export function LabelFrameSync() {
  useFrame(({ camera, size }) => {
    const frame = { camera, width: size.width, height: size.height };
    for (const place of placers) place(frame);
  });
  return null;
}

export function SurfaceLabel({
  at: { lat, lon },
  interactive = false,
  children,
}: {
  at: LatLon;
  interactive?: boolean;
  children: ReactNode;
}) {
  const element = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const anchor = vectorFromLatLon({ lat, lon }, LABEL_RADIUS);
    const place: Placer = ({ camera, width, height }) => {
      const style = element.current?.style;
      if (!style) return;
      const facing = isFacingCamera(anchor, camera.position);
      projected.copy(anchor).project(camera);
      const x = ((projected.x + 1) / 2) * width;
      const y = ((1 - projected.y) / 2) * height;
      style.transform = `translate3d(${x}px, ${y}px, 0)`;
      style.opacity = facing ? "1" : "0";
      style.pointerEvents = facing && interactive ? "auto" : "none";
    };
    placers.add(place);
    return () => {
      placers.delete(place);
    };
  }, [lat, lon, interactive]);
  return (
    <div
      ref={element}
      className="pointer-events-none absolute top-0 left-0 opacity-0 transition-opacity duration-150"
    >
      {children}
    </div>
  );
}
