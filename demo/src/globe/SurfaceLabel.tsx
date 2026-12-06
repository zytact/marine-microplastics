import { Html } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useMemo, useRef, type ReactNode } from "react";
import type { LatLon } from "../geo.ts";
import { isFacingCamera, vectorFromLatLon } from "./coords.ts";

const LABEL_RADIUS = 1.02;

export function SurfaceLabel({ at, children }: { at: LatLon; children: ReactNode }) {
  const position = useMemo(() => vectorFromLatLon(at, LABEL_RADIUS), [at]);
  const element = useRef<HTMLDivElement>(null);
  useFrame(({ camera }) => {
    const style = element.current?.style;
    if (!style) return;
    const facing = isFacingCamera(position, camera.position);
    style.opacity = facing ? "1" : "0";
    style.pointerEvents = facing ? "auto" : "none";
  });
  return (
    <Html
      ref={element}
      position={position}
      zIndexRange={[5, 0]}
      style={{ transition: "opacity 160ms" }}
    >
      {children}
    </Html>
  );
}
