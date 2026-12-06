import { useThree } from "@react-three/fiber";
import { useEffect, useEffectEvent } from "react";
import { Raycaster, Sphere, Vector2, Vector3, type Camera } from "three";
import type { LatLon } from "../geo.ts";
import { latLonFromVector } from "./coords.ts";

const CLICK_TOLERANCE_PX = 5;
const unitSphere = new Sphere(new Vector3(), 1);

export interface ScreenPoint {
  x: number;
  y: number;
  ndc: Vector2;
}

export function screenPoint(event: PointerEvent, element: HTMLElement): ScreenPoint {
  const rect = element.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  return { x, y, ndc: new Vector2((x / rect.width) * 2 - 1, -(y / rect.height) * 2 + 1) };
}

export function surfaceAt(ndc: Vector2, camera: Camera): LatLon | null {
  const raycaster = new Raycaster();
  raycaster.setFromCamera(ndc, camera);
  const hit = raycaster.ray.intersectSphere(unitSphere, new Vector3());
  return hit ? latLonFromVector(hit) : null;
}

export function useGlobeClick(onClick: (point: ScreenPoint) => void): void {
  const element = useThree((state) => state.gl.domElement);
  const handleClick = useEffectEvent(onClick);

  useEffect(() => {
    let pressed: { x: number; y: number } | null = null;
    const down = (event: PointerEvent) => {
      pressed = { x: event.clientX, y: event.clientY };
    };
    const up = (event: PointerEvent) => {
      if (
        pressed &&
        Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y) < CLICK_TOLERANCE_PX
      ) {
        handleClick(screenPoint(event, element));
      }
      pressed = null;
    };
    element.addEventListener("pointerdown", down);
    element.addEventListener("pointerup", up);
    return () => {
      element.removeEventListener("pointerdown", down);
      element.removeEventListener("pointerup", up);
    };
  }, [element]);
}
