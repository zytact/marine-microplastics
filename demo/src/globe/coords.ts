import { Vector3 } from "three";
import type { LatLon } from "../geo.ts";

const RADIANS = Math.PI / 180;

export const RADIUS = {
  surface: 1,
  graticule: 1.0015,
  coastline: 1.002,
  overlay: 1.003,
  arrows: 1.004,
  particles: 1.006,
  samples: 1.007,
  atmosphere: 1.1,
} as const;

export function writeLatLon(
  target: Float32Array,
  offset: number,
  lat: number,
  lon: number,
  radius: number,
): void {
  const phi = lat * RADIANS;
  const lambda = lon * RADIANS;
  target[offset] = radius * Math.cos(phi) * Math.cos(lambda);
  target[offset + 1] = radius * Math.sin(phi);
  target[offset + 2] = -radius * Math.cos(phi) * Math.sin(lambda);
}

export function vectorFromLatLon({ lat, lon }: LatLon, radius: number): Vector3 {
  const phi = lat * RADIANS;
  const lambda = lon * RADIANS;
  return new Vector3(
    radius * Math.cos(phi) * Math.cos(lambda),
    radius * Math.sin(phi),
    -radius * Math.cos(phi) * Math.sin(lambda),
  );
}

export function latLonFromVector(vector: Vector3): LatLon {
  const unit = vector.clone().normalize();
  return { lat: Math.asin(unit.y) / RADIANS, lon: Math.atan2(-unit.z, unit.x) / RADIANS };
}

export function gridToLatLon(gridY: number, gridX: number): LatLon {
  return { lat: gridY - 89.5, lon: gridX - 179.5 };
}

export function isFacingCamera(point: Vector3, camera: Vector3): boolean {
  return point.dot(camera) > point.lengthSq();
}
