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

function sphericalPoint(
  lat: number,
  lon: number,
  radius: number,
): readonly [number, number, number] {
  const phi = lat * RADIANS;
  const lambda = lon * RADIANS;
  const cosPhi = radius * Math.cos(phi);
  return [cosPhi * Math.cos(lambda), radius * Math.sin(phi), -cosPhi * Math.sin(lambda)];
}

export function writeLatLon(
  target: Float32Array,
  offset: number,
  lat: number,
  lon: number,
  radius: number,
): void {
  const [x, y, z] = sphericalPoint(lat, lon, radius);
  target[offset] = x;
  target[offset + 1] = y;
  target[offset + 2] = z;
}

export function vectorFromLatLon({ lat, lon }: LatLon, radius: number): Vector3 {
  const [x, y, z] = sphericalPoint(lat, lon, radius);
  return new Vector3(x, y, z);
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
