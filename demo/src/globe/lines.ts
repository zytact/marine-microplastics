import { BufferAttribute, BufferGeometry } from "three";
import type { Coastlines } from "../data/schema.ts";
import type { LatLon } from "../geo.ts";
import { writeLatLon } from "./coords.ts";

const GRATICULE_STEP = 30;
const SAMPLE_STEP = 2;

export function segmentGeometry(
  polylines: readonly (readonly LatLon[])[],
  radius: number,
): BufferGeometry {
  const segments = polylines.reduce((total, line) => total + Math.max(line.length - 1, 0), 0);
  const positions = new Float32Array(segments * 6);
  let offset = 0;
  for (const line of polylines) {
    line.slice(1).forEach((point, index) => {
      const previous = line[index] ?? point;
      writeLatLon(positions, offset, previous.lat, previous.lon, radius);
      writeLatLon(positions, offset + 3, point.lat, point.lon, radius);
      offset += 6;
    });
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(positions, 3));
  return geometry;
}

export function coastlinePolylines({ scale, lines }: Coastlines): LatLon[][] {
  return lines.map((flat) =>
    Array.from({ length: flat.length / 2 }, (_, i) => ({
      lon: (flat[2 * i] ?? 0) / scale,
      lat: (flat[2 * i + 1] ?? 0) / scale,
    })),
  );
}

function range(from: number, to: number, step: number): number[] {
  return Array.from({ length: Math.floor((to - from) / step) + 1 }, (_, i) => from + i * step);
}

export function graticulePolylines(): LatLon[][] {
  const meridians = range(-180, 150, GRATICULE_STEP).map((lon) =>
    range(-90, 90, SAMPLE_STEP).map((lat) => ({ lat, lon })),
  );
  const parallels = range(-60, 60, GRATICULE_STEP).map((lat) =>
    range(-180, 180, SAMPLE_STEP).map((lon) => ({ lat, lon })),
  );
  return [...meridians, ...parallels];
}

export function circlePolyline(center: LatLon, radiusKm: number, earthRadiusKm: number): LatLon[] {
  const angular = radiusKm / earthRadiusKm;
  const lat1 = (center.lat * Math.PI) / 180;
  const lon1 = (center.lon * Math.PI) / 180;
  return range(0, 360, 4).map((bearingDeg) => {
    const bearing = (bearingDeg * Math.PI) / 180;
    const lat2 = Math.asin(
      Math.sin(lat1) * Math.cos(angular) + Math.cos(lat1) * Math.sin(angular) * Math.cos(bearing),
    );
    const lon2 =
      lon1 +
      Math.atan2(
        Math.sin(bearing) * Math.sin(angular) * Math.cos(lat1),
        Math.cos(angular) - Math.sin(lat1) * Math.sin(lat2),
      );
    return { lat: (lat2 * 180) / Math.PI, lon: (lon2 * 180) / Math.PI };
  });
}
