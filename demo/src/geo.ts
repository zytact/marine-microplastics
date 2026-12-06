export const EARTH_RADIUS_KM = 6371;
export const DEG_TO_RAD = Math.PI / 180;

export interface LatLon {
  lat: number;
  lon: number;
}

export function haversineKm(a: LatLon, b: LatLon): number {
  const dLat = (b.lat - a.lat) * DEG_TO_RAD;
  const dLon = (b.lon - a.lon) * DEG_TO_RAD;
  const h =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(a.lat * DEG_TO_RAD) * Math.cos(b.lat * DEG_TO_RAD) * Math.sin(dLon / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}

export interface PointSet {
  lat: readonly number[];
  lon: readonly number[];
}

export interface Nearest {
  index: number;
  km: number;
}

export function nearest(points: PointSet, target: LatLon): Nearest {
  let best: Nearest = { index: -1, km: Number.POSITIVE_INFINITY };
  points.lat.forEach((lat, index) => {
    const km = haversineKm(target, { lat, lon: points.lon[index] ?? Number.NaN });
    if (km < best.km) {
      best = { index, km };
    }
  });
  return best;
}
