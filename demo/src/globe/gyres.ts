import type { LatLon } from "../geo.ts";
import { flyTo } from "../state/store.ts";

export const GYRE_VIEW_DISTANCE = 2.3;

export const GYRES = [
  { name: "North Pacific", lat: 32, lon: -145 },
  { name: "South Pacific", lat: -30, lon: -110 },
  { name: "North Atlantic", lat: 30, lon: -45 },
  { name: "South Atlantic", lat: -30, lon: -15 },
  { name: "Indian Ocean", lat: -28, lon: 80 },
] as const;

export function flyToGyre(gyre: LatLon): void {
  flyTo({ lat: gyre.lat, lon: gyre.lon, distance: GYRE_VIEW_DISTANCE });
}
