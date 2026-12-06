import type { Family, Models, ProtocolInput } from "../data/schema.ts";
import { nearest, type PointSet } from "../geo.ts";
import type { Band } from "../model/estimate.ts";

export const FAR_FROM_FAMILY_KM = 500;

export type FamilyPoints = Record<Family, PointSet>;

export interface ReliabilityFlags {
  bulkOrPump: boolean;
  meshOutsideRange: boolean;
  farFromFamily: boolean;
  wideInterval: boolean;
  nearestFamilyKm: number;
}

export function reliabilityFlags(
  input: ProtocolInput,
  cqr: Band,
  models: Pick<Models, "preprocessing" | "cqrWideWidthLog10">,
  familyPoints: FamilyPoints,
): ReliabilityFlags {
  const { meshMinMm, meshMaxMm } = models.preprocessing;
  const mesh = input.meshMm;
  const nearestFamilyKm = nearest(familyPoints[input.family], input).km;
  return {
    bulkOrPump: input.family !== "surface net",
    meshOutsideRange: mesh !== null && (mesh < meshMinMm || mesh > meshMaxMm),
    farFromFamily: nearestFamilyKm > FAR_FROM_FAMILY_KM,
    wideInterval: cqr.hi - cqr.lo > models.cqrWideWidthLog10,
    nearestFamilyKm,
  };
}
