import { describe, expect, it } from "vite-plus/test";
import type { ProtocolInput } from "../data/schema.ts";
import { haversineKm, nearest } from "../geo.ts";
import { reliabilityFlags, type FamilyPoints } from "./flags.ts";

const MEAN_KM_PER_DEGREE = (2 * Math.PI * 6371) / 360;

describe("haversineKm", () => {
  it("measures one degree of latitude as 2 pi R / 360", () => {
    expect(haversineKm({ lat: 10, lon: 40 }, { lat: 11, lon: 40 })).toBeCloseTo(
      MEAN_KM_PER_DEGREE,
      9,
    );
  });

  it("treats -180 and 180 longitude as the same meridian", () => {
    expect(haversineKm({ lat: 0, lon: -179.5 }, { lat: 0, lon: 179.5 })).toBeCloseTo(
      MEAN_KM_PER_DEGREE,
      9,
    );
  });

  it("gives half the circumference between antipodes", () => {
    expect(haversineKm({ lat: 30, lon: 0 }, { lat: -30, lon: 180 })).toBeCloseTo(Math.PI * 6371, 6);
  });
});

describe("nearest", () => {
  it("returns the closest point and its distance", () => {
    const points = { lat: [0, 50, 10], lon: [0, 0, 170] };
    expect(nearest(points, { lat: 9, lon: 171 })).toEqual({
      index: 2,
      km: haversineKm({ lat: 9, lon: 171 }, { lat: 10, lon: 170 }),
    });
  });

  it("reports an infinite distance when no points exist", () => {
    expect(nearest({ lat: [], lon: [] }, { lat: 0, lon: 0 }).km).toBe(Number.POSITIVE_INFINITY);
  });
});

describe("reliabilityFlags", () => {
  const models = {
    preprocessing: { medians: {}, families: [], meshMinMm: 0.01, meshMaxMm: 0.5, offset: 0.001 },
    cqrWideWidthLog10: 4,
  };
  const familyPoints: FamilyPoints = {
    "surface net": { lat: [30], lon: [-140] },
    pump: { lat: [], lon: [] },
    "bulk water": { lat: [0], lon: [0] },
  };
  const net: ProtocolInput = {
    lat: 30,
    lon: -142,
    year: 2015,
    month: 6,
    meshMm: 0.335,
    depthM: 0,
    family: "surface net",
    lagAcc: 2,
  };
  const narrow = { lo: 0, hi: 3.9 };

  it("raises no flag for a net sample near NCEI nets with a narrow interval", () => {
    const flags = reliabilityFlags(net, narrow, models, familyPoints);
    expect(flags).toMatchObject({
      bulkOrPump: false,
      meshOutsideRange: false,
      farFromFamily: false,
      wideInterval: false,
    });
    expect(flags.nearestFamilyKm).toBeCloseTo(haversineKm(net, { lat: 30, lon: -140 }), 9);
  });

  it("flags pumps, out-of-range mesh, distance above 500 km and wide intervals", () => {
    const pump = { ...net, family: "pump" as const, meshMm: 1 };
    expect(reliabilityFlags(pump, { lo: -2, hi: 2.5 }, models, familyPoints)).toMatchObject({
      bulkOrPump: true,
      meshOutsideRange: true,
      farFromFamily: true,
      wideInterval: true,
    });
  });

  it("switches the distance flag exactly at 500 km", () => {
    const degreesFor = (km: number) => km / MEAN_KM_PER_DEGREE;
    const inside = { ...net, lat: 30 + degreesFor(499.9), lon: -140 };
    const outside = { ...net, lat: 30 + degreesFor(500.1), lon: -140 };
    expect(reliabilityFlags(inside, narrow, models, familyPoints).farFromFamily).toBe(false);
    expect(reliabilityFlags(outside, narrow, models, familyPoints).farFromFamily).toBe(true);
  });

  it("does not flag missing mesh as out of range", () => {
    const bulk = { ...net, family: "bulk water" as const, meshMm: null, lat: 0, lon: 0 };
    expect(reliabilityFlags(bulk, narrow, models, familyPoints).meshOutsideRange).toBe(false);
  });
});
