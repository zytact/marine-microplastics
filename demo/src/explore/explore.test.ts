import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { cellCenter, isOcean, nearestOcean, columns } from "../geo";
import fixtures from "./fixtures.json";
import { decode, simulate, stepsPerYear } from "./simulation";
import { explain, twoPart, type Family, type TwoPart } from "./twopart";

const model: TwoPart = JSON.parse(readFileSync("public/twopart.json", "utf8"));
const field = new Float32Array(new Uint8Array(readFileSync("public/currents.bin")).buffer);

describe("two-part model", () => {
  test.each(fixtures)("matches Python for $family $mesh mm at $depth m", (fixture) => {
    const protocol = { family: fixture.family as Family, mesh: fixture.mesh, depth: fixture.depth };
    const result = twoPart(model, protocol, fixture.drift);
    expect(result.probability).toBeCloseTo(fixture.probability, 9);
    expect(result.log).toBeCloseTo(fixture.log, 9);
  });

  test("explanation adds up to the estimate", () => {
    const protocol = { family: "pump", mesh: 0.05, depth: 3 } as const;
    const { base, terms } = explain(model, protocol, 0.4);
    const sum = terms.reduce((a, b) => a + b, base);
    expect(sum).toBeCloseTo(twoPart(model, protocol, 0.4).log, 12);
  });
});

describe("drift simulation", () => {
  const japan = nearestOcean(field, 34, 143);
  const release = { seed: 3, count: 500, sources: [japan] };

  test("repeats exactly for the same seed", () => {
    const a = simulate(field, release),
      b = simulate(field, release);
    for (let step = 0; step < 20; step++) expect(a().frame).toEqual(b().frame);
  });

  test("never moves a particle onto land", () => {
    const next = simulate(field, { ...release, sources: [] });
    for (let step = 0; step < 40; step++) {
      const { frame } = next();
      for (let i = 0; i < 500; i++) {
        const { lat, lon } = decode(frame, i);
        const cell = Math.min(179, Math.round(lat + 89.5)) * columns + (Math.round(lon + 179.5) % columns);
        expect(isOcean(field, cell)).toBe(true);
      }
    }
  });

  test("starts near the release site and freezes after year one", () => {
    const next = simulate(field, { ...release, freezeAfter: stepsPerYear });
    const start = decode(next().frame, 0);
    const site = cellCenter(japan);
    expect(Math.abs(start.lat - site.lat)).toBeLessThanOrEqual(0.5);
    let frozen = next().frame;
    for (let step = 2; step <= stepsPerYear + 5; step++) {
      const { frame } = next();
      if (step > stepsPerYear) expect(frame).toEqual(frozen);
      frozen = frame;
    }
  });
});
