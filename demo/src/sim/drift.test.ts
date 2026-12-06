import { describe, expect, it } from "vite-plus/test";
import { advect, DriftSimulation, type Particles } from "./drift.ts";
import { cellIndex, GRID_COLS, GRID_ROWS, gridFromFields, type DriftGrid } from "./grid.ts";
import type { Random } from "./random.ts";

const CELLS = GRID_ROWS * GRID_COLS;
const STILL: Random = { uniform: () => 0.5, normal: () => 0 };

function uniformGrid(
  u: number,
  v: number,
  isOcean: (row: number, col: number) => boolean,
): DriftGrid {
  const ocean = new Uint8Array(CELLS);
  for (let row = 0; row < GRID_ROWS; row += 1) {
    for (let col = 0; col < GRID_COLS; col += 1) {
      ocean[cellIndex(row, col)] = isOcean(row, col) ? 1 : 0;
    }
  }
  return gridFromFields({
    u: new Float32Array(CELLS).fill(u),
    v: new Float32Array(CELLS).fill(v),
    speed: new Float32Array(CELLS).fill(Math.hypot(u, v)),
    lagAcc: new Float32Array(CELLS),
    ocean,
  });
}

function particle(y: number, x: number): Particles {
  return { y: Float64Array.of(y), x: Float64Array.of(x) };
}

const cellsPerStep = (speed: number) => (speed * 5 * 86_400) / (6.371e6 * (Math.PI / 180));

describe("advect", () => {
  it("moves a particle north by v * dt in grid cells at the equator", () => {
    const grid = uniformGrid(0, 0.25, () => true);
    const p = particle(89.5, 100);
    advect(grid, p, STILL);
    expect(p.y[0]).toBeCloseTo(89.5 + cellsPerStep(0.25), 10);
    expect(p.x[0]).toBe(100);
  });

  it("wraps longitude across the 0 and 360 seam", () => {
    const grid = uniformGrid(0.0625, 0, () => true);
    const p = particle(89.5, 359.8);
    advect(grid, p, STILL);
    expect(p.x[0]).toBeCloseTo((359.8 + cellsPerStep(0.0625)) % 360, 10);
    expect(p.x[0]).toBeLessThan(1);
  });

  it("clamps latitude at the last grid row", () => {
    const grid = uniformGrid(0, 1, () => true);
    const p = particle(178.9, 20);
    advect(grid, p, STILL);
    expect(p.y[0]).toBe(GRID_ROWS - 1);
  });

  it("keeps a particle at its prior ocean position when the move lands on land", () => {
    const grid = uniformGrid(1, 0, (_row, col) => col < 50);
    const p = particle(89.5, 49.4);
    advect(grid, p, STILL);
    expect(p.y[0]).toBe(89.5);
    expect(p.x[0]).toBe(49.4);
  });

  it("widens the eastward step by 1 / cos(latitude), floored at 0.15", () => {
    const grid = uniformGrid(0.125, 0, () => true);
    const highLatitude = particle(89.5 + 60, 100);
    const nearPole = particle(179, 100);
    advect(grid, highLatitude, STILL);
    advect(grid, nearPole, STILL);
    expect((highLatitude.x[0] ?? 0) - 100).toBeCloseTo(
      cellsPerStep(0.125) / Math.cos(Math.PI / 3),
      8,
    );
    expect((nearPole.x[0] ?? 0) - 100).toBeCloseTo(cellsPerStep(0.125) / 0.15, 8);
  });
});

describe("DriftSimulation", () => {
  const grid = uniformGrid(0.05, -0.02, (row) => row > 20 && row < 160);

  it("releases every particle on an ocean cell", () => {
    const simulation = new DriftSimulation(grid, 500);
    simulation.particles.y.forEach((y) => {
      expect(y).toBeGreaterThanOrEqual(20.5);
      expect(y).toBeLessThan(159.5);
    });
  });

  it("replays the same trajectory when seeking backward", () => {
    const simulation = new DriftSimulation(grid, 500);
    simulation.seek(40);
    const forward = simulation.particles.x.slice();
    simulation.seek(10);
    simulation.seek(40);
    expect(simulation.particles.x).toEqual(forward);
    expect(new DriftSimulation(grid, 500).particles.x).not.toEqual(forward);
  });

  it("matches a fresh simulation with the same seed", () => {
    const a = new DriftSimulation(grid, 300);
    const b = new DriftSimulation(grid, 300);
    a.seek(25);
    b.seek(25);
    expect(a.particles.y).toEqual(b.particles.y);
  });

  it("re-seeds with a distinct uniform ocean release and resets step to zero", () => {
    const simulation = new DriftSimulation(grid, 300);
    const initial = simulation.particles.x.slice();
    simulation.seek(15);
    simulation.reseed();
    expect(simulation.step).toBe(0);
    expect(simulation.particles.x).not.toEqual(initial);
    simulation.seek(10);
    const reseededStep10 = simulation.particles.x.slice();
    simulation.seek(3);
    simulation.seek(10);
    expect(simulation.particles.x).toEqual(reseededStep10);
  });

  it("restores across keyframe boundaries identically to a fresh forward run", () => {
    const scrubbed = new DriftSimulation(grid, 300);
    scrubbed.seek(70);
    scrubbed.seek(33);
    const fresh = new DriftSimulation(grid, 300);
    fresh.seek(33);
    expect(scrubbed.particles.x).toEqual(fresh.particles.x);
    expect(scrubbed.particles.y).toEqual(fresh.particles.y);
  });
});
