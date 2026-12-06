import { cellAt, GRID_COLS, GRID_ROWS, type DriftGrid } from "./grid.ts";
import { seededRandom, type Random } from "./random.ts";

export const DRIFT = {
  particles: 24_000,
  steps: 365,
  daysPerStep: 5,
  diffusionCells: 0.15,
  minCosLat: 0.15,
  earthRadiusM: 6.371e6,
  seed: 0,
} as const;

const STEP_SECONDS = DRIFT.daysPerStep * 86_400;
const CELL_RADIANS = Math.PI / 180;
const MAX_ROW = GRID_ROWS - 1;

export interface Particles {
  y: Float64Array;
  x: Float64Array;
}

export function releaseUniformly(grid: DriftGrid, count: number, random: Random): Particles {
  const particles: Particles = { y: new Float64Array(count), x: new Float64Array(count) };
  for (let i = 0; i < count; i += 1) {
    const cell = grid.oceanCells[Math.floor(random.uniform() * grid.oceanCells.length)] ?? 0;
    particles.y[i] = Math.floor(cell / GRID_COLS) + random.uniform() - 0.5;
    particles.x[i] = (cell % GRID_COLS) + random.uniform() - 0.5;
  }
  return particles;
}

export function advect(grid: DriftGrid, particles: Particles, random: Random): void {
  const { y, x } = particles;
  for (let i = 0; i < y.length; i += 1) {
    const py = y[i] ?? 0;
    const px = x[i] ?? 0;
    const cell = cellAt(py, px);
    const cosLat = Math.max(Math.cos((py - 89.5) * CELL_RADIANS), DRIFT.minCosLat);
    const dy =
      ((grid.v[cell] ?? 0) * STEP_SECONDS) / (DRIFT.earthRadiusM * CELL_RADIANS) +
      random.normal() * DRIFT.diffusionCells;
    const dx =
      ((grid.u[cell] ?? 0) * STEP_SECONDS) / (DRIFT.earthRadiusM * cosLat * CELL_RADIANS) +
      random.normal() * DRIFT.diffusionCells;
    const nextY = Math.min(Math.max(py + dy, 0), MAX_ROW);
    const nextX = (((px + dx) % GRID_COLS) + GRID_COLS) % GRID_COLS;
    if (grid.ocean[cellAt(nextY, nextX)] === 1) {
      y[i] = nextY;
      x[i] = nextX;
    }
  }
}

export function concentratedShare(grid: DriftGrid, particles: Particles): number {
  let concentrated = 0;
  particles.y.forEach((py, i) => {
    const lagAcc = grid.lagAcc[cellAt(py, particles.x[i] ?? 0)] ?? 0;
    if (lagAcc >= grid.topLagAccThreshold) {
      concentrated += 1;
    }
  });
  return concentrated / particles.y.length;
}

export class DriftSimulation {
  step = 0;
  version = 0;
  particles: Particles;
  previous: Particles;
  private random: Random;
  private readonly grid: DriftGrid;
  private readonly count: number;
  private seed: number;

  constructor(grid: DriftGrid, count: number = DRIFT.particles, seed: number = DRIFT.seed) {
    this.grid = grid;
    this.count = count;
    this.seed = seed;
    this.random = seededRandom(seed);
    this.particles = releaseUniformly(grid, count, this.random);
    this.previous = copyOf(this.particles);
  }

  reset(): void {
    this.random = seededRandom(this.seed);
    this.particles = releaseUniformly(this.grid, this.count, this.random);
    this.previous = copyOf(this.particles);
    this.step = 0;
    this.version += 1;
  }

  reseed(): void {
    this.seed += 1;
    this.reset();
  }

  seek(target: number): void {
    const clamped = Math.min(Math.max(Math.round(target), 0), DRIFT.steps);
    if (clamped < this.step) {
      this.reset();
    }
    while (this.step < clamped) {
      if (this.step === clamped - 1) {
        this.previous = copyOf(this.particles);
      }
      advect(this.grid, this.particles, this.random);
      this.step += 1;
    }
    this.version += 1;
  }
}

function copyOf(particles: Particles): Particles {
  return { y: particles.y.slice(), x: particles.x.slice() };
}

export function elapsedYears(step: number): number {
  return (step * DRIFT.daysPerStep) / 365;
}
