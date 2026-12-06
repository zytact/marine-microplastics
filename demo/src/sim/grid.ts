import { haversineKm, type LatLon } from "../geo.ts";

export const GRID_ROWS = 180;
export const GRID_COLS = 360;
const CELLS = GRID_ROWS * GRID_COLS;
const FLOAT_FIELDS = 4;
const TOP_SHARE = 0.1;

export interface DriftGrid {
  u: Float32Array;
  v: Float32Array;
  speed: Float32Array;
  lagAcc: Float32Array;
  ocean: Uint8Array;
  oceanCells: Int32Array;
  maxLagAcc: number;
  topLagAccThreshold: number;
}

export function parseDriftGrid(buffer: ArrayBuffer): DriftGrid {
  const expected = CELLS * (FLOAT_FIELDS * Float32Array.BYTES_PER_ELEMENT + 1);
  if (buffer.byteLength !== expected) {
    throw new Error(`drifter_grid.bin has ${buffer.byteLength} bytes, expected ${expected}`);
  }
  const field = (index: number) => new Float32Array(buffer, index * CELLS * 4, CELLS);
  return gridFromFields({
    u: field(0),
    v: field(1),
    speed: field(2),
    lagAcc: field(3),
    ocean: new Uint8Array(buffer, FLOAT_FIELDS * CELLS * 4, CELLS),
  });
}

export function gridFromFields(
  fields: Pick<DriftGrid, "u" | "v" | "speed" | "lagAcc" | "ocean">,
): DriftGrid {
  const oceanCells = Int32Array.from(fields.ocean.keys()).filter(
    (cell) => fields.ocean[cell] === 1,
  );
  const oceanValues = Array.from(oceanCells, (cell) => fields.lagAcc[cell] ?? 0).sort(
    (a, b) => a - b,
  );
  return {
    ...fields,
    oceanCells,
    maxLagAcc: oceanValues.at(-1) ?? 0,
    topLagAccThreshold: oceanValues[Math.floor((1 - TOP_SHARE) * oceanValues.length)] ?? 0,
  };
}

export function cellIndex(row: number, col: number): number {
  return row * GRID_COLS + col;
}

export function gridToLatLon(gridY: number, gridX: number): LatLon {
  return { lat: gridY - 89.5, lon: gridX - 179.5 };
}

export function cellCenter(cell: number): LatLon {
  return gridToLatLon(Math.floor(cell / GRID_COLS), cell % GRID_COLS);
}

export function cellAt(gridY: number, gridX: number): number {
  const row = Math.min(Math.max(Math.round(gridY), 0), GRID_ROWS - 1);
  const col = ((Math.round(gridX) % GRID_COLS) + GRID_COLS) % GRID_COLS;
  return cellIndex(row, col);
}

export function isOceanLatLon(grid: DriftGrid, at: LatLon): boolean {
  return grid.ocean[cellAt(at.lat + 89.5, at.lon + 179.5)] === 1;
}

export function nearestOceanCell(grid: DriftGrid, target: LatLon): number {
  let bestCell = -1;
  let bestKm = Number.POSITIVE_INFINITY;
  for (const cell of grid.oceanCells) {
    const km = haversineKm(target, cellCenter(cell));
    if (km < bestKm) {
      bestKm = km;
      bestCell = cell;
    }
  }
  return bestCell;
}
