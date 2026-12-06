import {
  DataTexture,
  LinearFilter,
  RepeatWrapping,
  RGBAFormat,
  SRGBColorSpace,
  UnsignedByteType,
} from "three";
import { ACCUMULATION_RAMP, sampleRamp } from "../color/ramps.ts";
import { cellIndex, GRID_COLS, GRID_ROWS, type DriftGrid } from "../sim/grid.ts";

const SHELF_RADIUS = 3;

function gridTexture(pixels: Uint8Array, srgb: boolean): DataTexture {
  const texture = new DataTexture(pixels, GRID_COLS, GRID_ROWS, RGBAFormat, UnsignedByteType);
  texture.magFilter = LinearFilter;
  texture.minFilter = LinearFilter;
  texture.wrapS = RepeatWrapping;
  if (srgb) {
    texture.colorSpace = SRGBColorSpace;
  }
  texture.needsUpdate = true;
  return texture;
}

function blurredOcean(grid: DriftGrid): Float32Array {
  const blurred = new Float32Array(GRID_ROWS * GRID_COLS);
  for (let row = 0; row < GRID_ROWS; row += 1) {
    for (let col = 0; col < GRID_COLS; col += 1) {
      let sum = 0;
      let count = 0;
      for (let dy = -SHELF_RADIUS; dy <= SHELF_RADIUS; dy += 1) {
        const r = row + dy;
        if (r < 0 || r >= GRID_ROWS) continue;
        for (let dx = -SHELF_RADIUS; dx <= SHELF_RADIUS; dx += 1) {
          sum += grid.ocean[cellIndex(r, (col + dx + GRID_COLS) % GRID_COLS)] ?? 0;
          count += 1;
        }
      }
      blurred[cellIndex(row, col)] = sum / count;
    }
  }
  return blurred;
}

export function oceanTexture(grid: DriftGrid): DataTexture {
  const blurred = blurredOcean(grid);
  const pixels = new Uint8Array(GRID_ROWS * GRID_COLS * 4);
  grid.ocean.forEach((isOcean, cell) => {
    pixels[cell * 4] = isOcean * 255;
    pixels[cell * 4 + 1] = Math.round((blurred[cell] ?? 0) * 255);
    pixels[cell * 4 + 3] = 255;
  });
  return gridTexture(pixels, false);
}

export function accumulationTexture(grid: DriftGrid): DataTexture {
  const pixels = new Uint8Array(GRID_ROWS * GRID_COLS * 4);
  grid.lagAcc.forEach((value, cell) => {
    const t = value / grid.maxLagAcc;
    const [r, g, b] = sampleRamp(ACCUMULATION_RAMP, t);
    const visible = grid.ocean[cell] === 1 ? Math.min(Math.max((t - 0.04) / 0.35, 0), 1) : 0;
    pixels.set([r * 255, g * 255, b * 255, visible * 235], cell * 4);
  });
  return gridTexture(pixels, true);
}
