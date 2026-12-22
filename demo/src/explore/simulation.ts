import { cells, columns, isOcean, rad, stride, type Field } from "../geo";

export const steps = 365;
export const stepsPerYear = 73;
export const encoded = 65535;

export type Release = {
  seed: number;
  count: number;
  sources: number[];
  diffusion?: number;
  current?: number;
  freezeAfter?: number;
};

export type Snapshot = { frame: Uint16Array; share: number };

export function decode(frame: Uint16Array, i: number) {
  return { lon: -180 + (360 * frame[2 * i]) / encoded, lat: -90 + (180 * frame[2 * i + 1]) / encoded };
}

export function hotCells(field: Field) {
  const ocean: number[] = [];
  for (let cell = 0; cell < cells; cell++) if (isOcean(field, cell)) ocean.push(cell);
  ocean.sort((a, b) => field[stride * b + 2] - field[stride * a + 2]);
  const hot = new Uint8Array(cells);
  for (const cell of ocean.slice(0, Math.ceil(ocean.length / 10))) hot[cell] = 1;
  return { ocean, hot };
}

export function simulate(
  field: Field,
  { seed, count, sources, diffusion = 0.15, current = 1, freezeAfter = steps }: Release,
) {
  let state = seed >>> 0;
  const uniform = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  };
  const { ocean, hot } = hotCells(field);
  const x = new Float64Array(count),
    y = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const random = ocean[Math.floor(uniform() * ocean.length)];
    const cell = sources.length ? sources[i % sources.length] : random;
    x[i] = (cell % columns) + uniform() - 0.5;
    y[i] = Math.floor(cell / columns) + uniform() - 0.5;
  }
  const scale = (current * 5 * 86400) / (6.371e6 * rad);
  const cellAt = (a: number, b: number) =>
    Math.min(179, Math.max(0, Math.round(b))) * columns + (((Math.round(a) % columns) + columns) % columns);
  let index = 0;
  return function next(): Snapshot {
    const advance = index > 0 && index <= freezeAfter;
    index++;
    const frame = new Uint16Array(count * 2);
    let inside = 0;
    for (let i = 0; i < count; i++) {
      if (advance) {
        const j = stride * cellAt(x[i], y[i]);
        const angle = uniform() * 2 * Math.PI;
        const noise = diffusion * Math.sqrt(-2 * Math.log(uniform()));
        const cos = Math.max(0.15, Math.cos((y[i] - 89.5) * rad));
        const nextX = (x[i] + (field[j] * scale) / cos + noise * Math.cos(angle) + columns) % columns;
        const nextY = Math.min(179, Math.max(0, y[i] + field[j + 1] * scale + noise * Math.sin(angle)));
        if (isOcean(field, cellAt(nextX, nextY))) {
          x[i] = nextX;
          y[i] = nextY;
        }
      }
      inside += hot[cellAt(x[i], y[i])];
      frame[2 * i] = Math.round((((x[i] + 0.5 + columns) % columns) / columns) * encoded);
      frame[2 * i + 1] = Math.round(((y[i] + 0.5) / 180) * encoded);
    }
    return { frame, share: inside / count };
  };
}

export const gyres = [
  { name: "North Atlantic", lat: 28, lon: -45 },
  { name: "North Pacific", lat: 32, lon: -145 },
  { name: "South Pacific", lat: -28, lon: -120 },
  { name: "South Atlantic", lat: -30, lon: -15 },
  { name: "Indian Ocean", lat: -30, lon: 80 },
] as const;
