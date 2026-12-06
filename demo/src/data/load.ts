import type { Archive, Family } from "./schema.ts";
import {
  BenchmarksSchema,
  CoastlinesSchema,
  ModelsSchema,
  SamplesSchema,
  type Benchmarks,
  type Coastlines,
  type Models,
  type Samples,
} from "./schema.ts";
import type { FamilyPoints } from "../audit/flags.ts";
import type { LatLon } from "../geo.ts";
import { parseDriftGrid, type DriftGrid } from "../sim/grid.ts";

export interface Dataset {
  samples: Samples;
  coastlines: Coastlines;
  grid: DriftGrid;
  models: Models;
  benchmarks: Benchmarks;
  familyPoints: FamilyPoints;
}

function dataUrl(name: string): string {
  return `${import.meta.env.BASE_URL}data/${name}`;
}

async function fetchOk(name: string): Promise<Response> {
  const response = await fetch(dataUrl(name));
  if (!response.ok) {
    throw new Error(
      `Could not load ${name} (HTTP ${response.status}). Run the data export script first.`,
    );
  }
  return response;
}

async function fetchJson(name: string): Promise<unknown> {
  const body: unknown = await (await fetchOk(name)).json();
  return body;
}

export function archiveOf(samples: Samples, index: number): Archive | undefined {
  return samples.archive.names[samples.archive.codes[index] ?? -1];
}

export function familyOf(samples: Samples, index: number): Family | undefined {
  return samples.family.names[samples.family.codes[index] ?? -1];
}

export function categoryName(column: Samples["study"], index: number): string | undefined {
  return column.names[column.codes[index] ?? -1];
}

export function sampleLatLon(samples: Samples, index: number): LatLon {
  return { lat: samples.lat[index] ?? 0, lon: samples.lon[index] ?? 0 };
}

function nceiFamilyPoints(samples: Samples): FamilyPoints {
  const points: Record<Family, { lat: number[]; lon: number[] }> = {
    "surface net": { lat: [], lon: [] },
    pump: { lat: [], lon: [] },
    "bulk water": { lat: [], lon: [] },
  };
  samples.lat.forEach((lat, index) => {
    const family = familyOf(samples, index);
    if (family && archiveOf(samples, index) === "NOAA NCEI") {
      points[family].lat.push(lat);
      points[family].lon.push(samples.lon[index] ?? Number.NaN);
    }
  });
  return points;
}

export async function loadDataset(): Promise<Dataset> {
  const [samples, coastlines, models, benchmarks, gridBuffer] = await Promise.all([
    fetchJson("samples.json").then((data) => SamplesSchema.assert(data)),
    fetchJson("coastlines.json").then((data) => CoastlinesSchema.assert(data)),
    fetchJson("models.json").then((data) => ModelsSchema.assert(data)),
    fetchJson("benchmarks.json").then((data) => BenchmarksSchema.assert(data)),
    fetchOk("drifter_grid.bin").then((response) => response.arrayBuffer()),
  ]);
  return {
    samples,
    coastlines,
    models,
    benchmarks,
    grid: parseDriftGrid(gridBuffer),
    familyPoints: nceiFamilyPoints(samples),
  };
}
