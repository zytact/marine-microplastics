import type { Models, ProtocolInput } from "../data/schema.ts";

const FAMILY_PREFIX = "method_family_";

function rawFeatures(input: ProtocolInput): Record<string, number> {
  const month = input.month ?? Number.NaN;
  return {
    lat: input.lat,
    lon: input.lon,
    year: input.year,
    month_sin: Math.sin((2 * Math.PI * month) / 12),
    month_cos: Math.cos((2 * Math.PI * month) / 12),
    log_mesh: Math.log10(input.meshMm ?? Number.NaN),
    log_depth: Math.log1p(input.depthM ?? Number.NaN),
  };
}

export function featureVector(
  names: readonly string[],
  input: ProtocolInput,
  preprocessing: Models["preprocessing"],
): number[] {
  const raw = rawFeatures(input);
  return names.map((name) => {
    if (name.startsWith(FAMILY_PREFIX)) {
      return name === `${FAMILY_PREFIX}${input.family}` ? 1 : 0;
    }
    const value = raw[name];
    const median = preprocessing.medians[name];
    if (value === undefined || median === undefined) {
      throw new Error(`Unknown model feature ${name}`);
    }
    return Number.isNaN(value) ? median : value;
  });
}
