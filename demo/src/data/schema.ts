import { type } from "arktype";

export const FAMILIES = ["surface net", "pump", "bulk water"] as const;
export type Family = (typeof FAMILIES)[number];

const family = type.enumerated(...FAMILIES);

export const ARCHIVES = ["NOAA NCEI", "AOMI v4.0", "PANGAEA", "Zhao et al. 2025"] as const;
export type Archive = (typeof ARCHIVES)[number];

const categorical = type({ names: "string[]", codes: "number[]" });

export const SamplesSchema = type({
  count: "number",
  lat: "number[]",
  lon: "number[]",
  year: "number[]",
  mesh: "(number | null)[]",
  depth: "(number | null)[]",
  conc: "number[]",
  y: "number[]",
  archivedY: "number[]",
  lagAcc: "number[]",
  randomFold: "number[]",
  studyFold: "number[]",
  isBongo: "boolean[]",
  archive: type({ names: type.enumerated(...ARCHIVES).array(), codes: "number[]" }),
  family: type({ names: family.array(), codes: "number[]" }),
  method: categorical,
  ocean: categorical,
  study: categorical,
  organization: categorical,
  unitFixStudy: categorical,
});
export type Samples = typeof SamplesSchema.infer;

export const CoastlinesSchema = type({ scale: "number", lines: "number[][]" });
export type Coastlines = typeof CoastlinesSchema.infer;

const tree = type({
  feature: "number[]",
  threshold: "number[]",
  left: "number[]",
  right: "number[]",
  leaf: "number[]",
});
export type Tree = typeof tree.infer;

const booster = type({ features: "string[]", trees: tree.array() });
export type Booster = typeof booster.infer;

export const ProtocolInputSchema = type({
  lat: "number",
  lon: "number",
  year: "number",
  month: "number | null",
  meshMm: "number | null",
  depthM: "number | null",
  family,
  lagAcc: "number",
});
export type ProtocolInput = typeof ProtocolInputSchema.infer;

const modelValues = type({
  baseline: "number",
  constrained: "number",
  physics: "number",
  cqrLo: "number",
  cqrHi: "number",
});

export const ModelsSchema = type({
  preprocessing: {
    medians: "Record<string, number>",
    families: family.array(),
    meshMinMm: "number",
    meshMaxMm: "number",
    offset: "number",
  },
  physicsBeta: "number",
  cqrStudyQuantile: "number",
  cqrWideWidthLog10: "number",
  ensembleHalfWidthLog10: "number",
  models: {
    baseline: booster,
    constrained: booster,
    physics: booster,
    cqrLo: booster,
    cqrHi: booster,
  },
  fixtures: type({ input: ProtocolInputSchema, expected: modelValues }).array(),
});
export type Models = typeof ModelsSchema.infer;

const unitFixScores = type({
  baselineR2: "number",
  constrainedR2: "number",
  physicsR2: "number",
  baselineMae: "number",
  yVariance: "number",
});

const modelKey = type.enumerated(
  "familyMeanPerSample",
  "familyMeanPerStudy",
  "baseline",
  "protocolOnly",
  "locationTime",
  "constrained",
  "physics",
  "oracle",
);
export type ModelKey = typeof modelKey.infer;

const scoredModel = type({ key: modelKey, label: "string", mae: "number", r2: "number" });
export type ScoredModel = typeof scoredModel.infer;

const intervalScores = type({
  ensembleCoverage: "number",
  cqrCoverage: "number",
  cqrHalfWidthFactor: "number",
  cqrMedianWidthLog10: "number",
});

const bootstrapGain = type({ delta: "number", ciLow: "number", ciHigh: "number" });
export type BootstrapGain = typeof bootstrapGain.infer;

const flagKey = type.enumerated("bulkOrPump", "meshOutsideRange", "farFromFamily", "wideInterval");
export type FlagKey = typeof flagKey.infer;

export const BenchmarksSchema = type({
  unitFix: { corrected: unitFixScores, archived: unitFixScores },
  splits: {
    samples: "number",
    studies: "number",
    randomR2Mean: "number",
    randomR2Seed0: "number",
    randomMaeMean: "number",
    groupedR2: "number",
    protocolR2: "number",
    locationTimeR2: "number",
    studyIcc: "number",
    oracleR2: "number",
  },
  drift: {
    constrainedR2: "number",
    physicsR2: "number",
    lagAccMedianSpearman: "number",
    surfaceNetStudies: "number",
  },
  benchmark: type({
    model: "string",
    r2Mean: "number",
    r2Min: "number | null",
    r2Max: "number | null",
    mae: "number",
  }).array(),
  bootstrapR2VsBaseline: { constrained: bootstrapGain, physics: bootstrapGain },
  external: {
    samples: "number",
    groups: "number",
    aomi: { samples: "number", groups: "number", scores: scoredModel.array() },
    pumpAndBottle: type({
      pumpDepthM: "number",
      samples: "number",
      scores: scoredModel.array(),
    }).array(),
  },
  intervals: { ncei: intervalScores, external: intervalScores },
  flags: type({
    key: flagKey,
    share: "number",
    flaggedMae: "number",
    unflaggedMae: "number",
  }).array(),
});
export type Benchmarks = typeof BenchmarksSchema.infer;
