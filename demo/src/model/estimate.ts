import type { Booster, Models, ProtocolInput } from "../data/schema.ts";
import { featureVector } from "./features.ts";
import { predictBooster } from "./lightgbm.ts";

export interface Band {
  lo: number;
  hi: number;
}

export const MODEL_OUTPUTS = ["baseline", "constrained", "physics", "cqrLo", "cqrHi"] as const;

export type ModelPredictions = Record<(typeof MODEL_OUTPUTS)[number], number>;

export interface Estimate extends ModelPredictions {
  driftOffset: number;
  ensemble: Band;
  cqr: Band;
}

export function driftOffset(models: Models, input: ProtocolInput): number {
  return input.family === "surface net" ? models.physicsBeta * input.lagAcc : 0;
}

export function predictAll(models: Models, input: ProtocolInput): ModelPredictions {
  const run = (booster: Booster) =>
    predictBooster(booster, featureVector(booster.features, input, models.preprocessing));
  return {
    baseline: run(models.models.baseline),
    constrained: run(models.models.constrained),
    physics: run(models.models.physics) + driftOffset(models, input),
    cqrLo: run(models.models.cqrLo),
    cqrHi: run(models.models.cqrHi),
  };
}

export function estimate(models: Models, input: ProtocolInput): Estimate {
  const predictions = predictAll(models, input);
  const q = models.cqrStudyQuantile;
  return {
    ...predictions,
    driftOffset: driftOffset(models, input),
    ensemble: {
      lo: predictions.baseline - models.ensembleHalfWidthLog10,
      hi: predictions.baseline + models.ensembleHalfWidthLog10,
    },
    cqr: {
      lo: Math.min(predictions.cqrLo, predictions.cqrHi) - q,
      hi: Math.max(predictions.cqrLo, predictions.cqrHi) + q,
    },
  };
}

export function piecesPerCubicMetre(log10Value: number, offset: number): number {
  return Math.max(10 ** log10Value - offset, 0);
}
