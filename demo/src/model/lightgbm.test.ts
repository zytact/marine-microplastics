import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vite-plus/test";
import { ModelsSchema, type Booster } from "../data/schema.ts";
import { MODEL_OUTPUTS, predictAll } from "./estimate.ts";
import { predictBooster } from "./lightgbm.ts";

const SYNTHETIC_BOOSTER: Booster = {
  features: ["x0", "x1"],
  trees: [
    {
      feature: [0, 1],
      threshold: [0.5, 2.0],
      left: [1, -1],
      right: [-3, -2],
      leaf: [10, 20, 30],
    },
    {
      feature: [],
      threshold: [],
      left: [],
      right: [],
      leaf: [0.5],
    },
  ],
};

describe("predictBooster", () => {
  it("routes values using <= threshold boundaries and sums across trees", () => {
    expect(predictBooster(SYNTHETIC_BOOSTER, [0.5, 2.0])).toBeCloseTo(10.5, 10);
    expect(predictBooster(SYNTHETIC_BOOSTER, [0.5, 2.0001])).toBeCloseTo(20.5, 10);
    expect(predictBooster(SYNTHETIC_BOOSTER, [0.5001, 0.0])).toBeCloseTo(30.5, 10);
  });
});

const MODELS_URL = new URL("../../public/data/models.json", import.meta.url);

describe("LightGBM tree export", () => {
  it("has generated models.json from export_data.py", () => {
    expect(
      existsSync(MODELS_URL),
      "Run `.venv/bin/python demo/scripts/export_data.py` before running fixture parity tests.",
    ).toBe(true);
  });

  const models = existsSync(MODELS_URL)
    ? ModelsSchema.assert(JSON.parse(readFileSync(MODELS_URL, "utf8")))
    : null;

  it("ships 12 verification fixtures", () => {
    expect(models?.fixtures).toHaveLength(12);
  });

  it.each((models?.fixtures ?? []).map((fixture, index) => [index, fixture] as const))(
    "reproduces Python predictions for fixture %i within 1e-5",
    (_index, fixture) => {
      if (!models) throw new Error("models.json not generated");
      const predictions = predictAll(models, fixture.input);
      for (const output of MODEL_OUTPUTS) {
        expect(Math.abs(predictions[output] - fixture.expected[output])).toBeLessThan(1e-5);
      }
    },
  );
});
