import { readFileSync } from "node:fs";
import { describe, expect, it } from "vite-plus/test";
import { ModelsSchema } from "../data/schema.ts";
import { MODEL_OUTPUTS, predictAll } from "./estimate.ts";

const models = ModelsSchema.assert(
  JSON.parse(readFileSync(new URL("../../public/data/models.json", import.meta.url), "utf8")),
);

describe("LightGBM tree export", () => {
  it("ships 12 verification fixtures", () => {
    expect(models.fixtures).toHaveLength(12);
  });

  it.each(models.fixtures.map((fixture, index) => [index, fixture] as const))(
    "reproduces Python predictions for fixture %i within 1e-5",
    (_index, fixture) => {
      const predictions = predictAll(models, fixture.input);
      for (const output of MODEL_OUTPUTS) {
        expect(Math.abs(predictions[output] - fixture.expected[output])).toBeLessThan(1e-5);
      }
    },
  );
});
