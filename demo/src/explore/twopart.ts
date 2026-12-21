import { walk, type Tree } from "../model";

export const families = ["surface net", "pump", "bulk water"] as const;
export type Family = (typeof families)[number];

export type TwoPart = {
  names: string[];
  beta: number;
  detector: Tree[];
  level: Tree[];
};

export type Protocol = { family: Family; mesh: number; depth: number };

export const reference: Protocol = { family: "surface net", mesh: 0.335, depth: 0 };

function inputs(model: TwoPart, { family, mesh, depth }: Protocol) {
  return model.names.map((name) =>
    name === "log_mesh"
      ? Math.log10(mesh)
      : name === "log_depth"
        ? Math.log1p(depth)
        : Number(name === "method_family_" + family),
  );
}

function total(trees: Tree[], values: number[]) {
  return trees.reduce<number>((sum, tree) => sum + walk(tree, values).leaf, 0);
}

export function driftOffset(model: TwoPart, family: Family, drift: number) {
  return family === "surface net" ? model.beta * drift : 0;
}

export function twoPart(model: TwoPart, protocol: Protocol, drift: number) {
  const values = inputs(model, protocol);
  const offset = driftOffset(model, protocol.family, drift);
  return {
    probability: 1 / (1 + Math.exp(-total(model.detector, values))),
    offset,
    log: total(model.level, values) + offset,
  };
}

const keys = ["family", "mesh", "depth"] as const;
export const factors = ["Sampler", "Mesh", "Depth", "Drift"] as const;

export function explain(model: TwoPart, protocol: Protocol, drift: number) {
  const level = (mask: number) =>
    twoPart(
      model,
      Object.fromEntries(
        keys.map((key, i) => [key, mask & (1 << i) ? protocol[key] : reference[key]]),
      ) as Protocol,
      0,
    ).log;
  const full = (1 << keys.length) - 1;
  const weight = (size: number) =>
    (factorial(size) * factorial(keys.length - size - 1)) / factorial(keys.length);
  const shares = keys.map((_, i) => {
    let share = 0;
    for (let mask = 0; mask <= full; mask++) {
      if (mask & (1 << i)) continue;
      share += weight(bits(mask)) * (level(mask | (1 << i)) - level(mask));
    }
    return share;
  });
  return {
    base: level(0),
    terms: [...shares, driftOffset(model, protocol.family, drift)],
  };
}

function factorial(n: number): number {
  return n <= 1 ? 1 : n * factorial(n - 1);
}

function bits(mask: number) {
  let count = 0;
  for (; mask; mask >>= 1) count += mask & 1;
  return count;
}
