import type { Booster, Tree } from "../data/schema.ts";

export function predictTree(tree: Tree, features: readonly number[]): number {
  let node = tree.feature.length > 0 ? 0 : -1;
  while (node >= 0) {
    const value = features[tree.feature[node] ?? -1];
    if (value === undefined) {
      throw new Error(`Tree split references missing feature at node ${node}`);
    }
    node =
      (value <= (tree.threshold[node] ?? Number.NaN) ? tree.left[node] : tree.right[node]) ?? -1;
  }
  return tree.leaf[-node - 1] ?? Number.NaN;
}

export function predictBooster(booster: Booster, features: readonly number[]): number {
  let total = 0;
  for (const tree of booster.trees) {
    total += predictTree(tree, features);
  }
  return total;
}
