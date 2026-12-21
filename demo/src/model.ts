export type Sample = {
  id: number;
  lat: number;
  lon: number;
  month: string;
  ocean: string;
  family: string;
  mesh: number;
  depth: number | null;
  fold: number;
  inputs: number[];
  conc: number;
  lag_acc: number;
};

export type Tree = number | [feature: number, threshold: number, left: Tree, right: Tree];
export type Bundle = {
  names: string[];
  protocol: number[];
  beta: number;
  baseline: Tree[];
  constrained: Tree[];
  physics: Tree[];
};

export function walk(tree: Tree, inputs: number[]) {
  let path = "";
  while (typeof tree !== "number") {
    const left = inputs[tree[0]] <= tree[1];
    path += left ? "L" : "R";
    tree = left ? tree[2] : tree[3];
  }
  return { path, leaf: tree };
}

function sum(trees: Tree[], inputs: number[]) {
  return trees.reduce<number>((score, tree) => score + walk(tree, inputs).leaf, 0);
}

export function predict(
  bundle: Bundle,
  { inputs, family, lag_acc }: Pick<Sample, "inputs" | "family" | "lag_acc">,
) {
  const protocol = bundle.protocol.map((i) => inputs[i]);
  let score = 0;
  const steps = bundle.physics.map((tree) => {
    const { path, leaf } = walk(tree, protocol);
    score += leaf;
    return { path, leaf, score };
  });
  const drift = family === "surface net" ? bundle.beta * lag_acc : 0;
  return {
    steps,
    drift,
    estimates: [
      10 ** sum(bundle.baseline, inputs),
      10 ** sum(bundle.constrained, protocol),
      10 ** (score + drift),
    ],
  };
}
export type Prediction = ReturnType<typeof predict>;
