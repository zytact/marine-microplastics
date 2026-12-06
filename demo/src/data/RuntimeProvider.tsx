import { useMemo, type ReactNode } from "react";
import { DriftSimulation } from "../sim/drift.ts";
import type { Dataset } from "./load.ts";
import { RuntimeContext } from "./runtime.ts";

export function RuntimeProvider({ dataset, children }: { dataset: Dataset; children: ReactNode }) {
  const runtime = useMemo(
    () => ({ dataset, simulation: new DriftSimulation(dataset.grid) }),
    [dataset],
  );
  return <RuntimeContext value={runtime}>{children}</RuntimeContext>;
}
