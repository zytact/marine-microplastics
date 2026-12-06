import { createContext, useCallback, useContext } from "react";
import { concentratedShare, type DriftSimulation } from "../sim/drift.ts";
import { patch } from "../state/store.ts";
import type { Dataset } from "./load.ts";

export interface Runtime {
  dataset: Dataset;
  simulation: DriftSimulation;
}

export const RuntimeContext = createContext<Runtime | null>(null);

function useRuntime(): Runtime {
  const runtime = useContext(RuntimeContext);
  if (!runtime) {
    throw new Error("useRuntime must be used inside RuntimeProvider");
  }
  return runtime;
}

export function useDataset(): Dataset {
  return useRuntime().dataset;
}

export function useSimulation(): DriftSimulation {
  return useRuntime().simulation;
}

export function useDriftSeek(): (step: number) => void {
  const { dataset, simulation } = useRuntime();
  return useCallback(
    (step: number) => {
      simulation.seek(step);
      patch("drift", {
        step: simulation.step,
        concentratedShare: concentratedShare(dataset.grid, simulation.particles),
      });
    },
    [dataset, simulation],
  );
}

export function useDriftReseed(): () => void {
  const { dataset, simulation } = useRuntime();
  return useCallback(() => {
    simulation.reseed();
    patch("drift", {
      playing: false,
      step: simulation.step,
      concentratedShare: concentratedShare(dataset.grid, simulation.particles),
    });
  }, [dataset, simulation]);
}
