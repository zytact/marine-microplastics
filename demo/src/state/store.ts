import { create } from "zustand";
import type { Family } from "../data/schema.ts";
import type { LatLon } from "../geo.ts";

export const MODES = [
  { id: "drift", label: "Drift simulation", shortcut: "1" },
  { id: "audit", label: "Sample audit", shortcut: "2" },
  { id: "splits", label: "Split leakage", shortcut: "3" },
  { id: "probe", label: "Uncertainty probe", shortcut: "4" },
] as const;
export type Mode = (typeof MODES)[number]["id"];

export const DRIFT_SPEEDS = [1, 3, 6] as const;
export type DriftSpeed = (typeof DRIFT_SPEEDS)[number];
export type DriftLayer = "particles" | "accumulation" | "currents" | "gyres";

export type ColorBy = "concentration" | "family" | "archive";
export type UnitView = "corrected" | "archived";
export type FocusId = "all" | "barrows" | "dehm" | "arteaga" | "aomi" | "outsidePumps";
export type SplitView = "random" | "study" | "external";
export const ALL = "all";
export type Filter<T extends string> = T | typeof ALL;

export interface Flight extends LatLon {
  distance: number;
}

export interface ProbeSettings extends LatLon {
  family: Family;
  meshMm: number;
  depthM: number;
  year: number;
  month: number;
}

export const HOME_VIEW: Flight = { lat: 18, lon: -40, distance: 3.9 };

export interface WorkbenchState {
  mode: Mode;
  presentation: boolean;
  autoRotate: boolean;
  flight: Flight | null;
  drift: {
    step: number;
    playing: boolean;
    speed: DriftSpeed;
    concentratedShare: number;
    layers: Record<DriftLayer, boolean>;
  };
  audit: {
    colorBy: ColorBy;
    units: UnitView;
    focus: FocusId;
    archive: Filter<string>;
    family: Filter<Family>;
    ocean: Filter<string>;
  };
  split: { view: SplitView; fold: number };
  probe: ProbeSettings;
  selectedSample: number | null;
  hoveredSample: number | null;
}

export const useWorkbench = create<WorkbenchState>()(() => ({
  mode: "drift",
  presentation: false,
  autoRotate: false,
  flight: HOME_VIEW,
  drift: {
    step: 0,
    playing: false,
    speed: 1,
    concentratedShare: 0,
    layers: { particles: true, accumulation: false, currents: false, gyres: true },
  },
  audit: {
    colorBy: "concentration",
    units: "corrected",
    focus: "all",
    archive: ALL,
    family: ALL,
    ocean: ALL,
  },
  split: { view: "random", fold: 0 },
  probe: {
    lat: 32,
    lon: -145,
    family: "surface net",
    meshMm: 0.335,
    depthM: 0,
    year: 2015,
    month: 7,
  },
  selectedSample: null,
  hoveredSample: null,
}));

type Section = "drift" | "audit" | "split" | "probe";

export function patch<K extends Section>(section: K, changes: Partial<WorkbenchState[K]>): void {
  useWorkbench.setState((state) => ({ [section]: { ...state[section], ...changes } }));
}

export function setMode(mode: Mode): void {
  useWorkbench.setState({ mode, selectedSample: null, hoveredSample: null });
}

export function flyTo(flight: Flight): void {
  useWorkbench.setState({ flight });
}

export function toggleLayer(layer: DriftLayer): void {
  const { layers } = useWorkbench.getState().drift;
  patch("drift", { layers: { ...layers, [layer]: !layers[layer] } });
}
