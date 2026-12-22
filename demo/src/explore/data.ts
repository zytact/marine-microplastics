import type { Family, TwoPart } from "./twopart";

export type Audit = {
  oceans: string[];
  methods: string[];
  organizations: string[];
  families: Family[];
  lat: number[];
  lon: number[];
  date: string[];
  ocean: number[];
  method: number[];
  organization: number[];
  family: number[];
  mesh: (number | null)[];
  depth: (number | null)[];
  conc: number[];
  baseline: number[];
  probability: number[];
  conditional: number[];
  fixed: boolean[];
};

export type ExploreData = { audit: Audit; model: TwoPart };

async function read<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url);
  return response.json();
}

export function loadExplore(): Promise<ExploreData> {
  return Promise.all([read<Audit>("/audit.json"), read<TwoPart>("/twopart.json")]).then(
    ([audit, model]) => ({ audit, model }),
  );
}
