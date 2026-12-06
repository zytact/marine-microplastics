import { useState } from "react";
import { ARCHIVE_COLORS, MUTED_COLOR, TEST_COLOR, TRAIN_COLOR } from "../color/ramps.ts";
import { useDataset } from "../data/runtime.ts";
import { ARCHIVES, type ModelKey, type ScoredModel } from "../data/schema.ts";
import { patch, useWorkbench, type SplitView } from "../state/store.ts";
import {
  Callout,
  Caption,
  Disclosure,
  Metric,
  MetricGrid,
  MetricRow,
  Section,
  Segmented,
} from "../ui/controls.tsx";
import { count, fixed, signed } from "../ui/format.ts";
import { CategoryLegend, LegendCard } from "../ui/Legend.tsx";
import { BenchmarkChart } from "./BenchmarkChart.tsx";

const FOLDS = 5;
const REFERENCE_KEYS: readonly ModelKey[] = ["familyMeanPerSample", "familyMeanPerStudy"];
const PROTOCOL_KEYS: readonly ModelKey[] = ["protocolOnly", "constrained", "physics"];
const MESH_AWARE_KEYS: readonly ModelKey[] = ["baseline", "protocolOnly", "constrained", "physics"];

function bestOf(
  scores: readonly ScoredModel[],
  keep: (key: ModelKey) => boolean,
): ScoredModel | undefined {
  return scores.filter((score) => keep(score.key)).sort((a, b) => a.mae - b.mae)[0];
}

function maeRange(scores: readonly ScoredModel[], keys: readonly ModelKey[]): string {
  const values = scores.filter((score) => keys.includes(score.key)).map((score) => score.mae);
  return `${fixed(Math.min(...values), 2)} to ${fixed(Math.max(...values), 2)}`;
}

const VIEWS: readonly { value: SplitView; label: string }[] = [
  { value: "random", label: "Random" },
  { value: "study", label: "Study" },
  { value: "external", label: "External" },
];

const DESCRIPTIONS: Record<SplitView, string> = {
  random:
    "Test samples (amber) share cruise tracks with training samples (blue), so the model is graded on neighbors it already saw.",
  study:
    "Whole studies move between folds. Every amber sample comes from a study the model never saw.",
  external:
    "AOMI v4.0, PANGAEA and Zhao et al. 2025 samples never appear in NCEI. Models trained on all of NCEI are scored on them.",
};

type ExternalSet = "aomi" | "pumps";

function SplitPicker() {
  const { view, fold } = useWorkbench((state) => state.split);
  return (
    <Section title="Split">
      <Segmented
        size="lg"
        label="Split view"
        options={VIEWS}
        value={view}
        onChange={(value) => patch("split", { view: value })}
      />
      {view !== "external" && (
        <div className="mt-3 flex items-center gap-3">
          <span className="text-[13px] text-fg-dim">Test fold</span>
          <div className="flex-1">
            <Segmented
              label="Test fold"
              options={Array.from({ length: FOLDS }, (_, value) => ({
                value,
                label: String(value + 1),
              }))}
              value={fold}
              onChange={(value) => patch("split", { fold: value })}
            />
          </div>
        </div>
      )}
      <div className="mt-4">
        <Caption>{DESCRIPTIONS[view]}</Caption>
      </div>
    </Section>
  );
}

function SplitScores() {
  const { splits } = useDataset().benchmarks;
  const drop = splits.groupedR2 - splits.randomR2Mean;
  return (
    <Section title="Baseline LightGBM, R²">
      <MetricGrid>
        <MetricRow>
          <Metric
            size="lg"
            label="Random to study folds"
            value={signed(drop)}
            tone="bad"
            hint={`${fixed(splits.randomR2Mean)} random, ${fixed(splits.groupedR2)} study-grouped`}
          />
        </MetricRow>
        <MetricRow>
          <Metric
            label="Location and time"
            value={fixed(splits.locationTimeR2)}
            tone={splits.locationTimeR2 < 0 ? "bad" : "neutral"}
          />
          <Metric label="Protocol only" value={fixed(splits.protocolR2)} />
        </MetricRow>
        <MetricRow>
          <Metric label="Study ICC" value={fixed(splits.studyIcc)} />
          <Metric label="Study-constant oracle" value={fixed(splits.oracleR2)} />
        </MetricRow>
      </MetricGrid>
      <div className="mt-4">
        <Caption>
          Random splits overstate transfer across {count(splits.samples)} samples in{" "}
          {splits.studies} studies. Coordinates and dates carry nothing to unseen studies.
        </Caption>
      </div>
    </Section>
  );
}

function ScoreBars({ scores }: { scores: readonly ScoredModel[] }) {
  const ranked = [...scores]
    .filter((score) => score.key !== "oracle")
    .sort((a, b) => a.mae - b.mae);
  const worst = Math.max(...ranked.map((score) => score.mae));
  return (
    <ul className="space-y-2">
      {ranked.map((score, rank) => (
        <li key={score.key} className="text-xs">
          <div className="flex items-baseline justify-between gap-3">
            <span className={`truncate ${rank === 0 ? "text-fg" : "text-fg-dim"}`}>
              {score.label}
            </span>
            <span className={`tabular-nums ${rank === 0 ? "text-fg" : "text-fg-dim"}`}>
              {fixed(score.mae)}
            </span>
          </div>
          <div className="mt-1 h-0.5 bg-[#1f1f1f]">
            <div
              className={`h-0.5 ${rank === 0 ? "bg-blue" : "bg-fg-mute"}`}
              style={{ width: `${(score.mae / worst) * 100}%` }}
            />
          </div>
        </li>
      ))}
    </ul>
  );
}

function AomiScores() {
  const { aomi } = useDataset().benchmarks.external;
  const reference = bestOf(aomi.scores, (key) => REFERENCE_KEYS.includes(key));
  const trained = bestOf(aomi.scores, (key) => !REFERENCE_KEYS.includes(key) && key !== "oracle");
  const referenceWins =
    reference !== undefined && trained !== undefined && reference.mae < trained.mae;
  return (
    <>
      <Caption>
        {count(aomi.samples)} surface-net samples in {aomi.groups} groups
      </Caption>
      <ScoreBars scores={aomi.scores} />
      {reference && trained && (
        <Callout tone={referenceWins ? "warning" : "neutral"}>
          {referenceWins
            ? `No trained model beats the ${reference.label} (MAE ${fixed(reference.mae)}). Best trained: ${trained.label}, ${fixed(trained.mae)}.`
            : `${trained.label} (MAE ${fixed(trained.mae)}) beats the ${reference.label} (${fixed(reference.mae)}).`}{" "}
          Protocol models score {maeRange(aomi.scores, PROTOCOL_KEYS)}.
        </Callout>
      )}
    </>
  );
}

function PumpScores() {
  const runs = useDataset().benchmarks.external.pumpAndBottle;
  const [depthIndex, setDepthIndex] = useState(Math.floor(runs.length / 2));
  const run = runs[depthIndex];
  if (!run) return null;
  const meshBeatsAllDepths = runs.every((candidate) => {
    const worstMesh = Math.max(
      ...candidate.scores.filter((s) => MESH_AWARE_KEYS.includes(s.key)).map((s) => s.mae),
    );
    const bestNonMesh = Math.min(
      ...candidate.scores
        .filter((s) => REFERENCE_KEYS.includes(s.key) || s.key === "locationTime")
        .map((s) => s.mae),
    );
    return worstMesh < bestNonMesh;
  });
  const depthWinners = new Set(
    runs.map((candidate) => bestOf(candidate.scores, (key) => key !== "oracle")?.key),
  );
  const winner = bestOf(run.scores, (key) => key !== "oracle");
  const locationTime = run.scores.find((s) => s.key === "locationTime")?.mae ?? Number.NaN;
  return (
    <>
      <Caption>{count(run.samples)} samples outside NCEI</Caption>
      <div className="flex items-center gap-3">
        <span className="text-[13px] whitespace-nowrap text-fg-dim">Pump depth</span>
        <div className="flex-1">
          <Segmented
            label="Assumed compilation pump depth"
            options={runs.map((candidate, index) => ({
              value: index,
              label: `${candidate.pumpDepthM} m`,
            }))}
            value={depthIndex}
            onChange={setDepthIndex}
          />
        </div>
      </div>
      <ScoreBars scores={run.scores} />
      <Callout>
        {meshBeatsAllDepths
          ? `Models that see mesh size (${maeRange(run.scores, MESH_AWARE_KEYS)}) beat family constants (${maeRange(run.scores, REFERENCE_KEYS)}) and location and time (${fixed(locationTime, 2)}) at every assumed depth`
          : "Mesh-aware models do not beat family constants at every assumed depth"}
        {winner ? `. ${winner.label} leads at ${run.pumpDepthM} m.` : "."}
        {depthWinners.size > 1 ? " The winner changes with the depth assumption." : ""}
      </Callout>
    </>
  );
}

function ExternalScores() {
  const { external } = useDataset().benchmarks;
  const [set, setSet] = useState<ExternalSet>("aomi");
  return (
    <Section title={`External test, MAE on ${count(external.samples)} samples`}>
      <div className="space-y-4">
        <Segmented
          label="External sample set"
          options={[
            { value: "aomi", label: "AOMI nets" },
            { value: "pumps", label: "Pumps and bottles" },
          ]}
          value={set}
          onChange={setSet}
        />
        {set === "aomi" ? <AomiScores /> : <PumpScores />}
      </div>
    </Section>
  );
}

export function SplitsRail() {
  const view = useWorkbench((state) => state.split.view);
  const models = useDataset().benchmarks.benchmark.filter((row) => row.r2Min !== null).length;
  return (
    <>
      <SplitPicker />
      {view === "external" ? <ExternalScores /> : <SplitScores />}
      <Disclosure title={`All ${models} models and bootstrap`}>
        <BenchmarkChart />
      </Disclosure>
    </>
  );
}

export function SplitsStage() {
  const view = useWorkbench((state) => state.split.view);
  const fold = useWorkbench((state) => state.split.fold);
  const items =
    view === "external"
      ? [
          { label: "NOAA NCEI training data", color: MUTED_COLOR },
          ...ARCHIVES.filter((archive) => archive !== "NOAA NCEI").map((archive) => ({
            label: archive,
            color: ARCHIVE_COLORS[archive],
          })),
        ]
      : [
          { label: "Training folds", color: TRAIN_COLOR },
          { label: `Test fold ${fold + 1}`, color: TEST_COLOR },
        ];
  return (
    <LegendCard>
      <CategoryLegend items={items} />
    </LegendCard>
  );
}
