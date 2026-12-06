import { useState } from "react";
import { ARCHIVE_COLORS, MUTED_COLOR, TEST_COLOR, TRAIN_COLOR } from "../color/ramps.ts";
import { useDataset } from "../data/runtime.ts";
import { ARCHIVES, type ModelKey, type ScoredModel } from "../data/schema.ts";
import { patch, useWorkbench, type SplitView } from "../state/store.ts";
import { Note, Panel, Segmented, Stat } from "../ui/controls.tsx";
import { count, fixed, signed } from "../ui/format.ts";
import { CategoryLegend } from "../ui/Legend.tsx";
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
  { value: "random", label: "Random folds" },
  { value: "study", label: "Study folds" },
  { value: "external", label: "External" },
];

const DESCRIPTIONS: Record<SplitView, string> = {
  random:
    "Each sample lands in a fold at random. Test points (amber) sit on the same cruise tracks as training points (blue), so the model is graded on neighbors of samples it already saw.",
  study:
    "Whole studies move between folds together. Every amber point belongs to a study the model never saw, which is the situation a new survey faces.",
  external:
    "Samples from AOMI v4.0, PANGAEA and the Zhao et al. 2025 compilation never appear in NCEI. Models trained on all of NCEI are scored on them here.",
};

export function SplitsControls() {
  const { view, fold } = useWorkbench((state) => state.split);
  return (
    <>
      <Panel title="Split view">
        <Segmented
          label="Split view"
          options={VIEWS}
          value={view}
          onChange={(value) => patch("split", { view: value })}
        />
        {view !== "external" && (
          <div className="mt-3">
            <Segmented
              label="Test fold"
              options={Array.from({ length: FOLDS }, (_, value) => ({
                value,
                label: `Fold ${value + 1}`,
              }))}
              value={fold}
              onChange={(value) => patch("split", { fold: value })}
            />
          </div>
        )}
        <p className="mt-3 text-xs leading-relaxed text-slate-300">{DESCRIPTIONS[view]}</p>
      </Panel>
    </>
  );
}

function SplitScores() {
  const { splits } = useDataset().benchmarks;
  const view = useWorkbench((state) => state.split.view);
  return (
    <Panel title="Baseline LightGBM scores">
      <div className="grid grid-cols-2 gap-2">
        <Stat
          label="Random split R²"
          value={fixed(splits.randomR2Mean)}
          tone={view === "random" ? "accent" : "neutral"}
          hint={`10-seed mean, seed 0 gives ${fixed(splits.randomR2Seed0)}`}
        />
        <Stat label="Random split MAE" value={fixed(splits.randomMaeMean)} hint="log10 units" />
        <Stat
          label="Study-grouped R²"
          value={fixed(splits.groupedR2)}
          tone={view === "study" ? "accent" : "neutral"}
          hint={`${signed(splits.groupedR2 - splits.randomR2Mean)} against random`}
        />
        <Stat
          label="Location and time only"
          value={fixed(splits.locationTimeR2)}
          tone="bad"
          hint="Study-grouped R²"
        />
        <Stat label="Protocol only" value={fixed(splits.protocolR2)} hint="Study-grouped R²" />
        <Stat
          label="Study identity alone"
          value={fixed(splits.studyIcc)}
          hint={`Intraclass correlation. Study-constant oracle R² ${fixed(splits.oracleR2)}`}
        />
      </div>
      <div className="mt-2">
        <Note>
          Random splits overstate transfer by {fixed(splits.randomR2Mean - splits.groupedR2)} R²
          across {count(splits.samples)} samples in {splits.studies} studies. Coordinates and dates
          alone carry nothing to unseen studies.
        </Note>
      </div>
    </Panel>
  );
}

function ScoreBars({ scores }: { scores: readonly ScoredModel[] }) {
  const ranked = [...scores]
    .filter((score) => score.key !== "oracle")
    .sort((a, b) => a.mae - b.mae);
  const worst = Math.max(...ranked.map((score) => score.mae));
  return (
    <ul className="space-y-1">
      {ranked.map((score, rank) => (
        <li key={score.key} className="grid grid-cols-[1fr_auto] items-center gap-x-2 text-[11px]">
          <span className={rank === 0 ? "font-semibold text-teal-200" : "text-slate-300"}>
            {score.label}
          </span>
          <span className="text-right text-slate-100 tabular-nums">{fixed(score.mae, 3)}</span>
          <span className="col-span-2 h-1 rounded-full bg-slate-800">
            <span
              className={`block h-1 rounded-full ${rank === 0 ? "bg-teal-300" : "bg-slate-500"}`}
              style={{ width: `${(score.mae / worst) * 100}%` }}
            />
          </span>
        </li>
      ))}
    </ul>
  );
}

function ExternalScores() {
  const { external } = useDataset().benchmarks;
  const [depthIndex, setDepthIndex] = useState(Math.floor(external.pumpAndBottle.length / 2));
  const pumpRun = external.pumpAndBottle[depthIndex];
  const aomi = external.aomi.scores;
  const reference = bestOf(aomi, (key) => REFERENCE_KEYS.includes(key));
  const trained = bestOf(aomi, (key) => !REFERENCE_KEYS.includes(key) && key !== "oracle");
  const referenceWinsAomi =
    reference !== undefined && trained !== undefined && reference.mae < trained.mae;
  const meshBeatsAllDepths = external.pumpAndBottle.every((run) => {
    const worstMesh = Math.max(
      ...run.scores.filter((s) => MESH_AWARE_KEYS.includes(s.key)).map((s) => s.mae),
    );
    const bestNonMesh = Math.min(
      ...run.scores
        .filter((s) => REFERENCE_KEYS.includes(s.key) || s.key === "locationTime")
        .map((s) => s.mae),
    );
    return worstMesh < bestNonMesh;
  });
  const depthWinners = new Set(
    external.pumpAndBottle.map((run) => bestOf(run.scores, (key) => key !== "oracle")?.key),
  );
  const currentPumpWinner = pumpRun ? bestOf(pumpRun.scores, (key) => key !== "oracle") : undefined;
  return (
    <>
      <Panel
        title={`External test, ${count(external.samples)} samples in ${external.groups} groups`}
      >
        <p className="text-xs text-slate-400">
          AOMI surface nets ({count(external.aomi.samples)} samples in {external.aomi.groups}{" "}
          groups)
        </p>
        <div className="mt-2">
          <ScoreBars scores={external.aomi.scores} />
        </div>
        <div className="mt-2">
          {reference && trained && (
            <Note tone={referenceWinsAomi ? "warning" : "neutral"}>
              {referenceWinsAomi
                ? `No trained model beats the ${reference.label} baseline (MAE ${fixed(reference.mae)}). The best trained model, ${trained.label}, scores ${fixed(trained.mae)}.`
                : `The best trained model, ${trained.label} (MAE ${fixed(trained.mae)}), beats the ${reference.label} baseline (${fixed(reference.mae)}).`}{" "}
              Protocol models score {maeRange(aomi, PROTOCOL_KEYS)}.
            </Note>
          )}
        </div>
      </Panel>
      {pumpRun && (
        <Panel title={`Pumps and bottles outside NCEI, ${count(pumpRun.samples)} samples`}>
          <div className="mb-2 space-y-1.5">
            <div className="text-[11px] text-slate-400">Assumed depth of compilation pumps</div>
            <Segmented
              label="Assumed compilation pump depth"
              options={external.pumpAndBottle.map((run, index) => ({
                value: index,
                label: `${run.pumpDepthM} m`,
              }))}
              value={depthIndex}
              onChange={setDepthIndex}
            />
          </div>
          <ScoreBars scores={pumpRun.scores} />
          <div className="mt-2">
            <Note>
              {meshBeatsAllDepths
                ? `Models that see mesh size (MAE ${maeRange(pumpRun.scores, MESH_AWARE_KEYS)}) beat family constants (${maeRange(pumpRun.scores, REFERENCE_KEYS)}) and location and time (${fixed(pumpRun.scores.find((s) => s.key === "locationTime")?.mae ?? Number.NaN, 2)}) at every assumed depth`
                : "Mesh-aware models do not beat family constants at every assumed depth"}
              {currentPumpWinner
                ? `, with ${currentPumpWinner.label} leading at ${pumpRun.pumpDepthM} m (MAE ${fixed(currentPumpWinner.mae)}).`
                : "."}
              {depthWinners.size > 1 ? " The winning model changes with the depth assumption." : ""}
            </Note>
          </div>
        </Panel>
      )}
    </>
  );
}

export function SplitsContext() {
  const view = useWorkbench((state) => state.split.view);
  return (
    <>
      {view === "external" ? <ExternalScores /> : <SplitScores />}
      <BenchmarkChart />
    </>
  );
}

export function SplitsDock() {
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
    <div className="glass rounded-2xl px-4 py-3">
      <CategoryLegend items={items} />
    </div>
  );
}
