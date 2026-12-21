import { useEffect, useState } from "react";
import { Globe } from "./Globe";
import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from "lucide-react";
import type { Bundle, Prediction, Sample, Tree } from "./model";

export function number(value: number) {
  return value.toLocaleString("en-US", { maximumSignificantDigits: 4 });
}

function question(bundle: Bundle, feature: number, threshold: number) {
  const name = bundle.names[bundle.protocol[feature]];
  if (name === "log_mesh")
    return {
      label: "Mesh size",
      test: "≤ " + number(1000 * 10 ** threshold) + " µm",
      left: "Yes",
      right: "No",
    };
  if (name === "log_depth")
    return {
      label: "Depth",
      test: "≤ " + number(threshold < 1e-12 ? 0 : Math.expm1(threshold)) + " m",
      left: "Yes",
      right: "No",
    };
  const method = name.replace("method_family_", "");
  return {
    label: "Method",
    test: method[0].toUpperCase() + method.slice(1) + "?",
    left: "No",
    right: "Yes",
  };
}

function Diagram({ bundle, index, path }: { bundle: Bundle; index: number; path: string | null }) {
  function draw(tree: Tree, key: string, x: number, y: number, span: number): React.ReactNode {
    const active = path?.startsWith(key);
    const state = active ? "picked" : path === null ? "" : "muted";
    if (typeof tree === "number") {
      return (
        <g className={"leaf " + state} transform={`translate(${x} ${y})`}>
          <rect x="-42" y="-18" width="84" height="36" rx="18" />
          <text y="5">
            {tree > 0 ? "+" : ""}
            {tree.toFixed(4)}
          </text>
        </g>
      );
    }
    const q = question(bundle, tree[0], tree[1]);
    return (
      <g>
        {(["L", "R"] as const).map((side) => {
          const left = side === "L";
          const childKey = key + side;
          const dx = left ? -span : span;
          const selected = path?.startsWith(childKey);
          const child = left ? tree[2] : tree[3];
          const end = y + 116;
          const mid = y + 59;
          return (
            <g key={side}>
              <path
                className={selected ? "route" : "branch"}
                pathLength="1"
                d={`M${x},${y} C${x},${y + 84} ${x + dx},${end - 84} ${x + dx},${end}`}
              />
              <g
                className={selected ? "answer chosen" : "answer"}
                transform={`translate(${x + dx / 2} ${mid})`}
              >
                <rect x="-19" y="-12" width="38" height="24" rx="12" />
                <text y="5">{left ? q.left : q.right}</text>
              </g>
              {draw(child, childKey, x + dx, end, span / 2)}
            </g>
          );
        })}
        <g className={"split " + state} transform={`translate(${x} ${y})`}>
          <rect x="-79" y="-32" width="158" height="64" rx="12" />
          <text y="-7">{q.label}</text>
          <text y="17">{q.test}</text>
        </g>
      </g>
    );
  }
  return (
    <svg
      className="diagram"
      viewBox="0 0 760 424"
      role="img"
      aria-label={"Physics decision tree " + (index + 1)}
    >
      {draw(bundle.physics[index], "", 380, 40, 190)}
    </svg>
  );
}

type SceneProps = {
  bundle: Bundle;
  samples: Sample[];
  index: number;
  select: (i: number) => void;
  field: Float32Array;
  result: Prediction | null;
  finished: boolean;
  revealed: boolean;
  onFinish: () => void;
  onReplay: () => void;
};

function Curve({
  result,
  cursor,
  finished,
  measured,
}: {
  result: Prediction;
  cursor: number;
  finished: boolean;
  measured?: number;
}) {
  const values = result.steps.map((s) => 10 ** s.score);
  const final = result.estimates[2];
  const upper = Math.max(final, measured ?? 0, ...values) * 1.08;
  const y = (v: number) => 88 - (v / upper) * 84;
  const x = (i: number) => 4 + (560 * i) / (values.length - 1);
  const points = values
    .slice(0, cursor)
    .map((v, i) => x(i) + "," + y(v))
    .join(" ");
  const end = values.length - 1;
  return (
    <svg
      className="curve"
      role="img"
      aria-label="Physics concentration in pieces per cubic metre after each tree"
      viewBox="0 0 600 94"
      preserveAspectRatio="none"
    >
      {[8, 48, 88].map((h) => (
        <line key={h} x1="4" x2="596" y1={h} y2={h} stroke="var(--line)" strokeDasharray="3 5" />
      ))}
      {measured !== undefined && (
        <line
          x1="4"
          x2="596"
          y1={y(measured)}
          y2={y(measured)}
          stroke="var(--mark)"
          strokeWidth="1.8"
          strokeDasharray="6 4"
        />
      )}
      {cursor > 0 && (
        <>
          <polygon
            points={"4,88 " + points + " " + x(cursor - 1) + ",88"}
            fill="currentColor"
            opacity=".1"
          />
          <polyline
            points={points}
            fill="none"
            stroke="currentColor"
            strokeWidth="2.8"
            strokeLinejoin="round"
          />
          {finished && (
            <path
              d={`M564 ${y(values[end])} L594 ${y(final)}`}
              stroke="var(--mark)"
              strokeWidth="3"
              strokeDasharray="4 2"
            />
          )}
          <circle
            cx={finished ? 594 : x(cursor - 1)}
            cy={y(finished ? final : values[cursor - 1])}
            r="4.5"
            fill={finished ? "var(--mark)" : "currentColor"}
          />
        </>
      )}
    </svg>
  );
}

export function Trace({
  bundle,
  samples,
  index,
  select,
  field,
  result,
  finished,
  revealed,
  onFinish,
  onReplay,
}: SceneProps) {
  const [frame, setFrame] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [paused, setPaused] = useState(false);
  const [override, setOverride] = useState<"tree" | "earth" | null>(null);
  const sample = samples[index];
  const count = bundle.physics.length;
  const playing = !!result && !finished;
  const intro = result?.steps[0].path.length ?? 0;
  const cursor = finished ? count : Math.max(0, Math.min(count, frame - intro));
  const tree = Math.max(0, Math.min(count - 1, frame - intro - 1));
  const step = result?.steps[tree];
  const show = override ?? (playing ? "tree" : "earth");
  const net = sample.family === "surface net";
  const amount = finished ? result?.estimates[2] : cursor && step ? 10 ** step.score : null;

  useEffect(() => {
    if (!result) {
      setFrame(0);
      setPaused(false);
      setOverride(null);
    }
  }, [result, sample]);
  useEffect(() => {
    if (!playing || paused) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches || frame > count + intro) {
      setOverride(null);
      setFrame(count + intro);
      onFinish();
      return;
    }
    const delay =
      frame <= intro ? 570 : frame === intro + 1 ? 640 : frame === count + intro ? 480 : 45;
    const timer = setTimeout(() => setFrame((n) => n + 1), delay / speed);
    return () => clearTimeout(timer);
  }, [playing, paused, frame, intro, count, speed, onFinish]);
  useEffect(() => {
    if (finished) {
      setFrame(count + intro);
      setOverride(null);
    }
  }, [finished, count, intro]);
  function inspect(n: number) {
    setFrame(n + intro + 1);
    setPaused(true);
    setOverride("tree");
  }
  const path = step ? (frame <= intro ? step.path.slice(0, frame) : step.path) : null;
  const displayAmount = amount == null ? null : number(amount);
  return (
    <div className={`stage ${show} ${result ? "active" : "idle"}`}>
      <div className="tabs">
        <button aria-pressed={show === "earth"} onClick={() => setOverride("earth")}>
          Globe
        </button>
        <button aria-pressed={show === "tree"} onClick={() => setOverride("tree")}>
          Decision trees
        </button>
      </div>
      <Globe
        samples={samples}
        field={field}
        index={index}
        select={select}
        value={displayAmount}
        actual={revealed ? number(sample.conc) : null}
      />
      <section className="tree-pane">
        <div className="trace-title">
          <h2>Physics model</h2>
          <div className="browse">
            {result && (
              <button
                aria-label="Previous tree"
                disabled={tree === 0}
                onClick={() => inspect(tree - 1)}
              >
                <ChevronLeft size={17} />
              </button>
            )}
            Tree {tree + 1} of {count}
            {result && (
              <button
                aria-label="Next tree"
                disabled={tree === count - 1}
                onClick={() => inspect(tree + 1)}
              >
                <ChevronRight size={17} />
              </button>
            )}
          </div>
        </div>
        <Diagram bundle={bundle} index={tree} path={path} />
        {result && (
          <input
            className="scrub"
            type="range"
            min={1}
            max={count}
            value={tree + 1}
            aria-label="Inspect tree"
            onChange={(e) => inspect(e.target.valueAsNumber - 1)}
          />
        )}
      </section>
      <section className="plot">
        <div className="plot-head">
          <strong>{result ? "Physics estimate" : net ? "Surface drift" : "Sampling method"}</strong>
          {result ? (
            <div className="playback">
              {playing && (
                <button onClick={() => setPaused(!paused)} aria-label={paused ? "Resume" : "Pause"}>
                  {paused ? <Play size={17} /> : <Pause size={17} />}
                </button>
              )}
              {finished && (
                <button
                  aria-label="Replay decisions"
                  onClick={() => {
                    setFrame(0);
                    setPaused(false);
                    setOverride(null);
                    onReplay();
                  }}
                >
                  <RotateCcw size={16} />
                  Replay
                </button>
              )}
              <select
                aria-label="Playback speed"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                {[0.25, 0.5, 1, 2, 4].map((n) => (
                  <option key={n} value={n}>
                    {n}×
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <span>
              {net ? "Low" : "No drift adjustment"}
              {net && (
                <>
                  <i className="scale" />
                  High
                </>
              )}
            </span>
          )}
        </div>
        {result ? (
          <>
            <Curve
              result={result}
              cursor={cursor}
              finished={finished}
              measured={revealed ? sample.conc : undefined}
            />
            <div className="plot-foot">
              <span>
                {finished
                  ? net
                    ? "Drift × " + number(10 ** result.drift)
                    : "No drift adjustment"
                  : "Tree " + (tree + 1) + " of " + count}
              </span>
              <b>{displayAmount ?? "…"} pieces/m³</b>
            </div>
          </>
        ) : (
          <p>
            {net
              ? "Moving lines follow ocean currents. Orange shows where particles accumulate."
              : "Only surface nets use the drift field."}
          </p>
        )}
      </section>
    </div>
  );
}
