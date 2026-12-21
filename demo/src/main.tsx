import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  ArrowRight,
  Compass,
  Crosshair,
  ChartNoAxesColumn,
  ChevronLeft,
  ChevronRight,
  Eye,
  Layers3,
  MapPin,
  Maximize,
  Minimize,
  Network,
  Play,
  Shuffle,
  SkipForward,
  X,
} from "lucide-react";
import { predict, type Bundle, type Sample } from "./model";
import { Trace, number } from "./Trace";
import "@fontsource-variable/newsreader/wght.css";
import "@fontsource-variable/newsreader/wght-italic.css";
import "@fontsource-variable/public-sans/wght.css";
import "./style.css";

const models = [
  {
    name: "Baseline",
    icon: Network,
    score: "0.708",
    mae: "0.731",
    largeMiss: "5.0%",
    detail: "500 trees use location, month, year, sampling method, mesh size and depth.",
  },
  {
    name: "Constrained protocol",
    icon: Layers3,
    score: "0.798",
    mae: "0.665",
    largeMiss: "1.8%",
    detail:
      "150 shallow trees use method, mesh size and depth. With other inputs fixed, a coarser mesh cannot raise the estimate.",
  },
  {
    name: "Within-Between Physics",
    icon: Activity,
    score: "0.815",
    mae: "0.633",
    largeMiss: "1.3%",
    detail:
      "150 constrained trees account for the sampling method, mesh and depth. For surface nets, the model also adjusts for particle drift learned within studies.",
  },
];
function coordinate(value: number, positive: string, negative: string) {
  return Math.abs(value).toFixed(4) + "° " + (value >= 0 ? positive : negative);
}
function ModelScores() {
  return (
    <>
      <p>
        All three models use LightGBM regression to estimate concentration after detection. Each
        study was held out in full when its samples were scored.
      </p>
      <div className="score-head" aria-hidden="true">
        <span>Model and inputs</span>
        <span>R² ↑</span>
        <span>MAE ↓</span>
        <span>Off by &gt;100× ↓</span>
      </div>
      {models.map(({ name, icon: Icon, detail, score, mae, largeMiss }) => (
        <section className="score" key={name}>
          <div>
            <h3>
              <Icon size={19} />
              {name}
            </h3>
            <p>{detail}</p>
          </div>
          <div>
            <small>R²</small>
            <b>{score}</b>
          </div>
          <div>
            <small>MAE</small>
            <b>{mae}</b>
          </div>
          <div>
            <small>Off by &gt;100×</small>
            <b>{largeMiss}</b>
          </div>
        </section>
      ))}
      <p>
        <strong>R²</strong> measures how much variation the model explains. Higher is better.{" "}
        <strong>MAE</strong> is the mean absolute error. Lower is better. Both use log₁₀
        concentration.
      </p>
      <p className="scope">
        Results cover all 12,030 positive measurements across ten five-fold evaluations. The 316
        selected demo examples are a subset.
      </p>
    </>
  );
}

type View = "predict" | "explore";
const Explore = lazy(() => import("./explore/Explore"));
const viewFromHash = (): View => (location.hash.startsWith("#explore") ? "explore" : "predict");

function Header({ view, setView }: { view: View; setView: (view: View) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [fullscreen, setFullscreen] = useState(false);
  useEffect(() => {
    const update = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);
  return (
    <header>
      <div className="brand">
        <svg
          width="39"
          height="36"
          viewBox="0 0 39 36"
          fill="none"
          stroke="currentColor"
          strokeWidth="3.4"
          strokeLinecap="round"
        >
          {[10, 18, 26].map((y) => (
            <path key={y} d={`M3 ${y} q8 -8 16 0 t16 0`} />
          ))}
        </svg>
        Pelagic
      </div>
      <span className="subtitle">Microplastic concentration</span>
      <div className="views" role="tablist" aria-label="View">
        <button role="tab" aria-selected={view === "predict"} onClick={() => setView("predict")}>
          <Crosshair size={15} />
          Predict
        </button>
        <button role="tab" aria-selected={view === "explore"} onClick={() => setView("explore")}>
          <Compass size={15} />
          Explore
        </button>
      </div>
      <nav>
        <button onClick={() => dialog.current?.showModal()}>
          <ChartNoAxesColumn size={17} />
          Model scores
        </button>
        {document.fullscreenEnabled && (
          <button
            aria-label="Toggle fullscreen"
            title="Toggle fullscreen"
            onClick={() =>
              fullscreen ? document.exitFullscreen() : document.documentElement.requestFullscreen()
            }
          >
            {fullscreen ? <Minimize size={18} /> : <Maximize size={18} />}
          </button>
        )}
      </nav>
      <dialog
        className="scores"
        ref={dialog}
        aria-labelledby="dialog-title"
        onClick={(e) => {
          if (e.target === dialog.current) dialog.current.close();
        }}
      >
        <article>
          <button className="close" aria-label="Close" onClick={() => dialog.current?.close()}>
            <X size={20} />
          </button>
          <h2 id="dialog-title">Model scores</h2>
          <ModelScores />
        </article>
      </dialog>
    </header>
  );
}

function App({
  samples,
  bundles,
  field,
}: {
  samples: Sample[];
  bundles: Bundle[];
  field: Float32Array;
}) {
  const [index, setIndex] = useState(0);
  const total = samples.length;
  const sample = samples[index];
  const bundle = bundles[sample.fold];
  const [result, setResult] = useState<ReturnType<typeof predict> | null>(null);
  const [finished, setFinished] = useState(false);
  const [revealed, setRevealed] = useState(false);
  const select = useCallback((i: number) => {
    setResult(null);
    setFinished(false);
    setRevealed(false);
    setIndex(i);
  }, []);
  const step = (n: number) => select((index + n + total) % total);
  const finish = useCallback(() => setFinished(true), []);
  const estimates = finished ? result?.estimates : undefined;
  const max = Math.max(...(estimates ?? [1]), revealed ? sample.conc : 0);
  const running = result && !finished;
  function advance() {
    if (!result) {
      setResult(predict(bundle, sample));
      if (matchMedia("(max-width:900px)").matches)
        document.querySelector(".stage")?.scrollIntoView({ block: "start" });
    } else if (!finished) finish();
    else if (!revealed) setRevealed(true);
    else {
      step(1);
      if (matchMedia("(max-width:900px)").matches) window.scrollTo(0, 0);
    }
  }
  const Action = running ? SkipForward : revealed ? ArrowRight : finished ? Eye : Play;
  return (
    <main className={result ? "started" : "ready"}>
        <Trace
          bundle={bundle}
          samples={samples}
          index={index}
          field={field}
          select={select}
          revealed={revealed}
          result={result}
          finished={finished}
          onFinish={finish}
          onReplay={() => {
            setFinished(false);
            setRevealed(false);
          }}
        />
        <aside>
          <section className="record">
            <div className="sample-nav">
              <span>Selected example #{String(sample.id).padStart(5, "0")}</span>
              <button aria-label="Previous sample" onClick={() => step(-1)}>
                <ChevronLeft size={18} />
              </button>
              <button aria-label="Next sample" onClick={() => step(1)}>
                <ChevronRight size={18} />
              </button>
              <button
                aria-label="Random sample"
                title="Random sample"
                onClick={() => step(1 + Math.floor(Math.random() * (total - 1)))}
              >
                <Shuffle size={16} />
              </button>
            </div>
            <h1>{sample.ocean}</h1>
            <div className="coords">
              <MapPin size={15} />
              {coordinate(sample.lat, "N", "S")} &nbsp; {coordinate(sample.lon, "E", "W")}
            </div>
            <div className="inputs">
              {(
                [
                  ["Date", sample.month],
                  ["Method", sample.family],
                  ["Mesh size", number(sample.mesh * 1000) + " µm"],
                  ["Depth", sample.depth === null ? "Unrecorded" : sample.depth + " m"],
                ] as const
              ).map(([label, value]) => (
                <div key={label}>
                  <small>{label}</small>
                  <strong>{value}</strong>
                </div>
              ))}
            </div>
          </section>
          <section className={revealed ? "revealed" : "predictions"} aria-live="polite">
            <div className="section-title">
              <h2>Model predictions</h2>
              <small>pieces/m³</small>
            </div>
            {models.map(({ name }, i) => {
              const value = estimates?.[i];
              return (
                <div key={name} className="result">
                  <div className="row">
                    {name}
                    <strong>{value === undefined ? "–" : number(value)}</strong>
                  </div>
                  <div className="track">
                    <div style={{ width: ((value ?? 0) / max) * 100 + "%" }} />
                    {revealed && <i style={{ left: (sample.conc / max) * 100 + "%" }} />}
                  </div>
                  {revealed && value !== undefined && (
                    <small>
                      {value === sample.conc
                        ? "Exact match"
                        : Math.abs(100 * (value / sample.conc - 1)).toFixed(1) +
                          "%" +
                          (value > sample.conc ? " above measurement" : " below measurement")}
                    </small>
                  )}
                </div>
              );
            })}
            <div className="actual">
              <span>Measured concentration</span>
              <b>{revealed ? number(sample.conc) : "Hidden"}</b>
            </div>
            <button className="primary" onClick={advance}>
              <span>
                <Action size={19} fill={finished ? "none" : "currentColor"} />
              </span>
              {running
                ? "Skip animation"
                : revealed
                  ? "Next sample"
                  : finished
                    ? "Reveal measurement"
                    : "Run prediction"}
            </button>
          </section>
        </aside>
    </main>
  );
}

function Shell(props: { samples: Sample[]; bundles: Bundle[]; field: Float32Array }) {
  const [view, setView] = useState<View>(viewFromHash);
  useEffect(() => {
    const update = () => setView(viewFromHash());
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return (
    <div>
      <Header
        view={view}
        setView={(next) => {
          history.replaceState(null, "", next === "explore" ? "#explore" : location.pathname);
          setView(next);
          window.scrollTo(0, 0);
        }}
      />
      <div hidden={view !== "predict"}>
        <App {...props} />
      </div>
      {view === "explore" && (
        <Suspense fallback={<p className="loading">Loading…</p>}>
          <Explore field={props.field} />
        </Suspense>
      )}
    </div>
  );
}

const root = createRoot(document.getElementById("root")!);
root.render(<p className="loading">Loading samples…</p>);
async function read<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(url);
  return response.json();
}
Promise.all([
  read<Sample[]>("/samples.json"),
  fetch("/currents.bin")
    .then((r) => r.arrayBuffer())
    .then((b) => {
      if (b.byteLength !== 360 * 180 * 4 * 4) throw new Error("Invalid current grid");
      return new Float32Array(b);
    }),
  Promise.all(Array.from({ length: 5 }, (_, i) => read<Bundle>("/fold-" + i + ".json"))),
])
  .then(([samples, field, bundles]) =>
    root.render(<Shell samples={samples} field={field} bundles={bundles} />),
  )
  .catch(() =>
    root.render(<p className="loading">Couldn’t load samples and models. Reload to try again.</p>),
  );
