import { useEffect, useRef, useState } from "react";
import type { Audit } from "./data";
import type { Cue } from "./ui";
import { Chapter, Segmented } from "./ui";

type Row = readonly [name: string, value: number];
type View = {
  title: string;
  intro: string;
  metric: string;
  scope: string;
  lower?: boolean;
  rows: readonly Row[];
  note: string;
  aside?: { title: string; body: string };
};

const concentration = {
  r2: [0.815, 0.798, 0.723, 0.708, 0.493],
  mae: [0.633, 0.665, 0.805, 0.731, 0.98],
  nll: [1.519, 1.559, 1.691, 1.714, 2.005],
};
const concentrationNames = [
  "Two-part Physics",
  "Two-part constrained",
  "Tobit Physics",
  "Two-part LightGBM",
  "Baseline LightGBM",
];
type Metric = keyof typeof concentration;

const views = {
  concentration: {
    title: "Two-part Physics leads on detected samples",
    intro:
      "The model splits the question in two. Will the sampler find plastic, and if it does, how much? Modelling the zeros separately does most of the work.",
    metric: "R² · log₁₀ concentration",
    scope: "12,030 positive samples · unseen studies · mean of ten assignments",
    rows: [],
    note: "Separating non-detections raised the baseline from 0.493 to 0.708. The protocol constraints raised it to 0.798 and the drift term to 0.815.",
  },
  detection: {
    title: "Predicting detection is still hard",
    intro:
      "Stage 1 guesses whether a sample holds any detectable plastic. About seven in ten samples do, so always saying yes is a strong rule.",
    metric: "Accuracy at a 0.5 threshold",
    scope: "All 16,988 samples · unseen studies",
    rows: [
      ["Always predict detected", 0.708],
      ["Two-part Physics classifier", 0.621],
    ],
    note: "Always predicting detection also wins on F1, 0.829 against 0.721. The 0.815 comes from the level model, not the classifier.",
    aside: {
      title: "Can it at least rank samples?",
      body: "Pooled AUC is 0.630, but scored within each held-out fold it is only 0.532. Most of the pooled value comes from detection rates differing between folds.",
    },
  },
  transfer: {
    title: "A familiar cruise is an easier test",
    intro:
      "Random splits put samples from the same cruise on both sides. Holding out whole studies removes that shortcut, and the score drops by about 0.31.",
    metric: "R² · log₁₀(c + 0.001)",
    scope: "All samples, zeros included · mean of ten assignments",
    rows: [
      ["LightGBM · random folds", 0.761],
      ["LightGBM · unseen studies", 0.456],
      ["Constrained protocol · unseen studies", 0.543],
      ["Within-Between Physics · unseen studies", 0.552],
    ],
    note: "These all-sample scores use a different target from the detected-only scores, so the two sets can't be compared directly.",
    aside: {
      title: "What does drift add?",
      body: "The drift term adds 0.009 over the constrained model. A bootstrap over the 72 studies can't separate that gain from zero, and it vanishes without the disputed studies.",
    },
  },
  external: {
    title: "The advantage didn't carry over to new nets",
    intro:
      "An outside test covered 3,044 samples from 39 groups that NOAA doesn't hold. On surface nets, a plain average beat every trained model.",
    metric: "MAE · log₁₀ concentration",
    lower: true,
    scope: "2,429 AOMI surface-net samples · 26 groups",
    rows: [
      ["Mean of NOAA net studies", 0.754],
      ["Baseline LightGBM", 0.92],
      ["Protocol models", 1.44],
    ],
    note: "The constrained protocol and Physics models scored 1.44 to 1.49, the worst here, because among nets mesh size mostly identifies which large study used it.",
    aside: {
      title: "Pumps and bottles differed",
      body: "On 571 outside pump and bottle samples, models that see mesh size beat sampler-family constants. Which one wins depends on the depth assumed where a source gives none.",
    },
  },
} satisfies Record<string, View>;
type ViewName = keyof typeof views;

function Scatter({ audit }: { audit: Audit }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = canvas.current!;
    const draw = () => {
      const width = c.clientWidth,
        height = (width * 420) / 640;
      const ratio = Math.min(2, devicePixelRatio);
      c.width = width * ratio;
      c.height = height * ratio;
      const g = c.getContext("2d")!;
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      const lo = -4,
        hi = 7,
        left = 44,
        bottom = height - 34;
      const x = (v: number) => left + ((v - lo) / (hi - lo)) * (width - left - 16);
      const y = (v: number) => bottom - ((v - lo) / (hi - lo)) * (bottom - 14);
      g.font = "13px 'Public Sans Variable', sans-serif";
      g.fillStyle = "#486381";
      g.strokeStyle = "#dde7f3";
      for (let k = lo; k <= hi; k += 2) {
        g.beginPath();
        g.moveTo(left, y(k));
        g.lineTo(width - 16, y(k));
        g.moveTo(x(k), 14);
        g.lineTo(x(k), bottom);
        g.stroke();
        g.fillText(String(k), x(k) - 4, bottom + 22);
        g.fillText(String(k), left - 22, y(k) + 4);
      }
      g.fillStyle = "rgba(19,77,182,.14)";
      audit.conc.forEach((conc, i) => {
        if (conc <= 0) return;
        g.fillRect(x(Math.log10(conc)) - 1.5, y(Math.log10(audit.conditional[i])) - 1.5, 3, 3);
      });
      g.strokeStyle = "#d13f25";
      g.lineWidth = 1.6;
      g.setLineDash([6, 5]);
      g.beginPath();
      g.moveTo(x(lo), y(lo));
      g.lineTo(x(hi), y(hi));
      g.stroke();
    };
    const observer = new ResizeObserver(draw);
    observer.observe(c);
    return () => observer.disconnect();
  }, [audit]);
  return (
    <figure className="scatter">
      <figcaption>
        <strong>Measured against predicted</strong>
        <small>Two-part Physics · held-out studies · one fold assignment</small>
      </figcaption>
      <canvas
        ref={canvas}
        role="img"
        aria-label="Scatter of measured against predicted log concentration"
      />
      <small>
        Measured (across) and predicted (up), log₁₀ pieces/m³. The dashed line is perfect agreement.
      </small>
    </figure>
  );
}

export function FindingsChapter({ audit, cue }: { audit: Audit; cue: Cue | null }) {
  const [name, setName] = useState<ViewName>("concentration");
  const [metric, setMetric] = useState<Metric>("r2");
  const view: View = views[name];
  const lower = name === "concentration" ? metric !== "r2" : Boolean(view.lower);
  const rows: readonly Row[] =
    name === "concentration"
      ? concentrationNames.map((n, i) => [n, concentration[metric][i]] as const)
      : view.rows;
  const top = Math.max(...rows.map(([, v]) => v));
  const best = lower ? Math.min(...rows.map(([, v]) => v)) : top;

  useEffect(() => {
    if (cue?.name === "findings:detection") setName("detection");
    if (cue?.name === "findings:concentration") setName("concentration");
  }, [cue]);

  return (
    <Chapter
      id="findings"
      number="05 · Findings"
      title={view.title}
      lede={view.intro}
      copy={
        <>
          <Segmented
            label="Result"
            value={name}
            onChange={(n) => {
              setName(n);
              setMetric("r2");
            }}
            options={[
              ["concentration", "Concentration"],
              ["detection", "Detection"],
              ["transfer", "Study transfer"],
              ["external", "External test"],
            ]}
          />
          {name === "concentration" && (
            <Segmented
              label="Metric"
              value={metric}
              onChange={setMetric}
              options={[
                ["r2", "R²"],
                ["mae", "MAE"],
                ["nll", "Joint NLL"],
              ]}
            />
          )}
          <div className="bars">
            <h3>
              {name === "concentration"
                ? { r2: "R² · log₁₀ concentration", mae: "MAE · log₁₀ concentration", nll: "Joint negative log-likelihood" }[metric]
                : view.metric}
              <small>{lower ? "Lower is better" : "Higher is better"}</small>
            </h3>
            <small>
              {name === "concentration" && metric === "nll"
                ? "All 16,988 samples · detection and level together"
                : view.scope}
            </small>
            {rows.map(([label, value]) => (
              <div className={"bar" + (value === best ? " best" : "")} key={label}>
                <span>
                  {label}
                  <b>{value.toFixed(3)}</b>
                </span>
                <i>
                  <b style={{ width: (100 * value) / (top * 1.04) + "%" }} />
                </i>
              </div>
            ))}
          </div>
          <p className="note">
            {name === "concentration" && metric === "mae"
              ? "Two-part Physics is off by a factor of 4.3 on a typical detected sample. Only 1.3% of its predictions miss by more than 100×, against 12.6% for the baseline."
              : name === "concentration" && metric === "nll"
                ? "Two-part Physics has the lowest joint loss. That doesn't make it the best at detection, as the next tab shows."
                : view.note}
          </p>
        </>
      }
      view={
        name === "concentration" ? (
          <Scatter audit={audit} />
        ) : (
          <div className="aside-card">
            <h3>{view.aside?.title}</h3>
            <p>{view.aside?.body}</p>
          </div>
        )
      }
    />
  );
}
