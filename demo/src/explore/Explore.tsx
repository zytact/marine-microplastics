import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, X } from "lucide-react";
import type { Field } from "../geo";
import { AuditChapter } from "./Audit";
import { loadExplore, type ExploreData } from "./data";
import { DriftChapter, ExperimentsChapter } from "./Drift";
import type { Cue } from "./ui";
import { FindingsChapter } from "./Findings";
import { LabChapter } from "./Lab";
import "./explore.css";

const tour = [
  { chapter: "drift", title: "One global ocean", text: "A one-degree grid of annual-mean surface currents from the Global Drifter Program." },
  { chapter: "drift", title: "Release the particles", text: "Each five-day step moves every particle with the current and adds a little random spread.", cue: "drift:release" },
  { chapter: "drift", title: "Five years of drift", text: "The live heatmap shows particles collecting in the North Atlantic gyre.", cue: "drift:heat" },
  { chapter: "experiments", title: "Change one thing", text: "Same release, same seed. Globe B turns off random spread.", cue: "experiments:play" },
  { chapter: "lab", title: "Inside Two-part Physics", text: "Stage 1 estimates detection. Stage 2 estimates the level if detected. Only surface nets get a drift offset.", cue: "lab:explain" },
  { chapter: "audit", title: "Check a real sample", text: "A NOAA measurement next to a prediction from a model that never trained on its study.", cue: "audit:sample" },
  { chapter: "audit", title: "Why units matter", text: "Two studies are stored a million times too low. Without the fix, every study-grouped score is negative.", cue: "audit:archive" },
  { chapter: "findings", title: "What improved", text: "On detected samples Two-part Physics reaches R² 0.815.", cue: "findings:concentration" },
  { chapter: "findings", title: "What didn't", text: "The detection classifier still loses to always predicting detected.", cue: "findings:detection" },
] as const;

function Tour({ step, move, paused, setPaused }: { step: number; move: (n: number) => void; paused: boolean; setPaused: (p: boolean) => void }) {
  const chapter = tour[step];
  return (
    <div className="tour" role="region" aria-label="Guided tour">
      <div key={step} className="tour-text" aria-live="polite">
        <small>
          {step + 1} / {tour.length}
        </small>
        <strong>{chapter.title}</strong>
        <span>{chapter.text}</span>
      </div>
      <div className="tour-controls">
        <button aria-label="Previous chapter" disabled={!step} onClick={() => move(step - 1)}>
          <ChevronLeft size={18} />
        </button>
        <button aria-label={paused ? "Resume tour" : "Pause tour"} onClick={() => setPaused(!paused)}>
          {paused ? <Play size={17} /> : <Pause size={17} />}
        </button>
        <button aria-label="Next chapter" disabled={step === tour.length - 1} onClick={() => move(step + 1)}>
          <ChevronRight size={18} />
        </button>
        <button aria-label="End tour" onClick={() => move(-1)}>
          <X size={18} />
        </button>
      </div>
      <i className="tour-progress" style={{ animationPlayState: paused ? "paused" : "running" }} key={"p" + step} />
    </div>
  );
}

export default function Explore({ field }: { field: Field }) {
  const [data, setData] = useState<ExploreData | null>(null);
  const [failed, setFailed] = useState(false);
  const [active, setActive] = useState("drift");
  const [step, setStep] = useState(-1);
  const [paused, setPaused] = useState(false);
  const [cue, setCue] = useState<Cue | null>(null);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    loadExplore().then(setData, () => setFailed(true));
  }, []);

  useEffect(() => {
    if (!data) return;
    const chapters = root.current!.querySelectorAll<HTMLElement>("[data-chapter]");
    const reveal = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) if (entry.isIntersecting) entry.target.classList.add("shown");
      },
      { threshold: 0.12 },
    );
    const focus = new IntersectionObserver(
      (entries) => {
        for (const entry of entries)
          if (entry.isIntersecting) setActive((entry.target as HTMLElement).dataset.chapter!);
      },
      { rootMargin: "-45% 0px -45% 0px" },
    );
    chapters.forEach((c) => {
      reveal.observe(c);
      focus.observe(c);
    });
    return () => {
      reveal.disconnect();
      focus.disconnect();
    };
  }, [data]);

  function move(next: number) {
    setStep(next);
    if (next < 0) return;
    const chapter = tour[next];
    document.getElementById(chapter.chapter)?.scrollIntoView({ behavior: "smooth", block: "start" });
    if ("cue" in chapter) setCue({ name: chapter.cue, at: performance.now() });
  }

  useEffect(() => {
    if (step < 0 || paused || step === tour.length - 1) return;
    const timer = setTimeout(() => move(step + 1), 9000);
    return () => clearTimeout(timer);
  }, [step, paused]);

  useEffect(() => {
    if (step < 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") move(Math.min(tour.length - 1, step + 1));
      else if (e.key === "ArrowLeft") move(Math.max(0, step - 1));
      else if (e.key === "Escape") move(-1);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [step]);

  if (failed) return <p className="loading">Couldn’t load the explore data. Reload to try again.</p>;
  if (!data) return <p className="loading">Loading 16,988 samples…</p>;
  return (
    <div className={"explore" + (step >= 0 ? " touring" : "")} ref={root}>
      <section className="intro">
        <span className="eyebrow">Explore</span>
        <h1>Behind the prediction</h1>
        <p>
          Five extra views for when someone asks how the drift term works, what the detection model
          does, or how the models compare. Scroll through them, or take the guided tour.
        </p>
        <div className="intro-actions">
          <button className="primary" onClick={() => move(0)}>
            <span>
              <Play size={18} fill="currentColor" />
            </span>
            Start the tour
          </button>
          <nav className="contents" aria-label="Sections">
            {[
              ["drift", "Ocean drift"],
              ["experiments", "Experiments"],
              ["lab", "Model lab"],
              ["audit", "Sample audit"],
              ["findings", "Findings"],
            ].map(([id, label], i) => (
              <a key={id} href={"#" + id} aria-current={active === id ? "true" : undefined}>
                <small>0{i + 1}</small>
                {label}
              </a>
            ))}
          </nav>
        </div>
      </section>
      <DriftChapter field={field} active={active === "drift"} cue={cue} />
      <ExperimentsChapter field={field} cue={cue} />
      <LabChapter field={field} model={data.model} cue={cue} />
      <AuditChapter field={field} audit={data.audit} cue={cue} />
      <FindingsChapter audit={data.audit} cue={cue} />
      <footer className="credits">
        Sources: NOAA NCEI Marine Microplastics. Global Drifter Program v3.10 annual means, resampled
        to 1°. Natural Earth relief. External results are aggregates only.
      </footer>
      {step >= 0 && <Tour step={step} move={move} paused={paused} setPaused={setPaused} />}
    </div>
  );
}
