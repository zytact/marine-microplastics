import type { ReactNode } from "react";
import { LocateFixed, Minus, Pause, Play, Plus } from "lucide-react";
import { steps, stepsPerYear } from "./simulation";
import type { Sphere } from "./sphere";

export type Cue = { name: string; at: number };

export const percent = (n: number) => (n * 100).toFixed(1) + "%";

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: readonly (readonly [T, string])[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button key={key} aria-pressed={value === key} onClick={() => onChange(key)}>
          {text}
        </button>
      ))}
    </div>
  );
}

export function Chip({
  on,
  onClick,
  children,
}: {
  on: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button className="chip" aria-pressed={on} onClick={onClick}>
      <i />
      {children}
    </button>
  );
}

export function Switch({
  on,
  onClick,
  children,
}: {
  on: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button className="switch" role="switch" aria-checked={on} onClick={onClick}>
      <i />
      {children}
    </button>
  );
}

export function Chapter({
  id,
  number,
  title,
  lede,
  copy,
  view,
  wide,
}: {
  id: string;
  number: string;
  title: string;
  lede: string;
  copy: ReactNode;
  view: ReactNode;
  wide?: boolean;
}) {
  return (
    <section id={id} className={"chapter" + (wide ? " wide" : "")} data-chapter={id}>
      <div className="copy">
        <span className="eyebrow">{number}</span>
        <h2>{title}</h2>
        <p className="lede">{lede}</p>
        {copy}
      </div>
      <div className="view">{view}</div>
    </section>
  );
}

export function Timeline({
  time,
  ready,
  playing,
  play,
  seek,
}: {
  time: number;
  ready: number;
  playing: boolean;
  play: (on: boolean) => void;
  seek: (t: number) => void;
}) {
  const day = Math.round(time) * 5;
  return (
    <div className="timeline">
      <button
        className="round"
        aria-label={playing ? "Pause drift" : "Play drift"}
        onClick={() => play(!playing)}
        disabled={!ready}
      >
        {playing ? <Pause size={18} /> : <Play size={18} fill="currentColor" />}
      </button>
      <div className="scrubber">
        <div className="buffer" style={{ width: (100 * Math.min(ready, steps + 1)) / (steps + 1) + "%" }} />
        <input
          type="range"
          min={0}
          max={steps}
          step={1}
          value={Math.round(time)}
          aria-label="Simulation step"
          onChange={(e) => {
            play(false);
            seek(Math.min(ready - 1, e.target.valueAsNumber));
          }}
        />
        <div className="ticks" aria-hidden="true">
          {Array.from({ length: 6 }, (_, i) => (
            <span key={i} style={{ left: (100 * i * stepsPerYear) / steps + "%" }}>
              {i ? "Year " + i : "Release"}
            </span>
          ))}
        </div>
      </div>
      <span className="clock">
        Day {day.toLocaleString("en-US")}
        <small>Year {(day / 365).toFixed(1)}</small>
      </span>
    </div>
  );
}

export function MapTools({ sphere }: { sphere: Sphere | null }) {
  return (
    <div className="map-tools">
      <button aria-label="Zoom in" onClick={() => sphere?.scale(0.3)}>
        <Plus size={17} />
      </button>
      <button aria-label="Zoom out" onClick={() => sphere?.scale(-0.3)}>
        <Minus size={17} />
      </button>
      <button aria-label="Reset view" onClick={() => sphere?.reset()}>
        <LocateFixed size={17} />
      </button>
    </div>
  );
}
