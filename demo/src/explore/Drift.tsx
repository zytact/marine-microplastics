import { useEffect, useMemo, useState } from "react";
import { Crosshair, MapPin, RefreshCw, X } from "lucide-react";
import { cellCenter, greatCircleKm, nearestOcean, type Field } from "../geo";
import { decode, gyres, steps, stepsPerYear, type Release } from "./simulation";
import { useInView, usePlayback, useSimulation, useSphere, type Simulation } from "./hooks";
import type { Marker, Sphere } from "./sphere";
import { Chapter, Chip, MapTools, Segmented, Timeline, percent, type Cue } from "./ui";

const counts = [10000, 30000, 80000] as const;

function useParticles(
  sphere: Sphere | null,
  { frames }: Simulation,
  ready: number,
  time: number,
  groups: number,
  heat: boolean,
) {
  const step = Math.min(Math.floor(time), ready - 1);
  useEffect(() => {
    if (!sphere || step < 0) return;
    const next = Math.min(step + 1, ready - 1);
    sphere.setParticles(frames[step], frames[next], next === step ? 0 : time - step, groups);
  }, [sphere, frames, ready, time, step, groups]);
  useEffect(() => {
    if (sphere && heat && step >= 0) sphere.setHeat(frames[step]);
  }, [sphere, frames, heat, step]);
  return step;
}

function countNear(frame: Uint16Array, lat: number, lon: number, km: number) {
  let n = 0;
  for (let i = 0; i < frame.length / 2; i++) {
    const p = decode(frame, i);
    if (greatCircleKm(lat, lon, p.lat, p.lon) <= km) n++;
  }
  return n;
}

function nearestParticle(sphere: Sphere, frame: Uint16Array, x: number, y: number) {
  let best = 14,
    found = -1;
  for (let i = 0; i < frame.length / 2; i++) {
    const p = decode(frame, i);
    const s = sphere.screen(p.lat, p.lon);
    if (!s.visible) continue;
    const d = Math.hypot(s.x - x, s.y - y);
    if (d < best) {
      best = d;
      found = i;
    }
  }
  return found;
}

const tenDegreesKm = 6371 * ((10 * Math.PI) / 180);

export function DriftChapter({ field, active, cue }: { field: Field; active: boolean; cue: Cue | null }) {
  const [release, setRelease] = useState<Release>({ seed: 7, count: 30000, sources: [] });
  const { ref, seen } = useInView<HTMLDivElement>(0.2);
  const { simulation, ready } = useSimulation(field, seen ? release : null);
  const playback = usePlayback(ready);
  const [layers, setLayers] = useState({
    particles: true,
    heat: false,
    reference: false,
    currents: false,
    gyres: true,
  });
  const [gyre, setGyre] = useState<number | null>(null);
  const [tracked, setTracked] = useState<number | null>(null);
  const [spin, setSpin] = useState(false);
  const { host, sphere } = useSphere(field, {
    onPick: ({ x, y }) => {
      if (!sphere || step < 0) return;
      const found = nearestParticle(sphere, simulation.frames[step], x, y);
      if (found >= 0) setTracked(found);
    },
  });
  const step = useParticles(sphere, simulation, ready, playback.time, 0, layers.heat);

  useEffect(() => {
    if (!sphere) return;
    sphere.focus(24, -40, true);
  }, [sphere]);
  useEffect(() => {
    if (!sphere) return;
    sphere.setLayer("particles", layers.particles);
    sphere.setLayer("heat", layers.heat);
    sphere.setLayer("reference", layers.reference);
    sphere.setLayer("currents", layers.currents);
  }, [sphere, layers]);
  useEffect(() => sphere?.spin(spin), [sphere, spin]);

  const path = useMemo(() => {
    if (tracked === null || step < 0) return [];
    return simulation.frames.slice(0, step + 1).map((frame) => decode(frame, tracked));
  }, [simulation, tracked, step]);
  const distance = path.reduce(
    (sum, p, i) => (i ? sum + greatCircleKm(path[i - 1].lat, path[i - 1].lon, p.lat, p.lon) : 0),
    0,
  );
  useEffect(() => sphere?.setTrail(path), [sphere, path]);

  useEffect(() => {
    if (!sphere) return;
    const markers: Marker[] = layers.gyres
      ? gyres.map((g, i) => ({
          id: "gyre-" + i,
          lat: g.lat,
          lon: g.lon,
          kind: gyre === i ? "target" : "gyre",
          label: g.name,
        }))
      : [];
    if (path.length) {
      const last = path[path.length - 1];
      markers.push({ id: "tracer", lat: last.lat, lon: last.lon, kind: "pin" });
    }
    sphere.setMarkers(markers);
  }, [sphere, layers.gyres, gyre, path]);

  const local =
    gyre !== null && step >= 0
      ? countNear(simulation.frames[step], gyres[gyre].lat, gyres[gyre].lon, tenDegreesKm)
      : null;
  const share = step >= 0 ? simulation.shares[step] : 0;
  const restart = (next: Release) => {
    playback.play(false);
    playback.seek(0);
    setTracked(null);
    setRelease(next);
  };

  useEffect(() => {
    if (!active) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === " ") {
        e.preventDefault();
        playback.play(!playback.playing);
      } else if (e.key === "r") sphere?.reset();
      else if (e.key === "a") setSpin((s) => !s);
      else if (e.key === "h") setLayers((l) => ({ ...l, heat: !l.heat }));
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [active, playback, sphere]);

  useEffect(() => {
    if (!cue) return;
    if (cue.name === "drift:release") {
      setLayers((l) => ({ ...l, particles: true, heat: false }));
      playback.seek(0);
      playback.play(true);
    }
    if (cue.name === "drift:heat") {
      setLayers((l) => ({ ...l, heat: true, particles: false }));
      setGyre(0);
      sphere?.focus(gyres[0].lat, gyres[0].lon);
      playback.play(true);
    }
  }, [cue]);

  const toggle = (key: keyof typeof layers) => setLayers((l) => ({ ...l, [key]: !l[key] }));

  return (
    <Chapter
      id="drift"
      number="01 · Ocean drift"
      title="Where floating particles collect"
      lede={`${release.count.toLocaleString("en-US")} virtual particles start spread evenly over the ocean. Every five days the annual-mean currents move them, plus a little random spread. After five years they bunch up in the gyres.`}
      copy={
        <>
          <div className="stat">
            <small>In the densest tenth of ocean cells</small>
            <strong>{percent(share)}</strong>
            <div className="meter">
              <b style={{ width: percent(share) }} />
              <i style={{ left: "10%" }} title="An even spread puts 10% there" />
            </div>
            <small>An even spread would put about 10% there.</small>
          </div>
          <h3>Layers</h3>
          <div className="chips">
            <Chip on={layers.particles} onClick={() => toggle("particles")}>
              Particles
            </Chip>
            <Chip on={layers.heat} onClick={() => toggle("heat")}>
              Live heatmap
            </Chip>
            <Chip on={layers.reference} onClick={() => toggle("reference")}>
              Five-year density
            </Chip>
            <Chip on={layers.currents} onClick={() => toggle("currents")}>
              Currents
            </Chip>
            <Chip on={layers.gyres} onClick={() => toggle("gyres")}>
              Gyre markers
            </Chip>
          </div>
          <h3>Focus on a gyre</h3>
          <div className="gyres">
            {gyres.map((g, i) => (
              <button
                key={g.name}
                aria-pressed={gyre === i}
                onClick={() => {
                  setGyre(gyre === i ? null : i);
                  if (gyre !== i) sphere?.focus(g.lat, g.lon);
                }}
              >
                {g.name}
              </button>
            ))}
          </div>
          {local !== null && gyre !== null && (
            <p className="note">
              <b>{local.toLocaleString("en-US")}</b> particles sit within 10° of the{" "}
              {gyres[gyre].name} marker.
            </p>
          )}
          <h3>Trace one particle</h3>
          {tracked === null ? (
            <p className="note">
              <Crosshair size={15} /> Click a particle on the globe to follow its path.
            </p>
          ) : (
            <div className="tracer">
              <span>
                Particle #{(tracked + 1).toLocaleString("en-US")}
                <b>{Math.round(distance).toLocaleString("en-US")} km travelled</b>
              </span>
              <button aria-label="Clear tracer" onClick={() => setTracked(null)}>
                <X size={16} />
              </button>
            </div>
          )}
          <div className="controls">
            <label>
              Particles
              <select
                value={release.count}
                onChange={(e) => restart({ ...release, count: Number(e.target.value) })}
              >
                {counts.map((n) => (
                  <option key={n} value={n}>
                    {n.toLocaleString("en-US")}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="ghost"
              onClick={() => restart({ ...release, seed: Math.floor(Math.random() * 1e9) })}
            >
              <RefreshCw size={15} /> Reseed
            </button>
          </div>
          <p className="fine">
            Shortcuts: Space plays, R resets the view, A rotates, H toggles the heatmap. The particles
            are simulated, not measured plastic. The live heatmap smooths the current step into 1°
            cells. Five-year density is the fixed reference run the model uses.
          </p>
        </>
      }
      view={
        <div className="stage-view" ref={ref}>
          <div className="globe-frame">
            <div ref={host} className="space" />
            <MapTools sphere={sphere} />
            {layers.heat && (
              <div className="legend">
                Fewer <i className="ramp" /> More particles
              </div>
            )}
          </div>
          <Timeline
            time={playback.time}
            ready={ready}
            playing={playback.playing}
            play={playback.play}
            seek={playback.seek}
          />
        </div>
      }
    />
  );
}

const variants = {
  diffusion: "No diffusion",
  current: "Half-speed currents",
  uniform: "Uniform release",
  freeze: "Frozen after year 1",
} as const;
type Variant = keyof typeof variants;

const presets = [
  { name: "India", lat: 17, lon: 72 },
  { name: "Japan", lat: 34, lon: 143 },
  { name: "USA", lat: 34, lon: -76 },
] as const;

function variantOf(release: Release, variant: Variant): Release {
  if (variant === "diffusion") return { ...release, diffusion: 0 };
  if (variant === "current") return { ...release, current: 0.5 };
  if (variant === "uniform") return { ...release, sources: [] };
  return { ...release, freezeAfter: stepsPerYear };
}

function cellLabel(cell: number) {
  const { lat, lon } = cellCenter(cell);
  return `${Math.abs(lat)}°${lat >= 0 ? "N" : "S"} · ${Math.abs(lon)}°${lon >= 0 ? "E" : "W"}`;
}

export function ExperimentsChapter({ field, cue }: { field: Field; cue: Cue | null }) {
  const presetCells = useMemo(() => presets.map((p) => nearestOcean(field, p.lat, p.lon)), [field]);
  const [release, setRelease] = useState<Release>({
    seed: 11,
    count: 10000,
    sources: [presetCells[1]],
  });
  const [variant, setVariant] = useState<Variant>("diffusion");
  const [picking, setPicking] = useState(false);
  const [layers, setLayers] = useState({ particles: true, heat: false, currents: true });
  const { ref, seen } = useInView<HTMLDivElement>(0.2);
  const a = useSimulation(field, seen ? release : null);
  const b = useSimulation(field, seen ? variantOf(release, variant) : null);
  const ready = Math.min(a.ready, b.ready);
  const playback = usePlayback(ready);
  const groups = release.sources.length;

  const left = useSphere(field, {
    onRotate: (r) => right.sphere?.setRotation(r),
    onPick: ({ lat, lon }) => {
      if (!picking || release.sources.length >= 3) return;
      const cell = nearestOcean(field, lat, lon);
      if (!release.sources.includes(cell)) restart({ ...release, sources: [...release.sources, cell] });
      setPicking(false);
    },
  });
  const right = useSphere(field, { onRotate: (r) => left.sphere?.setRotation(r) });
  const stepA = useParticles(left.sphere, a.simulation, ready, playback.time, groups, layers.heat);
  useParticles(right.sphere, b.simulation, ready, playback.time, variant === "uniform" ? 0 : groups, layers.heat);

  useEffect(() => {
    for (const s of [left.sphere, right.sphere]) {
      if (!s) continue;
      s.setLayer("particles", layers.particles);
      s.setLayer("heat", layers.heat);
      s.setLayer("currents", layers.currents);
    }
  }, [left.sphere, right.sphere, layers]);
  useEffect(() => {
    if (left.sphere && right.sphere) {
      left.sphere.focus(30, 160, true);
      right.sphere.focus(30, 160, true);
    }
  }, [left.sphere, right.sphere]);
  useEffect(() => {
    const markers: Marker[] = release.sources.map((cell, i) => ({
      id: "source-" + i,
      ...cellCenter(cell),
      kind: "source",
      tone: i,
    }));
    left.sphere?.setMarkers(markers);
    right.sphere?.setMarkers(variant === "uniform" ? [] : markers);
  }, [left.sphere, right.sphere, release.sources, variant]);

  function restart(next: Release) {
    playback.play(false);
    playback.seek(0);
    setRelease(next);
  }

  useEffect(() => {
    if (cue?.name === "experiments:play") {
      setLayers({ particles: false, heat: true, currents: false });
      playback.seek(0);
      playback.play(true);
    }
  }, [cue]);

  const shareA = stepA >= 0 ? a.simulation.shares[stepA] : 0;
  const shareB = stepA >= 0 ? b.simulation.shares[stepA] : 0;
  const toggle = (key: keyof typeof layers) => setLayers((l) => ({ ...l, [key]: !l[key] }));

  return (
    <Chapter
      id="experiments"
      number="02 · Experiments"
      title="Change one thing, keep everything else"
      lede="Both globes release the same particles with the same random seed. Globe B changes one physical setting, so any difference between them comes from that setting alone."
      wide
      copy={
        <>
          <h3>Release sites</h3>
          <div className="gyres">
            {presets.map((p, i) => {
              const cell = presetCells[i];
              return (
                <button
                  key={p.name}
                  disabled={release.sources.length >= 3 || release.sources.includes(cell)}
                  onClick={() => restart({ ...release, sources: [...release.sources, cell] })}
                >
                  Off {p.name}
                </button>
              );
            })}
          </div>
          <div className="sources">
            {release.sources.map((cell, i) => (
              <div key={cell} className="source">
                <i style={{ background: ["#134db6", "#d13f25", "#0f7f72"][i] }} />
                <button
                  onClick={() => {
                    const { lat, lon } = cellCenter(cell);
                    left.sphere?.focus(lat, lon);
                  }}
                >
                  {cellLabel(cell)}
                </button>
                <button
                  aria-label={"Remove site " + (i + 1)}
                  onClick={() => {
                    const sources = release.sources.filter((s) => s !== cell);
                    if (!sources.length && variant === "uniform") setVariant("diffusion");
                    restart({ ...release, sources });
                  }}
                >
                  <X size={15} />
                </button>
              </div>
            ))}
            {!release.sources.length && <p className="note">No sites. Particles start evenly spread.</p>}
          </div>
          {release.sources.length < 3 && (
            <button
              className="ghost pick"
              aria-pressed={picking}
              onClick={() => {
                playback.play(false);
                setPicking(!picking);
              }}
            >
              <MapPin size={15} />
              {picking ? "Click the left globe · Cancel" : "Pick a site on the globe"}
            </button>
          )}
          <h3>Globe B changes</h3>
          <Segmented
            label="Comparison"
            value={variant}
            onChange={(v) => {
              playback.play(false);
              playback.seek(0);
              setVariant(v);
            }}
            options={(Object.keys(variants) as Variant[])
              .filter((v) => v !== "uniform" || release.sources.length)
              .map((v) => [v, variants[v]] as const)}
          />
          <h3>Layers</h3>
          <div className="chips">
            <Chip on={layers.particles} onClick={() => toggle("particles")}>
              Particles
            </Chip>
            <Chip on={layers.heat} onClick={() => toggle("heat")}>
              Live heatmap
            </Chip>
            <Chip on={layers.currents} onClick={() => toggle("currents")}>
              Currents
            </Chip>
          </div>
          <div className="controls">
            <label>
              Particles
              <select
                value={release.count}
                onChange={(e) => restart({ ...release, count: Number(e.target.value) })}
              >
                {counts.map((n) => (
                  <option key={n} value={n}>
                    {n.toLocaleString("en-US")}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <p className="fine">
            Particles split evenly between up to three sites. Changing a setting restarts at day zero.
            This is a what-if exercise, not an estimate of real emissions, and it never retrains the
            model.
          </p>
        </>
      }
      view={
        <div className="stage-view" ref={ref}>
          <div className={"pair" + (picking ? " picking" : "")}>
            {[
              { side: left, label: "A · As simulated", share: shareA },
              { side: right, label: "B · " + variants[variant], share: shareB },
            ].map(({ side, label, share }) => (
              <div className="globe-frame" key={label.slice(0, 1)}>
                <div className="pair-label">
                  {label}
                  <b>{percent(share)}</b>
                  <small>in the densest tenth</small>
                </div>
                <div ref={side.host} className="space" />
              </div>
            ))}
          </div>
          <Timeline
            time={playback.time}
            ready={ready}
            playing={playback.playing}
            play={playback.play}
            seek={playback.seek}
          />
          {ready > steps && (
            <p className="fine center">
              After five years B has{" "}
              {simulationShare(b.simulation) > simulationShare(a.simulation) ? "more" : "fewer"} particles
              in the densest tenth ({percent(simulationShare(b.simulation))} against{" "}
              {percent(simulationShare(a.simulation))}).
            </p>
          )}
        </div>
      }
    />
  );
}

function simulationShare({ shares }: Simulation) {
  return shares[shares.length - 1] ?? 0;
}
