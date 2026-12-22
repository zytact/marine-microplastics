import { useEffect, useMemo, useState } from "react";
import { MapPin, RotateCcw } from "lucide-react";
import { cellCenter, coordinate, nearestOcean, stride, type Field } from "../geo";
import { number } from "../Trace";
import { gyres } from "./simulation";
import type { Cue } from "./ui";
import { useSphere } from "./hooks";
import { explain, factors, families, reference, twoPart, type Protocol, type TwoPart } from "./twopart";
import { Chapter, Segmented, Switch, percent } from "./ui";

const defaults: Record<Protocol["family"], Protocol> = {
  "surface net": reference,
  pump: { family: "pump", mesh: 0.05, depth: 3 },
  "bulk water": { family: "bulk water", mesh: 0.02, depth: 1 },
};
const familyNames = { "surface net": "Surface net", pump: "Pump", "bulk water": "Bulk water" };

export function Stages({ probability, level }: { probability: number; level: number }) {
  return (
    <div className="stages">
      <div>
        <small>Stage 1 · Detection probability</small>
        <strong>{percent(probability)}</strong>
        <div className="meter">
          <b style={{ width: percent(probability) }} />
          <i style={{ left: "50%" }} />
        </div>
        <small>{probability >= 0.5 ? "Detected" : "Not detected"} at a 50% threshold</small>
      </div>
      <div>
        <small>Stage 2 · Concentration if detected</small>
        <strong>
          {number(level)} <em>pieces/m³</em>
        </strong>
        <small>Conditional on a detection</small>
      </div>
    </div>
  );
}

export function LabChapter({ field, model, cue }: { field: Field; model: TwoPart; cue: Cue | null }) {
  const start = useMemo(() => nearestOcean(field, gyres[0].lat, gyres[0].lon), [field]);
  const [cell, setCell] = useState(start);
  const [protocol, setProtocol] = useState<Protocol>(reference);
  const [explaining, setExplaining] = useState(false);
  const { host, sphere } = useSphere(field, {
    onPick: ({ lat, lon }) => setCell(nearestOcean(field, lat, lon)),
  });
  const place = cellCenter(cell);
  const drift = field[stride * cell + 2];
  const { probability, offset, log } = twoPart(model, protocol, drift);
  const { base, terms } = explain(model, protocol, drift);
  const largest = Math.max(0.01, ...terms.map(Math.abs));

  useEffect(() => {
    if (!sphere) return;
    sphere.setLayer("reference", true);
    sphere.setLayer("currents", true);
    sphere.focus(place.lat, place.lon, true);
  }, [sphere]);
  useEffect(() => {
    sphere?.setMarkers([{ id: "cell", ...place, kind: "pin" }]);
    sphere?.focus(place.lat, place.lon);
  }, [sphere, cell]);
  useEffect(() => {
    if (cue?.name === "lab:explain") setExplaining(true);
  }, [cue]);

  return (
    <Chapter
      id="lab"
      number="03 · Model lab"
      title="Two questions, two models"
      lede="Two-part Physics first asks whether a sample will contain any detectable plastic. A second model then estimates how much, assuming it does. Pick any ocean cell and change how the water is sampled."
      copy={
        <>
          <h3>Sampling protocol</h3>
          <Segmented
            label="Sampler"
            value={protocol.family}
            onChange={(family) => setProtocol(defaults[family])}
            options={families.map((f) => [f, familyNames[f]] as const)}
          />
          <label className="slider">
            <span>
              Mesh size <b>{number(protocol.mesh * 1000)} µm</b>
            </span>
            <input
              type="range"
              min={-2}
              max={Math.log10(5)}
              step={0.001}
              value={Math.log10(protocol.mesh)}
              onChange={(e) =>
                setProtocol({ ...protocol, mesh: Number((10 ** e.target.valueAsNumber).toPrecision(3)) })
              }
            />
          </label>
          <label className="slider">
            <span>
              Depth <b>{protocol.depth} m</b>
            </span>
            <input
              type="range"
              min={0}
              max={50}
              step={0.5}
              value={protocol.depth}
              onChange={(e) => setProtocol({ ...protocol, depth: e.target.valueAsNumber })}
            />
          </label>
          <div className="place">
            <MapPin size={15} />
            {coordinate(place.lat, "N", "S", 1)} &nbsp;{coordinate(place.lon, "E", "W", 1)}
            <span>
              Drift offset <b>{offset ? "+" + offset.toFixed(3) + " log₁₀" : "none"}</b>
            </span>
          </div>
          <div className="gyres">
            {gyres.slice(0, 3).map((g) => (
              <button key={g.name} onClick={() => setCell(nearestOcean(field, g.lat, g.lon))}>
                {g.name}
              </button>
            ))}
            <button aria-label="Reset protocol" onClick={() => setProtocol(reference)}>
              <RotateCcw size={15} /> Reset
            </button>
          </div>
          <Stages probability={probability} level={10 ** log} />
          <Switch on={explaining} onClick={() => setExplaining(!explaining)}>
            Explain the estimate
          </Switch>
          {explaining && (
            <div className="explain">
              <p className="note">
                How each input moves log₁₀ concentration away from a 0.335 mm surface net at the surface
                with no drift. Protocol shares average over every order of adding the inputs. Drift is
                added on its own.
              </p>
              {terms.map((v, i) => (
                <div className="term" key={factors[i]}>
                  <span>{factors[i]}</span>
                  <i>
                    <b
                      className={v < 0 ? "down" : "up"}
                      style={{
                        width: (Math.abs(v) * 50) / largest + "%",
                        left: v < 0 ? 50 - (Math.abs(v) * 50) / largest + "%" : "50%",
                      }}
                    />
                  </i>
                  <em>
                    {v > 0 ? "+" : ""}
                    {v.toFixed(3)}
                  </em>
                </div>
              ))}
              <small>
                Reference {base.toFixed(3)} → this sample {log.toFixed(3)} log₁₀ pieces/m³
              </small>
            </div>
          )}
          <p className="fine">
            {protocol.family === "surface net"
              ? "Only surface nets get the drift offset, so moving the pin changes this estimate."
              : "Pumps and bulk water get no drift offset, so location doesn't change this estimate."}{" "}
            This lab uses models fitted on all data. It explores model behaviour, not a calibrated
            forecast, and the shares are not causal effects.
          </p>
        </>
      }
      view={
        <div className="stage-view">
          <div className="globe-frame">
            <div ref={host} className="space" />
            <div className="legend">
              Click the ocean to move the sample <i className="scale" /> Five-year density
            </div>
          </div>
        </div>
      }
    />
  );
}
