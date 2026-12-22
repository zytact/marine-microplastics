import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, MapPin, Shuffle } from "lucide-react";
import * as T from "three";
import { coordinate, type Field } from "../geo";
import { number } from "../Trace";
import type { Audit } from "./data";
import type { Cue } from "./ui";
import { useSphere } from "./hooks";
import { Stages } from "./Lab";
import { Chapter, Switch } from "./ui";

const affectedTone = new T.Color("#d13f25");
const plainTone = new T.Color("#134db6");
const quietTone = new T.Color("#9db4d3");

function colors(audit: Audit, archived: boolean) {
  const out = new Float32Array(audit.lat.length * 3);
  audit.fixed.forEach((fixed, i) => {
    const tone = archived ? (fixed ? affectedTone : quietTone) : plainTone;
    out.set([tone.r, tone.g, tone.b], i * 3);
  });
  return out;
}

export function AuditChapter({ field, audit, cue }: { field: Field; audit: Audit; cue: Cue | null }) {
  const total = audit.lat.length;
  const opening = useMemo(
    () => audit.conc.findIndex((c, i) => c > 0 && audit.depth[i] !== null && audit.fixed[i] === false),
    [audit],
  );
  const [index, setIndex] = useState(opening);
  const [archived, setArchived] = useState(false);
  const { host, sphere } = useSphere(field, {
    onPick: ({ x, y }) => {
      if (!sphere) return;
      let best = 12,
        found = -1;
      for (let i = 0; i < total; i++) {
        const s = sphere.screen(audit.lat[i], audit.lon[i]);
        const d = Math.hypot(s.x - x, s.y - y);
        if (s.visible && d < best) {
          best = d;
          found = i;
        }
      }
      if (found >= 0) setIndex(found);
    },
  });
  const lat = audit.lat[index],
    lon = audit.lon[index];
  const fixed = audit.fixed[index];
  const measured = archived && fixed ? audit.conc[index] / 1e6 : audit.conc[index];

  useEffect(() => {
    if (!sphere) return;
    sphere.setDots(audit.lat, audit.lon, colors(audit, false));
  }, [sphere, audit]);
  useEffect(() => sphere?.setDotColors(colors(audit, archived)), [sphere, audit, archived]);
  useEffect(() => {
    sphere?.setMarkers([{ id: "sample", lat, lon, kind: "pin" }]);
    sphere?.focus(lat, lon);
  }, [sphere, index]);
  useEffect(() => {
    if (cue?.name === "audit:archive") toggleArchive(true);
    if (cue?.name === "audit:sample") setArchived(false);
  }, [cue]);

  function step(n: number) {
    setIndex((index + n + total) % total);
  }
  function toggleArchive(on: boolean) {
    if (on && !fixed) setIndex(audit.fixed.findIndex((f, i) => f && audit.conc[i] > 0));
    setArchived(on);
  }

  const mesh = audit.mesh[index],
    depth = audit.depth[index];
  return (
    <Chapter
      id="audit"
      number="04 · Sample audit"
      title="Check a real measurement"
      lede="Every one of the 16,988 NOAA samples from 72 studies. Each prediction comes from a model that never saw the sample's study while training."
      copy={
        <>
          <div className="sample-head">
            <div>
              <h3>{audit.oceans[audit.ocean[index]]}</h3>
              <span className="coords">
                <MapPin size={14} />
                {coordinate(lat, "N", "S", 2)} &nbsp;{coordinate(lon, "E", "W", 2)}
              </span>
            </div>
            <div className="nav">
              <button aria-label="Previous sample" onClick={() => step(-1)}>
                <ChevronLeft size={18} />
              </button>
              <button aria-label="Next sample" onClick={() => step(1)}>
                <ChevronRight size={18} />
              </button>
              <button
                aria-label="Random sample"
                onClick={() => setIndex(Math.floor(Math.random() * total))}
              >
                <Shuffle size={16} />
              </button>
            </div>
          </div>
          <dl className="facts">
            <div>
              <dt>Study</dt>
              <dd>{audit.organizations[audit.organization[index]]}</dd>
            </div>
            <div>
              <dt>Date</dt>
              <dd>{audit.date[index]}</dd>
            </div>
            <div>
              <dt>Method</dt>
              <dd>{audit.methods[audit.method[index]]}</dd>
            </div>
            <div>
              <dt>Mesh · depth</dt>
              <dd>
                {mesh === null ? "Unrecorded" : number(mesh * 1000) + " µm"} ·{" "}
                {depth === null ? "unrecorded" : depth + " m"}
              </dd>
            </div>
            <div className={archived && fixed ? "flagged" : ""}>
              <dt>Measured</dt>
              <dd>{number(measured)} pieces/m³</dd>
            </div>
          </dl>
          <Switch on={archived} onClick={() => toggleArchive(!archived)}>
            Show archived units
          </Switch>
          {archived ? (
            <div className="archive">
              <p>
                Two studies, Barrows and Dehm, reported 1,470 values that the NOAA archive stores a
                million times too low. Red dots mark them. {fixed ? "This sample is one of them." : "This sample is unaffected."}
              </p>
              <dl className="facts compact">
                <div>
                  <dt>LightGBM R², unseen studies</dt>
                  <dd>0.456 → −0.088</dd>
                </div>
                <div>
                  <dt>Variance of the target</dt>
                  <dd>3.81 → 1.92</dd>
                </div>
                <div>
                  <dt>MAE</dt>
                  <dd>1.048 → 1.054</dd>
                </div>
              </dl>
              <p className="fine">
                Corrected → archived. The fix doubles the target's variance, so the two R² values
                aren't directly comparable. Estimates are hidden here because the models were fitted on
                corrected data.
              </p>
            </div>
          ) : (
            <>
              <h3>Two-part Physics · held-out study</h3>
              <Stages probability={audit.probability[index]} level={audit.conditional[index]} />
              <dl className="facts compact">
                <div>
                  <dt>All-sample baseline</dt>
                  <dd>{number(audit.baseline[index])} pieces/m³</dd>
                </div>
              </dl>
              <p className="fine">
                {audit.conc[index] === 0
                  ? "No plastic was detected here, so stage 2 isn't scored on this sample."
                  : "Compare the measured value with the stage 2 estimate."}{" "}
                Predictions use the first five-fold study assignment from the report.
              </p>
            </>
          )}
        </>
      }
      view={
        <div className="stage-view">
          <div className="globe-frame">
            <div ref={host} className="space" />
            <div className="legend">
              {archived ? (
                <>
                  <i className="dot" style={{ background: "#d13f25" }} /> Stored a million times too low
                  <i className="dot" style={{ background: "#9db4d3" }} /> Unchanged
                </>
              ) : (
                <>
                  <i className="dot" style={{ background: "#134db6" }} /> {total.toLocaleString("en-US")} samples.
                  Click one to inspect it.
                </>
              )}
            </div>
          </div>
        </div>
      }
    />
  );
}
