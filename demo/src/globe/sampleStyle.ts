import { isUnitFixAffected, matchesFocus } from "../audit/focus.ts";
import {
  ARCHIVE_COLORS,
  CONCENTRATION_RAMP,
  FAMILY_COLORS,
  MUTED_COLOR,
  sampleRamp,
  TEST_COLOR,
  TRAIN_COLOR,
  type Rgb,
} from "../color/ramps.ts";
import { archiveOf, categoryName, familyOf } from "../data/load.ts";
import type { Samples } from "../data/schema.ts";
import { ALL, type Mode, type WorkbenchState } from "../state/store.ts";

export const CONCENTRATION_DOMAIN = { min: -3, max: 6 } as const;

export interface SampleView {
  mode: Mode;
  audit: WorkbenchState["audit"];
  split: WorkbenchState["split"];
  probeFamily: WorkbenchState["probe"]["family"];
  selected: number | null;
}

interface PointStyle {
  color: Rgb;
  size: number;
  ring: boolean;
}

const HIDDEN: PointStyle = { color: MUTED_COLOR, size: 0, ring: false };

export function concentrationColor(y: number): Rgb {
  return sampleRamp(
    CONCENTRATION_RAMP,
    (y - CONCENTRATION_DOMAIN.min) / (CONCENTRATION_DOMAIN.max - CONCENTRATION_DOMAIN.min),
  );
}

export function displayedY(
  samples: Samples,
  units: WorkbenchState["audit"]["units"],
  index: number,
): number {
  return (units === "archived" ? samples.archivedY[index] : samples.y[index]) ?? Number.NaN;
}

function passesFilters(samples: Samples, audit: SampleView["audit"], index: number): boolean {
  return (
    (audit.archive === ALL || archiveOf(samples, index) === audit.archive) &&
    (audit.family === ALL || familyOf(samples, index) === audit.family) &&
    (audit.ocean === ALL || categoryName(samples.ocean, index) === audit.ocean) &&
    matchesFocus(samples, audit.focus, index)
  );
}

function auditStyle(samples: Samples, audit: SampleView["audit"], index: number): PointStyle {
  if (!passesFilters(samples, audit, index)) return HIDDEN;
  const archive = archiveOf(samples, index) ?? "NOAA NCEI";
  const ring = audit.units === "archived" && isUnitFixAffected(samples, index);
  const color =
    audit.colorBy === "concentration"
      ? concentrationColor(displayedY(samples, audit.units, index))
      : audit.colorBy === "family"
        ? FAMILY_COLORS[familyOf(samples, index) ?? "bulk water"]
        : ARCHIVE_COLORS[archive];
  return { color, size: ring ? 6 : archive === "NOAA NCEI" ? 2.8 : 3.6, ring };
}

function splitStyle(samples: Samples, split: SampleView["split"], index: number): PointStyle {
  const isNcei = archiveOf(samples, index) === "NOAA NCEI";
  if (split.view === "external") {
    return isNcei
      ? { color: MUTED_COLOR, size: 2.5, ring: false }
      : { color: ARCHIVE_COLORS[archiveOf(samples, index) ?? "AOMI v4.0"], size: 4, ring: false };
  }
  if (!isNcei) return HIDDEN;
  const fold = (split.view === "random" ? samples.randomFold : samples.studyFold)[index];
  return fold === split.fold
    ? { color: TEST_COLOR, size: 4, ring: false }
    : { color: TRAIN_COLOR, size: 2.6, ring: false };
}

function probeStyle(
  samples: Samples,
  family: SampleView["probeFamily"],
  index: number,
): PointStyle {
  const sameFamilyNcei =
    archiveOf(samples, index) === "NOAA NCEI" && familyOf(samples, index) === family;
  return sameFamilyNcei ? { color: FAMILY_COLORS[family], size: 2.8, ring: false } : HIDDEN;
}

function styleFor(samples: Samples, view: SampleView, index: number): PointStyle {
  const base =
    view.mode === "audit"
      ? auditStyle(samples, view.audit, index)
      : view.mode === "splits"
        ? splitStyle(samples, view.split, index)
        : view.mode === "probe"
          ? probeStyle(samples, view.probeFamily, index)
          : HIDDEN;
  return index === view.selected && base.size > 0 ? { ...base, size: 10, ring: true } : base;
}

export function writeSampleStyle(
  samples: Samples,
  view: SampleView,
  target: { aColor: Float32Array; aSize: Float32Array; aRing: Float32Array },
): void {
  for (let index = 0; index < samples.count; index += 1) {
    const style = styleFor(samples, view, index);
    target.aColor.set(style.color, index * 3);
    target.aSize[index] = style.size;
    target.aRing[index] = style.ring ? 1 : 0;
  }
}
