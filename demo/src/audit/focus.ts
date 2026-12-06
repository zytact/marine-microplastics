import { archiveOf, categoryName, familyOf } from "../data/load.ts";
import type { Samples } from "../data/schema.ts";
import type { FocusId } from "../state/store.ts";

export const FOCUS_CHIPS: readonly { id: FocusId; label: string; detail: string }[] = [
  { id: "all", label: "All", detail: "NCEI and external samples" },
  { id: "barrows", label: "Barrows 2018", detail: "Grab samples, unit fix" },
  { id: "dehm", label: "Dehm 2020", detail: "Niskin bottles, unit fix" },
  { id: "arteaga", label: "Arteaga 2024", detail: "Bongo net, unverified" },
  { id: "aomi", label: "AOMI nets", detail: "External surface nets" },
  { id: "outsidePumps", label: "Outside pumps", detail: "External pumps and bottles" },
];

export function matchesFocus(samples: Samples, focus: FocusId, index: number): boolean {
  switch (focus) {
    case "all":
      return true;
    case "barrows":
      return categoryName(samples.unitFixStudy, index) === "Barrows et al. 2018";
    case "dehm":
      return categoryName(samples.unitFixStudy, index) === "Dehm et al. 2020";
    case "arteaga":
      return samples.isBongo[index] === true;
    case "aomi":
      return archiveOf(samples, index) === "AOMI v4.0";
    case "outsidePumps":
      return (
        archiveOf(samples, index) !== "NOAA NCEI" && familyOf(samples, index) !== "surface net"
      );
  }
}

export function isUnitFixAffected(samples: Samples, index: number): boolean {
  return (samples.unitFixStudy.codes[index] ?? -1) >= 0;
}

export function focusIndices(samples: Samples, focus: FocusId): number[] {
  return samples.lat.flatMap((_, index) => (matchesFocus(samples, focus, index) ? [index] : []));
}
