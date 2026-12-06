import type { LatLon } from "../geo.ts";

const MINUS = "−";

const SUPERSCRIPT: Record<string, string> = {
  "-": "⁻",
  "0": "⁰",
  "1": "¹",
  "2": "²",
  "3": "³",
  "4": "⁴",
  "5": "⁵",
  "6": "⁶",
  "7": "⁷",
  "8": "⁸",
  "9": "⁹",
};

function superscript(value: number): string {
  return String(value)
    .split("")
    .map((char) => SUPERSCRIPT[char] ?? char)
    .join("");
}

export function fixed(value: number, digits = 3): string {
  const text = Math.abs(value).toFixed(digits);
  return value < 0 && Number(text) !== 0 ? `${MINUS}${text}` : text;
}

export function signed(value: number, digits = 3): string {
  const text = fixed(value, digits);
  return text.startsWith(MINUS) ? text : `+${text}`;
}

export function percent(share: number, digits = 1): string {
  return `${(share * 100).toFixed(digits)}%`;
}

export function count(value: number): string {
  return value.toLocaleString("en-US");
}

export function factor(value: number): string {
  return `${Math.round(value).toLocaleString("en-US")}×`;
}

export function formatConcentration(value: number): string {
  if (value === 0) return "0";
  if (value >= 1e6 || value < 0.001) {
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return `${mantissa} × 10${superscript(Number(exponent))}`;
  }
  return value.toLocaleString("en-US", { maximumSignificantDigits: 3 });
}

export function formatLatLon({ lat, lon }: LatLon, digits = 2): string {
  const ns = lat >= 0 ? "N" : "S";
  const wrapped = ((((lon + 180) % 360) + 360) % 360) - 180;
  const ew = wrapped >= 0 ? "E" : "W";
  return `${Math.abs(lat).toFixed(digits)}° ${ns}, ${Math.abs(wrapped).toFixed(digits)}° ${ew}`;
}

export function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
