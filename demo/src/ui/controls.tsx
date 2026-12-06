import type { ReactNode } from "react";

export function Section({
  title,
  aside,
  children,
}: {
  title?: string;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="px-5 py-3.5">
      {title && (
        <div className="mb-3 flex items-center justify-between gap-3">
          <h2 className="text-xs font-medium text-fg-mute">{title}</h2>
          {aside}
        </div>
      )}
      {children}
    </section>
  );
}

export function Disclosure({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="group">
      <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-[13px] text-fg-dim transition-colors select-none hover:text-fg [&::-webkit-details-marker]:hidden">
        {title}
        <svg
          viewBox="0 0 16 16"
          className="size-3.5 text-fg-mute transition-transform group-open:rotate-90"
          aria-hidden
        >
          <path d="M6 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      </summary>
      <div className="space-y-4 px-5 pb-5">{children}</div>
    </details>
  );
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  label,
  size = "md",
}: {
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  label: string;
  size?: "md" | "lg";
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex rounded-lg border border-edge p-0.5">
      {options.map((option) => (
        <button
          key={String(option.value)}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          onClick={() => onChange(option.value)}
          className={`flex-1 rounded-md px-2 font-medium whitespace-nowrap transition-colors ${
            size === "lg" ? "h-9 text-sm" : "h-7 text-[13px]"
          } ${
            option.value === value
              ? "bg-active text-fg shadow-[inset_0_0_0_1px_var(--color-strong)]"
              : "text-fg-mute hover:text-fg"
          }`}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={onChange}
      className={`flex w-full items-center justify-between gap-3 py-1.5 text-left text-[13px] transition-colors ${
        checked ? "text-fg" : "text-fg-dim hover:text-fg"
      }`}
    >
      <span>{children}</span>
      <span
        className={`relative h-[18px] w-8 shrink-0 rounded-full transition-colors ${checked ? "bg-fg" : "bg-[#262626]"}`}
      >
        <span
          className={`absolute top-[3px] size-3 rounded-full transition-all ${
            checked ? "left-[17px] bg-canvas" : "left-[3px] bg-fg-mute"
          }`}
        />
      </span>
    </button>
  );
}

export function ListButton({
  active = false,
  onClick,
  aside,
  children,
}: {
  active?: boolean;
  onClick: () => void;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`-mx-2 flex w-[calc(100%+1rem)] items-center justify-between gap-3 rounded-md px-2 py-1.5 text-left text-[13px] transition-colors ${
        active ? "bg-active text-fg" : "text-fg-dim hover:bg-hover hover:text-fg"
      }`}
    >
      <span className="truncate">{children}</span>
      {aside !== undefined && (
        <span className="shrink-0 text-xs text-fg-mute tabular-nums">{aside}</span>
      )}
    </button>
  );
}

export function RangeInput({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <input
      type="range"
      aria-label={label}
      className="block w-full"
      min={min}
      max={max}
      step={step}
      value={value}
      style={{ backgroundSize: `${fill}% 2px, 100% 2px` }}
      onChange={(event) => onChange(Number(event.target.value))}
    />
  );
}

export function Slider({
  label,
  display,
  children,
  ...range
}: {
  label: string;
  display: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  children?: ReactNode;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between text-[13px]">
        <span className="text-fg-dim">{label}</span>
        <span className="text-fg tabular-nums">{display}</span>
      </div>
      <div className="mt-1">
        <RangeInput label={label} {...range} />
      </div>
      {children}
    </div>
  );
}

export function Select<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <label className="grid grid-cols-[96px_1fr] items-center gap-3 text-[13px]">
      <span className="text-fg-dim">{label}</span>
      <span className="relative">
        <select
          value={value}
          onChange={(event) => {
            const chosen = options.find((option) => option.value === event.target.value);
            if (chosen) onChange(chosen.value);
          }}
          className="h-8 w-full rounded-md border border-edge bg-raised pr-7 pl-2.5 text-[13px] text-fg transition-colors outline-none hover:border-strong focus:border-fg-mute"
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
        <svg
          viewBox="0 0 16 16"
          className="pointer-events-none absolute top-1/2 right-2 size-3.5 -translate-y-1/2 text-fg-mute"
          aria-hidden
        >
          <path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.5" />
        </svg>
      </span>
    </label>
  );
}

const TONES = {
  neutral: "text-fg",
  bad: "text-red",
  warn: "text-amber",
  accent: "text-blue",
} as const;

export type Tone = keyof typeof TONES;

export function Metric({
  label,
  value,
  tone = "neutral",
  hint,
  size = "md",
}: {
  label: string;
  value: ReactNode;
  tone?: Tone;
  hint?: ReactNode;
  size?: "md" | "lg";
}) {
  return (
    <div className="min-w-0">
      <div className="truncate text-xs text-fg-mute">{label}</div>
      <div
        className={`mt-1 font-semibold tracking-tight tabular-nums transition-colors duration-500 ${
          size === "lg" ? "text-[34px] leading-none" : "text-xl leading-tight"
        } ${TONES[tone]}`}
      >
        {value}
      </div>
      {hint && <div className="mt-1 truncate text-xs text-fg-mute tabular-nums">{hint}</div>}
    </div>
  );
}

export function MetricRow({ children }: { children: ReactNode }) {
  return (
    <div className="grid grid-flow-col divide-x divide-edge [grid-auto-columns:minmax(0,1fr)] [&>*]:px-4 [&>*]:py-3 [&>*:first-child]:pl-0 [&>*:last-child]:pr-0">
      {children}
    </div>
  );
}

export function MetricGrid({ children }: { children: ReactNode }) {
  return <div className="-my-3 divide-y divide-edge">{children}</div>;
}

export function Caption({ children }: { children: ReactNode }) {
  return <p className="text-xs leading-relaxed text-fg-dim">{children}</p>;
}

export function Callout({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "warning";
}) {
  return (
    <p
      className={`border-l-2 pl-3 text-xs leading-relaxed text-fg-dim ${
        tone === "warning" ? "border-amber" : "border-strong"
      }`}
    >
      {children}
    </p>
  );
}

export function GhostButton({
  children,
  onClick,
  active,
  title,
}: {
  children: ReactNode;
  onClick: () => void;
  active?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      title={title}
      className={`h-8 rounded-md px-3 text-[13px] transition-colors ${
        active
          ? "bg-active text-fg shadow-[inset_0_0_0_1px_var(--color-strong)]"
          : "text-fg-dim hover:bg-hover hover:text-fg"
      }`}
    >
      {children}
    </button>
  );
}
