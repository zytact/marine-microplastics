import type { ReactNode } from "react";

export function Panel({
  title,
  children,
  className = "",
}: {
  title?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`glass rounded-2xl p-4 ${className}`}>
      {title && (
        <h2 className="mb-3 text-[13px] font-semibold tracking-wide text-slate-100">{title}</h2>
      )}
      {children}
    </section>
  );
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  label,
}: {
  options: readonly { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  label: string;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className="flex rounded-lg bg-slate-900/70 p-0.5 ring-1 ring-white/5"
    >
      {options.map((option) => (
        <button
          key={String(option.value)}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          onClick={() => onChange(option.value)}
          className={`flex-1 rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
            option.value === value
              ? "bg-sky-400/20 text-sky-100 ring-1 ring-sky-300/40"
              : "text-slate-400 hover:text-slate-100"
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
      className="flex w-full items-center justify-between gap-3 rounded-lg px-2 py-1.5 text-left text-xs text-slate-300 hover:bg-white/5"
    >
      <span>{children}</span>
      <span
        className={`relative h-4 w-7 shrink-0 rounded-full transition ${checked ? "bg-teal-400/80" : "bg-slate-700"}`}
      >
        <span
          className={`absolute top-0.5 size-3 rounded-full bg-white shadow transition-all ${checked ? "left-3.5" : "left-0.5"}`}
        />
      </span>
    </button>
  );
}

export function Field({
  label,
  value,
  children,
}: {
  label: string;
  value?: ReactNode;
  children: ReactNode;
}) {
  return (
    <label className="block space-y-1.5">
      <span className="flex items-baseline justify-between text-[11px] text-slate-400">
        <span>{label}</span>
        {value !== undefined && (
          <span className="font-medium text-slate-100 tabular-nums">{value}</span>
        )}
      </span>
      {children}
    </label>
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
    <Field label={label}>
      <select
        value={value}
        onChange={(event) => {
          const chosen = options.find((option) => option.value === event.target.value);
          if (chosen) onChange(chosen.value);
        }}
        className="w-full rounded-lg bg-slate-900/80 px-2.5 py-1.5 text-xs text-slate-100 ring-1 ring-white/10 outline-none focus:ring-sky-300/50"
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </Field>
  );
}

export function Stat({
  label,
  value,
  tone = "neutral",
  hint,
}: {
  label: string;
  value: ReactNode;
  tone?: "neutral" | "good" | "bad" | "accent";
  hint?: ReactNode;
}) {
  const color = {
    neutral: "text-slate-50",
    good: "text-teal-300",
    bad: "text-rose-300",
    accent: "text-amber-300",
  }[tone];
  return (
    <div className="rounded-xl bg-slate-900/50 px-3 py-2 ring-1 ring-white/5">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className={`text-xl font-semibold tabular-nums transition-colors duration-500 ${color}`}>
        {value}
      </div>
      {hint && <div className="mt-0.5 text-[11px] leading-snug text-slate-500">{hint}</div>}
    </div>
  );
}

export function Note({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "warning";
}) {
  const style =
    tone === "warning"
      ? "bg-amber-400/10 text-amber-100 ring-amber-300/25"
      : "bg-slate-900/50 text-slate-300 ring-white/5";
  return (
    <p className={`rounded-xl px-3 py-2 text-xs leading-relaxed ring-1 ${style}`}>{children}</p>
  );
}
