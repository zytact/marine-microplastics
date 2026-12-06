import { flyTo, HOME_VIEW, MODES, setMode, useWorkbench } from "../state/store.ts";

function IconButton({
  label,
  active,
  onClick,
  shortcut,
}: {
  label: string;
  active?: boolean;
  onClick: () => void;
  shortcut: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      title={`${label} (${shortcut})`}
      className={`rounded-lg px-2.5 py-1.5 text-xs ring-1 transition ${
        active
          ? "bg-teal-400/20 text-teal-100 ring-teal-300/40"
          : "text-slate-300 ring-white/10 hover:bg-white/5 hover:text-slate-50"
      }`}
    >
      {label}
      <kbd className="ml-1.5 font-mono text-[10px] text-slate-500">{shortcut}</kbd>
    </button>
  );
}

export function TopBar() {
  const mode = useWorkbench((state) => state.mode);
  const presentation = useWorkbench((state) => state.presentation);
  const autoRotate = useWorkbench((state) => state.autoRotate);
  return (
    <header className="glass pointer-events-auto flex items-center gap-4 rounded-2xl px-4 py-2.5">
      <div className="min-w-0 shrink">
        <h1 className="truncate text-sm font-semibold text-slate-50">
          What transfers across studies?
        </h1>
        {!presentation && (
          <p className="truncate text-[11px] text-slate-400">
            Ocean drift and audit workbench for marine microplastic models
          </p>
        )}
      </div>
      <nav
        className="mx-auto flex gap-1 rounded-xl bg-slate-950/50 p-1 ring-1 ring-white/5"
        aria-label="Modes"
      >
        {MODES.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setMode(item.id)}
            aria-current={item.id === mode ? "page" : undefined}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap transition ${
              item.id === mode
                ? "bg-sky-400/20 text-sky-50 ring-1 ring-sky-300/40"
                : "text-slate-400 hover:text-slate-100"
            }`}
          >
            <span className="mr-1.5 font-mono text-[10px] text-slate-500">{item.shortcut}</span>
            {item.label}
          </button>
        ))}
      </nav>
      <div className="flex shrink-0 gap-1.5">
        <IconButton label="Reset view" shortcut="R" onClick={() => flyTo(HOME_VIEW)} />
        <IconButton
          label="Rotate"
          shortcut="A"
          active={autoRotate}
          onClick={() => useWorkbench.setState({ autoRotate: !autoRotate })}
        />
        <IconButton
          label="Presentation"
          shortcut="P"
          active={presentation}
          onClick={() => useWorkbench.setState({ presentation: !presentation })}
        />
      </div>
    </header>
  );
}
