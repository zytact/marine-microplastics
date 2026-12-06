import { flyTo, HOME_VIEW, MODES, setMode, useWorkbench } from "../state/store.ts";
import { GhostButton } from "./controls.tsx";

export function TopBar() {
  const mode = useWorkbench((state) => state.mode);
  const presentation = useWorkbench((state) => state.presentation);
  const autoRotate = useWorkbench((state) => state.autoRotate);
  return (
    <header className="relative z-20 grid h-12 shrink-0 grid-cols-[1fr_auto_1fr] items-center gap-4 border-b border-edge bg-canvas/85 px-4 backdrop-blur-md">
      <h1 className="truncate text-sm font-medium tracking-tight text-fg">
        What transfers across studies?
      </h1>
      <nav className="flex h-12 items-stretch" aria-label="Modes">
        {MODES.map((item) => {
          const current = item.id === mode;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setMode(item.id)}
              aria-current={current ? "page" : undefined}
              title={`${item.label} (${item.shortcut})`}
              className={`relative px-3 text-[13px] whitespace-nowrap transition-colors ${
                current ? "text-fg" : "text-fg-mute hover:text-fg"
              }`}
            >
              {item.label}
              {current && <span className="absolute inset-x-3 -bottom-px h-px bg-fg" />}
            </button>
          );
        })}
      </nav>
      <div className="flex justify-end gap-1">
        <GhostButton title="Reset view (R)" onClick={() => flyTo(HOME_VIEW)}>
          Reset
        </GhostButton>
        <GhostButton
          title="Auto rotate (A)"
          active={autoRotate}
          onClick={() => useWorkbench.setState({ autoRotate: !autoRotate })}
        >
          Rotate
        </GhostButton>
        <GhostButton
          title="Presentation mode, hides the inspector (P)"
          active={presentation}
          onClick={() => useWorkbench.setState({ presentation: !presentation })}
        >
          Present
        </GhostButton>
      </div>
    </header>
  );
}
