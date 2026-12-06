import { useEffect } from "react";
import { useDriftTogglePlay } from "../data/runtime.ts";
import { flyTo, HOME_VIEW, MODES, setMode, useWorkbench } from "../state/store.ts";

function isTextEntry(target: EventTarget | null): boolean {
  if (target instanceof HTMLInputElement) {
    return target.type !== "range";
  }
  return (
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement ||
    (target instanceof HTMLElement && target.isContentEditable)
  );
}

export function useShortcuts(): void {
  const togglePlay = useDriftTogglePlay();
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.metaKey || event.ctrlKey || event.altKey || isTextEntry(event.target)) return;
      const state = useWorkbench.getState();
      const modeForKey = MODES.find((item) => item.shortcut === event.key);
      if (modeForKey) {
        setMode(modeForKey.id);
        return;
      }
      switch (event.key.toLowerCase()) {
        case "p":
          useWorkbench.setState({ presentation: !state.presentation });
          return;
        case "a":
          useWorkbench.setState({ autoRotate: !state.autoRotate });
          return;
        case "r":
          flyTo(HOME_VIEW);
          return;
        case "escape":
          useWorkbench.setState({ selectedSample: null });
          return;
        case " ":
          if (state.mode !== "drift") return;
          event.preventDefault();
          if (event.target instanceof HTMLButtonElement) event.target.blur();
          togglePlay();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [togglePlay]);
}
