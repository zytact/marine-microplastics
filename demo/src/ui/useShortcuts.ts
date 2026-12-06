import { useEffect } from "react";
import { flyTo, HOME_VIEW, MODES, patch, setMode, useWorkbench } from "../state/store.ts";

function isTextEntry(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLSelectElement ||
    target instanceof HTMLTextAreaElement ||
    (target instanceof HTMLElement && target.isContentEditable)
  );
}

export function useShortcuts(): void {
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
          patch("drift", { playing: !state.drift.playing });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);
}
