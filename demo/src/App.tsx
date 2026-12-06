import { Component, Suspense, use, type ComponentType, type ReactNode } from "react";
import { loadDataset, type Dataset } from "./data/load.ts";
import { RuntimeProvider } from "./data/RuntimeProvider.tsx";
import { GlobeScene } from "./globe/GlobeScene.tsx";
import { AuditContext, AuditControls, AuditDock } from "./modes/audit.tsx";
import { DriftContext, DriftControls, DriftDock } from "./modes/drift.tsx";
import { ProbeContext, ProbeControls, ProbeDock } from "./modes/probe.tsx";
import { SplitsContext, SplitsControls, SplitsDock } from "./modes/splits.tsx";
import { useWorkbench, type Mode } from "./state/store.ts";
import { TopBar } from "./ui/TopBar.tsx";
import { useShortcuts } from "./ui/useShortcuts.ts";

interface ModeView {
  Controls: ComponentType;
  Context: ComponentType;
  Dock: ComponentType;
}

const VIEWS: Record<Mode, ModeView> = {
  drift: { Controls: DriftControls, Context: DriftContext, Dock: DriftDock },
  audit: { Controls: AuditControls, Context: AuditContext, Dock: AuditDock },
  splits: { Controls: SplitsControls, Context: SplitsContext, Dock: SplitsDock },
  probe: { Controls: ProbeControls, Context: ProbeContext, Dock: ProbeDock },
};

const datasetRequest = loadDataset();

function Screen({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-dvh items-center justify-center p-8 text-center text-sm text-slate-300">
      {children}
    </div>
  );
}

class LoadErrorBoundary extends Component<{ children: ReactNode }, { message: string | null }> {
  state: { message: string | null } = { message: null };

  static getDerivedStateFromError(error: unknown) {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  render() {
    return this.state.message === null ? (
      this.props.children
    ) : (
      <Screen>{this.state.message}</Screen>
    );
  }
}

function ShortcutListener() {
  useShortcuts();
  return null;
}

function Workbench({ request }: { request: Promise<Dataset> }) {
  const dataset = use(request);
  const mode = useWorkbench((state) => state.mode);
  const presentation = useWorkbench((state) => state.presentation);
  const { Controls, Context, Dock } = VIEWS[mode];
  return (
    <RuntimeProvider dataset={dataset}>
      <ShortcutListener />
      <main className="relative h-dvh w-screen overflow-hidden">
        <GlobeScene />
        <div className="pointer-events-none absolute inset-x-3 top-3 z-10 [&>*]:pointer-events-auto">
          <TopBar />
        </div>
        {!presentation && (
          <>
            <aside className="scrollbar-thin pointer-events-auto absolute top-[76px] bottom-3 left-3 z-10 w-[320px] space-y-3 overflow-y-auto pb-28">
              <Controls />
            </aside>
            <aside className="scrollbar-thin pointer-events-auto absolute top-[76px] right-3 bottom-3 z-10 w-[350px] space-y-3 overflow-y-auto pb-3">
              <Context />
            </aside>
          </>
        )}
        <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center px-3 [&>*]:pointer-events-auto">
          <Dock />
        </div>
      </main>
    </RuntimeProvider>
  );
}

export function App() {
  return (
    <LoadErrorBoundary>
      <Suspense fallback={<Screen>Loading drifter grid, samples and models</Screen>}>
        <Workbench request={datasetRequest} />
      </Suspense>
    </LoadErrorBoundary>
  );
}
