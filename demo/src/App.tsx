import { Component, Suspense, use, type ComponentType, type ReactNode } from "react";
import { loadDataset, type Dataset } from "./data/load.ts";
import { RuntimeProvider } from "./data/RuntimeProvider.tsx";
import { GlobeScene } from "./globe/GlobeScene.tsx";
import { GlobeLabels } from "./globe/GlobeLabels.tsx";
import { AuditRail, AuditStage } from "./modes/audit.tsx";
import { DriftRail, DriftStage } from "./modes/drift.tsx";
import { ProbeRail, ProbeStage } from "./modes/probe.tsx";
import { SplitsRail, SplitsStage } from "./modes/splits.tsx";
import { useWorkbench, type Mode } from "./state/store.ts";
import { TopBar } from "./ui/TopBar.tsx";
import { useShortcuts } from "./ui/useShortcuts.ts";

interface ModeView {
  Rail: ComponentType;
  Stage: ComponentType;
}

const VIEWS: Record<Mode, ModeView> = {
  drift: { Rail: DriftRail, Stage: DriftStage },
  audit: { Rail: AuditRail, Stage: AuditStage },
  splits: { Rail: SplitsRail, Stage: SplitsStage },
  probe: { Rail: ProbeRail, Stage: ProbeStage },
};

const datasetRequest = loadDataset();

function Screen({ children }: { children: ReactNode }) {
  return (
    <div className="flex h-dvh items-center justify-center p-8 text-center text-sm text-fg-dim">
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
  const { Rail, Stage } = VIEWS[mode];
  return (
    <RuntimeProvider dataset={dataset}>
      <ShortcutListener />
      <main className="flex h-dvh w-screen flex-col overflow-hidden bg-canvas">
        <TopBar />
        <div className="flex min-h-0 flex-1">
          <div className="relative min-w-0 flex-1 overflow-hidden">
            <GlobeScene />
            <GlobeLabels />
            <div className="pointer-events-none absolute inset-x-4 bottom-4 z-10 flex items-end gap-4 [&>*]:pointer-events-auto">
              <Stage />
            </div>
          </div>
          {!presentation && (
            <aside className="scrollbar-thin w-[340px] shrink-0 divide-y divide-edge overflow-y-auto border-l border-edge bg-surface/92">
              <Rail />
            </aside>
          )}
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
