import { Canvas } from "@react-three/fiber";
import { HOME_VIEW, useWorkbench } from "../state/store.ts";
import { CameraRig } from "./CameraRig.tsx";
import { vectorFromLatLon } from "./coords.ts";
import { DriftLayers } from "./DriftLayers.tsx";
import { Earth } from "./Earth.tsx";
import { ProbeMarker } from "./ProbeMarker.tsx";
import { SamplePoints } from "./SamplePoints.tsx";
import { LabelFrameSync } from "./SurfaceLabel.tsx";

const START = vectorFromLatLon({ lat: HOME_VIEW.lat, lon: HOME_VIEW.lon - 60 }, 4.6).toArray();

export function GlobeScene() {
  const mode = useWorkbench((state) => state.mode);
  return (
    <Canvas
      className="!absolute inset-0"
      camera={{ position: START, fov: 38, near: 0.01, far: 50 }}
      dpr={[1, 2]}
      gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
    >
      <Earth />
      {mode === "drift" ? <DriftLayers /> : <SamplePoints />}
      {mode === "probe" && <ProbeMarker />}
      <CameraRig />
      <LabelFrameSync />
    </Canvas>
  );
}
