import { useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import { Quaternion, Vector3 } from "three";
import { FAR_FROM_FAMILY_KM } from "../audit/flags.ts";
import { useDataset } from "../data/runtime.ts";
import { EARTH_RADIUS_KM } from "../geo.ts";
import { isOceanLatLon } from "../sim/grid.ts";
import { flyTo, patch, useWorkbench } from "../state/store.ts";
import { formatLatLon } from "../ui/format.ts";
import { RADIUS, vectorFromLatLon } from "./coords.ts";
import { circlePolyline, segmentGeometry } from "./lines.ts";
import { surfaceAt, useGlobeClick } from "./pointer.ts";
import { SurfaceLabel } from "./SurfaceLabel.tsx";

const STEM_LENGTH = 0.09;

export function ProbeMarker() {
  const { grid } = useDataset();
  const lat = useWorkbench((state) => state.probe.lat);
  const lon = useWorkbench((state) => state.probe.lon);
  const camera = useThree((state) => state.camera);
  useEffect(() => {
    const { probe } = useWorkbench.getState();
    flyTo({ lat: probe.lat, lon: probe.lon, distance: 2.9 });
  }, []);
  useGlobeClick(({ ndc }) => {
    const hit = surfaceAt(ndc, camera);
    if (hit && isOceanLatLon(grid, hit)) patch("probe", hit);
  });

  const at = useMemo(() => ({ lat, lon }), [lat, lon]);
  const ring = useMemo(
    () => segmentGeometry([circlePolyline(at, FAR_FROM_FAMILY_KM, EARTH_RADIUS_KM)], RADIUS.arrows),
    [at],
  );
  useEffect(() => () => ring.dispose(), [ring]);
  const stem = useMemo(() => {
    const direction = vectorFromLatLon(at, 1);
    return {
      position: direction.clone().multiplyScalar(RADIUS.surface + STEM_LENGTH / 2),
      quaternion: new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), direction),
      head: direction.clone().multiplyScalar(RADIUS.surface + STEM_LENGTH),
    };
  }, [at]);

  return (
    <group>
      <lineSegments geometry={ring}>
        <lineBasicMaterial color="#fbbf24" transparent opacity={0.85} depthWrite={false} />
      </lineSegments>
      <mesh position={stem.position} quaternion={stem.quaternion}>
        <cylinderGeometry args={[0.0035, 0.0035, STEM_LENGTH, 8]} />
        <meshBasicMaterial color="#fde68a" />
      </mesh>
      <mesh position={stem.head}>
        <sphereGeometry args={[0.012, 16, 12]} />
        <meshBasicMaterial color="#fbbf24" />
      </mesh>
      <SurfaceLabel at={at}>
        <div className="pointer-events-none ml-4 -translate-y-[160%] rounded-md bg-slate-950/80 px-2 py-1 text-[11px] whitespace-nowrap text-amber-100 tabular-nums ring-1 ring-amber-300/30">
          {formatLatLon(at)}. Ring radius {FAR_FROM_FAMILY_KM} km
        </div>
      </SurfaceLabel>
    </group>
  );
}
