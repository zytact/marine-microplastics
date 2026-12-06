import { useThree } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import { Quaternion, Vector3 } from "three";
import { FAR_FROM_FAMILY_KM } from "../audit/flags.ts";
import { useDataset } from "../data/runtime.ts";
import { EARTH_RADIUS_KM } from "../geo.ts";
import { isOceanLatLon } from "../sim/grid.ts";
import { flyTo, patch, useWorkbench } from "../state/store.ts";
import { RADIUS, vectorFromLatLon } from "./coords.ts";
import { circlePolyline, segmentGeometry } from "./lines.ts";
import { surfaceAt, useGlobeClick } from "./pointer.ts";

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
        <lineBasicMaterial color="#fafafa" transparent opacity={0.55} depthWrite={false} />
      </lineSegments>
      <mesh position={stem.position} quaternion={stem.quaternion}>
        <cylinderGeometry args={[0.0035, 0.0035, STEM_LENGTH, 8]} />
        <meshBasicMaterial color="#a1a1aa" />
      </mesh>
      <mesh position={stem.head}>
        <sphereGeometry args={[0.011, 16, 12]} />
        <meshBasicMaterial color="#fafafa" />
      </mesh>
    </group>
  );
}
