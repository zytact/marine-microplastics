import { OrbitControls } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useRef, type ComponentRef } from "react";
import { Quaternion } from "three";
import { useWorkbench } from "../state/store.ts";
import { vectorFromLatLon } from "./coords.ts";

const FLIGHT_RATE = 2.6;
const ARRIVED_RADIANS = 0.002;
const identity = new Quaternion();
const turn = new Quaternion();

export function CameraRig() {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const autoRotate = useWorkbench((state) => state.autoRotate);
  const flying = useWorkbench((state) => state.flight !== null);

  useFrame(({ camera }, delta) => {
    const { flight } = useWorkbench.getState();
    if (!flight) return;
    const blend = 1 - Math.exp(-delta * FLIGHT_RATE);
    const direction = camera.position.clone().normalize();
    const target = vectorFromLatLon(flight, 1);
    const distance =
      camera.position.length() + (flight.distance - camera.position.length()) * blend;
    turn.setFromUnitVectors(direction, target);
    direction.applyQuaternion(identity.clone().slerp(turn, blend));
    camera.position.copy(direction.multiplyScalar(distance));
    camera.lookAt(0, 0, 0);
    controls.current?.update();
    if (
      direction.angleTo(target) < ARRIVED_RADIANS &&
      Math.abs(distance - flight.distance) < 0.01
    ) {
      useWorkbench.setState({ flight: null });
    }
  });

  return (
    <OrbitControls
      ref={controls}
      enablePan={false}
      enableDamping
      dampingFactor={0.08}
      rotateSpeed={0.45}
      zoomSpeed={0.6}
      minDistance={1.35}
      maxDistance={6}
      autoRotate={autoRotate && !flying}
      autoRotateSpeed={0.35}
      onStart={() => useWorkbench.setState({ flight: null })}
    />
  );
}
