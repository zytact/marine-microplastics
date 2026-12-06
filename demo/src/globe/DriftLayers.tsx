import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef, type RefObject } from "react";
import { BufferAttribute, BufferGeometry, Color, SRGBColorSpace } from "three";
import { FLOW_RAMP, FLOW_SPEED_MAX, sampleRamp } from "../color/ramps.ts";
import { useDataset, useDriftSeek, useSimulation } from "../data/runtime.ts";
import { DRIFT, type Particles } from "../sim/drift.ts";
import { cellAt, cellCenter, GRID_COLS, gridToLatLon, type DriftGrid } from "../sim/grid.ts";
import { patch, useWorkbench } from "../state/store.ts";
import { RADIUS, writeLatLon } from "./coords.ts";
import { PointLayer } from "./pointLayer.ts";
import { flyToGyre, GYRES } from "./gyres.ts";
import { SurfaceLabel } from "./SurfaceLabel.tsx";
import { accumulationTexture } from "./textures.ts";

const STEPS_PER_SECOND = 6;
const PARTICLE_SIZE = 5;
const ARROW_SPACING = 4;
const ARROW_DEGREES_PER_MPS = 7;
const ARROW_MIN_SPEED = 0.03;

export function DriftLayers() {
  const layers = useWorkbench((state) => state.drift.layers);
  const progress = useRef(0);
  const seek = useDriftSeek();

  useEffect(() => {
    seek(useWorkbench.getState().drift.step);
  }, [seek]);

  useFrame((_, delta) => {
    const { playing, speed, step } = useWorkbench.getState().drift;
    if (!playing) {
      progress.current = 1;
      return;
    }
    if (step >= DRIFT.steps) {
      patch("drift", { playing: false });
      return;
    }
    const base = progress.current >= 1 ? 1 : progress.current;
    const advanced = base + delta * STEPS_PER_SECOND * speed;
    const whole = Math.floor(advanced);
    progress.current = advanced - whole;
    if (whole > 0) {
      seek(Math.min(step + whole, DRIFT.steps));
    }
  });

  return (
    <group>
      {layers.accumulation && <AccumulationOverlay />}
      {layers.currents && <CurrentArrows />}
      {layers.particles && <Particles progress={progress} />}
      {layers.gyres && <GyrePins />}
    </group>
  );
}

function Particles({ progress }: { progress: RefObject<number> }) {
  const { grid } = useDataset();
  const simulation = useSimulation();
  const count = simulation.particles.x.length;
  const layer = useMemo(() => {
    const created = new PointLayer(count, RADIUS.particles, true);
    created.arrays.aSize.fill(PARTICLE_SIZE);
    created.upload("aSize");
    return created;
  }, [count]);
  useEffect(() => () => layer.dispose(), [layer]);
  const syncedVersion = useRef(-1);

  useFrame(({ gl }) => {
    layer.setFrame(gl.getPixelRatio(), Math.min(progress.current, 1));
    if (syncedVersion.current === simulation.version) return;
    syncedVersion.current = simulation.version;
    writePositions(simulation.previous, layer.arrays.aFrom);
    writePositions(simulation.particles, layer.arrays.position);
    writeFlowColors(grid, simulation.particles, layer.arrays.aColor);
    layer.upload("aFrom", "position", "aColor");
  });

  return <points geometry={layer.geometry} material={layer.material} frustumCulled={false} />;
}

function writePositions(particles: Particles, target: Float32Array): void {
  particles.y.forEach((py, i) => {
    const { lat, lon } = gridToLatLon(py, particles.x[i] ?? 0);
    writeLatLon(target, i * 3, lat, lon, 1);
  });
}

function writeFlowColors(grid: DriftGrid, particles: Particles, target: Float32Array): void {
  particles.y.forEach((py, i) => {
    const speed = grid.speed[cellAt(py, particles.x[i] ?? 0)] ?? 0;
    target.set(sampleRamp(FLOW_RAMP, speed / FLOW_SPEED_MAX), i * 3);
  });
}

function AccumulationOverlay() {
  const { grid } = useDataset();
  const texture = useMemo(() => accumulationTexture(grid), [grid]);
  useEffect(() => () => texture.dispose(), [texture]);
  return (
    <mesh>
      <sphereGeometry args={[RADIUS.overlay, 160, 120]} />
      <meshBasicMaterial map={texture} transparent depthWrite={false} />
    </mesh>
  );
}

function arrowGeometry(grid: DriftGrid): BufferGeometry {
  const positions: number[] = [];
  const colors: number[] = [];
  const vertex = new Float32Array(3);
  const linear = new Color();
  const push = (lat: number, lon: number, rgb: readonly [number, number, number]) => {
    writeLatLon(vertex, 0, lat, lon, RADIUS.arrows);
    positions.push(...vertex);
    linear.setRGB(rgb[0], rgb[1], rgb[2], SRGBColorSpace);
    colors.push(linear.r, linear.g, linear.b);
  };
  for (const cell of grid.oceanCells) {
    const row = Math.floor(cell / GRID_COLS);
    const col = cell % GRID_COLS;
    const speed = grid.speed[cell] ?? 0;
    if (row % ARROW_SPACING !== 2 || col % ARROW_SPACING !== 2 || speed < ARROW_MIN_SPEED) continue;
    const { lat, lon } = cellCenter(cell);
    const cosLat = Math.max(Math.cos((lat * Math.PI) / 180), 0.2);
    const length = Math.min(speed, FLOW_SPEED_MAX) * ARROW_DEGREES_PER_MPS;
    const east = ((grid.u[cell] ?? 0) / speed) * length;
    const north = ((grid.v[cell] ?? 0) / speed) * length;
    const tip = { lat: lat + north, lon: lon + east / cosLat };
    const color = sampleRamp(FLOW_RAMP, speed / FLOW_SPEED_MAX);
    const tail: readonly [number, number, number] = [
      color[0] * 0.25,
      color[1] * 0.25,
      color[2] * 0.25,
    ];
    push(lat, lon, tail);
    push(tip.lat, tip.lon, color);
    for (const side of [-1, 1]) {
      const backEast = -east * 0.35 + side * north * 0.22;
      const backNorth = -north * 0.35 - side * east * 0.22;
      push(tip.lat, tip.lon, color);
      push(tip.lat + backNorth, tip.lon + backEast / cosLat, color);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setAttribute("color", new BufferAttribute(Float32Array.from(colors), 3));
  return geometry;
}

function CurrentArrows() {
  const { grid } = useDataset();
  const geometry = useMemo(() => arrowGeometry(grid), [grid]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial vertexColors transparent opacity={0.9} depthWrite={false} />
    </lineSegments>
  );
}

function GyrePins() {
  return (
    <group>
      {GYRES.map((gyre) => (
        <SurfaceLabel key={gyre.name} at={gyre}>
          <button
            type="button"
            onClick={() => flyToGyre(gyre)}
            className="group flex -translate-x-1.5 -translate-y-1.5 items-center gap-2 whitespace-nowrap"
          >
            <span className="relative flex size-3">
              <span className="absolute inline-flex size-full animate-ping rounded-full bg-amber-300/60" />
              <span className="relative inline-flex size-3 rounded-full border border-amber-100 bg-amber-400" />
            </span>
            <span className="rounded-md bg-slate-950/70 px-2 py-0.5 text-[11px] font-medium text-amber-100 ring-1 ring-amber-300/30 backdrop-blur group-hover:bg-amber-400/20">
              {gyre.name} gyre
            </span>
          </button>
        </SurfaceLabel>
      ))}
    </group>
  );
}
