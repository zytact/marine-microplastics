import { useEffect, useMemo } from "react";
import { AdditiveBlending, BackSide, Vector3 } from "three";
import { hex } from "../color/ramps.ts";
import { useDataset } from "../data/runtime.ts";
import { RADIUS } from "./coords.ts";
import { coastlinePolylines, graticulePolylines, segmentGeometry } from "./lines.ts";
import { ATMOSPHERE_FRAGMENT, ATMOSPHERE_VERTEX, EARTH_FRAGMENT, EARTH_VERTEX } from "./shaders.ts";
import { oceanTexture } from "./textures.ts";

const rgbVector = (value: string) => new Vector3(...hex(value));

export function Earth() {
  const { grid, coastlines } = useDataset();
  const earthUniforms = useMemo(
    () => ({
      uOcean: { value: oceanTexture(grid) },
      uOceanDeep: { value: rgbVector("#05070a") },
      uOceanShelf: { value: rgbVector("#0b0f15") },
      uLand: { value: rgbVector("#121316") },
      uRim: { value: rgbVector("#94a3b8") },
    }),
    [grid],
  );
  const atmosphereUniforms = useMemo(() => ({ uColor: { value: rgbVector("#cbd5e1") } }), []);
  const coastGeometry = useMemo(
    () => segmentGeometry(coastlinePolylines(coastlines), RADIUS.coastline),
    [coastlines],
  );
  const graticuleGeometry = useMemo(
    () => segmentGeometry(graticulePolylines(), RADIUS.graticule),
    [],
  );

  useEffect(() => () => earthUniforms.uOcean.value.dispose(), [earthUniforms]);
  useEffect(() => () => coastGeometry.dispose(), [coastGeometry]);
  useEffect(() => () => graticuleGeometry.dispose(), [graticuleGeometry]);

  return (
    <group>
      <mesh>
        <sphereGeometry args={[RADIUS.surface, 160, 120]} />
        <shaderMaterial
          uniforms={earthUniforms}
          vertexShader={EARTH_VERTEX}
          fragmentShader={EARTH_FRAGMENT}
        />
      </mesh>
      <lineSegments geometry={graticuleGeometry}>
        <lineBasicMaterial color="#ffffff" transparent opacity={0.05} depthWrite={false} />
      </lineSegments>
      <lineSegments geometry={coastGeometry}>
        <lineBasicMaterial color="#71717a" transparent opacity={0.9} depthWrite={false} />
      </lineSegments>
      <mesh scale={RADIUS.atmosphere}>
        <sphereGeometry args={[1, 96, 64]} />
        <shaderMaterial
          uniforms={atmosphereUniforms}
          vertexShader={ATMOSPHERE_VERTEX}
          fragmentShader={ATMOSPHERE_FRAGMENT}
          side={BackSide}
          blending={AdditiveBlending}
          transparent
          depthWrite={false}
        />
      </mesh>
    </group>
  );
}
