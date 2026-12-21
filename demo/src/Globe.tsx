import { useEffect, useRef, useState } from "react";
import * as T from "three";
import { LocateFixed, Minus, Plus, Waves } from "lucide-react";
import type { Sample } from "./model";

const rad = Math.PI / 180;
function point(lat: number, lon: number, r = 1) {
  return new T.Vector3().setFromSphericalCoords(r, (90 - lat) * rad, (90 + lon) * rad);
}

function streamlines(field: Float32Array) {
  const positions: number[] = [],
    phases: number[] = [];
  const day = 86400 / 6371000 / rad;
  for (let start = 0; start < field.length / 3; start += 5) {
    const cell = start + Math.floor(((start * 0.618034) % 1) * 5);
    let y = Math.floor(cell / 360),
      x = cell % 360;
    let from = point(y - 89.5, x - 179.5, 1.002);
    for (let step = 0; step < 12; step++) {
      const i = 3 * (Math.round(y) * 360 + ((Math.round(x) + 360) % 360));
      const u = field[i],
        v = field[i + 1];
      if (!u && !v) break;
      x += (2 * day * u) / Math.max(0.16, Math.cos((y - 89.5) * rad));
      y += 2 * day * v;
      const to = point(y - 89.5, x - 179.5, 1.002);
      positions.push(from.x, from.y, from.z, to.x, to.y, to.z);
      const phase = (start * 0.618034) % 1;
      phases.push(phase + step / 12, phase + (step + 1) / 12);
      from = to;
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("phase", new T.Float32BufferAttribute(phases, 1));
  return new T.LineSegments(
    geometry,
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { time: { value: 0 } },
      vertexShader: `attribute float phase; varying float t;
 void main(){ t=phase; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `uniform float time; varying float t;
 void main(){float a=fract(t-time);gl_FragColor=vec4(.025,.31,.54,.77*pow(a,2.)+.07);}`,
    }),
  );
}

function mount(
  host: HTMLDivElement,
  pin: HTMLDivElement,
  samples: Sample[],
  field: Float32Array,
  select: (index: number) => void,
) {
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true });
  const canvas = renderer.domElement;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  host.prepend(canvas);
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 3;
  const texture = new T.TextureLoader().load("/atlas.webp", () => {
    dirty = true;
  });
  texture.anisotropy = 4;
  const density = new Uint8Array(360 * 180);
  for (let i = 0; i < density.length; i++) density[i] = Math.min(255, field[3 * i + 2] * 80);
  const heat = new T.DataTexture(density, 360, 180, T.RedFormat);
  heat.magFilter = T.LinearFilter;
  heat.minFilter = T.LinearFilter;
  heat.needsUpdate = true;
  const earth = new T.Mesh(
    new T.SphereGeometry(1, 160, 96),
    new T.ShaderMaterial({
      uniforms: { mapTex: { value: texture }, heat: { value: heat }, show: { value: 0 } },
      vertexShader: `varying vec2 coord; varying vec3 n; void main(){
 coord=uv;n=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `uniform sampler2D mapTex,heat;uniform float show;varying vec2 coord;varying vec3 n;
 void main(){
 float edge=1.-max(0.,normalize(n).z);
 vec3 color=texture2D(mapTex,coord).rgb;
 vec2 cell=coord*vec2(24.,12.);
 vec2 line=abs(fract(cell-.5)-.5)/fwidth(cell);
 float grid=1.-smoothstep(0.,.85,min(line.x,line.y));
 color-=grid*.09+vec3(.12,.1,.06)*pow(edge,2.);
 float intensity=texture2D(heat,coord).r;
 color=mix(color,vec3(.99,.53,.12),show*intensity*.83);
 gl_FragColor=vec4(color,1.);}`,
    }),
  );
  const positions = samples.map((s) => point(s.lat, s.lon, 1.003));
  const dots = new T.Points(
    new T.BufferGeometry().setFromPoints(positions),
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { size: { value: renderer.getPixelRatio() * 5 } },
      vertexShader: `uniform float size;void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=size;}`,
      fragmentShader: `void main(){gl_FragColor=vec4(.02,.23,.70,1.-smoothstep(.29,.5,distance(gl_PointCoord,vec2(.5))));}`,
    }),
  );
  const currents = streamlines(field);
  scene.add(earth, dots, currents);
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let width = 0,
    height = 0,
    radius = 1,
    zoom = 1,
    index = 0,
    dirty = true,
    frame = 0,
    last = 0;
  let drag: { x: number; y: number; lat: number; lon: number } | undefined;
  const target = new T.Euler();
  function resize() {
    width = host.clientWidth;
    height = host.clientHeight;
    if (!width || !height) return;
    radius = Math.min(width, height) * 0.441 * zoom;
    Object.assign(camera, {
      left: -width / 2 / radius,
      right: width / 2 / radius,
      top: height / 2 / radius,
      bottom: -height / 2 / radius,
    });
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    host.style.setProperty("--diameter", radius * 2 + "px");
    dirty = true;
  }
  function loop(time: number) {
    frame = requestAnimationFrame(loop);
    if (!width || !height || (!dirty && (!currents.visible || reduced || time - last < 33))) return;
    const dx = target.x - scene.rotation.x,
      dy = target.y - scene.rotation.y;
    const moving = Math.abs(dx) + Math.abs(dy) > 0.0001 && !reduced && !drag;
    if (moving) {
      scene.rotation.x += dx * 0.105;
      scene.rotation.y += dy * 0.105;
    } else scene.rotation.copy(target);
    dirty = Boolean(moving);
    last = time;
    if (!reduced) currents.material.uniforms.time.value = time * 0.00048;
    renderer.render(scene, camera);
    const p = positions[index].clone().applyEuler(scene.rotation);
    pin.hidden = p.z < 0;
    pin.style.transform = `translate(${width / 2 + p.x * radius}px,${height / 2 - p.y * radius}px)`;
  }
  function focus(i: number, instant = false) {
    index = i;
    const sample = samples[i];
    target.set(sample.lat * rad, -(90 + sample.lon) * rad, 0);
    target.y -= Math.round((target.y - scene.rotation.y) / (2 * Math.PI)) * 2 * Math.PI;
    if (instant) scene.rotation.copy(target);
    dirty = true;
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    target.copy(scene.rotation);
    drag = { x: e.clientX, y: e.clientY, lat: target.x, lon: target.y };
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    target.x = T.MathUtils.clamp(
      drag.lat + (e.clientY - drag.y) / radius,
      -Math.PI / 2,
      Math.PI / 2,
    );
    target.y = drag.lon + (e.clientX - drag.x) / radius;
    dirty = true;
  };
  canvas.onpointercancel = () => {
    drag = undefined;
  };
  canvas.onpointerup = (e) => {
    const start = drag;
    drag = undefined;
    if (!start || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 5) return;
    let distance = 14,
      nearest = -1;
    positions.forEach((v, i) => {
      const p = v.clone().applyEuler(scene.rotation);
      const d = Math.hypot(
        e.offsetX - width / 2 - p.x * radius,
        e.offsetY - height / 2 + p.y * radius,
      );
      if (p.z > 0 && d < distance) {
        distance = d;
        nearest = i;
      }
    });
    if (nearest >= 0) {
      focus(nearest);
      select(nearest);
    }
  };
  const observer = new ResizeObserver(resize);
  observer.observe(host);
  frame = requestAnimationFrame(loop);
  return {
    focus,
    scale(step: number) {
      zoom = step ? T.MathUtils.clamp(zoom + step, 0.7, 4) : 1;
      resize();
      if (!step) focus(index);
    },
    layers(show: boolean) {
      currents.visible = show;
      earth.material.uniforms.show.value = Number(show);
      dirty = true;
    },
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      for (const item of [earth, dots, currents]) {
        item.geometry.dispose();
        item.material.dispose();
      }
      texture.dispose();
      heat.dispose();
      renderer.dispose();
      canvas.remove();
    },
  };
}

type Props = {
  samples: Sample[];
  index: number;
  select: (index: number) => void;
  field: Float32Array;
  value: string | null;
  actual: string | null;
};
export function Globe({ samples, index, select, field, value, actual }: Props) {
  const host = useRef<HTMLDivElement>(null),
    pin = useRef<HTMLDivElement>(null);
  const globe = useRef<ReturnType<typeof mount> | null>(null);
  const [flow, setFlow] = useState(true);
  const surface = samples[index].family === "surface net";
  useEffect(() => {
    const map = mount(host.current!, pin.current!, samples, field, select);
    globe.current = map;
    map.focus(index, true);
    return () => map.dispose();
  }, [samples, select, field]);
  useEffect(() => globe.current?.focus(index), [index, value !== null]);
  useEffect(() => globe.current?.layers(surface && flow), [flow, surface]);
  return (
    <section className="globe" aria-label="Sample locations">
      <div ref={host} className="space">
        <div ref={pin} className="pin">
          <i />
          {value && (
            <div className="flag">
              Physics estimate<b>{value} pieces/m³</b>
              {actual && <span>Measured {actual}</span>}
            </div>
          )}
        </div>
      </div>
      <div className="map-tools">
        <button aria-label="Zoom in" onClick={() => globe.current?.scale(0.3)}>
          <Plus size={17} />
        </button>
        <button aria-label="Zoom out" onClick={() => globe.current?.scale(-0.3)}>
          <Minus size={17} />
        </button>
        <button aria-label="Center sample" onClick={() => globe.current?.scale(0)}>
          <LocateFixed size={17} />
        </button>
      </div>
      {surface ? (
        <button className="flow" aria-pressed={flow} onClick={() => setFlow(!flow)}>
          <Waves size={17} /> {flow ? "Hide drift" : "Show drift"}
        </button>
      ) : (
        <span className="flow">No drift adjustment</span>
      )}
    </section>
  );
}
