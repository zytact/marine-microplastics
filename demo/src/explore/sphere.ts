import * as T from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { cells, columns, point, rad, streamlines, stride, type Field } from "../geo";
import { encoded } from "./simulation";

export type Layer = "currents" | "reference" | "heat" | "particles";
export type Marker = {
  id: string;
  lat: number;
  lon: number;
  kind: "gyre" | "source" | "pin" | "target";
  label?: string;
  tone?: number;
};
export type Pick = { lat: number; lon: number; x: number; y: number };
export type Rotation = { x: number; y: number };

export const tones = ["#134db6", "#d13f25", "#0f7f72"];

function heatTexture() {
  const texture = new T.DataTexture(new Uint8Array(cells), columns, 180, T.RedFormat);
  texture.wrapS = T.RepeatWrapping;
  texture.magFilter = texture.minFilter = T.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

function smoothCounts(frame: Uint16Array, pixels: Uint8Array) {
  const bins = new Float32Array(cells),
    temp = new Float32Array(cells);
  for (let i = 0; i < frame.length; i += 2) {
    const x = Math.floor((frame[i] * columns) / (encoded + 1)),
      y = Math.min(179, Math.floor((frame[i + 1] * 180) / (encoded + 1)));
    bins[y * columns + x]++;
  }
  const kernel = [1, 4, 6, 4, 1];
  for (let i = 0; i < cells; i++) {
    const x = i % columns,
      row = i - x;
    let sum = 0;
    for (let k = -2; k <= 2; k++) sum += kernel[k + 2] * bins[row + ((x + k + columns) % columns)];
    temp[i] = sum / 16;
  }
  for (let i = 0; i < cells; i++) {
    let sum = 0;
    for (let k = -2; k <= 2; k++) sum += kernel[k + 2] * (temp[i + k * columns] ?? 0);
    pixels[i] = Math.min(255, Math.round((255 * Math.log1p(sum / 16)) / Math.log(41)));
  }
}

const particleVertex = `
attribute vec2 a; attribute vec2 b;
uniform float blend, size; uniform int groups;
varying float tone;
vec3 sphere(vec2 c){
  float lon=radians(c.x*360.-180.), lat=radians(c.y*180.-90.);
  return 1.004*vec3(cos(lat)*cos(lon), sin(lat), -cos(lat)*sin(lon));
}
void main(){
  vec2 c = abs(b.x-a.x) > .5 ? b : mix(a,b,blend);
  tone = groups > 0 ? float(gl_VertexID % groups) : -1.;
  gl_Position = projectionMatrix*modelViewMatrix*vec4(sphere(c),1.);
  gl_PointSize = size;
}`;

const particleFragment = `
uniform vec3 base; uniform vec3 palette[3]; uniform float alpha;
varying float tone;
void main(){
  float d = distance(gl_PointCoord, vec2(.5));
  vec3 color = tone < 0. ? base : tone < .5 ? palette[0] : tone < 1.5 ? palette[1] : palette[2];
  gl_FragColor = vec4(color, alpha*(1.-smoothstep(.3,.5,d)));
}`;

export function createSphere(
  host: HTMLDivElement,
  field: Field,
  events: { onPick?: (pick: Pick) => void; onRotate?: (rotation: Rotation) => void } = {},
) {
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: false });
  const canvas = renderer.domElement;
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  host.prepend(canvas);
  const overlay = document.createElement("div");
  overlay.className = "markers";
  host.append(overlay);
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
  camera.position.z = 3;

  const map = new T.TextureLoader().load("/atlas.webp");
  map.anisotropy = 4;
  const reference = new Uint8Array(cells);
  for (let i = 0; i < cells; i++) reference[i] = Math.min(255, field[stride * i + 2] * 80);
  const referenceTexture = new T.DataTexture(reference, columns, 180, T.RedFormat);
  referenceTexture.magFilter = referenceTexture.minFilter = T.LinearFilter;
  referenceTexture.needsUpdate = true;
  const live = heatTexture();

  const earth = new T.Mesh(
    new T.SphereGeometry(1, 160, 96),
    new T.ShaderMaterial({
      uniforms: {
        mapTex: { value: map },
        reference: { value: referenceTexture },
        live: { value: live },
        showReference: { value: 0 },
        showLive: { value: 0 },
      },
      vertexShader: `varying vec2 coord; varying vec3 n; void main(){
 coord=uv;n=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
      fragmentShader: `uniform sampler2D mapTex,reference,live;uniform float showReference,showLive;
 varying vec2 coord;varying vec3 n;
 void main(){
 float edge=1.-max(0.,normalize(n).z);
 vec3 color=texture2D(mapTex,coord).rgb;
 vec2 cell=coord*vec2(24.,12.);
 vec2 line=abs(fract(cell-.5)-.5)/fwidth(cell);
 float grid=1.-smoothstep(0.,.85,min(line.x,line.y));
 color-=grid*.09+vec3(.12,.1,.06)*pow(edge,2.);
 color=mix(color,vec3(.99,.53,.12),showReference*texture2D(reference,coord).r*.83);
 float v=texture2D(live,coord).r;
 vec3 ramp=v<.55?mix(vec3(.55,.76,.96),vec3(.075,.3,.71),v/.55):mix(vec3(.075,.3,.71),vec3(.82,.25,.15),(v-.55)/.45);
 color=mix(color,ramp,showLive*smoothstep(.03,.25,v)*.9);
 gl_FragColor=vec4(color,1.);}`,
    }),
  );

  const currents = streamlines(field, "speed");
  currents.visible = false;

  const particleGeometry = new T.BufferGeometry();
  const particleMaterial = new T.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      blend: { value: 0 },
      size: { value: 2 },
      groups: { value: 0 },
      alpha: { value: 0.75 },
      base: { value: new T.Color("#0d3d8f") },
      palette: { value: tones.map((c) => new T.Color(c)) },
    },
    vertexShader: particleVertex,
    fragmentShader: particleFragment,
  });
  const particles = new T.Points(particleGeometry, particleMaterial);
  particles.frustumCulled = false;

  const dotGeometry = new T.BufferGeometry();
  const dots = new T.Points(
    dotGeometry,
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { size: { value: renderer.getPixelRatio() * 3.2 } },
      vertexShader: `attribute vec3 color; varying vec3 c; uniform float size;
 void main(){c=color;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_PointSize=size;}`,
      fragmentShader: `varying vec3 c;void main(){gl_FragColor=vec4(c,.62*(1.-smoothstep(.29,.5,distance(gl_PointCoord,vec2(.5)))));}`,
    }),
  );

  const trailMaterial = new LineMaterial({ color: "#d13f25", linewidth: 3 });
  let trail = new Line2(new LineGeometry(), trailMaterial);
  trail.visible = false;

  scene.add(earth, currents, dots, particles, trail);

  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let width = 0,
    height = 0,
    radius = 1,
    zoom = 1,
    frame = 0,
    visible = true,
    spin = false,
    markers: { marker: Marker; element: HTMLDivElement; position: T.Vector3 }[] = [];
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
    trailMaterial.resolution.set(width, height);
    host.style.setProperty("--diameter", radius * 2 + "px");
  }

  function project(position: T.Vector3) {
    const p = position.clone().applyEuler(scene.rotation);
    return { x: width / 2 + p.x * radius, y: height / 2 - p.y * radius, visible: p.z > 0 };
  }

  function loop(time: number) {
    frame = requestAnimationFrame(loop);
    if (!visible || !width || !height) return;
    if (spin && !drag) target.y += 0.0016;
    const dx = target.x - scene.rotation.x,
      dy = target.y - scene.rotation.y;
    if (Math.abs(dx) + Math.abs(dy) > 0.00001 && !reduced && !drag) {
      scene.rotation.x += dx * 0.1;
      scene.rotation.y += dy * 0.1;
    } else scene.rotation.copy(target);
    if (!reduced) currents.material.uniforms.time.value = time * 0.00048;
    renderer.render(scene, camera);
    for (const { element, position } of markers) {
      const p = project(position);
      element.hidden = !p.visible;
      element.style.transform = `translate(${p.x}px,${p.y}px)`;
    }
  }

  function setTarget(x: number, y: number, instant: boolean) {
    target.set(T.MathUtils.clamp(x, -Math.PI / 2, Math.PI / 2), y, 0);
    if (instant) scene.rotation.copy(target);
  }

  function focus(lat: number, lon: number, instant = false) {
    let y = -(90 + lon) * rad;
    y -= Math.round((y - scene.rotation.y) / (2 * Math.PI)) * 2 * Math.PI;
    setTarget(lat * rad, y, instant);
    events.onRotate?.({ x: target.x, y: target.y });
  }

  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    target.copy(scene.rotation);
    drag = { x: e.clientX, y: e.clientY, lat: target.x, lon: target.y };
  };
  canvas.onpointermove = (e) => {
    if (!drag) return;
    setTarget(drag.lat + (e.clientY - drag.y) / radius, drag.lon + (e.clientX - drag.x) / radius, false);
    events.onRotate?.({ x: target.x, y: target.y });
  };
  canvas.onpointercancel = () => {
    drag = undefined;
  };
  canvas.onpointerup = (e) => {
    const start = drag;
    drag = undefined;
    if (!start || Math.hypot(e.clientX - start.x, e.clientY - start.y) > 5) return;
    const sx = (e.offsetX - width / 2) / radius,
      sy = -(e.offsetY - height / 2) / radius;
    const r2 = sx * sx + sy * sy;
    if (r2 > 1) return;
    const v = new T.Vector3(sx, sy, Math.sqrt(1 - r2)).applyQuaternion(
      new T.Quaternion().setFromEuler(scene.rotation).invert(),
    );
    events.onPick?.({
      lat: Math.asin(v.y) / rad,
      lon: Math.atan2(-v.z, v.x) / rad,
      x: e.offsetX,
      y: e.offsetY,
    });
  };

  const sizeObserver = new ResizeObserver(resize);
  sizeObserver.observe(host);
  const viewObserver = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
  });
  viewObserver.observe(host);
  frame = requestAnimationFrame(loop);

  let a: T.BufferAttribute | undefined, b: T.BufferAttribute | undefined;
  const pixels = live.image.data as Uint8Array;

  return {
    setLayer(layer: Layer, on: boolean) {
      if (layer === "currents") currents.visible = on;
      if (layer === "particles") particles.visible = on;
      if (layer === "reference") earth.material.uniforms.showReference.value = Number(on);
      if (layer === "heat") earth.material.uniforms.showLive.value = Number(on);
    },
    setParticles(from: Uint16Array, to: Uint16Array, blend: number, groups: number) {
      const count = from.length / 2;
      if (!a || a.array !== from) {
        a = new T.BufferAttribute(from, 2, true);
        particleGeometry.setAttribute("a", a);
      }
      if (!b || b.array !== to) {
        b = new T.BufferAttribute(to, 2, true);
        particleGeometry.setAttribute("b", b);
      }
      if (!particleGeometry.getAttribute("position") || particleGeometry.getAttribute("position").count !== count)
        particleGeometry.setAttribute("position", new T.BufferAttribute(new Float32Array(count * 3), 3));
      particleGeometry.setDrawRange(0, count);
      const u = particleMaterial.uniforms;
      u.blend.value = blend;
      u.groups.value = groups;
      const density = count > 40000 ? 1.5 : count > 15000 ? 2 : count > 5000 ? 2.6 : 3.4;
      u.size.value = density * renderer.getPixelRatio() * Math.sqrt(zoom);
      u.alpha.value = count > 40000 ? 0.5 : count > 15000 ? 0.62 : 0.78;
    },
    setHeat(snapshot: Uint16Array) {
      smoothCounts(snapshot, pixels);
      live.needsUpdate = true;
    },
    setDots(lat: number[], lon: number[], colors: Float32Array) {
      dotGeometry.setFromPoints(lat.map((y, i) => point(y, lon[i], 1.003)));
      dotGeometry.setAttribute("color", new T.BufferAttribute(colors, 3));
    },
    setDotColors(colors: Float32Array) {
      dotGeometry.setAttribute("color", new T.BufferAttribute(colors, 3));
    },
    setTrail(path: { lat: number; lon: number }[]) {
      scene.remove(trail);
      trail.geometry.dispose();
      trail = new Line2(new LineGeometry(), trailMaterial);
      trail.visible = path.length > 1;
      if (trail.visible)
        trail.geometry.setPositions(path.flatMap((p) => point(p.lat, p.lon, 1.006).toArray()));
      scene.add(trail);
    },
    setMarkers(next: Marker[]) {
      overlay.replaceChildren();
      markers = next.map((marker) => {
        const element = document.createElement("div");
        element.className = "marker " + marker.kind;
        if (marker.tone !== undefined) element.style.setProperty("--tone", tones[marker.tone]);
        element.dataset.id = marker.id;
        element.append(document.createElement("i"));
        if (marker.label) {
          const label = document.createElement("span");
          label.textContent = marker.label;
          element.append(label);
        }
        overlay.append(element);
        return { marker, element, position: point(marker.lat, marker.lon, 1.004) };
      });
    },
    screen(lat: number, lon: number) {
      return project(point(lat, lon, 1));
    },
    focus,
    setRotation({ x, y }: Rotation) {
      setTarget(x, y, false);
    },
    spin(on: boolean) {
      spin = on;
    },
    scale(step: number) {
      zoom = step ? T.MathUtils.clamp(zoom + step, 0.7, 4) : 1;
      resize();
    },
    reset() {
      zoom = 1;
      resize();
      setTarget(0.35, target.y, false);
    },
    dispose() {
      cancelAnimationFrame(frame);
      sizeObserver.disconnect();
      viewObserver.disconnect();
      trail.geometry.dispose();
      trailMaterial.dispose();
      for (const item of [earth, currents, dots, particles]) {
        item.geometry.dispose();
        (item.material as T.Material).dispose();
      }
      for (const texture of [map, referenceTexture, live]) texture.dispose();
      renderer.dispose();
      canvas.remove();
      overlay.remove();
    },
  };
}

export type Sphere = ReturnType<typeof createSphere>;
