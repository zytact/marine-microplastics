import * as T from "three";

export const rad = Math.PI / 180;
export const columns = 360;
export const rows = 180;
export const cells = columns * rows;
export const stride = 4;

export type Field = Float32Array;

export function point(lat: number, lon: number, r = 1) {
  return new T.Vector3().setFromSphericalCoords(r, (90 - lat) * rad, (90 + lon) * rad);
}

export function cellCenter(cell: number) {
  return { lat: Math.floor(cell / columns) - 89.5, lon: (cell % columns) - 179.5 };
}

export function isOcean(field: Field, cell: number) {
  return field[stride * cell + 3] > 0;
}

export function nearestOcean(field: Field, lat: number, lon: number) {
  const a = Math.sin(lat * rad),
    b = Math.cos(lat * rad);
  let best = -Infinity,
    nearest = 0;
  for (let cell = 0; cell < cells; cell++) {
    if (!isOcean(field, cell)) continue;
    const c = cellCenter(cell);
    const dot =
      a * Math.sin(c.lat * rad) + b * Math.cos(c.lat * rad) * Math.cos((c.lon - lon) * rad);
    if (dot > best) {
      best = dot;
      nearest = cell;
    }
  }
  return nearest;
}

export function greatCircleKm(lat1: number, lon1: number, lat2: number, lon2: number) {
  const h =
    Math.sin(((lat2 - lat1) * rad) / 2) ** 2 +
    Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(((lon2 - lon1) * rad) / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(h)));
}

export function coordinate(value: number, positive: string, negative: string, digits = 4) {
  return Math.abs(value).toFixed(digits) + "° " + (value >= 0 ? positive : negative);
}

export function streamlines(field: Field, tint: "flat" | "speed" = "flat") {
  const positions: number[] = [],
    phases: number[] = [],
    speeds: number[] = [];
  const day = 86400 / 6371000 / rad;
  for (let start = 0; start < cells; start += 5) {
    const cell = start + Math.floor(((start * 0.618034) % 1) * 5);
    let y = Math.floor(cell / columns),
      x = cell % columns;
    let from = point(y - 89.5, x - 179.5, 1.002);
    for (let step = 0; step < 12; step++) {
      const i = stride * (Math.round(y) * columns + ((Math.round(x) + columns) % columns));
      const u = field[i],
        v = field[i + 1];
      if (!u && !v) break;
      x += (2 * day * u) / Math.max(0.16, Math.cos((y - 89.5) * rad));
      y += 2 * day * v;
      const to = point(y - 89.5, x - 179.5, 1.002);
      positions.push(from.x, from.y, from.z, to.x, to.y, to.z);
      const phase = (start * 0.618034) % 1;
      phases.push(phase + step / 12, phase + (step + 1) / 12);
      const speed = Math.min(1, Math.hypot(u, v) / 0.35);
      speeds.push(speed, speed);
      from = to;
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("phase", new T.Float32BufferAttribute(phases, 1));
  geometry.setAttribute("speed", new T.Float32BufferAttribute(speeds, 1));
  return new T.LineSegments(
    geometry,
    new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { time: { value: 0 }, bySpeed: { value: tint === "speed" ? 1 : 0 } },
      vertexShader: `attribute float phase,speed; varying float t,s;
 void main(){ t=phase;s=speed; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `uniform float time,bySpeed; varying float t,s;
 void main(){float a=fract(t-time);
 vec3 c=mix(vec3(.025,.31,.54),mix(vec3(.36,.62,.86),vec3(.03,.16,.5),s),bySpeed);
 gl_FragColor=vec4(c,.77*pow(a,2.)+.07);}`,
    }),
  );
}
