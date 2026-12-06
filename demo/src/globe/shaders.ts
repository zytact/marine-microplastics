export const EARTH_VERTEX = `
varying vec2 vUv;
varying vec3 vNormal;
void main() {
  vUv = uv;
  vNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const EARTH_FRAGMENT = `
uniform sampler2D uOcean;
uniform vec3 uOceanDeep;
uniform vec3 uOceanShelf;
uniform vec3 uLand;
uniform vec3 uRim;
varying vec2 vUv;
varying vec3 vNormal;
void main() {
  vec4 sampled = texture2D(uOcean, vUv);
  float ocean = sampled.r;
  float shelf = smoothstep(0.35, 0.95, sampled.g);
  vec3 water = mix(uOceanShelf, uOceanDeep, shelf);
  vec3 base = mix(uLand, water, smoothstep(0.35, 0.6, ocean));
  vec3 light = normalize(vec3(-0.45, 0.55, 0.75));
  float diffuse = 0.42 + 0.58 * max(dot(vNormal, light), 0.0);
  float rim = pow(1.0 - max(dot(vNormal, vec3(0.0, 0.0, 1.0)), 0.0), 2.6);
  gl_FragColor = vec4(base * diffuse + uRim * rim * 0.35, 1.0);
}
`;

export const ATMOSPHERE_VERTEX = `
varying vec3 vNormal;
void main() {
  vNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const ATMOSPHERE_FRAGMENT = `
uniform vec3 uColor;
varying vec3 vNormal;
void main() {
  float intensity = pow(max(0.62 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 0.0), 3.0);
  gl_FragColor = vec4(uColor, 1.0) * intensity * 1.15;
}
`;

export const POINT_VERTEX = `
attribute vec3 aFrom;
attribute vec3 aColor;
attribute float aSize;
attribute float aRing;
uniform float uMix;
uniform float uScale;
uniform float uRadius;
varying vec3 vColor;
varying float vRing;
void main() {
  vec3 surface = normalize(mix(aFrom, position, uMix)) * uRadius;
  vec4 viewPosition = modelViewMatrix * vec4(surface, 1.0);
  gl_Position = projectionMatrix * viewPosition;
  gl_PointSize = aSize * uScale / -viewPosition.z;
  vColor = aColor;
  vRing = aRing;
}
`;

export const POINT_FRAGMENT = `
uniform float uOpacity;
varying vec3 vColor;
varying float vRing;
void main() {
  float d = length(gl_PointCoord - vec2(0.5));
  if (d > 0.5) discard;
  float edge = 1.0 - smoothstep(0.38, 0.5, d);
  float band = smoothstep(0.27, 0.33, d);
  vec3 color = mix(vColor, vec3(1.0, 0.9, 0.62), vRing * band);
  gl_FragColor = vec4(color, edge * uOpacity);
}
`;
