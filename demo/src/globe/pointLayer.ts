import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  NormalBlending,
  ShaderMaterial,
} from "three";
import { POINT_FRAGMENT, POINT_VERTEX } from "./shaders.ts";

const PIXELS_PER_UNIT_DEPTH = 3;

type AttributeName = "position" | "aFrom" | "aColor" | "aSize" | "aRing";

const ITEM_SIZES: Record<AttributeName, number> = {
  position: 3,
  aFrom: 3,
  aColor: 3,
  aSize: 1,
  aRing: 1,
};

export class PointLayer {
  readonly geometry = new BufferGeometry();
  readonly material: ShaderMaterial;
  readonly arrays: Record<AttributeName, Float32Array>;
  private readonly attributes: Record<AttributeName, BufferAttribute>;
  private readonly uniforms = {
    uMix: { value: 1 },
    uScale: { value: 1 },
    uRadius: { value: 1 },
    uOpacity: { value: 1 },
  };

  constructor(count: number, radius: number, style: { additive: boolean; opacity: number }) {
    const buffer = (name: AttributeName) => new Float32Array(count * ITEM_SIZES[name]);
    this.arrays = {
      position: buffer("position"),
      aFrom: buffer("aFrom"),
      aColor: buffer("aColor"),
      aSize: buffer("aSize"),
      aRing: buffer("aRing"),
    };
    const attribute = (name: AttributeName) =>
      new BufferAttribute(this.arrays[name], ITEM_SIZES[name]);
    this.attributes = {
      position: attribute("position"),
      aFrom: attribute("aFrom"),
      aColor: attribute("aColor"),
      aSize: attribute("aSize"),
      aRing: attribute("aRing"),
    };
    for (const [name, value] of Object.entries(this.attributes)) {
      this.geometry.setAttribute(name, value);
    }
    this.uniforms.uRadius.value = radius;
    this.uniforms.uOpacity.value = style.opacity;
    this.material = new ShaderMaterial({
      uniforms: { ...this.uniforms },
      vertexShader: POINT_VERTEX,
      fragmentShader: POINT_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: style.additive ? AdditiveBlending : NormalBlending,
    });
  }

  setFrame(pixelRatio: number, mix = 1): void {
    this.uniforms.uScale.value = pixelRatio * PIXELS_PER_UNIT_DEPTH;
    this.uniforms.uMix.value = mix;
  }

  upload(...names: AttributeName[]): void {
    for (const name of names) {
      this.attributes[name].needsUpdate = true;
    }
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
