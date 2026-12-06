export interface Random {
  uniform(): number;
  normal(): number;
}

export interface RandomSnapshot {
  state: number;
  spareNormal: number | null;
}

export interface SnapshotRandom extends Random {
  snapshot(): RandomSnapshot;
  restore(snapshot: RandomSnapshot): void;
}

export function seededRandom(seed: number): SnapshotRandom {
  let state = seed >>> 0;
  let spareNormal: number | null = null;

  const uniform = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const normal = (): number => {
    if (spareNormal !== null) {
      const value = spareNormal;
      spareNormal = null;
      return value;
    }
    const radius = Math.sqrt(-2 * Math.log(1 - uniform()));
    const angle = 2 * Math.PI * uniform();
    spareNormal = radius * Math.sin(angle);
    return radius * Math.cos(angle);
  };

  const snapshot = (): RandomSnapshot => ({ state, spareNormal });

  const restore = (saved: RandomSnapshot): void => {
    state = saved.state;
    spareNormal = saved.spareNormal;
  };

  return { uniform, normal, snapshot, restore };
}
