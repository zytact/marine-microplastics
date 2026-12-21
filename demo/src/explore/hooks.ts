import { useEffect, useRef, useState } from "react";
import type { Field } from "../geo";
import { steps, type Release } from "./simulation";
import type { Request, Response } from "./simulation.worker";
import { createSphere, type Pick, type Rotation, type Sphere } from "./sphere";

export function useSphere(
  field: Field,
  events: { onPick?: (pick: Pick) => void; onRotate?: (rotation: Rotation) => void } = {},
) {
  const host = useRef<HTMLDivElement>(null);
  const [sphere, setSphere] = useState<Sphere | null>(null);
  const latest = useRef(events);
  latest.current = events;
  useEffect(() => {
    const created = createSphere(host.current!, field, {
      onPick: (pick) => latest.current.onPick?.(pick),
      onRotate: (rotation) => latest.current.onRotate?.(rotation),
    });
    setSphere(created);
    return () => created.dispose();
  }, [field]);
  return { host, sphere };
}

export type Simulation = {
  frames: Uint16Array[];
  shares: number[];
  ready: number;
};

let runs = 0;

export function useSimulation(field: Field, release: Release | null) {
  const worker = useRef<Worker | null>(null);
  const store = useRef<Simulation>({ frames: [], shares: [], ready: 0 });
  const [ready, setReady] = useState(0);
  const key = JSON.stringify(release);
  useEffect(() => {
    worker.current = new Worker(new URL("./simulation.worker.ts", import.meta.url), { type: "module" });
    return () => worker.current?.terminate();
  }, []);
  useEffect(() => {
    if (!release || !worker.current) return;
    const run = ++runs;
    store.current = { frames: [], shares: [], ready: 0 };
    setReady(0);
    let scheduled = 0;
    worker.current.onmessage = ({ data }: MessageEvent<Response>) => {
      if (data.run !== run) return;
      store.current.frames[data.index] = data.frame;
      store.current.shares[data.index] = data.share;
      store.current.ready = data.index + 1;
      if (!scheduled)
        scheduled = requestAnimationFrame(() => {
          scheduled = 0;
          setReady(store.current.ready);
        });
    };
    const request: Request = { run, field, release };
    worker.current.postMessage(request);
    return () => cancelAnimationFrame(scheduled);
  }, [field, key]);
  return { simulation: store.current, ready, complete: ready > steps };
}

export function usePlayback(limit: number, stepsPerSecond = 24) {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const bound = useRef(limit);
  bound.current = limit;
  useEffect(() => {
    if (!playing) return;
    let frame = 0,
      last = performance.now();
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      setTime((t) => {
        const next = Math.min(steps, t + dt * stepsPerSecond);
        if (next >= steps) setPlaying(false);
        return Math.min(next, Math.max(0, bound.current - 1));
      });
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, stepsPerSecond]);
  return {
    time,
    playing,
    seek: (t: number) => setTime(Math.max(0, Math.min(steps, t))),
    play: (on: boolean) => {
      if (on) setTime((t) => (t >= steps ? 0 : t));
      setPlaying(on);
    },
  };
}

export function useInView<T extends Element>(threshold = 0.35) {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) setSeen(true);
      },
      { threshold },
    );
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, [threshold]);
  return { ref, seen };
}
