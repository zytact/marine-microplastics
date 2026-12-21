import { simulate, steps, type Release } from "./simulation";

export type Request = { run: number; field: Float32Array; release: Release };
export type Response = { run: number; index: number; frame: Uint16Array; share: number };

let current = 0;

self.onmessage = ({ data }: MessageEvent<Request>) => {
  current = data.run;
  const next = simulate(data.field, data.release);
  let index = 0;
  const tick = () => {
    if (data.run !== current) return;
    const deadline = performance.now() + 12;
    while (index <= steps && performance.now() < deadline) {
      const { frame, share } = next();
      const message: Response = { run: data.run, index, frame, share };
      postMessage(message, { transfer: [frame.buffer] });
      index++;
    }
    if (index <= steps) setTimeout(tick, 0);
  };
  tick();
};
