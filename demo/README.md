# Ocean audit workbench

A static 3D workbench for presenting the microplastic transfer audit. It runs the project's five-year Lagrangian drift on the 1° NOAA drifter field, plots every NCEI and external sample, contrasts random and study-grouped splits, and evaluates the real LightGBM models in the browser. There is no backend at runtime.

## Run it

Generate the data once from the repository root. The script imports `core.py`, `experiments.py` and `external.py`, fits the exported models on all 16,988 NCEI samples and writes `demo/public/data/` (gitignored, about 4.6 MB).

```sh
.venv/bin/python demo/scripts/export_data.py
```

Then, inside `demo/`:

```sh
pnpm install
pnpm dev
```

`pnpm build` writes a static site to `dist/` that works offline.

## Checks

```sh
pnpm typecheck
pnpm check
pnpm test
pnpm build
```

`pnpm test` compares the TypeScript tree evaluator with 12 Python LightGBM predictions (tolerance 1e-5), and covers particle advection, haversine distance and the reliability flags.

## Keyboard

The header buttons show their shortcut in a tooltip.

| Key    | Action                                      |
| ------ | ------------------------------------------- |
| 1 to 4 | Switch mode                                 |
| Space  | Play or pause the drift                     |
| P      | Presentation mode, hides the inspector rail |
| R      | Reset the camera                            |
| A      | Toggle auto-rotation                        |
| Esc    | Close the sample inspector                  |

## What the browser simulation reproduces

The drift step matches `core.lagrangian_accumulation_field()`: 5-day steps, 0.15° Gaussian diffusion, longitude wrap, latitude clamp, and particles that would enter land keep their previous position. The browser uses its own seeded random generator, so particle paths differ from the Python run. The accumulation overlay is the exact field the models use.

The uncertainty probe reads `lag_acc` from the nearest ocean cell, as `core.with_features()` does. The ensemble band uses the median audited ensemble half-width from `artifacts/audit_intervals.csv`, not a live ensemble. The wide-interval flag compares against the 75th percentile of out-of-fold study-grouped CQR widths over NCEI.
