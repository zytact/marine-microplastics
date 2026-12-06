# Interactive 3D ocean transport simulation and audit workbench spec

## Purpose

Build a self-contained, offline-capable interactive 3D presentation workbench in `demo/` for the B.Tech semester project "What Transfers Across Studies? An Internal and External Audit of Machine Learning for Marine Microplastic Concentrations."

The UI is NOT a black-box "upload data to predict microplastics" product. It is a scientific simulation and audit workbench designed for a live presentation on a projector. It lets the presenter run the project's actual 5-year Lagrangian ocean drift simulation in 3D, toggle the NOAA NCEI `10^6` archive unit fix live, contrast random splits with study-grouped splits on the globe, and probe why naive ocean prediction fails compared with protocol effects and study-grouped CQR uncertainty intervals.

## Scope and constraints

- All new application code lives under `demo/`.
- Do NOT modify `paper/`, `briefing/`, `core.py`, `experiments.py`, `experiments_v2.py`, `experiments_v3.py`, `external.py`, or `PROGRESS.md`.
- Static offline architecture: no live Python backend server required at runtime. A single Python export script `demo/scripts/export_data.py` runs via `.venv/bin/python` to generate static JSON/binary assets into `demo/public/data/`.
- `demo/public/data/` is gitignored and generated reproducibly by `demo/scripts/export_data.py`.
- Zero external CDN dependencies at runtime (all coastlines, fonts fallback, drifter grids, sample points, and exported LightGBM trees load locally from `demo/public/data/` or bundled assets).
- Never display or link to any GitHub repository URL.

## Tech stack and coding standards

- React + TypeScript + Tailwind CSS + Three.js (`three`, `@react-three/fiber`, `@react-three/drei`) + Vite (`vite-plus` via `vp` / `pnpm`, or standard Vite with `oxlint` and `oxfmt` if `vite-plus` conflicts with R3F). Use `pnpm`.
- Strict TypeScript (`strict: true`, `noUncheckedIndexedAccess: true`). Zero `any` types anywhere in `demo/`.
- Zero comments in all source files (`.ts`, `.tsx`, `.py`, `.css`). Code must be self-explanatory through clear naming and structure.
- Writing style for all UI copy, labels, tooltips, and documentation:
  - No em dashes, en dashes, or hyphen-as-dash substitutes. Use periods or commas.
  - Sentence case headings.
  - Active voice, plain concrete wording with exact numbers from the repo's `artifacts/*.csv` outputs.
- Automated tests using Vitest (`vp test` or `pnpm test`) covering:
  1. The TypeScript LightGBM decision-tree evaluator against exact Python LightGBM predictions on fixture rows.
  2. The Lagrangian particle advection step physics (ocean mask boundary behavior, longitude wrapping at 0/360, latitude clamping, deterministic seeded step).
  3. Reliability flag and haversine nearest-neighbor logic.

## Data export pipeline (`demo/scripts/export_data.py`)

Runs with `.venv/bin/python demo/scripts/export_data.py` from the repository root and imports directly from `core.py`, `experiments.py`, `experiments_v2.py`, and `external.py` without duplicating their scientific definitions. Produces compact static assets in `demo/public/data/`:

1. `coastlines.json`: simplified ocean coastlines parsed directly from `data/environment/ne_10m_coastline.zip` (`ne_10m_coastline.shp`) with pure Python `struct` (thinned cleanly so file size stays under 500 KB while preserving clear continent silhouettes on a 3D globe).
2. `drifter_grid.json` (or `.bin` + metadata JSON): the exact 180x360 1-degree `u` velocity, `v` velocity, `ocean_mask`, `lag_acc` smoothed 5-year accumulation field (from `core.lagrangian_accumulation_field()`), and surface current speed (`hypot(u, v)`), quantized compactly (e.g. Float32 binary or compact typed JSON).
3. `samples.json` (or columnar typed JSON/binary):
   - All `16,988` NOAA NCEI ocean-water samples from `core.load_data()` (`lat`, `lon`, `year`, `ocean`, `method`, `method_family`, `mesh`, `depth`, `conc`, `y`, `archived_y`, `study`, `organization`, `lag_acc`, `is_unit_fix_study` for Barrows/Dehm, `is_bongo` for Arteaga, plus `random_fold` from `KFold(5, shuffle=True, random_state=0)` and `study_fold` from `GroupKFold(5, shuffle=True, random_state=0)`).
   - All `3,044` external samples from `external.py` (`AOMI`, `PANGAEA`, `Zhao et al. compilation`) with the same coordinate, protocol, concentration, `archive`, and `study` fields.
4. `benchmarks.json`: exact numbers read directly from `artifacts/` CSVs (`v2_global_benchmark.csv`, `v2_sensitivity.csv`, `v2_study_bootstrap.csv`, `v3_random_split.csv`, `audit_intervals.csv`, `audit_flags.csv`, `external_scores.csv`, `external_intervals.csv`), never hardcoded by hand in TypeScript.
5. `models.json`: real trained LightGBM models fitted on the full NCEI dataset using the exact feature pipelines in `core.py` and `experiments.py`, exported via `booster_.dump_model()` (compact tree structure only):
   - `baseline`: full-feature LightGBM (`predict_baseline`)
   - `constrained`: shallow monotonic Huber protocol LightGBM (`predict_constrained_protocol`)
   - `physics`: Within-Between Physics (`within_study_slope` beta + shallow protocol tree on residual target)
   - `cqr_lo` and `cqr_hi`: 5% and 95% quantile LightGBM models plus the study-weighted conformal quantile `q_cqr_study` (from 4-fold study-grouped inner CV matching `experiments.py:interval_split`)
   - `ensemble_spread_ref`: median 10-seed ensemble half-width (`1.645 * std`) or 10 lightweight seed trees/std lookup so the probe compares real ensemble spread vs study-grouped CQR.
   - `preprocessing`: exact `SimpleImputer` training medians and `OneHotEncoder` category order, training mesh min/max bounds (`mesh_min`, `mesh_max`), and offset. Same-family NCEI coordinates for haversine nearest-neighbor distance (`> 500 km` flag) are built directly from `samples.json` at load time to avoid duplicating coordinates.
   - `verification_fixtures`: 12 sample input vectors with their exact Python LightGBM predictions so Vitest tests verify TypeScript tree evaluation matches Python to within `1e-5`.

## Interactive 3D UI requirements

### Visual direction and layout

- Deep oceanic scientific aesthetic (dark slate-navy background, matte bathymetric ocean sphere, crisp luminous vector coastlines, subtle 30-degree graticule lines, atmospheric Fresnel rim glow).
- Full-bleed 3D canvas (`100vw x 100vh`) with clean floating glassmorphic HUD panels that never crowd the globe.
- Top bar: concise project title, 4-mode navigation tabs, quick camera reset, auto-rotate toggle, and a **Presentation Mode** toggle (`P` shortcut) that collapses side panels so the 3D globe fills the projector screen.
- Smooth `OrbitControls` with damping, plus smooth camera fly-to transitions when selecting an ocean gyre or audit study.
- Responsive and crisp at 1280x720 and 1920x1080 projector resolutions.

### Mode 1: five-year Lagrangian drift simulation (default mode)

- Runs live particle advection directly in WebGL/Three.js (`20,000` to `30,000` particles) on the exact 1-degree NOAA `u`/`v` velocity field using the exact physics from `core.py`:
  - Uniform random release across valid ocean cells at `t = 0`.
  - Each simulation step advances 5 days (`dt = 5 * 86400 s`) with `sigma = 0.15 deg` isotropic Gaussian diffusion, longitude wrap `[0, 360)`, latitude clamp, and ocean-mask boundary reflection (particles attempting to enter land stay at their prior ocean position).
  - Runs up to `365` steps (5.0 years).
- Interactive controls:
  - Play / Pause toggle (`Space` shortcut when focused outside inputs).
  - Reset / Re-seed uniform ocean button.
  - Speed selector (`1x`, `3x`, `6x`).
  - Interactive timeline scrubber (`Year 0.0` to `Year 5.0`, displaying current step `k / 365` and elapsed days) that smoothly steps forward or replays deterministically from the current seed when scrubbed backward.
  - Layer toggles:
    - Animated particles ON/OFF (colored along a perceptual teal-to-amber velocity/density ramp).
    - Smoothed 5-year `lag_acc` density heatmap overlay ON/OFF (mapped directly onto the globe surface from `core.lagrangian_accumulation_field()`).
    - Surface current vectors ON/OFF (sampled directional flow glyphs on the sphere).
    - Five subtropical gyre pins ON/OFF (North Pacific, South Pacific, North Atlantic, South Atlantic, Indian Ocean); clicking a gyre pin flies the camera to it.
- Scientific context card:
  - Live telemetry: active particles, simulation year/step, share of particles concentrated in top 10% accumulation cells.
  - Plain-language note backed by `benchmarks.json`: the drift field adds `+0.009` R2 globally (`0.543` to `0.552`) and gives median Spearman rho `+0.141` within surface-net studies, showing transport physics captures within-survey gradients but cannot erase protocol gaps across studies.

### Mode 2: global sample audit and `10^6` unit-fix switch

- Renders all `16,988` NCEI samples and `3,044` external samples on the 3D globe as GPU `THREE.Points` with hover/click picking.
- Color-by selector:
  - Concentration `log10(c + 0.001)` (perceptual color ramp with explicit numeric colorbar legend).
  - Sampler family (`surface net`, `pump`, `bulk water`).
  - Archive (`NOAA NCEI`, `AOMI v4.0`, `PANGAEA`, `Zhao et al. 2025`).
- Hero toggle: **NCEI Archive Unit Fix: Corrected / As Archived**.
  - Flipping to "As Archived" immediately switches Barrows et al. 2018 (`1,389` grab samples) and Dehm et al. 2020 (`81` Niskin samples) to their archived `10^6`-lower values on the 3D globe, optionally highlights them with a glowing marker ring, and updates the live Scorecard from `benchmarks.json`:
    - Baseline study-grouped R2 flips from `+0.456` to `-0.088`.
    - Constrained Protocol study-grouped R2 flips from `+0.543` to `-0.184`.
    - Explicitly displays target variance `Var(y)` (`3.81` corrected vs `1.92` archived) alongside baseline MAE (`1.048` vs `1.054`) so the user sees why archived R2 and corrected R2 are not directly comparable.
- Quick-focus chips: All Samples, Barrows 2018 (`1,389` grab), Dehm 2020 (`81` Niskin), Arteaga 2024 (`33` bongo net), AOMI External (`2,429` nets), Outside Pumps and Bottles (`571`).
- Filter controls: Archive, Sampler family, Ocean basin.
- Click any sample point to open a clean Sample Inspector card showing coordinates, year, archive, study/organization, sampling method, family, mesh size (mm), depth (m), concentration (`pieces/m3`), `log10(c + 0.001)`, `lag_acc`, and whether the row is affected by the `10^6` unit fix.

### Mode 3: split leakage and external transfer audit

- Three-way view switcher on the globe:
  1. **Random 5-Fold Split**: colors NCEI points blue (train) and amber-orange (test) for the selected fold (`Fold 1` to `Fold 5`). Shows test samples interleaved directly along the same cruise tracks as training samples. Displays `LightGBM R2 = 0.761` (10-seed mean; seed 0 `0.763`), `MAE = 0.574`.
  2. **Study-Grouped 5-Fold Split**: colors entire studies/cruises amber-orange together for the selected fold (`Fold 1` to `Fold 5`). Displays the `~0.31` R2 drop (`0.761` to `0.456`), Location and Time alone (`-0.022`), study ICC (`0.631` variance share between studies), and study-constant oracle (`0.666` R2).
  3. **External Transfer (`3,044` Unseen Samples)**: highlights AOMI, PANGAEA, and Zhao et al. 2025 samples on the globe while muting NCEI training points, and displays an honest comparison table from `external_scores.csv`:
     - On AOMI surface nets (`2,429` samples, `26` groups), no trained model beats the study-weighted NCEI net mean (`MAE 0.754` vs Baseline `0.920`; Constrained/Physics `1.44` to `1.49`).
     - On outside pump and bottle samples (`571` samples), models using mesh size (`MAE 0.88` to `1.14`) beat family constants (`1.32` to `1.46`) and location/time (`1.37`) across assumed pump depths (`1 m`, `3 m`, `10 m`), while noting the winning model depends on assumed depth.
- Compact expandable Model Benchmark chart from `v2_global_benchmark.csv` and `v2_study_bootstrap.csv`, noting that the 72-study bootstrap does not separate Constrained or Physics R2 gains from zero (`-0.047` to `+0.198`).

### Mode 4: protocol vs. geography and honest uncertainty probe

- Framed explicitly around why clicking the ocean cannot reliably predict microplastic counts without protocol and calibrated uncertainty.
- Interactive globe picking: click anywhere on the ocean surface (or choose presets: North Pacific Gyre, North Atlantic, Coastal Shelf, Southern Ocean) to place a 3D ocean pin and read its exact `lat`, `lon`, and nearest ocean cell `lag_acc` accumulation value.
- Protocol controls:
  - Sampler family: `surface net`, `pump`, `bulk water`.
  - Mesh size slider on a logarithmic scale (`0.01 mm` to `5.0 mm`, with preset ticks `0.02 mm`, `0.10 mm`, `0.335 mm` standard manta/neuston, `1.0 mm`).
  - Sample depth slider (`0 m` to `50 m`).
  - Year (`1972` to `2024`) and Month (`1` to `12`).
- Live browser inference using the exported real LightGBM trees in `models.json`:
  - Shows predicted `log10(c + 0.001)` and implied `pieces/m3` for **Baseline LightGBM**, **Constrained Protocol**, and **Within-Between Physics**, plus the explicit drift offset `beta * lag_acc` (active on surface nets, zero on pump/bulk water).
  - **Honest Uncertainty Bar (Log10 scale):** renders side-by-side:
    - Naive 10-run ensemble band (tight band; notes `15.2%` NCEI / `19.5%` external actual coverage at nominal 90%).
    - Study-grouped CQR 90% interval `[lo - q_cqr_study, hi + q_cqr_study]` (wide band spanning orders of magnitude; notes `90.9%` NCEI / `93.7%` external coverage, median `84x` to `174x` half-width factor).
  - **Live Reliability Flags:** computes exact flags against the NCEI training set:
    - Bulk water or pump family.
    - Mesh outside NCEI training range.
    - More than `500 km` to the nearest same-family NCEI sample (showing exact computed distance in km).
    - Wide CQR interval warning.
  - Explicit caveat banner noting that Constrained and Physics models fail to beat the NCEI net mean on external AOMI surface nets (`MAE 1.44` to `1.49` vs `0.754`), so point values are diagnostic rather than field forecasts.

## Acceptance criteria

1. `.venv/bin/python demo/scripts/export_data.py` runs cleanly from repo root with exit code 0 and populates `demo/public/data/`.
2. TypeScript type-check (`tsc --noEmit`), linter (`oxlint` / `vp check`), Vitest unit tests, and production build (`vp build` / `pnpm build`) all pass with zero errors.
3. Zero comments and zero `any` types exist in any file under `demo/`.
4. All benchmark numbers shown in the UI match `artifacts/*.csv` directly via `benchmarks.json`.
5. The TypeScript LightGBM evaluator reproduces Python LightGBM predictions within `1e-5` on all 12 verification fixtures.
6. `paper/` and `briefing/` remain completely untouched in `git diff main...HEAD`.
