# Pelagic

From the repository root, run `pnpm -C demo install` and then `pnpm -C demo dev`, and open the local URL. For the offline demo, run `pnpm -C demo build` and then `pnpm -C demo preview`. All fonts, models and observations are local.

Select a dot on the globe or advance through the examples.

Run prediction evaluates all three LightGBM ensembles in the browser. The animation slows down the first Physics tree and shows the combined estimate as more trees contribute. Pause to discuss a decision or skip to the result. Drag the slider after the run to inspect any Physics tree. Reveal measurement compares each estimate with the NOAA observation in pieces per cubic metre. Each error label gives the difference as a percentage of the measurement.

Each tree selects one leaf. Its value contributes to the log₁₀ concentration. The Physics model adds a drift term for surface nets. The app converts the sum back to pieces per cubic metre. Displayed thresholds and values are rounded.

## Explore

The Explore tab holds five extra views, hidden until someone opens it: a live drift simulation, paired drift experiments, a lab for the two-part model, an audit of every NOAA sample, and the report's findings. A guided tour steps through them. In the drift view, Space plays, R resets the view, A rotates and H toggles the heatmap.

The drift simulation runs in a web worker. It follows the same five-day integration as `core.lagrangian_accumulation_field()` with its own seeded random stream, so a live run differs from the fixed reference field. The lab and audit use the two-part Physics model: a detection classifier and a level model for detected samples. Explanations are Shapley shares of the protocol inputs against a 0.335 mm surface net at the surface, plus the drift offset. Run `pnpm -C demo test` to check the browser model against Python fixtures.

## Data

From the repository root, run `uv run python -m demo.export` to refresh the samples and five model bundles. The export prepares model inputs, including the drift field, log transforms, training medians and method indicators. It uses the first five-fold study assignment from the report. Each sample points to the models trained without its entire study. IDs are one-based row numbers in the project's ocean-water data. The opening sample is 15545. The example set contains 316 observations with recorded depth. All three estimates are within a factor of two of the measurement. Physics has the smallest absolute percentage error after rounding to one decimal place, excluding ties. This deliberately excludes large errors and is unsuitable for estimating accuracy.

Run `uv run python -m demo.explore` to refresh the Explore data. It fits the two-part model on all data for the lab, writes held-out predictions for all 16,988 samples using the first five-fold study assignment, and writes test fixtures. Run `uv run python -m demo.currents` to rebuild the globe layer, which also holds the ocean mask. The moving lines illustrate advection using the project’s current grid. The orange layer uses the project's simulated log accumulation field. The textures use recolored public-domain Natural Earth II relief.

Model scores come from the censored models table in the semester report. They average ten study assignments. The demo covers concentration conditional on detection and does not evaluate the detection classifier.
