import json
import os
import struct
import sys
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

import core
import external
from core import (
    BARROWS_DOI,
    DEHM_DOI,
    DRIFTER_DATA,
    FEATURES,
    OFFSET_C,
    PROTOCOL_FEATURES,
    SEED,
    UNIT_FIXES,
    Predictor,
    as_archived,
    design_matrices,
    lagrangian_accumulation_field,
    lgbm,
    load_data,
    predict_baseline,
    predict_constrained_protocol,
    predict_within_between_physics,
    repeated_folds,
    within_study_slope,
)
from experiments import interval_split
from experiments_v2 import BASELINE, CONSTRAINED, PHYSICS

OUT = REPO / "demo" / "public" / "data"
COASTLINE_ZIP = REPO / "data" / "environment" / "ne_10m_coastline.zip"
ARTIFACTS = REPO / "artifacts"

ALPHA = 0.10
GRID_ROWS, GRID_COLS = 180, 360
EXPECTED_NCEI = 16_988
EXPECTED_EXTERNAL = {"AOMI": 2_429, "PANGAEA": 154, "Zhao et al. compilation": 461}
ARCHIVE_LABELS = {"NCEI": "NOAA NCEI", "AOMI": "AOMI v4.0", "PANGAEA": "PANGAEA", "Zhao et al. compilation": "Zhao et al. 2025"}
UNIT_FIX_STUDIES = {BARROWS_DOI: "Barrows et al. 2018", DEHM_DOI: "Dehm et al. 2020"}
FIXTURES_PER_GROUP = 2
LEAF_DIGITS = 10
THRESHOLD_DIGITS = 12
COASTLINE_TOLERANCE_DEG = 0.06
COASTLINE_MIN_EXTENT_DEG = 0.4
ENSEMBLE_90 = "Ensemble spread (±1.645σ, nominal 90%)"
CQR_STUDY = "Study-grouped CQR (study)"
REPORTED_FLAGS = {"Bulk water or pump": "bulkOrPump", "Mesh outside training range": "meshOutsideRange",
                  ">500 km to same-family training sample": "farFromFamily", "Widest 25% of CQR intervals": "wideInterval"}
MODEL_KEYS = {
    "NCEI family mean, per sample": ("familyMeanPerSample", "NCEI family mean, sample weighted"),
    "NCEI family mean, per study": ("familyMeanPerStudy", "NCEI family mean, study weighted"),
    BASELINE: ("baseline", "Baseline LightGBM"),
    "LightGBM, protocol only": ("protocolOnly", "LightGBM, protocol only"),
    "LightGBM, location and time only": ("locationTime", "LightGBM, location and time only"),
    CONSTRAINED: ("constrained", "Constrained protocol"),
    PHYSICS: ("physics", "Within-Between Physics"),
    "Study-constant oracle": ("oracle", "Study-constant oracle"),
}

type JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
type Json = dict[str, JsonValue]


def write_json(name: str, payload: Json) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    print(f"{name}: {path.stat().st_size / 1024:,.0f} KB")


def rounded(values: pd.Series | np.ndarray, decimals: int) -> list[float | None]:
    series = pd.Series(np.asarray(values, dtype=float))
    return [None if np.isnan(v) else round(float(v), decimals) for v in series]


def significant(values: pd.Series, digits: int) -> list[float | None]:
    return [None if np.isnan(v) else float(f"{v:.{digits}g}") for v in values.astype(float)]


def categorical(values: pd.Series) -> Json:
    codes, names = pd.factorize(values, sort=True)
    return {"names": names.tolist(), "codes": codes.tolist()}


def shapefile_polylines(shp: bytes) -> Iterator[np.ndarray]:
    offset = 100
    while offset < len(shp):
        _, words = struct.unpack(">2i", shp[offset:offset + 8])
        content = offset + 8
        shape_type, = struct.unpack("<i", shp[content:content + 4])
        if shape_type == 3:
            part_count, point_count = struct.unpack("<2i", shp[content + 36:content + 44])
            parts = struct.unpack(f"<{part_count}i", shp[content + 44:content + 44 + 4 * part_count])
            start = content + 44 + 4 * part_count
            points = np.frombuffer(shp, dtype="<f8", count=2 * point_count, offset=start).reshape(-1, 2)
            for first, last in zip(parts, [*parts[1:], point_count], strict=True):
                yield points[first:last]
        offset = content + 2 * words


def douglas_peucker(points: np.ndarray, tolerance: float) -> np.ndarray:
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last - first < 2:
            continue
        segment = points[last] - points[first]
        length = np.hypot(*segment)
        inner = points[first + 1:last] - points[first]
        cross = segment[0] * inner[:, 1] - segment[1] * inner[:, 0]
        distance = np.abs(cross) / length if length > 0 else np.hypot(inner[:, 0], inner[:, 1])
        farthest = int(np.argmax(distance))
        if distance[farthest] > tolerance:
            split = first + 1 + farthest
            keep[split] = True
            stack += [(first, split), (split, last)]
    return points[keep]


def export_coastlines() -> None:
    with zipfile.ZipFile(COASTLINE_ZIP) as archive:
        shp = archive.read("ne_10m_coastline.shp")
    lines = []
    for line in shapefile_polylines(shp):
        extent = line.max(axis=0) - line.min(axis=0)
        if np.hypot(*extent) < COASTLINE_MIN_EXTENT_DEG:
            continue
        simplified = np.round(douglas_peucker(line, COASTLINE_TOLERANCE_DEG) * 100).astype(int)
        if len(simplified) >= 2:
            lines.append(simplified.ravel().tolist())
    write_json("coastlines.json", {"scale": 100, "lines": lines})


def drifter_velocity_grids() -> tuple[np.ndarray, np.ndarray]:
    drifters = pd.read_csv(REPO / DRIFTER_DATA)
    lat_idx = np.round(drifters.lat.to_numpy() + 89.5).astype(int)
    lon_idx = np.round(drifters.lon.to_numpy() + 179.5).astype(int) % GRID_COLS
    u_grid = np.zeros((GRID_ROWS, GRID_COLS))
    v_grid = np.zeros((GRID_ROWS, GRID_COLS))
    u_grid[lat_idx, lon_idx] = drifters.u.to_numpy()
    v_grid[lat_idx, lon_idx] = drifters.v.to_numpy()
    return u_grid, v_grid


def export_drifter_grid() -> None:
    ocean_y, ocean_x, accumulation, speed = lagrangian_accumulation_field()
    u_grid, v_grid = drifter_velocity_grids()
    assert np.allclose(np.hypot(u_grid, v_grid), speed)
    ocean_mask = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)
    ocean_mask[ocean_y, ocean_x] = 1
    fields = [u_grid, v_grid, speed, accumulation]
    payload = b"".join(f.astype("<f4").tobytes() for f in fields) + ocean_mask.tobytes()
    path = OUT / "drifter_grid.bin"
    path.write_bytes(payload)
    print(f"drifter_grid.bin: {path.stat().st_size / 1024:,.0f} KB, {len(ocean_y):,} ocean cells")


def load_external(ncei: pd.DataFrame) -> pd.DataFrame:
    aomi = external.read_aomi()
    overlap = external.ncei_overlap(aomi, external.read_ncei_water())
    frames = [external.load_aomi_external(aomi, overlap), external.load_pangaea_external(),
              external.load_zhao_external(ncei)]
    return pd.concat(frames, ignore_index=True)


def fold_ids(n: int, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    ids = np.full(n, -1)
    for fold, (_, test_idx) in enumerate(folds):
        ids[test_idx] = fold
    return ids


def export_samples(ncei: pd.DataFrame, ext: pd.DataFrame) -> None:
    random_folds = list(KFold(5, shuffle=True, random_state=SEED).split(ncei))
    [study_folds] = repeated_folds(ncei, repeats=1)
    archived = as_archived(ncei)
    combined = pd.concat([
        ncei.assign(archive="NCEI", archived_y=archived.y, random_fold=fold_ids(len(ncei), random_folds),
                    study_fold=fold_ids(len(ncei), study_folds)),
        ext.assign(archived_y=ext.y, random_fold=-1, study_fold=-1, ocean=np.nan),
    ], ignore_index=True)
    unit_fix_study = combined.doi.map(UNIT_FIX_STUDIES)
    write_json("samples.json", {
        "count": len(combined),
        "lat": rounded(combined.lat, 4),
        "lon": rounded(combined.lon, 4),
        "year": combined.year.astype(int).tolist(),
        "mesh": significant(combined.mesh, 5),
        "depth": rounded(combined.depth, 2),
        "conc": significant(combined.conc, 6),
        "y": rounded(combined.y, 5),
        "archivedY": rounded(combined.archived_y, 5),
        "lagAcc": rounded(combined.lag_acc, 5),
        "randomFold": combined.random_fold.astype(int).tolist(),
        "studyFold": combined.study_fold.astype(int).tolist(),
        "isBongo": (combined.method == "bongo net").tolist(),
        "archive": categorical(combined.archive.map(ARCHIVE_LABELS)),
        "family": categorical(combined.method_family),
        "method": categorical(combined.method),
        "ocean": categorical(combined.ocean.fillna("Not recorded")),
        "study": categorical(combined.study),
        "organization": categorical(combined.organization.fillna("Not recorded")),
        "unitFixStudy": categorical(unit_fix_study),
    })


@contextmanager
def recorded_fits() -> Iterator[list[LGBMRegressor]]:
    fitted: list[LGBMRegressor] = []

    class RecordingRegressor(LGBMRegressor):
        def fit(self, *args: object, **kwargs: object) -> "RecordingRegressor":
            super().fit(*args, **kwargs)
            fitted.append(self)
            return self

    with patch.object(core, "LGBMRegressor", RecordingRegressor):
        yield fitted


def fit_once(predict: Predictor, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, LGBMRegressor]:
    with recorded_fits() as fitted:
        prediction = predict(train, test)
    [model] = fitted
    return prediction, model


def flatten_tree(root: dict[str, object]) -> Json:
    feature: list[JsonValue] = []
    threshold: list[JsonValue] = []
    left: list[JsonValue] = []
    right: list[JsonValue] = []
    leaf: list[JsonValue] = []

    def visit(node: dict[str, object]) -> int:
        if "leaf_value" in node:
            leaf_val = node["leaf_value"]
            assert isinstance(leaf_val, (int, float))
            leaf.append(float(f"{leaf_val:.{LEAF_DIGITS}g}"))
            return -len(leaf)
        assert node["decision_type"] == "<=" and node["missing_type"] == "None", node
        split_feature = node["split_feature"]
        threshold_val = node["threshold"]
        left_child = node["left_child"]
        right_child = node["right_child"]
        assert isinstance(split_feature, int) and isinstance(threshold_val, (int, float))
        assert isinstance(left_child, dict) and isinstance(right_child, dict)
        index = len(feature)
        feature.append(split_feature)
        threshold.append(float(f"{threshold_val:.{THRESHOLD_DIGITS}g}"))
        left.append(0)
        right.append(0)
        left[index] = visit(left_child)
        right[index] = visit(right_child)
        return index

    visit(root)
    return {"feature": feature, "threshold": threshold, "left": left, "right": right, "leaf": leaf}


def exported_model(model: LGBMRegressor, cols: list[str], ncei: pd.DataFrame) -> Json:
    dump = model.booster_.dump_model()
    assert dump["num_class"] == 1 and not dump["average_output"]
    features = design_matrices(ncei, ncei.head(1), cols)[2]
    assert len(features) == dump["max_feature_idx"] + 1
    return {"features": features, "trees": [flatten_tree(t["tree_structure"]) for t in dump["tree_info"]]}


def fixture_rows(ncei: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    picks = [ncei.groupby("method_family").sample(FIXTURES_PER_GROUP, random_state=SEED),
             ext.groupby("archive").sample(FIXTURES_PER_GROUP, random_state=SEED)]
    return pd.concat(picks, ignore_index=True)


def quantile_predictor(level: float) -> Predictor:
    return lambda train, test: lgbm(train, test, FEATURES, objective="quantile", alpha=level)


def study_cqr_quantile(ncei: pd.DataFrame, fixtures: pd.DataFrame, lo: np.ndarray, hi: np.ndarray) -> float:
    combined = pd.concat([ncei, fixtures], ignore_index=True)
    test_idx = np.arange(len(ncei), len(combined))
    split = interval_split(combined, [(np.arange(len(ncei)), test_idx)], alpha=ALPHA).iloc[test_idx]
    lower_offsets = np.minimum(lo, hi) - split.cqr_study_lo.to_numpy()
    upper_offsets = split.cqr_study_hi.to_numpy() - np.maximum(lo, hi)
    assert np.allclose(lower_offsets, lower_offsets[0]) and np.allclose(upper_offsets, lower_offsets[0])
    return float(lower_offsets[0])


def fixture_inputs(rows: pd.DataFrame) -> list[Json]:
    month = rows.date.dt.month
    return [
        {"lat": float(r.lat), "lon": float(r.lon), "year": int(r.year),
         "month": None if np.isnan(m) else int(m),
         "meshMm": None if np.isnan(r.mesh) else float(r.mesh),
         "depthM": None if np.isnan(r.depth) else float(r.depth),
         "family": r.method_family, "lagAcc": float(r.lag_acc)}
        for r, m in zip(rows.itertuples(), month.astype(float), strict=True)
    ]


def oof_cqr_wide_width(ncei: pd.DataFrame) -> float:
    [study_folds] = repeated_folds(ncei, repeats=1)
    oof_split = interval_split(ncei, study_folds, alpha=ALPHA)
    widths = (oof_split.cqr_study_hi - oof_split.cqr_study_lo).to_numpy()
    return float(np.quantile(widths, 0.75))


def export_models(ncei: pd.DataFrame, ext: pd.DataFrame) -> None:
    fixtures = fixture_rows(ncei, ext)
    specs: dict[str, tuple[Predictor, list[str]]] = {
        "baseline": (predict_baseline, FEATURES),
        "constrained": (predict_constrained_protocol, PROTOCOL_FEATURES),
        "physics": (predict_within_between_physics, PROTOCOL_FEATURES),
        "cqrLo": (quantile_predictor(ALPHA / 2), FEATURES),
        "cqrHi": (quantile_predictor(1 - ALPHA / 2), FEATURES),
    }
    predictions: dict[str, np.ndarray] = {}
    models: dict[str, JsonValue] = {}
    for name, (predict, cols) in specs.items():
        predictions[name], model = fit_once(predict, ncei, fixtures)
        exported = exported_model(model, cols, ncei)
        models[name] = exported
        trees = exported["trees"]
        assert isinstance(trees, list)
        print(f"model {name}: {len(trees)} trees")

    q_cqr_study = study_cqr_quantile(ncei, fixtures, predictions["cqrLo"], predictions["cqrHi"])
    wide_width = oof_cqr_wide_width(ncei)
    intervals = pd.read_csv(ARTIFACTS / "audit_intervals.csv").set_index("method")
    expected: list[JsonValue] = [
        {name: float(predictions[name][i]) for name in specs} for i in range(len(fixtures))
    ]

    numeric = [c for c in FEATURES if c != "method_family"]
    write_json("models.json", {
        "preprocessing": {
            "medians": {c: float(ncei[c].median()) for c in numeric},
            "families": sorted(ncei.method_family.unique().tolist()),
            "meshMinMm": float(ncei.mesh.min()),
            "meshMaxMm": float(ncei.mesh.max()),
            "offset": OFFSET_C,
        },
        "physicsBeta": within_study_slope(ncei),
        "cqrStudyQuantile": q_cqr_study,
        "cqrWideWidthLog10": wide_width,
        "ensembleHalfWidthLog10": float(intervals.loc[ENSEMBLE_90, "median_width_log10"] / 2),
        "models": models,
        "fixtures": [{"input": i, "expected": e} for i, e in zip(fixture_inputs(fixtures), expected, strict=True)],
    })
    print(f"q_cqr_study {q_cqr_study:.4f}, wide_width {wide_width:.4f}, beta {within_study_slope(ncei):.4f}")


def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / f"{name}.csv")


def row(frame: pd.DataFrame, **match: str) -> pd.Series:
    selected = frame
    for column, value in match.items():
        selected = selected[selected[column] == value]
    assert len(selected) == 1, match
    return selected.iloc[0]


def unit_fix_scores(sensitivity: pd.DataFrame, audit: pd.DataFrame, subset: str) -> Json:
    return {
        "baselineR2": float(row(sensitivity, subset=subset, model=BASELINE).R2_mean),
        "constrainedR2": float(row(sensitivity, subset=subset, model=CONSTRAINED).R2_mean),
        "baselineMae": float(row(sensitivity, subset=subset, model=BASELINE).MAE),
        "yVariance": float(row(audit, subset=subset).y_variance),
    }


def bootstrap_gain(bootstrap: pd.DataFrame, model: str) -> Json:
    gain = row(bootstrap, model=model, against=BASELINE, metric="R2")
    return {"delta": gain.delta, "ciLow": gain.ci_low, "ciHigh": gain.ci_high}


def interval_scores(frame: pd.DataFrame) -> Json:
    ensemble, cqr = row(frame, method=ENSEMBLE_90), row(frame, method=CQR_STUDY)
    return {"ensembleCoverage": ensemble.row_coverage, "cqrCoverage": cqr.row_coverage,
            "cqrHalfWidthFactor": cqr.half_width_factor_x, "cqrMedianWidthLog10": cqr.median_width_log10}


def scored_models(frame: pd.DataFrame) -> list[Json]:
    return [{"key": MODEL_KEYS[r.model][0], "label": MODEL_KEYS[r.model][1], "mae": r.MAE, "r2": r.R2}
            for r in frame.itertuples()]


def export_benchmarks(ncei: pd.DataFrame) -> None:
    benchmark, sensitivity, audit = csv("v2_global_benchmark"), csv("v2_sensitivity"), csv("audit_sensitivity")
    random_split, ranking, bootstrap = csv("v3_random_split"), csv("v2_surface_net_ranking"), csv("v2_study_bootstrap")
    scores, ext_intervals, flags = csv("external_scores"), csv("external_intervals"), csv("audit_flags")
    full = row(audit, subset="Full dataset")
    random_r2 = row(random_split, model=BASELINE, scope="all samples", metric="R2")
    pump_depth = float(ncei.loc[ncei.method_family == "pump", "depth"].median())
    pump_subsets = {pump_depth: "Pump and bottle"} | {d: f"Pump and bottle, compilation pumps at {d:g} m"
                                                      for d in external.ZHAO_PUMP_DEPTH_SENSITIVITY}
    aomi = scores[scores.subset == "AOMI"]
    write_json("benchmarks.json", {
        "unitFix": {"corrected": unit_fix_scores(sensitivity, audit, "Full dataset"),
                    "archived": unit_fix_scores(sensitivity, audit, "As archived (no unit fix)")},
        "splits": {
            "samples": int(full.rows), "studies": int(full.studies),
            "randomR2Mean": random_r2.random_mean, "randomR2Seed0": random_r2.random_seed0,
            "randomMaeMean": row(random_split, model=BASELINE, scope="all samples", metric="MAE").random_mean,
            "groupedR2": full.grouped_R2, "protocolR2": full.grouped_protocol_R2,
            "locationTimeR2": full.grouped_location_time_R2, "studyIcc": full.ICC,
            "oracleR2": row(benchmark, model="Study-constant oracle").R2_mean,
        },
        "drift": {
            "constrainedR2": row(benchmark, model=CONSTRAINED).R2_mean,
            "physicsR2": row(benchmark, model=PHYSICS).R2_mean,
            "lagAccMedianSpearman": row(ranking, feature="lag_acc").median_spearman,
            "surfaceNetStudies": int(row(ranking, feature="lag_acc").studies),
        },
        "benchmark": [
            {"model": r.model, "r2Mean": r.R2_mean, "r2Min": None if np.isnan(r.R2_min) else r.R2_min,
             "r2Max": None if np.isnan(r.R2_max) else r.R2_max, "mae": r.MAE}
            for r in benchmark.itertuples()
        ],
        "bootstrapR2VsBaseline": {key: bootstrap_gain(bootstrap, model) for key, model in
                                  [("constrained", CONSTRAINED), ("physics", PHYSICS)]},
        "external": {
            "samples": int(row(scores, subset="All external", model=BASELINE).samples),
            "groups": int(row(scores, subset="All external", model=BASELINE).groups),
            "aomi": {"samples": int(aomi.samples.iat[0]), "groups": int(aomi.groups.iat[0]), "scores": scored_models(aomi)},
            "pumpAndBottle": [
                {"pumpDepthM": depth, "samples": int(scores[scores.subset == subset].samples.iat[0]),
                 "scores": scored_models(scores[scores.subset == subset])}
                for depth, subset in sorted(pump_subsets.items())
            ],
        },
        "intervals": {"ncei": interval_scores(csv("audit_intervals")),
                      "external": interval_scores(ext_intervals[ext_intervals.subset == "All external"])},
        "flags": [
            {"key": REPORTED_FLAGS[r.flag], "share": r.share, "flaggedMae": r.flagged_MAE, "unflaggedMae": r.unflagged_MAE}
            for r in flags[flags.flag.isin(list(REPORTED_FLAGS))].itertuples()
        ],
    })


def checked_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    ncei = load_data()
    ext = load_external(ncei)
    archive_counts = ext.archive.value_counts().to_dict()
    assert len(ncei) == EXPECTED_NCEI, len(ncei)
    assert archive_counts == EXPECTED_EXTERNAL, archive_counts
    assert set(ncei.doi[ncei.doi.isin(UNIT_FIXES)]) == set(UNIT_FIX_STUDIES)
    print(f"NCEI {len(ncei):,} samples, external {len(ext):,} samples {archive_counts}")
    return ncei, ext


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ncei, ext = checked_inputs()
    steps: list[Callable[[], None]] = [
        export_coastlines,
        export_drifter_grid,
        lambda: export_samples(ncei, ext),
        lambda: export_benchmarks(ncei),
        lambda: export_models(ncei, ext),
    ]
    for step in steps:
        step()


if __name__ == "__main__":
    main()
