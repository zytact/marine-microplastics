import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor

from core import (
    PROTOCOL_FEATURES,
    SEED,
    SHALLOW,
    OFFSET_C,
    UNIT_FIXES,
    design_matrices,
    load_data,
    out_of_fold,
    predict_baseline,
    predict_within_between_physics,
    repeated_folds,
    transport_offset,
    within_study_slope,
)
from demo.export import compact

PUBLIC = Path("demo/public")
FIXTURES = Path("demo/src/explore/fixtures.json")


def forest(model):
    return [compact(tree["tree_structure"]) for tree in model.booster_.dump_model()["tree_info"]]


def two_part(train, test):
    x, x_test, names = design_matrices(train, test, PROTOCOL_FEATURES)
    detector = LGBMClassifier(**SHALLOW, learning_rate=0.05, random_state=SEED, n_jobs=4, verbose=-1)
    detector.fit(x, (train.conc > 0).astype(int))
    detected = train[train.conc > 0].assign(y=lambda t: np.log10(t.conc))
    beta = within_study_slope(detected)
    x, x_level, level_names = design_matrices(detected, test, PROTOCOL_FEATURES)
    if level_names != names:
        raise ValueError("Detector and level inputs differ")
    level = LGBMRegressor(
        **SHALLOW,
        learning_rate=0.05,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
        objective="huber",
        monotone_constraints=[-int(name == "log_mesh") for name in names],
    )
    level.fit(x, detected.y.to_numpy() - transport_offset(detected, beta))
    log_level = level.predict(x_level) + transport_offset(test, beta)
    np.testing.assert_allclose(log_level, predict_within_between_physics(detected, test), atol=1e-9)
    bundle = {"names": names, "beta": beta, "detector": forest(detector), "level": forest(level)}
    return detector.predict_proba(x_test)[:, 1], log_level, bundle


def encode(values):
    labels = sorted(values.unique())
    return labels, values.map({label: i for i, label in enumerate(labels)}).tolist()


def export():
    data = load_data()
    folds = repeated_folds(data, repeats=1)[0]
    baseline = np.maximum(0, 10 ** out_of_fold(data, folds, predict_baseline) - OFFSET_C)
    probability = np.empty(len(data))
    level = np.empty(len(data))
    for train, test in folds:
        probability[test], level[test], _ = two_part(data.iloc[train], data.iloc[test])

    fixtures = data.dropna(subset=["depth", "mesh"]).groupby("method_family").sample(8, random_state=SEED)
    p, log_level, bundle = two_part(data, fixtures)
    (PUBLIC / "twopart.json").write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
    FIXTURES.write_text(json.dumps([
        {"family": row.method_family, "mesh": row.mesh, "depth": row.depth, "drift": row.lag_acc, "probability": prob, "log": log}
        for row, prob, log in zip(fixtures.itertuples(), p, log_level, strict=True)
    ], indent=1))

    oceans, ocean = encode(data.ocean)
    methods, method = encode(data.method)
    organizations, organization = encode(data.organization)
    families, family = encode(data.method_family)
    audit = {
        "oceans": oceans,
        "methods": methods,
        "organizations": organizations,
        "families": families,
        "lat": data.lat.round(4).tolist(),
        "lon": data.lon.round(4).tolist(),
        "date": data.date.dt.strftime("%d %b %Y").tolist(),
        "ocean": ocean,
        "method": method,
        "organization": organization,
        "family": family,
        "mesh": data.mesh.astype(object).where(data.mesh.notna(), None).tolist(),
        "depth": data.depth.astype(object).where(data.depth.notna(), None).tolist(),
        "conc": [float(f"{c:.5g}") for c in data.conc],
        "baseline": [float(f"{c:.4g}") for c in baseline],
        "probability": np.round(probability, 4).tolist(),
        "conditional": [float(f"{c:.4g}") for c in 10**level],
        "fixed": data.doi.isin(UNIT_FIXES).tolist(),
    }
    (PUBLIC / "audit.json").write_text(json.dumps(audit, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    export()
