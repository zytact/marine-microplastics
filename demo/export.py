import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMRegressor

from core import (
    FEATURES,
    PROTOCOL_FEATURES,
    SEED,
    SHALLOW,
    design_matrices,
    load_data,
    repeated_folds,
    transport_offset,
    within_study_slope,
)

PUBLIC = Path("demo/public")


def compact(node):
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] != "<=":
        raise ValueError("Only numeric splits are supported")
    return [
        node["split_feature"],
        node["threshold"],
        compact(node["left_child"]),
        compact(node["right_child"]),
    ]


def fit(x, y, test, **params):
    model = LGBMRegressor(learning_rate=0.05, random_state=SEED, n_jobs=4, verbose=-1, **params)
    model.fit(x, y)
    return [compact(tree["tree_structure"]) for tree in model.booster_.dump_model()["tree_info"]], model.predict(test)


def export():
    data = load_data()
    data["id"] = data.index + 1
    data["month"] = data.date.dt.strftime("%b %Y")
    data["family"] = data.method_family
    data["inputs"] = None
    data["example"] = False
    for fold, (tr, te) in enumerate(repeated_folds(data, repeats=1)[0]):
        train = data.iloc[tr].query("conc > 0").copy()
        test = data.iloc[te].query("conc > 0")
        train["y"] = np.log10(train.conc)
        x, inputs, names = design_matrices(train, test, FEATURES)
        protocol = [names.index(name) for name in names if name in PROTOCOL_FEATURES or name.startswith("method_family_")]
        settings = dict(**SHALLOW, objective="huber", monotone_constraints=[-int(names[i] == "log_mesh") for i in protocol])
        beta = within_study_slope(train)
        baseline, base = fit(x, train.y, inputs, n_estimators=500)
        constrained, protocol_level = fit(x[:, protocol], train.y, inputs[:, protocol], **settings)
        physics, level = fit(x[:, protocol], train.y - transport_offset(train, beta), inputs[:, protocol], **settings)
        estimates = np.column_stack([base, protocol_level, level + transport_offset(test, beta)])
        ratios = 10 ** estimates / test.conc.to_numpy()[:, None]
        within_range = ((ratios >= 0.5) & (ratios <= 2)).all(axis=1)
        errors = np.round(100 * np.abs(ratios - 1), 1)
        physics_closest = errors[:, 2] < errors[:, :2].min(axis=1)
        data.loc[test.index, "example"] = within_range & physics_closest & test.depth.notna()
        bundle = {
            "names": names,
            "protocol": protocol,
            "beta": beta,
            "baseline": baseline,
            "constrained": constrained,
            "physics": physics,
        }
        (PUBLIC / f"fold-{fold}.json").write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False))
        data.loc[test.index, "fold"] = fold
        for index, row in zip(test.index, inputs.tolist(), strict=True):
            data.at[index, "inputs"] = row

    columns = [
        "id", "lat", "lon", "month", "ocean", "family", "mesh", "depth",
        "fold", "inputs", "conc", "lag_acc",
    ]
    samples = data.loc[data.example, columns].sample(frac=1, random_state=0)
    samples["fold"] = samples.fold.astype(int)
    opening = [15545, 12621, 14524, 13426, 5128]
    samples = samples.set_index("id").loc[opening + samples.id[~samples.id.isin(opening)].tolist()].reset_index()
    (PUBLIC / "samples.json").write_text(json.dumps(samples.astype(object).where(samples.notna(), None).to_dict("records"), separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    export()

