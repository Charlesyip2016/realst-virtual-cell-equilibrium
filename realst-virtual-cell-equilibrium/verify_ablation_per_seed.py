"""Resolve whether no_spatial truly equals static per seed, dataset by dataset."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_experiments import build_model, load_config, state_from_config  # noqa: E402

ROOT = HERE.parent
config = load_config(HERE / "config" / "datasets.json")
frac = float(config["stability_fraction"])
SEEDS = [7, 17, 29, 43, 61]

recs = []
for entry in config["datasets"]:
    state = state_from_config(ROOT, entry)
    model = build_model(state, config, int(config["default_k"]))
    control = model.simulate(max_rounds=config["max_rounds"])
    for seed in SEEDS:
        perturbed = model.perturb_labels(control.labels, frac, seed)
        row = {"dataset": state.name, "seed": seed}
        for mode in ("static", "no_interaction", "no_spatial", "spatial"):
            r = model.simulate(initial_labels=perturbed,
                               max_rounds=config["max_rounds"], mode=mode)
            row[f"rec_{mode}"] = float(np.mean(r.labels == control.labels))
            row[f"moved_{mode}"] = int(np.sum(r.labels != perturbed))
        recs.append(row)

df = pd.DataFrame(recs)
pd.set_option("display.width", 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

print("\n=== equality of the three arms, per (dataset, seed) ===")
for a, b in [("static", "no_interaction"), ("static", "no_spatial"),
             ("no_interaction", "no_spatial")]:
    eq = np.isclose(df[f"rec_{a}"], df[f"rec_{b}"]).all()
    print(f"  recovery {a} == {b} across all 30 runs: {bool(eq)}")
    if not eq:
        bad = df[~np.isclose(df[f"rec_{a}"], df[f"rec_{b}"])]
        print(bad[["dataset", "seed", f"rec_{a}", f"rec_{b}"]].to_string(index=False))

print("\n=== paired difference vector spatial-minus-arm (what Table 2 tests) ===")
for arm in ("static", "no_interaction", "no_spatial"):
    d = (df["rec_spatial"] - df[f"rec_{arm}"]).to_numpy()
    print(f"  spatial - {arm:<14} mean={d.mean():.12f}  "
          f"sha={abs(hash(d.tobytes())) % 10**12:012d}  "
          f"n_distinct={len(np.unique(np.round(d,12)))}")

out_path = HERE / "outputs" / "ABLATION_PER_SEED_RECOMPUTATION.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print("\nwrote ABLATION_PER_SEED_RECOMPUTATION.csv")
