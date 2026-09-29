"""Verify the ablation-degeneracy root cause before rewriting the manuscript.

Checks, for every dataset, whether the no-interaction and no-spatial arms leave
every agent at its perturbed starting label (making them identical to the
endpoint-static arm), and measures the quantity that decides whether they can
ever move: the agent-invariant interaction term versus the agent-varying anchor.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_experiments import build_model, load_config, state_from_config  # noqa: E402

ROOT = HERE.parent
config = load_config(HERE / "config" / "datasets.json")
mw, iw = float(config["memory_weight"]), float(config["interaction_weight"])
frac = float(config["stability_fraction"])
print(f"memory_weight={mw}  interaction_weight={iw}  stability_fraction={frac}\n")

rows = []
for entry in config["datasets"]:
    state = state_from_config(ROOT, entry)
    model = build_model(state, config, int(config["default_k"]))
    control = model.simulate(max_rounds=config["max_rounds"])
    n = len(state.initial_labels)

    perturbed = model.perturb_labels(control.labels, frac, 7)
    out = {}
    for mode in ("static", "no_interaction", "no_spatial", "spatial"):
        out[mode] = model.simulate(initial_labels=perturbed,
                                   max_rounds=config["max_rounds"], mode=mode)

    # does each arm leave every agent at its perturbed label?
    identical = {m: bool(np.array_equal(r.labels, perturbed)) for m, r in out.items()}
    recov = {m: float(np.mean(r.labels == control.labels)) for m, r in out.items()}

    # the agent-invariant interaction term under the mean-field (no_spatial) arm
    g = np.asarray([np.mean(perturbed == i) for i in range(len(state.strategies))])
    spread_iw = iw * (g @ model.interaction_matrix.T)
    spread = float(spread_iw.max() - spread_iw.min())

    rows.append({
        "dataset": state.name,
        "n_agents": n,
        "static==start": identical["static"],
        "no_interaction==start": identical["no_interaction"],
        "no_spatial==start": identical["no_spatial"],
        "spatial==start": identical["spatial"],
        "recovery_all_three": round(recov["static"], 6),
        "recovery_spatial": round(recov["spatial"], 6),
        "predicted_1_minus_frac": round(1 - round(frac * n) / n, 6),
        "meanfield_spread": round(spread, 4),
        "anchor_gap": mw,
        "spread<mw": spread < mw,
    })

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(df.to_string(index=False))
print()
print("=== verdict ===")
for c in ("static==start", "no_interaction==start", "no_spatial==start"):
    print(f"  {c:<26} all datasets: {bool(df[c].all())}")
print(f"  spatial==start (should be False) all: {bool(df['spatial==start'].all())}")
print(f"  recovery == 1-round(frac*n)/n for all: "
      f"{bool((df['recovery_all_three'] == df['predicted_1_minus_frac']).all())}")
print(f"  mean-field spread < memory_weight for all: {bool(df['spread<mw'].all())}")

out_path = HERE / "outputs" / "ABLATION_DEGENERACY_VERIFICATION.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print("\nwrote ABLATION_DEGENERACY_VERIFICATION.csv")
