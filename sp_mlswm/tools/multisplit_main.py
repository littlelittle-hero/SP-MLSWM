"""Multi-split validation of the main model (3 split seeds x 5 model seeds)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm import build_dataset, load_config, split_indices
from sp_mlswm.models import build_named_model
from sp_mlswm.runtime import resolve_device, set_seed, write_json
from sp_mlswm.trainer import fit_and_test

OUT = Path(r"D:\1111\runs_multisplit")
SPLITS = (2049, 2050, 2051)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    per_split = {}
    for split_seed in SPLITS:
        config = load_config(
            r"D:\1111\sp_mlswm\configs\optimized.json",
            overrides={"data": {"split": {"seed": split_seed}}, "paths": {"runs": str(OUT / str(split_seed))}},
        )
        data = build_dataset(config)
        split = split_indices(data, config)
        device = resolve_device(config)
        rows = []
        for seed in config.seeds:
            set_seed(seed)
            model = build_named_model("sp_gated", config).to(device)
            result = fit_and_test(
                model,
                data,
                split,
                tag="sp_gated",
                seed=seed,
                config=config,
                device=device,
            )
            row = {"split_seed": split_seed, "seed": seed, "nmse": float(result["average_nmse"])}
            rows.append(row)
            all_rows.append(row)
            print(split_seed, seed, round(row["nmse"], 6))
        values = [row["nmse"] for row in rows]
        per_split[split_seed] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": values,
        }
        print("split", split_seed, "mean", round(per_split[split_seed]["mean"], 6))

    split_means = [entry["mean"] for entry in per_split.values()]
    summary = {
        "per_split": {str(key): value for key, value in per_split.items()},
        "overall_mean": float(np.mean([row["nmse"] for row in all_rows])),
        "overall_std": float(np.std([row["nmse"] for row in all_rows])),
        "split_mean_of_means": float(np.mean(split_means)),
        "split_std_of_means": float(np.std(split_means)),
    }
    write_json(OUT / "summary.json", {"summary": summary, "rows": all_rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
