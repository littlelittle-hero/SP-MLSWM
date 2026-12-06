"""Multi-split recurrent baselines (GRU/LSTM) for the synthetic benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm import build_dataset, load_config, split_indices
from sp_mlswm.models import build_baseline
from sp_mlswm.runtime import resolve_device, set_seed, write_json
from sp_mlswm.trainer import fit_and_test

OUT = Path(r"D:\1111\runs_multisplit")
SPLITS = (2049, 2050, 2051)


def main() -> None:
    rows = []
    per_split = {}
    for split_seed in SPLITS:
        config = load_config(
            r"D:\1111\sp_mlswm\configs\optimized.json",
            overrides={
                "data": {"split": {"seed": split_seed}},
                "training": {"epochs": 24, "seeds": [42, 43, 44, 45, 46]},
                "paths": {"runs": str(OUT / str(split_seed))},
            },
        )
        data = build_dataset(config)
        split = split_indices(data, config)
        device = resolve_device(config)
        for name in ("GRU", "LSTM"):
            values = []
            for seed in config.seeds:
                set_seed(seed)
                model = build_baseline(name, config).to(device)
                result = fit_and_test(
                    model,
                    data,
                    split,
                    tag=name,
                    seed=seed,
                    config=config,
                    device=device,
                )
                rows.append(
                    {
                        "split_seed": split_seed,
                        "model": name,
                        "seed": seed,
                        "nmse": float(result["average_nmse"]),
                    }
                )
                values.append(float(result["average_nmse"]))
                print(split_seed, name, seed, round(values[-1], 6))
            per_split[f"{split_seed}/{name}"] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    summary = {}
    for name in ("GRU", "LSTM"):
        entries = [row for row in rows if row["model"] == name]
        summary[name] = {
            "overall_mean": float(np.mean([row["nmse"] for row in entries])),
            "overall_std": float(np.std([row["nmse"] for row in entries])),
            "per_split": {key: value for key, value in per_split.items() if key.endswith(name)},
        }
    write_json(OUT / "baselines.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
