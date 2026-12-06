# Public data

This directory documents the public datasets used by the paper. Raw and
processed data are **not** committed to the repository; the commands below
regenerate the NPZ files locally.

## 1. SCA-LLM UMa/UMi CSI corpus

- Source: SCA-LLM reference implementation and UMa/UMi CSI corpus
  (see the paper's reference `sca-llm`).
- Local raw layout (example): `channel_data/2.4GHz/UMa` and
  `channel_data/2.4GHz/UMi`.
- Prepare:

```bash
python -m sp_mlswm.tools.prepare_csi --raw-dir <path-to-channel_data> --output data_public
```

Expected outputs:

- `data_public/csi_UMa.npz`
- `data_public/csi_UMi.npz`

Each archive contains `values`, `targets`, `train`, `validation`, `test`,
`*_users`, `*_links`, and `umts` arrays in the format expected by
`sp_mlswm/experiments/csi_anchor.py`.

## 2. RAN PM counters (Zenodo 17815388)

- Source: <https://zenodo.org/records/17815388>
- License: **CC BY 4.0**
- Dataset used in the paper: `Dataset_01` (LTE 2100 / NR 1800), 18 cells
  (3 sites x 3 sectors x 2 technologies), 15-minute KPIs.
- Prepare:

```bash
python -m sp_mlswm.tools.prepare_ran_pm_multilink \
  --input data_public/pm_counters/Dataset_01 \
  --output data_public/ran_pm_multilink.npz
```

Expected output:

- `data_public/ran_pm_multilink.npz` with `values`, `targets`, `hours`,
  `links`, and `sites`.

## Notes

- The `csi_UMa.npz` and `csi_UMi.npz` files are large (about 81 MB each);
  they are excluded by `.gitignore`.
- The RAN PM raw CSVs are excluded by `.gitignore`.
- Please cite the original dataset providers in addition to this paper.
