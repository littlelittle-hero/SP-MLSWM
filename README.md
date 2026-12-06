# SP-MLSWM: Probe-Verified Shared–Private Decoupling for Multi-Link Spectral Forecasting

**Repository:** <https://github.com/littlelittle-hero/SP-MLSWM>

This repository contains the code, paper source, and result artifacts for:

> **Probe-Verified Shared–Private Decoupling for Multi-Link Spectral Forecasting: A Controlled Study**

The model separates a cross-link common factor `c_t` (shared spectral encoder) from
link-specific observations (private residual branch), and optionally uses a
zero-initialized gated cross-link graph. The repository includes the synthetic
benchmark, the SCA-LLM UMa/UMi CSI anchor, the public RAN PM pilot, the 3-link
user-space UDP testbed, and all scripts used to generate the paper tables.

## What is included

| Path | Contents |
|---|---|
| `sp_mlswm/` | Main package: data generator, models, losses, trainer, experiments, tools |
| `testbed/` | 3-link UDP testbed, dataset builder, ablations, linear/param baselines |
| `paper/` | IEEE TAN paper source, tables, figures, `make_tables.py`, `make_figures.py` |
| `runs/` | JSON/Markdown/PNG result artifacts behind the paper tables |
| `runs_multisplit/` | 3-split × 5-seed main and GRU/LSTM results |
| `data_public/README.md` | Public dataset sources and preparation commands |

## What is not included

To keep the repository small and respect dataset licenses, raw/processed public
data and model checkpoints are **not** committed:

- `data_public/csi_UMa.npz`, `data_public/csi_UMi.npz` — prepared SCA-LLM CSI data
- `data_public/ran_pm_multilink.npz` — prepared RAN PM counters
- `runs/**/checkpoints*/`, `*.pt` — trained model checkpoints

The preparation scripts and download instructions are in `data_public/README.md`.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The code was developed with Python 3.11 and PyTorch 2.x; a CUDA GPU is recommended
but the `--quick` path runs on CPU.

## Quick start

```bash
python -m sp_mlswm --quick
python -m unittest sp_mlswm.tests.test_smoke
python -m sp_mlswm.tools.parity_check --old-bundle <path-to-reference-bundle>
```

## Reproduce the paper

```bash
# Synthetic benchmark and RQ experiments
python -m sp_mlswm all --optimized

# Tables and figures
python paper/make_tables.py
python paper/make_figures.py

# 3-split validation
python -m sp_mlswm.tools.multisplit_main
python -m sp_mlswm.tools.multisplit_baselines

# Public CSI anchor
python -m sp_mlswm.experiments.csi_anchor
python -m sp_mlswm.experiments.csi_controls

# Public RAN PM pilot
python -m sp_mlswm.experiments.ran_pm_stress
python -m sp_mlswm.experiments.ran_pm_shuffle
python -m sp_mlswm.tools.ran_pm_param_baseline

# Testbed
python testbed/emulator.py --seconds 600 --output testbed/testbed_log.csv
python testbed/build_dataset.py
python testbed/run_ablation.py
python testbed/run_linear_head.py
python testbed/run_param_baseline.py
```

## Public data

- **SCA-LLM UMa/UMi CSI corpus**: see `data_public/README.md` and
  `sp_mlswm/tools/prepare_csi.py`.
- **RAN PM counters**: Zenodo record
  [17815388](https://zenodo.org/records/17815388), CC BY 4.0; see
  `sp_mlswm/tools/prepare_ran_pm_multilink.py`.

The public datasets are not redistributed here. Please follow their original
licenses and cite the dataset providers.

## Paper

- Source: `paper/main.tex`
- PDF: `paper/main.pdf`
- Tables: `paper/tables/`
- Figures: `paper/figures/`

## Citation

If you use this code or benchmark, please cite the paper (BibTeX will be added
after publication). A placeholder `CITATION.cff` is included.

## Provenance and license

The MIT License in `LICENSE` applies to the original code authored by the
SP-MLSWM authors. Portions of the architecture and refactoring are adapted from
the SCA-LLM reference implementation; SCA-LLM code, checkpoints, and the
UMa/UMi CSI corpus are **not** redistributed here and remain under their
original terms. See `NOTICE` for details.

Public datasets and any third-party components remain under their original
licenses. The RAN PM counters are from Zenodo record 17815388 (CC BY 4.0).

## Contact

Repository: <https://github.com/littlelittle-hero/SP-MLSWM>
