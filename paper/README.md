# Paper workspace (IEEE TNSM)

Source, tables, and figures for:

> **Probe-Verified Shared–Private Decoupling for Multi-Link Spectral Forecasting: A Controlled Study**

## Build

```powershell
cd paper
pdflatex -jobname=main_tmp main.tex
bibtex main_tmp
pdflatex -jobname=main_tmp main.tex
pdflatex -jobname=main_tmp main.tex
Copy-Item main_tmp.pdf main.pdf -Force
```

`main_tmp` is used to avoid Windows viewer locks on `main.pdf`.

## Files

| File | Purpose |
|---|---|
| `main.tex` | manuscript source (IEEEtran journal) |
| `main.pdf` | compiled manuscript |
| `refs.bib` | bibliography (SCA-LLM is a complete citation) |
| `tables/*.tex` | paper tables |
| `figures/` | architecture/experiment figures and author photos |
| `make_tables.py` | regenerate tables from `../runs/*.json` |
| `make_figures.py` | regenerate the architecture figure |
| `make_fig_optimization.py` | regenerate Figure 5 (readable horizontal-bar version) |
| `biographies_camera_ready.tex` | author biographies for the camera-ready version only |

## Camera-ready

The submission version intentionally omits author biographies. For the
camera-ready version, insert the contents of `biographies_camera_ready.tex`
immediately after `\bibliography{refs}` in `main.tex`.

## Data and results

- Result artifacts: `../runs/`, `../runs_multisplit/`, `../testbed/`
- Public-data preparation: `../data_public/README.md`
- Code: `../sp_mlswm/`
- Repository: <https://github.com/littlelittle-hero/SP-MLSWM>

Processed public data and checkpoints are not committed; see the repository
README for preparation commands and exclusions.
