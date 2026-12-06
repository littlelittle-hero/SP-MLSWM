# Paper workspace (IEEE TNSM)

Draft, tables and figures for the SP-MLSWM manuscript.

## Build

```powershell
cd "D:\1111\paper"
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

Output: `main.pdf` (currently 14 pages; TNSM allows 10 free pages plus paid pages up to 16).

## Files

| File | Purpose |
|---|---|
| `main.tex` | manuscript source (IEEEtran journal) |
| `refs.bib` | bibliography (SCA-LLM entry is a placeholder; verify) |
| `tables/*.tex` | generated tables from `../runs/*.json` (E1, per-target, optimization, probes, ablations, RQ3–RQ5, efficiency, robustness, backup case, real CSI anchor) |
| `figures/` | architecture figure + experiment figures |
| `make_tables.py` | regenerate tables from experiment JSON |
| `make_figures.py` | regenerate the architecture figure |
| `TNSM_SUBMISSION_PLAN.md` | strategy, required experiments, timeline, checklist |
| `PUBLIC_DATA_PLAN.md` | public-dataset roadmap, field mapping, real-data pilot results |
| `cover_letter.md` | cover letter template |

## Regenerate assets

```powershell
$py = "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe"
& $py make_tables.py
& $py make_figures.py
```

## Status

- Results in the draft come from `runs/doc_validation.json`, `runs/comparison.json`,
  `runs/premise_report.md` and `runs/optimization.md`.
- Marked TODOs: author list, SCA-LLM citation, real-data section, multi-split results,
  RQ3–RQ5 formal numbers, cover letter details.
- Read `TNSM_SUBMISSION_PLAN.md` before submitting: the current evidence is not yet
  sufficient for TNSM (synthetic-only, cross-scenario gap, physics neutral).
