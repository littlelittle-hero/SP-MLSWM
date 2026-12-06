# Testbed (best path only)

This directory keeps the **best-performing / most informative** testbed code path.
Exploratory variants are in `archive/testbed_exploratory/`.

## Best configuration

| Choice | Value | Why |
|---|---|---|
| Link dynamics | shared level + per-link AR(2) private delay | common factor is strong **and** private dynamics are predictable |
| Split | chronological 70/15/15 | better absolute NMSE than block-random |
| Pooling | `last` | mean pooling erases the most recent `c_t` |
| Output activation | `activations=False` | testbed targets are z-scored; the physical `sigmoid/softplus` head is invalid |
| Private branch | `sp_gated` residual | best after fixing the activation; `sp_private` is kept as an alternative |
| Shared decoder | `clean_shared_decoder=True` | A2 is a true no-private control |

## Files

| File | Purpose |
|---|---|
| `emulator.py` | 3 UDP links (`wifi`/`lte`/`5g`), shared 120 s congestion wave, per-link AR(2) delay, 20 Hz probes |
| `build_dataset.py` | `testbed_log.csv` → `testbed_dataset.npz`; 8-feature / 4-target episodes; chronological split |
| `run_ablation.py` | Full / No-private / Private fusion / Leak, MSE + persistence skip |
| `run_linear_head.py` | pure `Linear(3D → pred_len×4)` sanity check (0.369 vs 0.315 analytical) |
| `run_param_baseline.py` | larger recurrent baselines (GRU/LSTM) |
| `testbed_log.csv` | 600 s log |
| `testbed_dataset.npz` | 582 windows × 3 links × 12 steps × 8 features |
| `diagnostics.json` | persistence, `c_t`-only, PCA share, private-only, headroom |
| `ablation.json` | 3 seeds × 4 variants |
| `best_config.json` | machine-readable best config + headline numbers |

## Diagnostics

| Metric | Value |
|---|---:|
| Persistence | 0.759 |
| `c_t`-only linear | 0.373 |
| PCA first-component share | 0.589 |
| Private-only ridge | 0.361 |
| Headroom vs persistence | 52.5% |
| `c_t` per-target: latency | 0.076 |
| `c_t` per-target: health | 0.223 |
| `c_t` per-target: capacity | 0.336 |
| `c_t` per-target: outage | 0.994 |

## Ablation (3 seeds, MSE + persistence skip)

| Variant | NMSE |
|---|---:|
| Full (`sp_gated`, residual) | **0.366** |
| No private decoder | **0.751** |
| Private fusion (`sp_private`) | 0.387 |
| Leak (private KPIs in shared) | **0.356** |

`activations=False` is essential: testbed targets are standardized, but the
paper's output head applies `sigmoid/softplus` (valid for raw physical targets).
With the physical head the model was capped around 0.60; removing it reproduces
the linear regime.

Linear-head sanity check: a pure `Linear(3D → pred_len×4)` reaches **0.369**
(SGD), versus **0.315** analytical least squares on the same 3D features and
**0.373** for the `c_t`-last-only linear baseline.

Parameter-matched recurrent baselines (same MSE + skip):
GRU **0.339** (341k params, 7.6$\times$ larger), LSTM **0.342** (454k).
Full (0.366, 45k) is about 8% worse than the GRU, so the testbed supports the
**A2 mechanism**, not an accuracy advantage over recurrent baselines.

- Removing the private decoder hurts clearly (0.366 → 0.751): **A2 is reproduced**.
- The residual `sp_gated` is better than `sp_private` here (0.366 vs 0.387); the
  separate private decoder/gate overfits this small testbed.
- Leak is the upper bound (0.356): routing only `c_t` costs a little accuracy, so
  its value is representation invariance, not accuracy.
- The model now beats the `c_t`-last-only linear baseline (0.373) and matches the
  pure linear head (0.369); the remaining gap is to the 3-feature analytical
  least squares (0.315).

## Reproduce

```powershell
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" testbed\emulator.py --seconds 600 --output testbed\testbed_log.csv
& "C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" testbed\build_dataset.py
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" testbed\run_ablation.py
```

## Archived alternatives (not best)

- `block-random split`: harder (full 0.721) and did not help.
- `two-stage linear head`: worse (private fusion 0.729).
- `shared-side sweep`: only `last` pooling mattered; graph/hidden/temporal no gain.
- `Dataset_02 / 6-link RAN pilots`: not this testbed.
