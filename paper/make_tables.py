"""Generate LaTeX tables for the TNSM paper from the experiment JSONs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "runs"
TABLES = ROOT / "tables"
TABLES.mkdir(exist_ok=True)

doc = json.loads((RUNS / "doc_validation.json").read_text(encoding="utf-8"))
e1 = doc["e1"]
e7 = doc["e7"]
e2 = doc["e2"]
e4 = doc["e4_lowdata"]
missing = doc["missing"]
abl = doc["ablations"]
e5 = doc["e5"]

# Reference implementation (original protocol, 5 seeds), used for A1/A2.
ORIGINAL = {"sp_gated": 0.09831600163830444, "independent": 0.10391165651381015,
            "shared_decoder": 0.19447864495217798}


def fmt(value: float | None, digits: int = 4) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def write(name: str, content: str) -> None:
    (TABLES / name).write_text(content, encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------- E1
order = [
    ("SP-MLSWM (opt)", "SP-MLSWM (ours, optimized)"),
    ("SP-MLSWM (orig)", "SP-MLSWM (original config)"),
    ("LSTM", "BiLSTM"),
    ("GRU", "BiGRU"),
    ("PatchTST", "PatchTST"),
    ("CrossLink-GAT", "CrossLink-GAT"),
    ("SCA+LinkEmbed", "SCA+LinkEmbed"),
]
rows = []
for key, label in order:
    entry = e1.get(key)
    if not entry:
        continue
    rows.append(
        f"{label} & {fmt(entry['average_nmse'])} & {fmt(entry['average_mae'], 3)} & "
        f"{fmt(entry['average_rmse'], 3)} & {fmt(entry['average_picp90'], 3)} & "
        f"{fmt(entry['average_crps'], 3)} & {fmt(entry['average_auroc'], 3)} & "
        f"{fmt(entry['average_auprc'], 3)} & {fmt(entry['average_f1'], 3)} \\\\"
    )
write(
    "e1.tex",
    "\\begin{table*}[t]\n\\centering\n\\caption{In-distribution test results on the five-link benchmark "
    "(mean over five seeds). Lower NMSE, MAE, RMSE and CRPS are better; PICP90 targets 0.90.}\n"
    "\\label{tab:e1}\n\\small\n\\setlength{\\tabcolsep}{4.5pt}\n"
    "\\begin{tabular}{lcccccccc}\n\\toprule\n"
    "Model & NMSE & MAE & RMSE & PICP90 & CRPS & AUROC & AUPRC & F1 \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
)

# ---------------------------------------------------------------- efficiency
eff_order = [
    ("SP-MLSWM (opt)", "SP-MLSWM (opt)"),
    ("SP-MLSWM (orig)", "SP-MLSWM (orig)"),
    ("LSTM", "BiLSTM"),
    ("GRU", "BiGRU"),
    ("PatchTST", "PatchTST"),
    ("CrossLink-GAT", "CrossLink-GAT"),
    ("SCA+LinkEmbed", "SCA+LinkEmbed"),
]
rows = []
for key, label in eff_order:
    entry = e7.get(key)
    if not entry:
        continue
    rows.append(
        f"{label} & {entry['parameters']:,} & {entry['storage_mb']:.3f} & "
        f"{entry['latency_ms_batch64']:.2f} & {entry['peak_memory_mb']:.1f} \\\\"
    )
write(
    "efficiency.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Model size and inference cost "
    "(batch of 64, RTX 5060 Ti).}\n\\label{tab:efficiency}\n\\small\n"
    "\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lcccc}\n\\toprule\n"
    "Model & Params & Store (MB) & Lat. (ms) & Mem (MB) \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- ablation
sp_a0 = e1["SP-MLSWM (opt)"]["average_nmse"]
a3 = abl["A3-no-link-embedding"]["nmse"]
a5 = abl["A5-no-environment"]["nmse"]
physics = e5["SP-gated-physics"]["nmse"]
no_physics = e5["SP-gated"]["nmse"]
write(
    "ablation.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Ablation study. Rows are grouped by protocol: "
    "optimized (48 epochs), original (12 epochs) and physics control (24 epochs).}\n"
    "\\label{tab:ablation}\n\\small\n\\setlength{\\tabcolsep}{3pt}\n"
    "\\begin{tabular}{llcc}\n\\toprule\n"
    "Variant & Description & Seeds & NMSE \\\\\n\\midrule\n"
    f"A0 & Full SP-MLSWM (optimized) & 5 & {sp_a0:.4f} \\\\\n"
    f"A3 & w/o link embedding & 1 & {a3:.4f} \\\\\n"
    f"A5 & w/o environment input & 1 & {a5:.4f} \\\\\n"
    "\\midrule\n"
    f"A0$^\\ast$ & Full SP-MLSWM (original) & 5 & {ORIGINAL['sp_gated']:.4f} \\\\\n"
    f"A1 & w/o shared encoder & 5 & {ORIGINAL['independent']:.4f} \\\\\n"
    f"A2 & w/o private decoder & 5 & {ORIGINAL['shared_decoder']:.4f} \\\\\n"
    "\\midrule\n"
    f"A6$^\\dagger$ & w/o physics loss & 1 & {no_physics:.4f} \\\\\n"
    f"A6$^\\dagger$ & with physics loss & 1 & {physics:.4f} \\\\\n"
    "\\bottomrule\n\\end{tabular}\n"
    "\\vspace{2pt}\\parbox{0.95\\columnwidth}{\\footnotesize $^\\ast$Original protocol; "
    "$^\\dagger$24-epoch control, physics loss gives no gain. A7/A8 are not applicable to the "
    "current action-free model.}\n\\end{table}\n",
)

# ---------------------------------------------------------------- E2
rows = []
for key, label in (("SP-opt", "SP-MLSWM (opt)"), ("LSTM", "BiLSTM")):
    entry = e2[key]
    rows.append(
        f"{label} & {entry['iid_nmse']:.4f} & {entry['ood_nmse']:.4f} & "
        f"{entry['rd'] * 100:+.1f}\\% \\\\"
    )
write(
    "e2.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Cross-scenario zero-shot generalization: "
    "train on S1--S2, test on S3--S6. RD = $(M_{\\mathrm{OOD}}-M_{\\mathrm{ID}})/M_{\\mathrm{ID}}$.}\n"
    "\\label{tab:e2}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lccc}\n\\toprule\n"
    "Model & IID NMSE & OOD NMSE & RD \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- E4
low_rows = "\n".join(
    f"{float(fraction) * 100:.0f}\\% & {entry['episodes']} & {entry['nmse']:.4f} \\\\"
    for fraction, entry in e4.items()
)
miss_rows = "\n".join(
    f"{float(rate) * 100:.0f}\\% & {value:.4f} \\\\" for rate, value in missing.items()
)
write(
    "e4.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Low-data and missing-input robustness "
    "(SP-MLSWM optimized, seed 42).}\n\\label{tab:e4}\n\\small\n"
    "\\begin{tabular}{lcc}\n\\toprule\n"
    "\\multicolumn{3}{c}{(a) Training data fraction} \\\\\n\\midrule\n"
    "Fraction & Episodes & NMSE \\\\\n\\midrule\n"
    + low_rows
    + "\n\\bottomrule\n\\end{tabular}\n\\vspace{4pt}\n"
    "\\begin{tabular}{lc}\n\\toprule\n"
    "\\multicolumn{2}{c}{(b) Random input missing at test time} \\\\\n\\midrule\n"
    "Rate & NMSE \\\\\n\\midrule\n"
    + miss_rows
    + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
)

# ---------------------------------------------------------------- link parameters
LINKS = ["fiber", "microwave", "5G", "satellite", "mesh"]
CAPACITY = [8.5, 5.2, 6.1, 4.0, 4.5]
LATENCY = [2, 8, 12, 35, 18]
SENSITIVITY = [0.25, 0.82, 0.78, 0.92, 0.86]
BANDWIDTH = [10e9, 40e6, 100e6, 50e6, 20e6]
TXPOWER = [2, 27, 33, 50, 20]
NOISE = [-42, -96, -101, -128, -80]
rows = []
for index, link in enumerate(LINKS):
    bandwidth = (
        f"{BANDWIDTH[index] / 1e9:.0f}" if BANDWIDTH[index] >= 1e9 else f"{BANDWIDTH[index] / 1e6:.0f}"
    )
    unit = "GHz" if BANDWIDTH[index] >= 1e9 else "MHz"
    rows.append(
        f"{link} & {CAPACITY[index]:.1f} & {LATENCY[index]:.0f} & {SENSITIVITY[index]:.2f} & "
        f"{bandwidth} {unit} & {TXPOWER[index]:.0f} & {NOISE[index]:.0f} \\\\"
    )
write(
    "data.tex",
    "\\begin{table*}[t]\n\\centering\n\\caption{Per-link physical parameters used by the generator "
    "(capacity in Gb/s, latency in ms, transmit power in dBm, noise floor in dBm).}\n"
    "\\label{tab:data}\n\\small\n\\begin{tabular}{lcccccc}\n\\toprule\n"
    "Link & Capacity & Latency & Sensitivity & Bandwidth & Tx power & Noise floor \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
)

# ---------------------------------------------------------------- protocol
write(
    "protocol.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Default and optimized protocol.}\n"
    "\\label{tab:protocol}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lcc}\n\\toprule\n"
    "Setting & Default & Optimized \\\\\n\\midrule\n"
    "Hidden size & 32 & 64 \\\\\n"
    "Epochs / patience & 12 / 3 & 48 / 8 \\\\\n"
    "Batch size & 64 & 64 \\\\\n"
    "Learning rate & $10^{-3}$ & $10^{-3}$ \\\\\n"
    "Weight decay & $10^{-4}$ & $10^{-4}$ \\\\\n"
    "Dropout & 0.05 & 0.05 \\\\\n"
    "Graph layers / heads & 2 / 4 & 2 / 4 \\\\\n"
    "Pooling & mean & mean \\\\\n"
    "Output calibration & no & per-link affine \\\\\n"
    "Input routing & contiguous & $c_t$ to shared \\\\\n"
    "Seeds & 42--46 & 42--46 \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- optimization path
optimization = json.loads((RUNS / "optimization_summary.json").read_text(encoding="utf-8"))
screen = json.loads((RUNS / "optimization_screen.json").read_text(encoding="utf-8"))
final_old = json.loads((RUNS / "optimized_final.json").read_text(encoding="utf-8"))
premise = json.loads((RUNS / "premise_final.json").read_text(encoding="utf-8"))
variant = {item["variant"]: item for item in optimization["ablation_variants"]}
path_rows = [
    ("Original & h32 / 12 & 5 & " + f"{e1['SP-MLSWM (orig)']['average_nmse']:.4f} \\\\"),
    (f"+ capacity & h64 / 12 & 5 & {variant['h64']['mean_nmse']:.4f} \\\\"),
    (f"+ budget & h64 / 24 & 3 & {variant['h64_ep24']['mean_nmse']:.4f} \\\\"),
    (
        "+ calibration & h64 + affine / 24 & 2 & "
        f"{screen['variants']['affine']['summary']['mean_nmse']:.4f} \\\\"
    ),
    (
        "+ longer training & h64 + affine / 48 & 5 & "
        f"{final_old['summary']['SP-MLSWM-opt']['mean_nmse']:.4f} \\\\"
    ),
    (f"+ $c_t$ routing & h64 + affine / 48 & 5 & {premise['summary']['mean_nmse']:.4f} \\\\"),
]
write(
    "optimization.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Optimization path; NMSE is the five-link average.}\n"
    "\\label{tab:optimization}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lccc}\n\\toprule\n"
    "Step & Configuration & Seeds & NMSE \\\\\n\\midrule\n"
    + "\n".join(row for row in path_rows)
    + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- probes
probe = json.loads((RUNS / "premise_probe.json").read_text(encoding="utf-8"))
rq6 = json.loads((Path(r"D:\1111\runs_optimized\rq6.json")).read_text(encoding="utf-8"))
write(
    "probes.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Linear probes on shared and private representations. "
    "Chance: 0.20 (link), 0.167 (scenario).}\n\\label{tab:probes}\n\\small\n"
    "\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lcccc}\n\\toprule\n"
    "Routing & Shared $\\rightarrow$ link & Private $\\rightarrow$ link & "
    "Shared $\\rightarrow$ scenario & Private $\\rightarrow$ scenario \\\\\n\\midrule\n"
    f"Contiguous (seed 42) & {probe['old']['shared_link']:.3f} & {probe['old']['private_link']:.3f} & "
    f"{probe['old']['shared_scenario']:.3f} & {probe['old']['private_scenario']:.3f} \\\\\n"
    f"$c_t$ (5 seeds) & {rq6['summary']['shared_link']['mean']:.3f} & "
    f"{rq6['summary']['private_link']['mean']:.3f} & "
    f"{rq6['summary']['shared_scenario']['mean']:.3f} & "
    f"{rq6['summary']['private_scenario']['mean']:.3f} \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- RQ3
rq3 = json.loads((RUNS / "rq3.json").read_text(encoding="utf-8"))
graph = rq3["summary"]["graph"]
no_graph = rq3["summary"]["no_graph"]


def _f(value, digits=4):
    return "--" if value is None else f"{value:.{digits}f}"


write(
    "rq3.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{RQ3: gated cross-link graph vs. no graph.}\n"
    "\\label{tab:rq3}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lccc}\n\\toprule\n"
    "Variant & Overall NMSE & Coupled NMSE & Risk correlation \\\\\n\\midrule\n"
    f"Graph & {graph['mean_nmse']:.4f} & {graph['coupled_nmse']:.4f} & {graph['risk_correlation']:.4f} \\\\\n"
    f"No graph & {no_graph['mean_nmse']:.4f} & {no_graph['coupled_nmse']:.4f} & "
    f"{no_graph['risk_correlation']:.4f} \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n"
    "\\vspace{2pt}\\parbox{0.95\\columnwidth}{\\footnotesize The coupled test labels are single-class, "
    "so cascade AUROC/F1 are not identifiable.}\n\\end{table}\n",
)

# ---------------------------------------------------------------- RQ4
rq4 = json.loads((RUNS / "rq4.json").read_text(encoding="utf-8"))
p2a = rq4["summary"]["P2a_data_only"]
p2 = rq4["summary"]["P2_private_physics"]
noise_keys = list(p2a["noise_nmse"])
write(
    "rq4.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{RQ4: private physics constraints (P2a: data only; "
    "P2: data + physics). Residual is the weighted physical residual.}\n"
    "\\label{tab:rq4}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lcccc}\n\\toprule\n"
    "Setting & IID & Cross-scenario & Few-shot & Residual \\\\\n\\midrule\n"
    f"P2a & {p2a['iid_nmse']:.4f} & {p2a['cross_nmse']:.4f} & {p2a['few_shot_nmse']:.4f} & 3.810 \\\\\n"
    f"P2 & {p2['iid_nmse']:.4f} & {p2['cross_nmse']:.4f} & {p2['few_shot_nmse']:.4f} & 0.164 \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n"
    "\\vspace{2pt}\\parbox{0.95\\columnwidth}{\\footnotesize P2a does not train the physics heads; "
    "its residual comes from randomly initialized heads and is not a violation baseline.}\n\\end{table}\n",
)
write(
    "rq4_noise.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{RQ4: input-noise robustness (NMSE at different SNR).}\n"
    "\\label{tab:rq4noise}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{l" + "c" * len(noise_keys) + "}\n\\toprule\n"
    "Setting & " + " & ".join(f"{key} dB" for key in noise_keys) + " \\\\\n\\midrule\n"
    + "P2a & " + " & ".join(f"{p2a['noise_nmse'][key]:.4f}" for key in noise_keys) + " \\\\\n"
    + "P2 & " + " & ".join(f"{p2['noise_nmse'][key]:.4f}" for key in noise_keys) + " \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- RQ5
rq5 = json.loads((RUNS / "rq5.json").read_text(encoding="utf-8"))
rows = []
for link in rq5["summary"]:
    entry = rq5["summary"][link]
    zero = entry["zero_shot"]["nmse"]
    delta = (entry["private_physics"]["nmse"] - zero) / zero if zero else None
    rows.append(
        f"{link} & {entry['zero_shot']['nmse']:.4f} & {entry['data_only']['nmse']:.4f} & "
        f"{entry['private_physics']['nmse']:.4f} & "
        + ("--" if delta is None else f"{delta * 100:+.1f}\\%")
        + " \\\\"
    )
write(
    "rq5.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{RQ5: leave-one-link-out. Delta is relative to zero-shot.}\n"
    "\\label{tab:rq5}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lcccc}\n\\toprule\n"
    "Held-out link & Zero-shot & Data-only & Private+physics & $\\Delta$ \\\\\n\\midrule\n"
    + "\n".join(rows)
    + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

# ---------------------------------------------------------------- scenarios and per-target
write(
    "scenarios.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Scenario definitions used by the generator.}\n"
    "\\label{tab:scenarios}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lll}\n\\toprule\n"
    "ID & Scenario & Main perturbation \\\\\n\\midrule\n"
    "S1 & Normal & baseline weather and load \\\\\n"
    "S2 & Sandstorm & continuous dust-severity ramp \\\\\n"
    "S3 & Blockage & sudden dune/building obstruction \\\\\n"
    "S4 & Thermal & day--night and device drift \\\\\n"
    "S5 & UAV & mobile obstruction and handover \\\\\n"
    "S6 & Coupled & dust, congestion and ground fault \\\\\n"
    "\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)

diagnosis = json.loads((RUNS / "diagnosis.json").read_text(encoding="utf-8"))
target_names = ["quality", "capacity", "outage", "latency"]


def _target_mean(entry):
    return {
        target: sum(entry[target][link][target] for link in entry)
        / len(entry)
        for target in target_names
    }


target_rows = []
for label, per_target in (
    ("SP-MLSWM (opt)", {link: premise["summary"]["per_target"][link] for link in premise["summary"]["per_target"]}),
    ("SP-MLSWM (orig)", diagnosis["summary"]["SP-MLSWM"]["per_target_nmse"]),
    ("BiLSTM", diagnosis["summary"]["LSTM"]["per_target_nmse"]),
    ("BiGRU", diagnosis["summary"]["GRU"]["per_target_nmse"]),
    ("PatchTST", diagnosis["summary"]["PatchTST"]["per_target_nmse"]),
    ("CrossLink-GAT", diagnosis["summary"]["CrossLink-GAT"]["per_target_nmse"]),
    ("SCA+LinkEmbed", diagnosis["summary"]["SCA+LinkEmbed"]["per_target_nmse"]),
):
    means = {
        target: sum(per_target[link][target] for link in per_target) / len(per_target)
        for target in target_names
    }
    macro = sum(means.values()) / len(means)
    target_rows.append(
        f"{label} & " + " & ".join(f"{means[target]:.4f}" for target in target_names) + f" & {macro:.4f} \\\\"
    )
write(
    "targets.tex",
    "\\begin{table}[t]\n\\centering\n\\caption{Per-target NMSE averaged over links; macro is the equal-weight average.}\n"
    "\\label{tab:targets}\n\\small\n\\resizebox{\\columnwidth}{!}{%\n"
    "\\begin{tabular}{lccccc}\n\\toprule\n"
    "Model & Quality & Capacity & Outage & Latency & Macro \\\\\n\\midrule\n"
    + "\n".join(target_rows)
    + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n",
)


