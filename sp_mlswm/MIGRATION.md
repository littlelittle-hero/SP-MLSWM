# 迁移对照：`sp_mlswm_final_bundle` → `sp_mlswm`

本文回答三件事：**旧文件去哪了**、**删掉了哪些重复实现**、**行为哪里变了**。

---

## 1. 文件级映射

| 原文件 | 行数 | 新位置 | 说明 |
|---|---:|---|---|
| `sp_mlswm_gated_graph/config.py` | 34 | `config.py` | 与 `physics_gated/config.py` 合并为单一 `Config` |
| `sp_mlswm_gated_graph/configs/gated_graph.json` | 45 | `configs/default.json` | 与 `physics.json` 合并 |
| `sp_mlswm_physics_gated/config.py` + `configs/physics.json` | 39 + 14 | `configs/default.json`（`physics` 段） | `PhysicsConfig.base` 嵌套取消 |
| `sp_mlswm_gated_graph/data.py` | 159 | `data.py`（`_simulate_links`） | 生成逻辑与随机数顺序逐字保留 |
| `sp_mlswm_physics_gated/data.py` | 130 | `data.py`（`_derive_physics`） | 两份 bundle / dataset 合并为 `ExperimentData` + `EpisodeDataset` |
| `sp_mlswm_gated_graph/model.py` | 313 | `models/layers.py` + `models/sp_mlswm.py` | `variant` 变成开关，不再复制网络 |
| `sp_mlswm_physics_gated/model.py` | 172 | `models/sp_mlswm.py`（`physics=True`） | 私有物理头并入同一个类 |
| `sp_mlswm_bigru/model.py` | 203 | `models/sp_mlswm.py`（`temporal="bigru"`） | BiGRU 支路并入同一个类 |
| `sp_mlswm_baselines/models.py` | 232 | `models/baselines.py` | 复用统一层与解码器 |
| `sp_mlswm_gated_graph/experiment.py` | 271 | `trainer.py` + `experiments/main.py` | 训练/评估抽成公共引擎 |
| `sp_mlswm_physics_gated/experiment.py` | 354 | `trainer.py` + `losses.py` + `experiments/rq4.py` | 物理损失独立成模块 |
| `sp_mlswm_baselines/train.py` | 103 | `experiments/baselines.py` + `trainer.fit_and_test` | 只剩编排代码 |
| `sp_mlswm_bigru/train.py` | 117 | `experiments/bigru.py` | 同上 |
| `sp_mlswm_bigru/ensemble.py` | 147 | `experiments/ensemble.py` + `metrics.simplex_weights` | 网格权重搜索抽到 metrics |
| `sp_mlswm_rq34/rq3.py` | 181 | `experiments/rq3.py` + `metrics.cascade_metrics` | AUROC/F1/相关抽到 metrics |
| `sp_mlswm_rq34/rq4.py` | 220 | `experiments/rq4.py` | 复用 `train(...)` 的冻结/物理参数 |
| `sp_mlswm_rq345/rq5.py` | 411 | `experiments/rq5.py` + `losses.physics_components` | 删除第二套物理公式（约 60 行） |
| `sp_mlswm_final_validation/rq6.py` | 120 | `experiments/rq6.py` + `metrics.representation_probes` | 探针抽到 metrics |
| `sp_mlswm_final_validation/run_all.py` | 150 | `experiments/pipeline.py` + `report.py` | 编排与报告分离，可单独重建 |
| `sp_mlswm_rq34/run_all.py`、`sp_mlswm_rq345/run_all.py` | 10 + 32 | `cli.py`（阶段参数） | 统一入口，不再各写一个 `__main__` |
| 6 个 `cli.py` / `__main__.py` / `__init__.py` | ~70 | `cli.py` + `__main__.py` + `__init__.py` | 一个入口、一份公共 API |
| 4 个 `tests/test_*.py` | ~130 | `tests/test_smoke.py` | 用例合并并扩充（14 个） |
| 6 份 `README.md` | — | `README.md` + 本文 | — |

> 原包中 7 份 `__init__.py` / `__main__.py` / `cli.py` / README 的重复脚手架已全部取消。

---

## 2. 被删除的重复实现

| 重复项 | 原位置 | 新实现 |
|---|---|---|
| 训练 + 早停 + 选 checkpoint 循环（7 份） | `gated_graph/experiment.py`、`physics_gated/experiment.py`（`epoch`）、`baselines/train.py`、`bigru/train.py`、`rq34/rq3.py`、`rq34/rq4.py`（`_train_private`）、`rq345/rq5.py`（`_train_target`） | `trainer.train` / `trainer.fit_and_test` |
| 物理残差 5 分量（3 份） | `physics_gated/experiment.py:physics_loss`、同文件 `evaluate` 内重算、`rq345/rq5.py:_physics_terms` | `losses.physics_components` |
| `set_seed`（6 份） | 每个子包各一份 | `runtime.set_seed` |
| `resolve_device`（6 份） | 每个子包各一份 | `runtime.resolve_device` |
| `move`（4 份，其中 2 份不支持嵌套 dict） | gated/physics/bigru/rq3 | `runtime.move`（统一递归） |
| 逐链路 Gaussian NLL（3 份） | `gated_experiment.link_losses`、`physics_experiment.data_loss`、`rq5._data_loss` | `losses.gaussian_nll` |
| `_future` 切片（3 份） | physics / rq5 | `losses._future` |
| 数据集类（2 套） | `gated_graph.data.EpisodeDataset`、`physics_gated.data.PhysicsEpisodeDataset` | `data.EpisodeDataset` |
| 数据生成（2 套 + 重复生成 6 次） | 各子实验各自 `generate_data` / `generate_physics` | `experiments.common.prepare`（一次生成、全体共享） |
| 模型前向（3 份近 90% 相同） | gated / physics / bigru 三个 `forward` | `models/sp_mlswm.SPMLSWM.forward` |
| 报告拼装 | `final_validation/run_all.py:_rq1_rq2` + `_report` | `report.derive_rq1_rq2` + `report.build_markdown` |
| 线性探针（`_probe`） | `final_validation/rq6.py` | `metrics.probe_accuracy` |
| AUROC/F1/相关 | `rq34/rq3.py` | `metrics.cascade_metrics` |
| 权重网格 | `bigru/ensemble.py` | `metrics.simplex_weights` |

---

## 3. 行为差异（逐条说明）

### 3.1 统一数据划分（会影响 RQ3–RQ6 的数字）

原包各实验的 split seed：

| 实验 | 原 split seed |
|---|---:|
| 主实验（gated 三变体） | 2049 |
| RQ3 | 2601 |
| RQ4 | 2611 |
| RQ5 | 2621 |
| RQ6 | 2601（探针） |
| BiGRU | 2633 |
| 强基线 | 2633 |

后果：主表与基线/RQ 表来自不同划分，彼此不可比；RQ6 的探针测试集与 checkpoint
训练集重叠。新包统一为 `data.split.seed = 2049`（可用 `--split-seed` 改）。

→ **主实验（RQ1/RQ2）与旧结果逐比特一致；RQ3–RQ6、基线、集成的数字会不同于旧报告。**

如需复现旧数字：

```powershell
# 旧 RQ3 的划分（其余阶段同理换 seed：2601/2611/2621/2633）
& $py -m sp_mlswm rq3 --split-seed 2601 --runs runs_legacy_rq3
```

### 3.2 不再写 `gated_data.npz`

原 `run_experiment` 每跑一次就把 3.8 MB 数据写到磁盘。新包由 `data.seed` 确定性生成，
不落盘（`tools/parity_check.py` 已证明与原包逐比特一致）。

### 3.3 删掉未使用的字段

`physics_gated/data.py` 里的 `common_latent` / `private_latent` 从未被任何代码读取，
已删除，减少约 2/5 的内存拷贝。

### 3.4 评估精度

NMSE/MAE 的分子分母用 float64 累加（原 float32），差 ~1e-9。

### 3.5 checkpoint 选择与早停参数化

原包不同实验用了两套准则，新包统一为 `train(..., worst_link_weight=λ)`：

| 原实现 | λ |
|---|---:|
| 主实验、基线、RQ3：`val_loss + 0.25·max(per_link)` | 0.25（配置项 `training.worst_link_weight`） |
| BiGRU、RQ4、RQ5：纯 `val_loss` | 0.0 |

原 RQ4 预热阶段不选 checkpoint（直接取最后一轮），新包用 `restore_best=False` 保留这一行为。

### 3.6 物理损失的标量除法

原实现逐分量除以 Python 标量，新实现最初写成"除以广播张量"。CPU 上逐比特相同，
但 CUDA 的标量除法走倒数乘法路径，会让 BiGRU 训练漂移约 1e-2 NMSE。
现已改回逐分量标量除法，BiGRU 全量复现到 5e-9。

### 3.7 确定性

新包在 `set_seed` 中开启 `cudnn.deterministic` 与 `benchmark=False`；
原包 BiGRU 的同种子结果在 cuDNN 下不可复现（1e-2 量级漂移）。

### 3.8 RQ6 结论措辞

原 README 写"共享表征应接近随机（0.2）"，但原包自身结果 `shared_link = 1.0`。
新报告只报告测量值，并明确提示"共享支路仍携带链路特异信息"，不再给出与数据相反的期望。

### 3.9 报告与 CSV

`report.md` 从原 ~10 行摘要扩展为：主表（逐链路）、基线表、RQ1–RQ6 表、
自动判定（由数据直接生成）。`summary.csv` 从只有三个变体扩展到基线/BiGRU/集成。
新增 `python -m sp_mlswm report`，可不重训重建。

### 3.10 命令行

| 原命令 | 新命令 |
|---|---|
| `python -m sp_mlswm_final_validation` | `python -m sp_mlswm all` |
| `python -m sp_mlswm_gated_graph` | `python -m sp_mlswm main` |
| `python -m sp_mlswm_physics_gated` | 合并进 `rq4`（见 3.11） |
| `python -m sp_mlswm_baselines` | `python -m sp_mlswm baselines` |
| `python -m sp_mlswm_bigru` | `python -m sp_mlswm bigru` |
| `python -m sp_mlswm_bigru.ensemble`（`__ensemble_main__`） | `python -m sp_mlswm ensemble` |
| `python -m sp_mlswm_rq34` | `python -m sp_mlswm rq3 rq4` |
| `python -m sp_mlswm_rq345` | `python -m sp_mlswm rq5` |

### 3.11 合并的独立入口

`sp_mlswm_physics_gated` 的独立全量实验（全训练集预热 → 冻结 → P2a/P2）没有进入
新流水线：它的协议是 RQ4 的子集（RQ4 在 IID 训练/测试之外还测跨场景、噪声和少样本），
内部代码路径完全一致。需要时可直接调 `experiments.rq4` 并在 `experiments.rq4` 的
`iid_scenarios` 配成全场景。

---

## 4. 旧 checkpoint 还能用吗

能。模型结构、参数名只有私有残差头的两处不同：

| 旧键 | 新键 |
|---|---|
| `residual_decoders.<link>.mean.{weight,bias}` | `residual_decoders.<link>.task_mean.{weight,bias}` |
| `residual_decoders.<link>.logvar.{weight,bias}` | `residual_decoders.<link>.task_logvar.{weight,bias}` |

```python
import torch
from sp_mlswm import load_config
from sp_mlswm.models import build_named_model

config = load_config()
model = build_named_model("sp_gated", config)
state = torch.load("sp_mlswm_gated_graph/runs/checkpoints/sp_gated_seed42.pt",
                   map_location="cpu", weights_only=True)
state = {
    (key.replace(".mean.", ".task_mean.").replace(".logvar.", ".task_logvar.")
     if "residual_decoders" in key else key): value
    for key, value in state.items()
}
model.load_state_dict(state)   # 严格匹配，无缺失/多余键
```

物理模型（`physics_gated` / `bigru`）的私有头本来就叫 `task_mean/task_logvar`，
无需改名。`tools/parity_check.py` 会自动做这个映射并校验前向输出。

---

## 5. 想完全复现旧报告

旧报告由 7 个不同划分的批次拼成，新包默认不再复刻这种拼接。若确有需要：

```powershell
$py = "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe"
& $py -m sp_mlswm main --runs runs_old_main                          # split 2049，逐比特一致
& $py -m sp_mlswm bigru baselines --split-seed 2633 --runs runs_old_base
& $py -m sp_mlswm rq3 --split-seed 2601 --runs runs_old_rq3
& $py -m sp_mlswm rq4 --split-seed 2611 --runs runs_old_rq4
& $py -m sp_mlswm rq5 --split-seed 2621 --runs runs_old_rq5
& $py -m sp_mlswm rq6 --split-seed 2601 --runs runs_old_rq6
```

注意 `ensemble` 需要 `bigru` 与 `baselines` 在同一 `--runs` 目录下的 checkpoint，
且各阶段必须使用相同 `--split-seed` 才能凑成一份完整报告。
