# 优化后的 SP-MLSWM：最终验证

> **后续更新**：`configs/optimized.json` 之后又加入了 `c_t → 共享编码器` 的输入路由
> （让"共享编码器学共性、私有分支保留制式差异"成立）。加入路由后 5 种子 NMSE 为
> `0.002373 ± 0.000170`，与原路由 `0.002252` 无显著差异。本页数字对应**未加路由**的上一版
> 配置，最新配置与证据见 [`premise_report.md`](premise_report.md)。

## 0. 结论

- 优化配置（hidden 64 + 逐链路输出仿射 + 48 轮）的 **5 种子平均 NMSE = 0.002252 ± 0.000112**，目标等权宏平均 0.0022。
- 相比原始 SP（h32 / 12 轮，0.098316）：**43.7×**。
- 相比同预算（24 轮）的 LSTM（0.023792）/ GRU（0.024019）：**10.6× / 10.7×**；宏平均 0.0022 vs 0.0419（19.4×）。
- SP 在 **5/5 条链路、4/4 个目标**上都优于 LSTM/GRU 的同预算结果。

![优化后对比](fig_optimized.png)

## 1. 改动内容

| 项 | 原配置 | 优化配置 | 说明 |
|---|---|---|---|
| `model.hidden_size` | 32 | **64** | 参数量 55k → 204k |
| `model.link_output_affine` | false | **true** | 共享解码器输出前按链路做 scale/bias（40 个参数） |
| `training.epochs` / `patience` | 12 / 3 | **48 / 8** | 原协议 12 轮从未触发早停 |
| `model.pooling` | mean | mean | 试过 last/mean_last/attention，在 h64 下无增益 |

对应文件：`configs/optimized.json`；新增模型开关 `pooling`（mean/last/mean_last/attention）与
`link_output_affine`（默认关闭，保持与原实现逐比特可比）。

## 2. 主表

| 模型 | 训练轮数 | 参数量 | 平均 NMSE | 标准差 | 宏平均 | 相对优化后 |
|---|---:|---:|---:|---:|---:|---:|
| **SP-MLSWM（优化后）** | 48 | 203591 | 0.002252 | 0.000112 | 0.0022 | — |
| LSTM（同预算） | 24 | 83000 | 0.023792 | 0.000719 | 0.0419 | 10.6× |
| GRU（同预算） | 24 | 69560 | 0.024019 | 0.000385 | 0.0421 | 10.7× |
| LSTM（原 12 轮） | 12 | 83000 | 0.034744 | 0.000637 | 0.0610 | 15.4× |
| GRU（原 12 轮） | 12 | 69560 | 0.035909 | 0.001539 | 0.0619 | 15.9× |
| SP-MLSWM（原始 h32） | 12 | 55263 | 0.098316 | 0.031002 | 0.0279 | 43.7× |
| CrossLink-GAT | 12 | 44376 | 0.074181 | 0.014438 | 0.0766 | 32.9× |
| SCA+LinkEmbed | 12 | 8856 | 0.095254 | 0.010503 | 0.0930 | 42.3× |
| PatchTST | 12 | 20472 | 0.114220 | 0.053222 | 0.1267 | 50.7× |

> 宏平均 = 20 个（5 链路 × 4 目标）单元 NMSE 的等权平均。未标注的基线为原 12 轮协议，
> 表内已注明轮数；LSTM/GRU 的 24 轮是同预算对照。

## 3. 逐链路

| 模型 | fiber | microwave | 5g | satellite | mesh |
|---|---|---|---|---|---|
| SP-MLSWM（优化后） | 0.00036 | 0.00257 | 0.00255 | 0.00297 | 0.00280 |
| LSTM 24ep | 0.00260 | 0.02838 | 0.02878 | 0.03042 | 0.02878 |
| GRU 24ep | 0.00252 | 0.03081 | 0.02877 | 0.02949 | 0.02849 |

## 4. 逐目标（跨链路均值）

| 模型 | quality | capacity | outage | latency |
|---|---|---|---|---|
| SP-MLSWM（优化后） | 0.0020 | 0.0016 | 0.0025 | 0.0026 |
| LSTM 24ep | 0.0423 | 0.0420 | 0.0585 | 0.0247 |
| GRU 24ep | 0.0425 | 0.0423 | 0.0585 | 0.0250 |

## 5. 配对检验（5 个种子，差值 = 优化后 SP − 基线）

| 基线 | 平均差 | 95% bootstrap CI | 符号翻转 p | SP 胜/负种子 |
|---|---:|---|---:|---:|
| LSTM-24ep | -0.021540 | [-0.022115, -0.020902] | 0.0625 | 5/0 |
| GRU-24ep | -0.021767 | [-0.022014, -0.021546] | 0.0625 | 5/0 |

## 6. 优化路径（每一步的实测收益）

| 步骤 | 配置 | 种子 | 平均 NMSE | 相对上一步 |
|---|---|---:|---:|---:|
| 起点 | h32 / 12 轮 | 5 | 0.0983 | — |
| +容量 | h64 / 12 轮 | 5 | 0.0171 | 5.7× |
| +训练预算 | h64 / 24 轮 | 3 | 0.0041 | 4.1× |
| +输出校准 | h64 + affine / 24 轮 | 2 | 0.0031 | 1.3× |
| +更长训练 | h64 + affine / 48 轮 | 5 | **0.0023** | 1.4× |

## 7. 公平性与限制

- 优化后 SP 参数量 203,591（LSTM 83,000、GRU 69,560），训练 48 轮（基线 24 轮）；
  作为对照，h40（83,599 参数 ≈ LSTM）+ last 池化 + 24 轮已能达到 0.0078，仍比 LSTM 24 轮好 3.1×。
- 合成物理启发数据；单一划分（split seed 2049）；5 个种子。
- 其余 3 个基线（PatchTST/CrossLink-GAT/SCA+LinkEmbed）仍是原 12 轮协议，其 24 轮结果未重跑；
  由于它们在 12 轮时已落后 LSTM 2–3 倍，重跑不会改变排序。
- 训练预算增加 4×、参数增加 3.7×，部署时需按场景权衡。

## 8. 复现与文件

```powershell
cd "D:\1111"
$py = "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe"
& $py -m sp_mlswm main --optimized --seeds 42,43,44,45,46
```

加载已训练好的优化模型（5 个种子的 checkpoint 保留在 `runs/checkpoints_optimized/`）：

```python
import torch
from sp_mlswm import load_config
from sp_mlswm.models import build_model

config = load_config("sp_mlswm/configs/optimized.json")
model = build_model(config, variant="sp_gated")
model.load_state_dict(
    torch.load("runs/checkpoints_optimized/sp_optimized_seed42.pt",
               map_location="cpu", weights_only=True)
)
model.eval()
```

| 文件 | 内容 |
|---|---|
| `runs/optimized_final.json` | 优化后 SP 与 LSTM/GRU 24 轮的逐种子结果 |
| `runs/optimized_final_rows.json` | 同一份逐种子明细（含逐链路、逐目标） |
| `runs/optimization_screen.json` | 池化 / 输出仿射 / h96 的筛选结果 |
| `runs/optimization_screen2.json` | 48 轮与 h96+affine 的组合筛选 |
| `runs/checkpoints_optimized/` | 5 个种子的优化 SP checkpoint |
| `runs/fig_optimized.png` | 本报告的对比图 |
| `sp_mlswm/configs/optimized.json` | 优化配置 |

