# SP-MLSWM 统一实验包

把原 `sp_mlswm_final_bundle` 的 **7 个并列 Python 包**重构为 **1 个包**，
保留 RQ1–RQ6、5 个强基线、BiGRU+SCA、验证集门控集成、私有物理约束与自动报告，
去掉到处复制的训练循环、物理公式、模型类和数据生成。

```
原：sp_mlswm_gated_graph / sp_mlswm_physics_gated / sp_mlswm_baselines /
    sp_mlswm_bigru / sp_mlswm_rq34 / sp_mlswm_rq345 / sp_mlswm_final_validation
新：sp_mlswm
```

---

## 1. 重构前后对照

| 维度 | 原包 | 新包 |
|---|---|---|
| 顶层 Python 包 | 7 个 | **1 个** |
| 运行时 `.py` 文件 | 37 个 | **25 个**（−32%） |
| 运行时"纯代码行"（去文档/注释） | 3203 | **2794**（−13%） |
| 训练 / 早停 / 选 checkpoint 循环 | 7 份（gated、physics、BiGRU、baselines、RQ3、RQ4、RQ5 各一份） | **1 份** `trainer.train` |
| 物理残差公式 | 3 份（物理包 `physics_loss`、物理包 `evaluate` 重算、RQ5 `_physics_terms`） | **1 份** `losses.physics_components` |
| 模型类 | 3 个（门控残差 / 物理门控 / BiGRU 物理门控） | **1 个** `SPMLSWM`（4 个开关） |
| 数据 + 数据集 + 配置 | 2 套（基础包 + 物理包各一套） | **1 套** |
| `set_seed` / `resolve_device` / `move` | 6 / 6 / 4 份 | 1 / 1 / 1 |
| 命令行入口 | 7 个 `__main__` | **1 个** `python -m sp_mlswm` |
| 配置文件 | 2 个 JSON（互相嵌套） | **1 个** `configs/default.json` |
| README | 7 份 | 1 份 + `MIGRATION.md` |
| 测试文件 | 4 个 | 1 个（覆盖全部关键契约） |

含文档/注释的总行数基本持平（约 3.5k），因为新包补了中文文档、类型注解、统一 CLI、
自动报告和一致性校验工具；**重复实现本身已经归零**（每类逻辑只有一处，见第 2 节）。

---

## 2. 目录结构

```
sp_mlswm/
├─ __init__.py              公共 API（Config / build_dataset / 模型 / train / evaluate）
├─ __main__.py + cli.py     唯一命令行入口与参数覆盖
├─ config.py                单一配置：JSON + 递归覆盖 + --quick 档
├─ data.py                  五链路仿真、10 个物理观测量、分层划分、噪声/遮链/缺失视图
├─ losses.py                Gaussian NLL + 5 个物理残差（训练与评估共用一份）
├─ metrics.py               级联 AUROC/AUPRC/F1、NMSE/MAE/RMSE/PICP/CRPS、探针、集成权重
├─ runtime.py               随机种子（含 cuDNN 确定性）、设备、batch 迁移、JSON 读写
├─ trainer.py               唯一训练引擎：run_epoch / train / evaluate / fit_and_test
├─ report.py                RQ1/RQ2 派生、summary.json、summary.csv、report.md
├─ models/
│  ├─ layers.py             适配器、频谱编码、BiGRU+SCA、图注意力、逐链路门控、解码器
│  ├─ sp_mlswm.py           开关化 SPMLSWM + 模型标签（MODEL_SPECS）
│  └─ baselines.py          LSTM / GRU / PatchTST / CrossLink-GAT / SCA+LinkEmbed
├─ experiments/
│  ├─ common.py             共享上下文：数据、划分、训练集统计、checkpoint 路径
│  ├─ main.py               RQ1/RQ2：independent / shared_decoder / sp_gated
│  ├─ baselines.py          5 个强基线
│  ├─ bigru.py              BiGRU+SCA（物理头 + 0.02 物理权重）
│  ├─ ensemble.py           验证集门控集成
│  ├─ rq3.py / rq4.py / rq5.py / rq6.py
│  ├─ comparison.py         SP-MLSWM vs 5 个强基线的对比分析（配对统计 + 图）
│  └─ pipeline.py           阶段编排、依赖、从已有 JSON 重建报告
├─ configs/default.json     原协议配置（hidden 32 / 12 轮）
├─ configs/optimized.json   优化配置（hidden 64 + 输出仿射 + c_t 路由 + 48 轮，见 runs/premise_report.md）
├─ tests/test_smoke.py      14 个冒烟测试（数据/模型/损失/训练/指标/端到端）
└─ tools/
   ├─ parity_check.py        可选：与原包逐项比对（数据、前向、损失、基线）
   ├─ doc_validation.py      可选：按《实验说明》逐项实测（E1/E7/E2/E4/E5/消融）
   ├─ rq_report.py           可选：把 runs/rq{3,4,5}.json 汇总成 rq345_formal.md
   ├─ backup_case.py         可选：风险排序→备份链路选择的管理案例分析
   ├─ prepare_csi.py         可选：SCA-LLM UMa/UMi CSI → 真实信道锚点数据
   └─ prepare_ran_pm_multilink.py  可选：公开 RAN PM 计数器 → 18 链路压力测试数据
```

---

## 3. 快速开始

```powershell
cd "D:\1111"
$py = "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe"

# 1) 冒烟：全部 8 个阶段 + 报告，约 1–2 分钟
& $py -m sp_mlswm all --quick

# 2) 正式：5 个种子 × 12 轮（RQ5 最重，整条约 1 小时量级，取决于 GPU）
& $py -m sp_mlswm all

# 3) 只跑某个阶段
& $py -m sp_mlswm main --seeds 42
& $py -m sp_mlswm rq3 rq4

# 4) 不重训，只从已有 runs/*.json 重建报告
& $py -m sp_mlswm report

# 5) SP-MLSWM 与 5 个强基线的对比分析（缺 checkpoint 会自动补训）
& $py -m sp_mlswm compare

# 6) 测试与一致性审计
& $py -m unittest sp_mlswm.tests.test_smoke -v
& $py -m sp_mlswm.tools.parity_check --old-bundle "D:\SCA-LLM-main - 副本\sp_mlswm_final_bundle"

# 7) 优化配置（hidden 64 + 逐链路输出仿射 + 48 轮，产物写到 runs_optimized/）
& $py -m sp_mlswm main --optimized
& $py -m sp_mlswm main --config sp_mlswm/configs/optimized.json   # 等价写法
```

常用参数：`--episodes`（每场景 episode 数）、`--seeds 42,43`、`--epochs`、
`--device cpu`、`--grid-step`、`--split-seed`、`--runs <目录>`、`--config <json>`。
`--quick` 只缩小规模（120 episode、1 个种子、2 轮），不跳过任何代码路径。

---

## 4. 阶段、产物与依赖

| 阶段 | 作用 | 产物 | 依赖 |
|---|---|---|---|
| `main` | RQ1/RQ2：三个模型变体 × 种子 | `main.json`、`checkpoints/{variant}_seed*.pt` | — |
| `bigru` | BiGRU+SCA 强时序版 | `bigru.json`、`checkpoints/bigru_seed*.pt` | — |
| `baselines` | 5 个强基线 | `baselines.json`、`checkpoints/baseline_*_seed*.pt` | — |
| `ensemble` | 4 模型逐链路加权集成 | `ensemble.json` | `bigru` + `baselines` |
| `rq3` | 门控图 vs 无图、耦合场景、级联风险 | `rq3.json` | — |
| `rq4` | 物理约束：跨场景 / 低 SNR / 少样本 | `rq4.json` | — |
| `rq5` | 五折留一链路：零样本 / 数据微调 / 物理微调 | `rq5.json` | — |
| `rq6` | 共享/私有表征线性探针 | `rq6.json` | `main` 的 sp_gated checkpoint |
| `compare` | SP-MLSWM vs 5 个强基线的对比分析 | `comparison.json`、`comparison.csv`、`comparison.md`、3 张图 | 缺 checkpoint 时自动补训 |
| `report` | 汇总所有 JSON | `summary.json`、`summary.csv`、`report.md` | 上述全部 |
| `all` | 以上全部（顺序执行） | 同上 | — |

> `ensemble` 只用到 BiGRU 与 LSTM/GRU/CrossLink-GAT 的 checkpoint，因此实际依赖
> `bigru` + `baselines`；`all` 会先跑这两个阶段。`compare` 是独立分析阶段
> （`all` 不包含它），已有 checkpoint 时只做评估。

### 4.1 对比分析（`compare`）

`compare` 把 SP-MLSWM（`sp_gated`）与 5 个强基线放在同一划分、同一种子、同一训练与
选模协议下比较，复用 `main`/`baselines` 的 checkpoint（缺失才补训），然后：

- 统一评估：全测试集、逐链路（5）、逐场景（6），指标含 NMSE 与 MAE；
- 汇总：均值±标准差、总体与逐链路排名、参数量；
- 配对统计：逐种子差值、（基线−SP）相对变化、bootstrap 95% CI、精确符号翻转检验；
- 输出 `comparison.json` / `comparison.csv`（逐次明细）/ `comparison_summary.csv`（模型汇总）
  / `comparison.md`，以及 `fig_overall_nmse.png`、`fig_per_link_nmse.png`、
  `fig_paired_difference.png`（matplotlib 可选，缺失时自动跳过）。

```powershell
& $py -m sp_mlswm compare                 # 5 种子、12 轮；首次会训练 30 个模型
& $py -m sp_mlswm compare --quick         # 冒烟（1 种子、2 轮）
```

单次运行的目录布局：

```
runs/
├─ dataset 不落盘（按 seed 确定性重建，见第 8 节）
├─ checkpoints/
├─ main.json  bigru.json  baselines.json  ensemble.json
├─ rq3.json  rq4.json  rq5.json  rq6.json
├─ summary.json  summary.csv  report.md
```

---

## 5. 实验协议

### 5.1 数据

- 5 条链路：`fiber / microwave / 5g / satellite / mesh`；6 个场景：
  `normal / sandstorm / blockage / thermal / uav / coupled`。
- 每个场景 300 episode，共 1800；输入 12 步 → 预测 3 步，
  目标 4 维：质量、容量、中断概率、时延。
- 公共退化 72% + 每链路私有差异 28%；特征 8 维（前 4 维任务观测量、后 4 维私有/公共隐变量）。
- 由 10 个物理观测量（SNR、路径损耗、阻塞、队列、到达率、服务率、丢包、带宽、发射功率、噪声底）
  提供物理约束。
- 划分：按场景分层、按 episode 切 70/15/15；归一化均值/标准差**只用训练集**。
- **统一 split seed = 2049**（原包每个子实验用不同 seed，见第 8 节）。

### 5.2 模型变体（`models/sp_mlswm.py`）

| 标签 | 共享编码器 | 跨链路图 | 私有残差 | 物理头 | 用途 |
|---|---|---|---|---|---|
| `independent` | 每链路独立频谱编码 | 无 | 无 | 无 | RQ1 对照（Single-Link Independent） |
| `shared_decoder` | 共享频谱编码 | 有 | 无 | 无 | RQ2 消融（无私有残差） |
| `sp_gated` | 共享频谱编码 | 有 | 有 | 无 | 主模型；RQ3 / RQ6 |
| `sp_gated_physics` | 共享频谱编码 | 有 | 有 | 有 | RQ4 / RQ5 |
| `bigru_physics` | 共享 BiGRU + 频谱残差 | 有 | 有 | 有 | BiGRU+SCA / 集成 |

一个 `SPMLSWM` 类由 `variant / temporal / graph / physics` 四个开关组合出全部五个标签，
前向输出是原三个模型输出的并集（`mean / log_variance / physics / residual_gate /
shared_representation / private_representation / decoder_representation / graph_gates`）。

### 5.2.1 共享/私有输入路由（立论前提）

数据 8 列：`0` health、`1` capacity、`2` outage、`3` latency（链路特异观测量）、
`4` 私有隐变量、`5` 公共因子 `c_t`、`6/7` 链路相位与频率。

- **默认配置（原实现）**：按 `common_feature_count = 4` 连续切分，共享编码器看的是 0–3
  （链路特异观测量），`c_t` 反而在私有侧。此时"共享编码器学共性"并不成立：
  RQ6 的共享表征链路探针 = 1.000，跨链路 token 差异 1.18。
- **优化配置**：用显式索引 `shared_feature_indices = [5]`、
  `private_feature_indices = [0,1,2,3,4,6,7]`，让共享编码器只吃 `c_t`、私有分支吃
  其余链路特异量。于是共享 token 跨链路完全一致（差异 2.4e-7）、链路探针降到 0.146
  （随机水平 0.2）、`c_t` 回归 R² = 1.0，私有表征链路探针仍为 1.000——立论前提成立。
  详见 `runs/premise_report.md`。

### 5.3 物理约束（`losses.physics_components`）

| 分量 | 含义 | 形式 |
|---|---|---|
| `supervision` | 物理量监督 | MSE(预测/尺度, 实测/尺度)，尺度 50/250/500/200/1 |
| `capacity` | 香农容量一致 | `relu(容量 − log2(1+10^(SNR/10)))`，上限 10 |
| `path` | 路径损耗一致 | `|SNR − (Tx − PL − Noise)| / 50` |
| `queue` | 队列递推 | `|Q_t − relu(Q_{t−1} − 服务 + 到达)| / 500` |
| `range` | 丢包率值域 | `relu(p−1) + relu(−p)` |

权重：`0.35 / 0.20 / 0.20 / 0.20 / 0.05`；总系数 `physics.weight = 0.2`
（BiGRU 版用 `0.02`）。训练损失与评估残差共用同一函数，不存在"训练一套、评估另一套"。

### 5.4 训练与选择

- 优化器 AdamW；主实验/基线/RQ3 的 checkpoint 准则是
  `验证损失 + 0.25 × 最差链路损失`；BiGRU、RQ4、RQ5 用纯验证损失（与原实现一致，
  由 `train(worst_link_weight=…)` 控制）。
- 早停 patience 3（主实验/基线/BiGRU/RQ3）、2（RQ4/RQ5 私有微调）。
- 全局开启 `cudnn.deterministic`，同一种子可复现（BiGRU 的 cuDNN 反向默认会漂移）。

### 5.5 RQ → 阶段对应

| RQ | 阶段 | 对比/条件 | 主要指标 |
|---|---|---|---|
| RQ1 | `main` | SP-MLSWM vs 单链路独立 | 逐链路与平均 NMSE、胜出链路数 |
| RQ2 | `main` | SP-MLSWM vs 无共享编码器 / 无私有残差 | 同上 |
| RQ3 | `rq3` | 门控图 vs 无图；耦合场景（coupled） | NMSE、级联 AUROC/F1、跨链路风险相关 |
| RQ4 | `rq4` | P2a（仅数据）vs P2（+私有物理）；S1+S2 训练、S3–S6 测试 | 跨场景/少样本 NMSE、20–0 dB 噪声、物理残差 |
| RQ5 | `rq5` | 五折留一链路；zero-shot / data-only / private+physics | 目标链路 NMSE、物理残差 |
| RQ6 | `rq6` | 共享/私有表征的链路与场景线性探针 | 探针准确率 vs 随机水平 |
| 基线 | `baselines` | LSTM/GRU/PatchTST/CrossLink-GAT/SCA+LinkEmbed | NMSE、参数量 |
| 集成 | `ensemble` | BiGRU+SCA/LSTM/GRU/CrossLink-GAT 逐链路加权 | 验证集网格搜索后的 NMSE、平均权重 |

---

## 6. 配置

`configs/default.json` 是原实验协议（hidden 32 / 12 轮）；`configs/optimized.json` 是实测更强的
配置（hidden 64、逐链路输出仿射、48 轮 / patience 8，见 `runs/optimization.md`）。两者结构相同，分为：

| 段 | 关键键 | 说明 |
|---|---|---|
| 顶层 | `links`、`scenarios` | 链路与场景清单（顺序即索引） |
| `paths` | `runs` | 产物根目录，相对仓库根 |
| `data` | `episodes_per_scenario`、`transitions`、`seq_len`、`pred_len`、`common_share`、`private_share`、`seed`、`split` | 数据规模与划分 |
| `model` | `feature_size`、`common_feature_count`、`hidden_size`、`heads`、`graph_layers`、`dropout`、`residual_scale_init`、`graph_gate_init`、`pooling`、`link_output_affine`、`shared_feature_indices`、`private_feature_indices`、`use_link_embedding`、`use_environment` | 结构超参（`pooling`：mean/last/mean_last/attention；`link_output_affine`：逐链路输出 scale/bias；`*_feature_indices`：共享/私有输入路由；`use_*`：A3/A5 消融开关） |
| `training` | `batch_size`、`epochs`、`patience`、`learning_rate`、`weight_decay`、`seeds`、`device`、`worst_link_weight` | 训练超参 |
| `physics` | `warmup_epochs`、`private_epochs`、`patience`、`weight`、`bigru_weight`、`private_learning_rate`、`weights` | 物理约束与两阶段训练 |
| `experiments` | `rq3.coupled_scenario`；`rq4.*`；`rq5.*`；`rq6.*`；`ensemble.grid_step` | 每类实验的协议参数（噪声档位、探针种子等都在这里，不再写死在代码里） |

任何键都可通过命令行覆盖（`--seeds`、`--epochs`、`--device` 等），无需改文件。

---

## 7. 验证证据

在本机（Python 3.14 / torch 2.11 / CUDA）实测：

1. **单元测试 19/19 通过**：数据契约、10 个物理量、5 个模型前向、私有输入不影响共享表征、
   门控有界、残差零初始化、池化变体、逐链路输出仿射、`c_t` 路由不变性、损失与梯度、
   训练/评估、噪声与遮链视图、指标与配对统计、对比分析结构、`main` 阶段端到端。
2. **一致性审计 34/34 通过**（`tools/parity_check.py`，与原包同进程逐项比对）：
   - 数据 `values / targets / scenario / adjacency` 与 10 个物理量**逐比特相同**；
   - 三个划分索引完全相同；
   - 5 个模型标签的 `state_dict` 键完全一致、同权重前向输出最大误差 `0`；
   - Gaussian NLL 与 5 个物理分量 + 总损失完全一致；
   - 5 个基线同权重输出最大误差 `0`。
3. **全量配置逐种子复现**（1800 episode、12 轮、seed 42）：

   | 变体 | 新包 | 原包 | 差 |
   |---|---:|---:|---:|
   | independent | 0.0852341477 | 0.0852341507 | 3.0e-9 |
   | shared_decoder | 0.1117257169 | 0.1117257194 | 2.5e-9 |
   | sp_gated | 0.0992304671 | 0.0992304699 | 2.8e-9 |

   残余差异只来自评估用 float64 累加；训练轨迹逐比特一致。
4. **BiGRU 复现**（用原包的 split seed 2633 做交叉验证）：
   新包 `0.0859341908` vs 原包 `0.0859341963`（差 5.5e-9）。
5. **`--quick` 全流程**：8 个阶段 + 报告全部跑通，产出 `summary.json`、`summary.csv`、`report.md`。
6. **对比分析复现**：`compare` 阶段 5 种子训练出的 SP-MLSWM 汇总 NMSE 为
   `0.0983160010`，与原包 `sp_gated` 的 5 种子汇总 `0.0983160016` 一致（差 6e-10）。
7. **优化配置验证**（`--optimized`）：hidden 64 + 逐链路输出仿射 + `c_t` 路由 + 48 轮，
   5 种子平均 NMSE `0.002373 ± 0.000170`（未加路由的上一版为 `0.002252`，差异不显著）；
   同预算 LSTM/GRU 为 `0.023792 / 0.024019`（约 10×），5/5 链路、4/4 目标全面领先。
   详见 `runs/premise_report.md`。
8. **《实验说明》覆盖验证**：`runs/doc_validation.md` 逐条矩阵（107 项：✅61 / ◐17 / ✗26 / —3），
   含 E1 八项指标、E2 跨场景 RD、E4 低数据/缺失、E5 物理残差与违约率、E7 效率、A3/A5 消融实测；
   关键未达标项为数据规格（120 步/30 窗口/H=6）、E2 跨场景泛化、E5 物理收益与 E6 动作反事实。

---

## 8. 与原包的差异（须知）

1. **统一划分**：原包主实验用 split seed 2049，而 RQ3/RQ6 用 2601、RQ4 用 2611、
   RQ5 用 2621、BiGRU 与基线用 2633——主表与 RQ 表其实不可比，RQ6 的探针还用了与
   checkpoint 训练集重叠的划分。新包统一为 2049。
   → 因此 **RQ3–RQ6 与基线/集成的数字不会等于旧报告**；这是把协议修正后的结果。
2. **不再缓存 `gated_data.npz`**：数据由 `data.seed` 确定性生成，逐比特可复现（第 7 节已证）。
3. **去掉未使用字段**：`common_latent` / `private_latent` 在原包从未被读取。
4. **删除原 `physics_gated` 的独立全量实验入口**：其"预热 → 冻结共享 → 只训私有头"
   逻辑已由 RQ4 覆盖（且 RQ4 更严格：IID + 跨场景 + 噪声 + 少样本）。
5. **评估用 float64 累加** NMSE/MAE，比原 float32 更稳，差异 ~1e-9。
6. **RQ6 措辞修正**：原 README 声称共享表征应接近随机，但其自身结果（链路探针 1.0）
   并不支持；新报告只陈述测量值，并提示"共享表征仍含链路信息"。
7. **开启 cuDNN 确定性**：保证同种子可复现。
8. **`summary.csv` 扩展**为主模型 + BiGRU + 集成 + 全部基线。

---

## 9. 迁移

文件级对应、去重清单、checkpoint 兼容写法见 [`MIGRATION.md`](MIGRATION.md)。
