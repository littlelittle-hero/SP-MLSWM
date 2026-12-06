# 真实信道锚点：SCA-LLM UMa/UMi CSI（30 km/h，SNR 10 dB）

## 协议

- 数据：`channel_data/2.4GHz/{UMa,UMi}_NLOS/*.mat`，HDF5，形状 `(13 速度, 1000 用户, 30 时隙, 12 子载波, 4, 4)`。
- 速度 30 km/h（索引 6）；12 子载波全部使用；4×4 MIMO 展平为 16 对，实部/虚部拼接为 32 维。
- 输入 24 步 → 预测 6 步；按 SCA-LLM 协议：对每条样本的历史加 AWGN（训练 0–20 dB 随机，测试 10 dB），用含噪历史功率归一化，再算 NMSE。
- 划分：Train 文件用户 0–799 训练、800–999 验证；Test 文件 1000 用户测试（每域 12,000 条）。
- 模型：BiGRU+频谱混合编码器（hidden 128），解码器输出 6×32。
- 基线：同输入输出的 2 层 LSTM/GRU（hidden 128）。
- 参考：SCA-LLM 在 UMa、30 km/h、10 dB 的 NMSE = **0.0755**（来自 `Results/UMa` 评测 JSON，单域 UMa）。

## 主结果（3 种子，mean）

| 模型 | 参数量 | UMa NMSE | UMi NMSE |
|---|---:|---:|---:|
| SCA-LLM（参考，GPT-2 级，UMa 单域） | 347 MB | **0.0755** | — |
| GRU | 186k | 0.1118 | 0.1628 |
| LSTM | 240k | 0.1213 | 0.1797 |
| Independent（每域独立，9.6k/域） | 473k | 0.1285 | 0.1854 |
| Shared（联合，19.2k） | 237k | 0.1266 | **0.1318** |
| Shared+private（联合，19.2k） | 320k | 0.1384 | 0.1556 |

## 混淆控制（3 种子，mean）

| 控制 | 训练数据 | 参数量 | UMa | UMi |
|---|---|---:|---:|---:|
| Shared UMa-only | 9.6k UMa | 237k | 0.1326 | — |
| Independent-joint（两套参数，各自看联合数据） | 19.2k | 474k | 0.1253 | 0.1337 |
| Shared half-data | 4.8k/域（共 9.6k） | 237k | 0.1646 | 0.1849 |
| Independent，2× epochs（无额外数据） | 9.6k/域 | 473k | 0.1289 | 0.1855 |

## 解读（已修正）

- **UMi 的约 29% 提升主要来自“多了一个域的数据”，而不是共享参数**。控制 `independent-joint` 用两套独立参数、但同样看 19.2k 联合数据，UMi 达到 0.1337，与 shared 的 0.1318 在种子噪声内不可区分（配对差 −0.0019 ± 0.0024）；把 independent 的 epochs 翻倍（不增加数据）几乎不变（0.1854→0.1855）。
- **half-data 控制**：shared 只用 9.6k 总数据时 UMi 退化到 0.1849，说明数据量是第一阶因素。
- **共享参数的价值是“省参数”，不是“更准”**：shared 237k vs independent-joint 474k，精度打平，参数量减半。
- **私有残差在 CSI 上无益**：shared+private 反而更差（0.1384/0.1556）。原因是该锚点只有一条信道流，shared+private 的残差分支没有独立私有观测（只接收共享 token + 域嵌入），只是额外容量，因此会过拟合；这条不是对合成 A2 的否定——A2 中私有分支接收 7 个链路特异特征，去掉它 NMSE 从 0.0983 升到 0.1945，那才是私有解码器的测试。
- **与 SCA-LLM 的同协议比较只能用 UMa 单域模型**：Shared UMa-only 0.1326 vs 0.0755（1.76×）；联合模型的 0.1266 不能与单域 SCA-LLM 直接比。
- **GRU 仍是最强轻量基线**（0.1118/0.1628）。

## 结论（可写进论文）

> On the real UMa/UMi corpus, joint training reduces UMi NMSE from 0.1854 to 0.1318, but a separate-parameter control trained on the same union reaches 0.1337, so the gain is attributable to additional domain data rather than parameter sharing. Sharing halves the parameter count (237k vs 474k) at statistically indistinguishable accuracy. The like-for-like single-domain comparison with SCA-LLM is 0.1326 vs 0.0755 (1.76×), which supports a parameter-efficiency argument, not state of the art.

## 复现

```powershell
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" sp_mlswm\tools\prepare_csi.py
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" -m sp_mlswm.experiments.csi_anchor
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" _csi_controls.py   # 控制实验
```

产物：`data_public/csi_{UMa,UMi}.npz`、`runs/csi_anchor.json`、`runs/csi_controls.json`。

## 限制

- 只跑 30 km/h、10 dB 一个点；SCA-LLM 论文扫 0–60 km/h、0–20 dB，需要补速度/SNR 曲线才是严格同协议。
- 只有 UMa/UMi 两个域，不是多制式多链路；不能替代 RAN PM pilot。
- 联合训练的收益是数据量效应；论文不能再写成“共享表示带来约 29% 提升”。
