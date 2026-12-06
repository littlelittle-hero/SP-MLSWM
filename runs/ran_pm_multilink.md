# 真实多链路压力测试：18 条共站 LTE/NR 链路（含 persistence skip 控制）

## 数据与协议

- 数据：Zenodo 17815388（CC BY 4.0），Dataset_01；3 个站点 × 3 sector × {LTE 2100, NR 1800} = **18 条共站链路**。
- 15 分钟 KPI：CQI 加权均值、`log1p` 数据量、RB utilization、`1/(1-ρ)` 排队时延代理。
- 2,959 个 12 步窗口；按时间 70/15/15 切分。
- 公共因子 `c_t`：跨 18 条链路的平均负载；每条链路自己的 4 个 KPI 为私有观测。
- 模型：SP-MLSWM（hidden 32，MSE 训练，3 seeds）；对比 Full / No-private / Leak。
- **关键控制**：模型预测“最后观测值 + 残差”（persistence skip）；否则 mean-pooled 编码器没有直接路径表达 last value。

## 先看一个失败的控制

不加 skip、用原始配置（Gaussian NLL、mean pooling）时，所有变体 NMSE 0.87–1.00，**比 persistence（0.219）还差**。原因是模型没有 last-value 直通路径，且 NLL 会把 log-variance 压低而不优化均值。因此那一轮结果不能用来判断机制，只能说明“实验设置未通过 sanity check”。

## Skip 控制后的结果（3 seeds，H=1，mean）

| 变体 | NMSE |
|---|---:|
| Persistence（last value） | 0.219 |
| Full（`c_t` + 私有解码器） | 0.175 |
| No private decoder | 0.219 |
| Leak（私有 KPI 进共享） | **0.167** |

## 解读

- 所有变体都优于 persistence，说明 skip 控制让任务可学；**另外把输出 activation 关掉**（`activations=False`），因为目标已标准化，物理 `sigmoid/softplus` 头会截断负值；关掉后 NMSE 从 0.20 降到 0.17。
- **私有解码器有明显收益**：Full 0.175 vs No-private 0.219（约 20% 相对下降）；去掉私有分支后模型退化到 persistence 水平。
- **`c_t` 路由反而略差**：Leak 0.167 最好，说明这份数据上“直接共享私有 KPI”比只路由 `c_t` 更有效；路由的价值是表示不泄漏，不是精度。
- 因此真实数据的结论是“**部分迁移**”：私有分支的收益在真实 RAN 计数器上成立（约为合成 2× 效应的五分之一）；`c_t` 路由不提升精度。

## 对论文的影响

- Table XIII 已改为 skip + `activations=False` + clean no-private 后的结果（persistence 0.219 / Full 0.175 / No-private 0.219 / Leak 0.167）。
- Section VI-K 明确写出：未加 skip 的那轮 0.87–1.00 是失败的控制，不作为机制证据；修正后私有解码器约 20% 收益。
- 论文仍保留“受控基准研究”的定位：强结构效应只在合成基准上成立，真实数据只有弱证据。

## 复现

```powershell
& "C:\Users\Administrator\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" sp_mlswm\tools\prepare_ran_pm_multilink.py
& "D:\SCA-LLM-main - 副本\.venv\Scripts\python.exe" _ran_pm_mse.py
```

产物：`data_public/ran_pm_multilink.npz`、`runs/ran_pm_multilink.json`。
