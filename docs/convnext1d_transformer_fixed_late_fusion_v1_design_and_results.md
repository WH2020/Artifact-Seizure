# ConvNeXt1D + CNN/Tiny-Transformer 固定后融合诊断 v1

## 结论

本轮只做同一 TUSZ train `outer2/inner1-held` 上的快速、不可晋级诊断，未训练新模型。预先固定的 `min / mean / max` 三个逐点融合算子都没有同时满足：

- 事件灵敏度 `>= 0.86124`
- 误报率 `<= 32.8292 FA/h`
- 报警占空比 `<= 0.10`

联合可行点为 0，因此本轮不能接受或晋级。

但 `maximum` 在保持事件灵敏度 `0.861244` 时，将两路实际输入模型的同-inner最佳误报前沿从 `47.5050` 降至 `36.3069 FA/h`，相对下降 `23.5725%`。在冻结 FA 上限内，整个固定融合族的最高灵敏度由 `arithmetic_mean` 提供，从父模型包络的 `0.727273` 提高到 `0.775120`，绝对增加 `0.047847`。因此结论是：

```text
decision = controlled_stop_no_outer_access
exploration_conclusion = diagnostic_frontier_improved_requires_fresh_inner_confirmation
promotable = false
```

该改善只能支持在一个从未参与本轮决策的预声明 inner fold 上原样确认，不能支持 outer-held、nested OOF 或正式性能声明。

## 范围与输入

本轮概率输入只有：

1. 纯因果 ConvNeXt 事件采样 v3：
   `output/convnext1d_end_to_end/inner1_event_sampling_ablation_v3_seed43`
2. CNN + Tiny Transformer v2：
   `output/convnext1d_transformer/outer2_inner1_diagnostic_v2_seed43`

两份 artifact 均通过完整 manifest 与 payload SHA-256 认证：

| 项目 | ConvNeXt v3 | CNN+Transformer v2 |
|---|---|---|
| manifest SHA-256 | `5cceb87078c5a95ae29f5297d226553d14b862f6e65302b3e1e5e17998b0596f` | `32e94008cba86f7b43cc1203122b82bb740c1abd527e1035a8b8668670b6a2fd` |
| result SHA-256 | `0f0a5946dd75c64c25ddf2ad8cbfc9f2f076fc5723441b11a10c52405863896d` | `1d404a824d4a1f247709371444376ad8c4854c04d79a707b5eefdae7348a70b0` |
| row NPY SHA-256 | `9e677df0da7da1cea51318df6913b1304d743465a218f7aa3bf53b7e8ae2b4ad` | 同左 |
| probability NPY SHA-256 | `7e4782632f90fba141c956878d9434ceaef825dd0c063e5ddabb994d1d1e6b5e` | `f63f45b9ec3fd6f1274af3a147db8b93c62c82afc8234ddc8657f11cf23592b9` |

两路 row 轴逐项完全相同：175,525 行、19 名 inner-held 患者、323 条 records；与 outer-held 行交集为 0。两路均报告 `candidate_gate_used=false`、`xgboost_scores_accessed=false`、`tcn_accessed=false` 和训练 `future_samples_read=0`。

旧的纯 ConvNeXt v2 只提供冻结验收上限，不是本轮概率输入。未读取 XGBoost candidate/score、TCN 文件、TUSZ dev/eval，也未读取波形或模型权重。

## 固定融合协议

在语义打开两个概率 NPY 前，代码和测试已冻结唯一允许的算子：

```text
minimum         = min(p_convnext, p_transformer)
arithmetic_mean = 0.5 * (p_convnext + p_transformer)
maximum         = max(p_convnext, p_transformer)
```

禁止拟合权重、校准器、元分类器、患者专属参数或看到结果后增加算子。每个输出只依赖同一行的两个当前概率，未来概率扰动不会改变过去输出。

阈值网格与原 CNN+Transformer runner 同口径：固定 `0–1`、步长 `0.005` 的 201 点，加 101 个当前概率分位点，去重后每个算子均为 302 点。事件评价继续使用：

- 当前窗口结束时刻作为可用时刻，不回填；
- `merge_gap_seconds=0`；
- `refractory_seconds=30`；
- 事件提前容忍 30 秒；
- 完整 inner-held timeline，不使用候选门禁。

完整 TUSZ train 事件真值只在两路概率已经融合后认证；随后立即过滤为 209 个 inner-held 事件，outer-held truth 不进入阈值或指标。

## 算子筛选结果

| 算子 | 联合可行点 | 灵敏度门槛下最低 FA/h | FA 门槛内最高灵敏度 | duty-feasible 诊断点 |
|---|---:|---:|---:|---|
| `minimum` | 0 | 42.8913 | 0.760766 | sens 0.861244 / FA/h 42.8913 / duty 0.066913 |
| `arithmetic_mean` | 0 | 40.3178 | 0.775120 | sens 0.918660 / FA/h 45.7662 / duty 0.087475 |
| `maximum` | 0 | **36.3069** | 0.765550 | sens 0.894737 / FA/h 45.2329 / duty 0.072839 |

两个父模型在相同门槛下的包络为：

- 灵敏度 `>=0.86124` 时最低 `47.5050 FA/h`；
- `FA/h<=32.8292` 时最高灵敏度 `0.727273`。

固定规则按“满足灵敏度后优先最低误报”选择 `maximum` 的阈值 `0.4023747325` 作为不可晋级的 fresh-inner 候选。它达到 `36.3069 FA/h`，仍比冻结上限高 `10.5934%`，所以没有通过联合门禁。

## 候选点完整指标

| 指标 | 结果 |
|---|---:|
| 事件数 / 检出 | 209 / 180 |
| 事件灵敏度 | 0.861244 |
| 误报/小时 | 36.306914 |
| 报警占空比 | 0.0501865 |
| 中位检测延迟 | 3.64375 秒 |
| 窗口灵敏度 | 0.211865 |
| 窗口精确率 | 0.203627 |
| 窗口 F1 | 0.207665 |
| 窗口特异度 | 0.891976 |
| ROC AUC | 0.580224 |
| Average Precision | 0.162049 |

事件时长分层：

| 时长 | 事件数 | 检出数 | 灵敏度 |
|---|---:|---:|---:|
| `<=10 s` | 4 | 2 | 0.500000 |
| `10–30 s` | 33 | 24 | 0.727273 |
| `30–60 s` | 60 | 50 | 0.833333 |
| `>60 s` | 112 | 105 | 0.937500 |

逐患者分布（19 名患者）：

| 指标 | 最小值 | 中位数 | 最大值 |
|---|---:|---:|---:|
| 事件灵敏度 | 0.000000 | 0.902439 | 1.000000 |
| FA/h | 0.000000 | 34.310696 | 74.284262 |
| duty | 0.000517 | 0.038263 | 0.494346 |

短事件仍是主要弱点；`<=10 s` 只有 2/4 检出。患者级最大 duty 仍高达 0.494，说明 pooled duty 通过不能替代逐患者误报控制。

## 资源与耗时

| 项目 | 实测 |
|---|---:|
| 新增可训练参数 | 0 |
| ConvNeXt / Transformer 参数 | 30,433 / 74,689 |
| 两路只读概率 memmap | 1,404,200 B |
| 单个融合输出激活 | 702,100 B |
| sampled RSS delta | 149,839,872 B（约 142.9 MiB） |
| preferred `<=128 MiB` | 未通过 |
| hard `<256 MiB` | 通过 |
| 纯融合时间 | 0.00252 秒 |
| 纯融合吞吐 | 约 2.09 亿 decisions/s |
| 三算子阈值评价 | 225.55 秒 |
| 总运行时间 | 226.83 秒（约 3.78 分钟） |

RSS preferred 超限来自 timeline、事件评价和结果对象，不是概率融合激活；距离 256 MiB 硬门限仍有约 113 MiB。下一轮无需优化 0.7 MiB 的融合向量，应优先避免同时保留三个完整报警列表或改为逐算子摘要发布。

## 因果性边界

融合算子本身严格逐点，未来概率扰动测试通过，新增未来读取为 0。CNN+Transformer v2 明确使用 exact-one-second、禁止物理未来预取。ConvNeXt v3 的模型输出在数学上严格因果，artifact 也报告 `future_samples_read=0`；但其历史 scorer 使用 60 秒 chunk 读取，因此不能把“数学因果”扩大表述为“物理 I/O 从未预取同 chunk 的后续样本”。本轮融合不会新增未来依赖，但继承该证据边界。

## 验证与复现

单元测试：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q `
  tests\test_tusz_convnext1d_transformer_late_fusion_v1.py
```

正式复现应使用新的输出目录，因为 runner 拒绝覆盖已发布证据：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\evaluate_tusz_convnext1d_transformer_late_fusion_inner_v1.py `
  --output output\convnext1d_transformer\outer2_inner1_fixed_late_fusion_v1_seed43_repro
```

本次正式 artifact：

```text
output/convnext1d_transformer/outer2_inner1_fixed_late_fusion_v1_seed43
manifest SHA-256:
f8a11d071b9df8529ca1d2a875978fe433a7244cbb7f11317024c8315bd423fe
```

manifest 内 3/3 artifact hash 已复算一致，启动/结束源码与输入 source hash 无漂移。

## 接受 / 拒绝判定

当前判定为：**联合门禁受控拒绝，但保留 `maximum` 作为一次 fresh-inner 确认候选。**

这不是正式接受，原因是：

1. 联合可行点仍为 0；
2. 同一个 inner 已用于多轮路线选择，结果永久不可晋级；
3. 没有在相同 folds 上读取或计算 80D XGBoost 与独立因果 TCN 对照，因此不能宣称相对二者达标；
4. `<=10 s` 短事件和部分患者 duty 仍明显不足。

如继续，只允许把 `maximum` 和全部规则原样冻结，在一个从未用于本路线决策的 inner fold 上执行一次性确认；不得继续在 inner1 搜索权重、校准器或更多融合算子，也不得直接访问 outer-held。
