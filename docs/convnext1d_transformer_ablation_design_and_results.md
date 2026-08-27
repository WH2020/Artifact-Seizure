# 严格因果 CNN + Tiny Transformer：设计与 train-only 诊断结果

## 1. 结论先行

本次候选无关、端到端的 CNN + Tiny Transformer v2 消融已完成，但结论为
`controlled_stop_no_outer_access`，不进入 outer-held，也不启动正式 nested OOF。

在预声明的 TUSZ train-only outer2/inner1 诊断上，模型在阈值 0.33 达到：

| 指标 | 结果 | 诊断门槛 | 状态 |
|---|---:|---:|---|
| event sensitivity | 0.88038 | >=0.86124 | 通过 |
| false alarms/hour | 55.3182 | <=32.8292 | **失败** |
| alarm duty cycle | 0.09157 | <=0.10 | 通过 |
| sampled RSS delta | 443,236,352 B（约 422.7 MiB） | <512 MiB | 通过 |

完整的 302 点阈值网格没有联合可行点：

- 达到 sensitivity 门槛且 duty 合格时，最低 FA/h 仍为 49.6612（阈值 0.34）。
- 满足 FA/h 与 duty 门槛时，最高 sensitivity 只有 0.72727（阈值 0.375）。
- 因此单纯改阈值或做单调概率校准不能修复当前 Pareto 前沿。

结论的准确含义是：当前 74,689 参数、1 epoch、事件均衡采样的
CNN + Tiny Transformer 在同一 inner 诊断上提高了高灵敏度端，但没有控制住误报；
这不证明所有 CNN + Transformer 都不可行，但不足以授权更昂贵的 outer/nested 运行。

## 2. 范围与隔离

- 数据仅使用 TUSZ v2.0.6 `train`。
- 固定 outer fold 2、inner fold 1、seed 43。
- inner-train 用于拟合；inner1-held 用于一次不可晋级诊断和阈值选择。
- outer-held waveform 和 score 未读取；outer-held truth 未用于训练、阈值或指标。
  完整 TUSZ train truth 文件仅为来源认证而解析，随后在进入评估前显式过滤为
  323 条 inner-held records 的 209 个事件；TUSZ dev/eval 未读取。
- 不使用 XGBoost score、候选 bitmap、record filter 或候选门禁。
- XGBoost 只作为既有基线概念；TCN 产物和实现未访问。
- 没有修改 README、共享入口、TCN 文件或 v11-v16。
- 没有提交或推送。

本结果永久标记为 `promotable=false`。由于阈值在 inner1-held 上选择，不能把它当作
outer-fold 泛化结果或正式模型性能。

## 3. 模型设计

### 3.1 输入与输出

- 输入：Ceribell 式 8 导联、50 Hz、float32 EEG。
- 历史：每个决策端点至多 60 秒，只使用记录内当前/历史样本。
- 局部分支：2 秒与 5 秒严格因果局部统计。
- 输出：每个完整 1 秒决策端点一个 seizure probability。
- 掩码：独立 lead mask 与 valid-prefix mask；无效/缺失位置不参与特征。

### 3.2 轻量网络

| 组件 | 配置 |
|---|---|
| causal ConvNeXt stem | 8 -> 24 channels，1x1 |
| ConvNeXt blocks | depths=(2,2,2)，depthwise kernel=7，dilation=1/2/4 |
| pointwise expansion | 4x，GELU，LayerNorm，residual |
| token rate | 1 Hz；不允许 raw-sample attention |
| token fusion | 当前 + 2 秒局部 + 5 秒局部 |
| Transformer | d_model=48，4 heads，2 layers，FFN=96 |
| attention history | 60 tokens + BOS |
| trainable parameters | 74,689（上限 120,000） |

卷积使用左填充；Transformer 使用显式上三角 future mask 与 padding key mask。
每个送入模型的端点张量都终止在自己的决策时刻。v2 评分器按记录长度分组，在相同
相对秒上跨最多 10 条记录组 batch；每条记录每次只执行一个严格的 1 秒
`[t-1, t)` source read，再更新自己的 60 秒滚动历史。因此 source I/O 和模型输入都不会
越过当前决策端点，未来扰动不能改变过去输出，`future_dependency_samples=0`。

历史 v1 曾为了吞吐对同一记录内 10 个相邻端点做 union prefetch，物理 I/O 最多越过早期
端点 9 秒。独立复核发现后已受控保留 v1、禁止晋级，并由 v2 exact-read 完整重跑替代；
v1/v2 事件指标完全一致，保存概率的最大绝对差仅 `1.34e-7`。

## 4. TDD 与验证覆盖

TDD 的初始 RED 包括模型模块不存在、诊断运行器不存在，以及 row 级患者范围参数尚未
实现。独立复核后的第二轮 RED 还明确捕获了 union future prefetch、缺失 joint selector
和缺失 partition evidence。最终聚焦测试为 31/31 通过，覆盖：

- config、shape、输出端点轴；
- 未来扰动不影响过去输出；
- 短前缀、padding、序列和 record 边界；
- 缺导联、NaN/Inf 的掩码语义；
- patient/record 隔离及 outer-held 拒绝；
- 确定性、参数上限与资源元数据；
- 完整 row 轴、候选无关 dense scorer；
- 每次评分 source read 恰为当前 1 秒、绝不读取该端点未来；
- 阈值来源、joint gate、统一结果 schema；
- 联合可行点优先选择反例、inner-held truth 过滤和 partition hash；
- synthetic benchmark 的资源门禁。

验证命令：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q `
  tests/test_tusz_convnext1d_transformer_end_to_end.py `
  tests/test_benchmark_tusz_convnext1d_transformer_v1.py `
  tests/test_train_tusz_convnext1d_transformer_inner_ablation_v1.py
```

结果：`31 passed in 14.18s`。三个实现文件也通过 `py_compile`，v2 dry-run 契约通过。

## 5. 资源 smoke

命令：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection/benchmark_tusz_convnext1d_transformer_v1.py
```

当前代码对应的 synthetic smoke：

| 项目 | 结果 |
|---|---:|
| 参数量 | 74,689 |
| 参数字节 | 298,756 B |
| attention elements/head | 3,600 |
| activation estimate（batch 10） | 32,356,160 B |
| inference batch / iterations | 10 / 5 |
| inference throughput | 68.1470 decisions/s（约 68.15x realtime） |
| one-step train batch | 8 |
| one-step train elapsed | 0.3465 s |
| sampled RSS delta | 286,658,560 B（约 273.4 MiB） |
| preferred <=480 MiB | 通过 |
| mandatory <512 MiB | 通过 |

Artifact：`output/convnext1d_transformer/resource_smoke_v1_seed43.json`，SHA-256：
`7be21377e0ab7bac15a72728d33854f735a0ceb37caed3afb02d04f707817d26`。

## 6. 真实 train-only 诊断协议

- inner-train sample plan：13,014 rows；3,874 positive，9,140 negative。
- 采样：每个 positive run 最多 3 个端点，短事件权重 2.0，中事件权重 1.5，
  negative:positive 目标 2:1，每记录负样本有界。
- 训练：1 epoch，batch 8，128-row bounded shuffle，AdamW，lr=1e-3，weight decay=1e-4。
- 评分：inner1-held 19 名患者、323 records、175,525 个完整 1 Hz 决策。
- 后处理：1/1 因果 vote、1 秒最小报警、0 秒 merge gap、30 秒 refractory，
  decision-end available-time 语义。
- 阈值：inner1-held 上扫描 302 点，先筛选 sensitivity、FA/h、duty 三项联合可行点；
  若存在则在联合可行集合中按 sensitivity、FA/h、duty、threshold 的冻结顺序选择。
  若不存在，才在 duty<=0.10 的集合中选择最高 sensitivity 诊断点并明确标记 fallback；
  该选择只用于不可晋级诊断。
- 训练时间：420.49 秒；exact scoring：1,795.24 秒；阈值评估：52.87 秒。
- exact scoring 真实端到端吞吐：97.7722 decisions/s。
- 总运行时间：2,297.09 秒（约 38.28 分钟）。

训练 audit：初始/最终模型 hash 不同，1,627 optimizer steps，mean loss 0.61014，
final loss 0.33378，`future_samples_read=0`。

## 7. 结果

### 7.1 事件与窗口指标

| 指标 | 结果 |
|---|---:|
| events / detected / missed | 209 / 184 / 25 |
| event sensitivity | 0.88038 |
| false alarms | 2,386 |
| false alarms/hour | 55.3182 |
| alarm duty cycle | 0.09157 |
| median detection latency | -4.247 s |
| window sensitivity | 0.28458 |
| window specificity | 0.80274 |
| window precision | 0.15830 |
| window F1 | 0.20344 |
| ROC AUC | 0.54005 |
| average precision | 0.13069 |
| Brier score | 0.13010 |

负延迟来自共享事件匹配的 30 秒 early-detection tolerance，并不表示模型读取未来。
窗口 AUC 接近随机、概率范围窄（0.13669 至 0.58394），而事件灵敏度较高且误报很多，
说明当前模型主要通过宽泛、频繁报警覆盖事件，没有形成足够好的逐秒排序。

### 7.2 事件时长分层

| 时长 | events | detected | sensitivity | median latency |
|---|---:|---:|---:|---:|
| <=10 s | 4 | 3 | 0.75000 | 2.000 s |
| 10-30 s | 33 | 29 | 0.87879 | -12.112 s |
| 30-60 s | 60 | 49 | 0.81667 | -8.127 s |
| >60 s | 112 | 103 | 0.91964 | -0.380 s |

`<=10 s` 只有 4 个事件，3/4 不能作为稳定的短事件改进证据。

### 7.3 逐患者分布

| 指标 | min | median | max | 有效患者数 |
|---|---:|---:|---:|---:|
| event sensitivity | 0.0000 | 0.97561 | 1.0000 | 19 |
| FA/h | 13.2933 | 64.6974 | 82.0511 | 19 |
| duty | 0.00411 | 0.07882 | 0.69405 | 19 |
| median latency | -17.991 s | -4.061 s | 27.835 s | 18 |

患者级 duty 最大值 69.4%，且有患者 event sensitivity 为 0，表明总体平均掩盖了明显的
患者异质性。这是当前路线不应晋级的重要诊断证据。

## 8. 与基线的同口径判断

诊断门槛来自同一 inner 参考的纯因果 ConvNeXt Pareto 点：sensitivity 0.86124、
FA/h 32.8292、duty 0.08816。当前 CNN + Transformer 在 duty<=0.10 的最高灵敏度点：

- sensitivity 增加 0.01914（约 +1.91 个百分点）；
- FA/h 增加 22.489（约 +68.5%）；
- duty 增加约 0.00341。

因此 Transformer 保留时序顺序后，高灵敏度端略有改善，但代价是明显更多误报。
本次未读取 80D XGBoost score，也没有访问 TCN 结果；`unified_confirmation_result_v1`
已保留 XGBoost/TCN 对照字段，但它们分别标记为 baseline-only/未访问。不同 partition 的
既有 outer 指标不能与当前 inner 诊断做正式数值胜负判断。

## 9. 验收矩阵

| 验收项 | 状态 | 证据 |
|---|---|---|
| 轻量多尺度 CNN + Tiny Transformer | 通过 | 74,689 参数；2/5 秒；60 个 1 Hz tokens |
| 严格因果数据依赖 | 通过 | 左填充、future mask、未来扰动测试、dependency=0 |
| patient/record 隔离 | 通过 | 精确 inner partition；完整 record 轴；outer-held=false |
| train-only / 禁止 dev/eval | 通过 | source_split=train；冻结来源 hash |
| 不使用 XGBoost 候选门禁 | 通过 | candidate_gate=false；xgboost scores=false |
| 资源门禁 | 通过 | synthetic 273.3 MiB；真实运行 427.3 MiB delta |
| 事件灵敏度门禁 | 通过 | 0.88038 >= 0.86124 |
| FA/h 门禁 | **失败** | 55.3182 > 32.8292；全网格无联合可行点 |
| duty 门禁 | 通过 | 0.09157 <= 0.10 |
| 短事件稳定改进 | 证据不足 | <=10 秒仅 4 个事件 |
| 正式 nested OOF | 未运行 | 前置 joint gate 失败，按契约受控停止 |

## 10. 剩余风险与建议

1. 当前只跑一个 inner fold，阈值也在该 held partition 上选择；指标只用于路线筛选。
2. 完整 train truth 文件会为来源认证被解析，但 v2 在评估前按 323 条 inner-held record
   显式过滤，并持久化三组患者/record、采样/评分行和 scorer source 的计数与 SHA；
   outer-held truth、waveform 和 score 均未用于诊断。
3. 一次 epoch 和当前事件均衡采样可能不足，但继续只增加 epoch 很可能放大过拟合与误报。
4. 概率单调校准不会改变阈值 Pareto；下一次若继续，应该只做一个有界的 train-only
   hard-negative / patient-balanced loss 消融，并复用相同 inner gate。只有出现联合可行点，
   才考虑第二个独立 inner；仍不得直接访问 outer-held。
5. 当前证据不支持扩大为更大的 Transformer、GNN 或 Mamba。

## 11. 交付与哈希

正式诊断目录：
`output/convnext1d_transformer/outer2_inner1_diagnostic_v2_seed43`

Manifest SHA-256：
`32e94008cba86f7b43cc1203122b82bb740c1abd527e1035a8b8668670b6a2fd`

发布 artifact 独立复核：4/4 hash 匹配；行轴严格递增；175,525 个 float32 概率全部有限；
启动/结束 code/source hash 一致，`drift_detected=false`。

真实运行命令：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection/train_tusz_convnext1d_transformer_inner_ablation_v1.py
```

最终决定：**受控拒绝当前配置，不运行 outer-held 或正式 nested OOF；保留全部诊断证据。**
