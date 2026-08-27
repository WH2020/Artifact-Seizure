# ConvNeXt1D 事件级 MIL 与因果报警预算：设计和结果

日期：2026-08-26

结论：**controlled reject**

数据范围：仅 TUSZ train；未读取 dev/eval，也未读取新的 held truth。
晋级属性：所有本页新增实验均为 `promotable=false`。

## 1. 本轮解决的问题

此前高召回纯 ConvNeXt1D 在已消耗的 outer-2/inner-1 诊断轴上达到：

- 总事件灵敏度 80.38%；
- 大于 10 秒事件灵敏度 80.98%；
- 误报 30.30 次/小时。

这证明模型具备基本召回能力，但概率阈值无法把误报压到 5.6 次/小时。本轮依次验证两个互相独立的假设：

1. 不重训模型，只对 dense ConvNeXt 概率做严格因果的 record-local 报警预算；
2. 不依赖 XGBoost、TCN 或 Transformer，改用事件级 multiple-instance learning（MIL）微调训练目标，再与因果报警预算组合。

inner1 已被旧实验消费，因此本轮只将它用于不可晋级的来源可行性诊断。outer2 held 以及其他新的 held 轴均未打开。

## 2. 严格验收口径

同时满足以下四项才算来源可行：

- 总事件灵敏度 ≥ 0.80；
- 大于 10 秒事件灵敏度 ≥ 0.80；
- 误报/小时 ≤ 5.60；
- 报警占空比 ≤ 0.10。

事件匹配、提前容忍 30 秒、record 边界、30 秒不应期和逐患者统计均沿用现有 train-only ConvNeXt 评估实现。

## 3. 因果报警预算

新增核心：

- `Seizure_Detection/optimized_pipeline/convnext1d_causal_alarm_budget_v14.py`
- `Seizure_Detection/diagnose_tusz_convnext1d_high_recall_alarm_budget_inner1_v14.py`

策略只读取当前及历史概率：

- record 开始时重置所有状态；
- 低阈值概率连续达到指定次数后形成 episode entry；
- token bucket 控制普通通知频率；
- 高置信 episode entry 可以绕过空 token，但不能绕过不应期；
- 每次通知从当前可用时刻开始，持续 1 秒，不回填到过去；
- 后缀概率扰动不改变任何前缀决策。

在高召回源概率上扫描 480 组预声明配置，耗时 27.86 秒。结果没有可行点：

- 诊断选择点：总灵敏度 57.42%，>10 秒 58.05%，误报 11.31 次/小时；
- 满足误报门禁的最佳点：总灵敏度 35.41%，>10 秒 35.61%，误报 5.36 次/小时。

因此，仅靠限频、阈值和不应期无法保留目标召回。

## 4. 事件级 MIL 微调

新增实现：

- `Seizure_Detection/optimized_pipeline/convnext1d_event_mil_training.py`
- `Seizure_Detection/optimized_pipeline/convnext1d_event_mil_source.py`
- `Seizure_Detection/train_tusz_convnext1d_event_mil_inner1.py`

### 4.1 患者和 record 隔离

- 训练患者：541；
- 已消耗 inner1 诊断患者：19；
- 排除的 outer2 held 患者：19；
- 三组两两不相交，合计覆盖 579 名 train 患者；
- 每个 bag 只能来自一个患者、一个 record；
- 所有正 bag 均位于同一个 record-local 阳性 run；
- 未访问当前已经变化的共享 fold manifest，inner1 患者轴由已认证的源 `row_indices` 恢复，原始 fold provenance SHA-256 仍绑定为 `313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083`。

### 4.2 采样

- 正 bag：每个阳性 run 一个 bag，最多 3 个均匀因果端点；
- 无事件 record 负 bag：每患者最多 3 个 record；
- 有事件 record 负 bag：每患者最多 1 个 record；
- 每个负 bag 最多 4 个均匀负端点；
- 实际 2,446 个 bag：1,293 正 bag、1,153 负 bag；
- 实际 8,478 个端点；bag-plan SHA-256 为 `09971f8ac62dc0608dd59a488915cf2678eb1798e8bac9e768df9cd93f94c6af`。

### 4.3 损失

正 bag 使用温度为 0.25 的归一化 log-sum-exp：

```text
z_pos = τ * (logsumexp(z_i / τ) - log(n))
```

这要求一个事件至少有一个高置信因果端点。负 bag 使用 `max(z_i)`，直接压制一个 record 负样本袋中最危险的端点。总损失为加权 bag BCE 加 0.10 倍逐端点 BCE。

模型从已认证的高召回 ConvNeXt 检查点 warm start，保持 30,433 个参数，仅微调 1 epoch。训练使用 1,223 个优化步，单批最多 8 个端点，`future_samples_read=0`。

### 4.4 历史 packed 波形绑定

旧 packed 波形由较早版本的 builder 创建。当前 reader 通过其已存在的 `expected_builder_code_sha256` 接口绑定清单内历史 builder 哈希，而不是要求当前源码与旧 builder 字节相同：

- packed record：4,282；
- fallback record：775；
- 完整 train record：5,057；
- packed manifest SHA-256：`a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34`；
- fallback manifest SHA-256：`5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945`；
- 数据、索引、shard 和 EDF 指纹校验未放宽。

## 5. 结果

### 5.1 主要对照

| 方案 | 总灵敏度 | >10 秒灵敏度 | 误报/小时 | 占空比 | 中位延迟 |
|---|---:|---:|---:|---:|---:|
| 高召回 ConvNeXt 源基线 | 80.38% | 80.98% | 30.30 | 6.28% | 5.05 秒 |
| 高召回源 + 报警预算（满足 FA 门禁的最佳点） | 35.41% | 35.61% | 5.36 | 0.16% | — |
| 事件级 MIL | **80.86%** | **81.46%** | 28.93 | 6.87% | **3.64 秒** |
| MIL + 报警预算（双灵敏度门禁可行点中最低 FA） | 80.38% | 80.98% | **26.01** | **0.75%** | 5.04 秒 |
| MIL + 报警预算（满足 FA 门禁的最高召回点） | 41.15% | 40.98% | 5.54 | 0.16% | — |
| 严格目标 | ≥80% | ≥80% | ≤5.60 | ≤10% | 报告 |

MIL 在维持并略增总体召回的同时，将误报从 30.30 降至 28.93 次/小时，仅下降 4.51%。加入报警预算后，在双灵敏度门禁仍通过的前提下，误报最低为 26.01 次/小时，相对原高召回基线下降 14.16%，仍是目标上限的 4.64 倍。

### 5.2 时长分层

| 方案 | ≤10 秒 | 10–30 秒 | 30–60 秒 | >60 秒 |
|---|---:|---:|---:|---:|
| 高召回 ConvNeXt 源基线 | 50.00% | 78.79% | 80.00% | 82.14% |
| 事件级 MIL | 50.00% | **87.88%** | 80.00% | 81.25% |
| MIL + 报警预算（26.01 FA/h 点） | 50.00% | 84.85% | **85.00%** | 78.57% |

MIL 对 10–30 秒事件改善最明显：26/33 提升到 29/33。组合预算进一步将 30–60 秒提升到 51/60，但 >60 秒下降到 88/112，因此不能把分层变化误写成所有时长均改善。

### 5.3 窗口指标与逐患者分布

事件级 MIL 在选定阈值 0.625 时的窗口指标：

- 灵敏度 45.88%；
- 特异度 85.25%；
- 精确率 28.85%；
- F1 35.42%。

19 名患者的事件灵敏度分布为：最小 0%、Q1 56.35%、中位数 97.56%、Q3 100%、最大 100%。误报/小时分布为：最小 0、Q1 7.43、中位数 18.08、Q3 33.24、最大 62.85。患者间差异很大，池化指标不能替代逐患者报告。

## 6. 资源

| 项目 | 结果 |
|---|---:|
| 模型参数 | 30,433 |
| 模型状态文件 | 141,558 B |
| MIL 训练 + 323-record 评分 + 阈值扫描 | 248.04 秒 |
| 峰值 RSS 增量 | 419,246,080 B |
| RSS 门禁 | 通过（上限 536,870,912 B） |
| v14 预算扫描 | 27.86 秒 |
| MIL 组合预算扫描 | 34.63 秒 |
| 组合扫描输入数组 | 2,106,300 B |

没有复制 460 维矩阵；训练只按端点读取必要的 30 秒历史与卷积感受野，评分按 60 秒块进行。

## 7. 可复现命令

在子仓库根目录执行：

```powershell
$py = 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe'

& $py -m pytest `
  tests/test_tusz_convnext1d_causal_alarm_budget_v14.py `
  tests/test_tusz_convnext1d_event_mil_training.py -q

& $py Seizure_Detection/diagnose_tusz_convnext1d_high_recall_alarm_budget_inner1_v14.py
& $py Seizure_Detection/train_tusz_convnext1d_event_mil_inner1.py
& $py Seizure_Detection/diagnose_tusz_convnext1d_event_mil_alarm_budget.py
```

主要产物：

- `output/convnext1d_high_recall_alarm_budget/inner1_posthoc_v14_seed43`
  - result SHA-256：`570777c05d0c9ac3198a5b1ac0509925fee86e4dc870c71a2b707406e93abb46`
- `output/convnext1d_event_mil/inner1_finetune_v1_seed47`
  - result SHA-256：`1088934bfb87792d1e092169e623384fdb059d0443deb98e96d175a24c90f288`
  - probability SHA-256：`f5244941613e580c93ac83cc6eb1cde16dc5e5f9b76a75188f6759f01dba6357`
- `output/convnext1d_event_mil/alarm_budget_posthoc_v1_seed47`
  - result SHA-256：`859d4c94c00190890bab1c6f2170c45306e627758d8c18f317b58f6c3372f73d`

## 8. 验收决定和下一步

正式决定保持 **controlled reject**：

- 灵敏度目标可以达到，且 MIL 对 10–30 秒事件有实质改善；
- 误报仍至少为 26.01 次/小时，未达到 5.60；
- 576 组 MIL+预算组合中严格可行点为 0；
- 不应为此消费新的 held 轴，也不应启动正式 nested OOF。

证据同时否定了继续微调普通阈值、token bucket、连续窗数量或 Transformer 后处理的价值。若继续研发，应改变可分辨信息，而不是继续扩大后处理网格：优先建立 false-alarm episode 的人工/规则表型标签和事件级 raw-wave 对照，验证哪些误报确实可由当前 8 导联历史区分；只有该来源实验能在未参与训练的 train-only cross-fit 上显著压低误报，才值得再次运行完整 nested OOF。
