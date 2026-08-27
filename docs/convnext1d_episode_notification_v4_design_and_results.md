# ConvNeXt1D 候选事件单次通知 v4：设计与结果

## 1. 结论

本实验已经完成，并按预先冻结的源域门禁作出 `controlled_reject_source_gate_failed_v4` 结论。

v4 不再使用 XGBoost 作为候选门禁，也没有读取 Transformer 或 TCN 概率。它直接在已有的严格因果 ConvNeXt1D 候选片段上，对每个连续候选事件最多发出一次 1 秒通知。源域 train-only nested OOF 中，事件灵敏度由 72.1930% 变为 70.2632%，误报由 43.0104 次/小时降为 35.5056 次/小时，降幅 17.4489%。灵敏度非劣、占空比和 TCP-LE 误报抑制均通过，但误报降幅没有达到 20% 的验收线，因此没有打开目标 fold 0。

最终可复核结果位于：

`output/convnext1d_episode_notification/source_nested_v4r3_seed43`

最终 manifest SHA-256：

`5df751fb9b8e8f21ea9c82c597b076924f28369403b3d64a3c84ec489068ccc1`

## 2. 范围和隔离约束

- 数据范围仅为 TUSZ `train`。
- 源域只使用 inner fold 1、2、3；患者两两无交集，每个 fold 140 名患者。
- nested 路由固定为：验证 1 时训练 2/3，验证 2 时训练 1/3，验证 3 时训练 1/2。
- fold 0 是目标确认集，只有源域门禁和资源门禁同时通过后才允许认证和读取。本次源域门禁失败，因此 `target_fold_accessed=false`。
- `dev_eval_accessed=false`、`outer_held_accessed=false`。
- `xgboost_accessed=false`、`tcn_accessed=false`、`transformer_probability_files_opened=false`。
- 不读取未来信号，不回填通知，不在 ConvNeXt 候选范围之外创建新报警。
- 事件合并间隔固定为 0 秒，不应期固定为 30 秒，通知持续时间固定为 1 秒。
- 本实验不是可晋级的正式 outer nested OOF；无论结果如何，runner 都不会自动把诊断结果标记为可推广。

## 3. 方案设计

### 3.1 输入与因果特征

v4 复用已认证的 ConvNeXt1D 候选波形特征缓存，不重新复制完整 EEG 矩阵。输入由 49 个严格因果的 montage/波形特征，加 8 个只依赖当前和历史候选点的 episode-prefix 状态组成，共 57 维：

- 当前候选事件已持续时间的 `log1p`；
- 首个候选点的 ConvNeXt 概率；
- 截至当前的概率均值与最大值；
- 当前概率相对首点的差值；
- 截至当前的 logit 均值与最大值；
- 候选事件起点标志。

record 切换或候选行不连续时，episode 状态立即重置。三份源 fold 共处理 445,869 个候选点、109,168 个连续候选事件；审计结果均为 `future_candidate_rows_read=0` 和 `future_signal_samples_read=0`。

### 3.2 轻量候选排序器

每条 nested 路由独立训练 montage-normalized L2 线性排序器。模型包含 57 个权重和 1 个偏置，只新增 58 个参数；连同 ConvNeXt1D 的 30,433 个参数，总计 30,491 个参数。

训练采样采用事件代表点和受限 hard-negative：

- 每个正/负 episode 最多各取 2 个代表点；
- 每条 nested 路由最多 20,000 个负样本；
- 每名患者最多 250 个负样本；
- 每条 record 最多 40 个负样本；
- hard-negative 目标占比 65%，TCP-LE 负样本最低占比 15%；
- seed 固定为 43。

三条路由实际训练行数分别为 26,555、27,073、28,898。源域 OOF 分数再做一次 Platt 校准，阈值只在合并后的源域 OOF 上冻结。

### 3.3 通知策略与阈值

当某个候选 episode 的校准分数第一次超过阈值时，立即发出 1 秒通知；同一 episode 后续即使再次超过阈值，也不再发通知。该策略严格在线、无未来观察、无回填。

阈值搜索由 35 个粗网格点和围绕门禁边界的 65 个局部加密点组成，共 100 个源域点。最终阈值为 `0.07778505484263103`，选择规则是：在满足事件灵敏度非劣的点中，选择误报最低的点。目标 fold 指标不参与阈值选择。

## 4. TDD 和验证

实现前先建立失败测试，然后完成最小实现。最终相关回归共 47 项，覆盖：

- shape、有限值和只读输出；
- 严格因果性：改变未来候选点不影响过去特征或通知；
- 患者、record、fold 隔离；
- record/sequence/episode 边界重置；
- 缺导联 mask 经既有 49 维特征契约传递；
- 采样上限、hard-negative、TCP-LE 配额和确定性；
- 单 episode 最多一次通知、30 秒不应期；
- 阈值冻结和目标 fold 访问门禁；
- 禁止读取 dev/eval、outer-held、Transformer 概率、XGBoost 和 TCN；
- 480 MiB 首选资源门禁和 512 MiB 硬上限；
- 代码、输入缓存和输出 artifact 的 SHA-256 绑定。

最终回归命令：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_montage_wave_confirmation_v1.py `
  tests/test_train_tusz_convnext1d_montage_wave_confirmation_fold0_v1.py `
  tests/test_tusz_convnext1d_montage_wave_episode_v2.py `
  tests/test_evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2.py `
  tests/test_tusz_convnext1d_montage_wave_latch_v3.py `
  tests/test_diagnose_tusz_convnext1d_montage_wave_latch_feasibility_v3.py `
  tests/test_tusz_convnext1d_episode_notification_v4.py `
  tests/test_train_tusz_convnext1d_episode_notification_source_v4.py
```

结果：`47 passed in 11.36s`。

## 5. 源域同口径结果

| 指标 | ConvNeXt 候选基线 | v4 单次通知 | 变化 |
|---|---:|---:|---:|
| 事件灵敏度 | 72.1930% | 70.2632% | -1.9298 个百分点 |
| 检出事件数 / 总事件数 | 823 / 1,140 | 801 / 1,140 | -22 个事件 |
| 误报/小时 | 43.0104 | 35.5056 | -17.4489% |
| 报警占空比 | 8.2351% | 1.0010% | -87.8448% |
| 中位检测延迟 | 0 秒 | 1.0 秒 | +1.0 秒 |
| 窗口假阳性 | 416,488 | 81,152 | -80.5152% |
| 窗口真阳性 | 29,381 | 5,870 | -80.0218% |

事件时长分层：

| 时长 | 基线灵敏度 | v4 灵敏度 |
|---|---:|---:|
| ≤10 秒 | 47.4138% | 43.9655% |
| 10–30 秒 | 72.1739% | 71.0870% |
| 30–60 秒 | 76.0684% | 73.0769% |
| >60 秒 | 84.5455% | 82.4242% |

逐患者分布：

- 误报/小时：P25 8.9713，中位数 25.6786，P75 53.0361，最大值 119.5313；
- 占空比：P25 0.2633%，中位数 0.7207%，P75 1.4756%，最大值 3.3203%；
- 有可计算延迟的 99 名患者：中位患者延迟 0.9956 秒，P25 -9.2227 秒，P75 8.2432 秒。

窗口指标只作为诊断证据。验收结论由事件灵敏度、误报/小时、占空比、延迟和时长分层共同决定，不使用 accuracy、AUC 或 F1 代替事件级结果。

## 6. 门禁判定

| 门禁 | 要求 | 实测 | 结果 |
|---|---:|---:|---|
| 事件灵敏度 | ≥70.1930% | 70.2632% | 通过 |
| 误报降幅 | ≥20% | 17.4489% | **失败** |
| 占空比 | ≤10% | 1.0010% | 通过 |
| TCP-LE 负窗 FPR 降幅 | ≥30% | 95.0705% | 通过 |

20% 误报目标对应不高于 34.4083 次/小时；最终点为 35.5056 次/小时，超出 1.0972 次/小时，误报降幅差 2.5511 个百分点。100 个阈值点中没有一个同时通过全部门禁。

最接近误报目标的点为阈值 `0.07988514006137848`，误报 34.4065 次/小时，但事件灵敏度只有 69.8246%，低于 70.1930% 下限。因此不能通过阈值微调合法晋级。

## 7. 误报原因判断

以下区分事实与推断：

**已证实事实：**

- v4 将窗口假阳性减少 80.52%，将占空比减少 87.84%，但事件级误报只减少 17.45%。
- 每个连续候选事件已经最多只允许一次通知，因此残留误报主要表现为“大量不同的负候选 episode 各发一次通知”，而不是同一 episode 内重复报警。
- 使用事件真值事后挑选每个候选 episode 的最佳通知点时，诊断上限为 73.5965% 灵敏度和 0.0203 次/小时误报。该 oracle 不可部署，只用于判断信息是否存在。
- TCP-LE 负窗 FPR 已下降 95.07%，三个 montage 的负窗 FPR 均有显著下降，因此失败不是单一 TCP-LE montage 未被处理。

**基于证据的推断：**

当前主要瓶颈是正、负候选 episode 的可学习排序重叠，而不是通知状态机或 Transformer 时序容量不足。线性 57 维因果前缀特征能压缩持续时间和重复窗口，但无法把足够多的负 episode 排在阈值以下，同时保住第 801 个事件。继续加长时序或继续做 Transformer，预计不会直接解决“不同负 episode 数量过多”的核心问题。

## 8. 资源与吞吐

- 参数量：ConvNeXt1D 30,433；v4 排序器新增 58；合计 30,491。
- 整个源域运行耗时：36.064 秒。
- 进程采样峰值 RSS 增量：440,614,912 B，约 420.3 MiB。
- 480 MiB 首选资源门禁：通过；512 MiB 硬上限：通过。
- 单 fold 最大 57 维特征张量：49,396,884 B，约 47.1 MiB。
- 445,869 个候选点的保守端到端吞吐：约 12,363 candidate/s。
- 仅三个线性排序器的累计评分时间约 0.369 秒，对应约 1.21 million candidate/s；该数不包含缓存认证、特征构建、事件评估和 artifact 发布。
- v4 不执行新的神经网络前向，因此没有新增 ConvNeXt 激活张量；主要新增内存来自单 fold 57 维因果特征和评估数组。

## 9. 可复现执行

先查看冻结合同：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  'Seizure_Detection/train_tusz_convnext1d_episode_notification_source_v4.py' `
  --dry-run
```

重新运行时使用新的输出目录，避免覆盖最终证据：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  'Seizure_Detection/train_tusz_convnext1d_episode_notification_source_v4.py' `
  --output 'output/convnext1d_episode_notification/source_nested_v4_repro_seed43'
```

最终 artifact 中 9 个结果文件和 4 个代码/测试文件的 SHA-256 已重新计算，零 mismatch。早期 v4、v4r1 和 v4r2 目录只作为被替代的诊断证据保留，不应作为最终结果引用。

独立只读复核结论为 P0=0、P1=0、P2=2，可作为 nonpromotable controlled-reject 交付。两个不阻断项需要保留在解释边界中：

- `nested_models[*].application_fold_used_for_threshold=false` 表示 application fold 没有用于该模型拟合或单模型阈值拟合；各 held-fold OOF 分数仍会按设计汇总后参与 source threshold 冻结，不能把该字段解释成“该 fold 不参与 pooled source threshold”。
- runner 当前断言 sparse/full gate 的最终布尔值一致；独立复核已对本次 artifact 的灵敏度、误报/小时、占空比和 TCP-LE FPR 逐项复算为零差。后续版本可以把这四项逐项一致性提升为自动回归断言。

## 10. 接受/拒绝与下一步

本方案明确拒绝晋级，保留全部诊断证据，不运行 fold 0，也不运行正式 ConvNeXt nested OOF。

若继续优化，优先方向应是 episode 级判别，而不是继续堆叠 Transformer：以每个候选 episode 为训练单位，增加严格因果的伪迹形态、跨导联一致性、episode 起点斜率、既往负 episode 频率等特征，并采用直接优化 episode 排序或报警计数的轻量非线性模型。任何新路线仍应先在 fold 1/2/3 的 source-only nested OOF 中证明同时达到灵敏度和 20% 误报门禁，之后才允许一次性打开 fold 0。

本次没有提交或推送任何内容。
