# ConvNeXt1D episode 级轻量 MLP v5：设计与结果

## 1. 结论

v5 已完成实现和 TUSZ train-only source nested OOF。正式结论为：

`controlled_reject_source_gate_failed_v5`

v5 不使用 XGBoost 候选门禁，不读取 Transformer 或 TCN 概率，并且没有打开 fold 0。它在 v4 严格因果候选特征之上增加 episode 形态与历史候选负担，使用 12 hidden-unit 的 tiny MLP、episode 等权 BCE 和正负 episode 成对排序损失。

正式 v5 在检出 801/1,140 个事件时，灵敏度为 70.2632%，误报为 35.8209 次/小时。灵敏度非劣、占空比和 TCP-LE 门禁通过，但误报仅下降 16.7157%，未达到 20%，因此拒绝晋级。

最终输出：

`output/convnext1d_episode_ranker_mlp/source_nested_v5_seed43`

Manifest SHA-256：

`03dcb9b7d11018c0fbedddf27d97854be111de87d9200d8e922f6565f50145a3`

## 2. 数据与访问边界

- 仅使用 TUSZ `train`。
- source folds 固定为 1、2、3，每组 140 名患者，患者交集为 0。
- nested 路由固定为 1←2/3、2←1/3、3←1/2。
- fold 0 只保留为独立目标确认集；本 runner 明确设置 `target_evaluation_enabled=false`，即使 source 通过也只允许后续独立执行，不会在同一进程自动打开。
- `target_fold_accessed=false`、`dev_eval_accessed=false`、`outer_held_accessed=false`。
- `transformer_probability_files_opened=false`、`xgboost_accessed=false`、`tcn_accessed=false`。
- 继续复用 v4 已认证的 49 维因果波形/montage cache，不复制完整 EEG 信号矩阵。
- 通知仍限制在 ConvNeXt 候选事件内，每个连续 episode 最多一次 1 秒通知；merge gap 为 0 秒，不应期为 30 秒。

## 3. v5 模型设计

### 3.1 严格因果特征

v4 的 57 维特征保持不变。v5 追加 14 个严格因果特征，共 71 维：

- 当前 episode 概率前缀标准差；
- 当前概率相对前缀均值、前缀最大值的差；
- 当前概率相对 episode 首点的斜率；
- 前缀中概率超过 0.05、0.10、0.20 的比例；
- 当前 record 内已经完成的 prior episode 数量；
- 距上一个 episode 结束的候选行间隔；
- prior episode 峰值均值与最大值；
- prior episode 平均长度；
- 最近 60 秒内 prior episode 数量；
- 当前前缀峰值相对 prior episode 平均峰值的差。

当前 episode 内的统计量只使用截至当前行的前缀；prior episode 特征只在前一个 episode 完整结束后用于后续 episode。record 切换时全部历史状态清零。审计结果为 `future_candidate_rows_read=0`、`future_signal_samples_read=0`。

### 3.2 Episode 级采样和损失

- 每个正 episode 选择最早可匹配事件的候选点；
- 每个负 episode 选择 ConvNeXt 分数最高的 hard representative；
- 每条 nested 路由最多 20,000 个负 episode；
- 每名患者最多 250 个负 episode，每条 record 最多 40 个；
- TCP-LE 负 episode 占比下限为 15%；
- 正、负 episode 各占总 BCE 权重的 50%；
- 每个正 episode 与同 montage、ConvNeXt 分数最接近的 hard negative 组成一个 pair；
- 总损失为 episode 等权 BCE 加 0.45 权重的 pairwise logistic ranking loss。

三条 nested 路由的训练规模：

| validation fold | training folds | 训练 episode 行 | ranking pairs |
|---:|---|---:|---:|
| 1 | 2、3 | 22,888 | 4,737 |
| 2 | 1、3 | 24,942 | 4,942 |
| 3 | 1、2 | 26,403 | 6,403 |

### 3.3 Tiny MLP

- 输入：71 维；
- hidden：12 个 `tanh` 单元；
- 输出：1 个候选通知概率；
- 训练：48 次 deterministic full-batch Adam，seed 43；
- L2：`2e-4`；
- 新增参数：877；
- ConvNeXt + v5 总参数：31,310。

三个 nested 模型分别只在其 training folds 拟合，held fold OOF 分数用于 pooled source 阈值冻结。审计字段明确写为 `application_fold_oof_used_for_pooled_source_threshold=true`，避免把“未参与模型拟合”误读为“未参与 pooled source threshold”。

## 4. TDD 与验证

实现前先建立测试，初始状态因 v5 模块不存在而出现预期的 import failure。完成最小实现后，新测试 10 项通过，覆盖：

- 71 维 shape、finite、只读输出；
- 未来候选扰动不影响过去特征；
- record/episode/gap 边界和历史状态复位；
- 缺导联 active mask 保留；
- 患者隔离、采样上限、TCP-LE 配额与确定性；
- 每个 episode 单代表点和 hard pair 身份；
- tiny MLP 参数上限、确定性和 pair margin；
- source-only 合同、禁止目标/外部模型访问；
- sparse/full 的灵敏度、误报/小时、占空比、TCP-LE FPR 四项逐项一致；
- 480 MiB 首选资源门禁和 512 MiB 硬上限。

最终执行的 v4/v5 相关回归：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_episode_notification_v4.py `
  tests/test_train_tusz_convnext1d_episode_notification_source_v4.py `
  tests/test_tusz_convnext1d_episode_ranker_mlp_v5.py `
  tests/test_train_tusz_convnext1d_episode_ranker_mlp_source_v5.py
```

结果：`30 passed in 2.88s`。

## 5. 正式 source nested OOF 结果

| 指标 | ConvNeXt 候选基线 | v4 线性 episode 排序 | v5 tiny MLP |
|---|---:|---:|---:|
| 事件灵敏度 | 72.1930% | 70.2632% | 70.2632% |
| 检出事件 / 总事件 | 823 / 1,140 | 801 / 1,140 | 801 / 1,140 |
| 误报/小时 | 43.0104 | 35.5056 | 35.8209 |
| 误报降幅 | — | 17.4489% | 16.7157% |
| 占空比 | 8.2351% | 1.0010% | 1.0095% |
| 中位检测延迟 | 0 秒 | 1.0 秒 | 1.0 秒 |
| 窗口假阳性 | 416,488 | 81,152 | 81,823 |
| 窗口真阳性 | 29,381 | 5,870 | 6,035 |

时长分层：

| 时长 | 基线 | v4 | v5 |
|---|---:|---:|---:|
| ≤10 秒 | 47.4138% | 43.9655% | 45.6897% |
| 10–30 秒 | 72.1739% | 71.0870% | 70.4348% |
| 30–60 秒 | 76.0684% | 73.0769% | 72.6496% |
| >60 秒 | 84.5455% | 82.4242% | 82.7273% |

v5 对 ≤10 秒和 >60 秒分层略有改善，但 10–60 秒下降，不能形成总体事件增益。

Montage 负窗结果显示：

- TCP-AR：v4 59,718 个正负窗，v5 59,043，v5 略好；
- TCP-AR-A：v4 15,544，v5 15,077，v5 略好；
- TCP-LE：v4 5,890，v5 7,703，v5 明显变差。

这解释了 v5 虽能利用 prior episode burden 改善部分 montage，整体误报仍高于 v4。窗口统计不是事件级误报的替代指标，但能够定位增益被 TCP-LE 抵消的方向。

## 6. 正式门禁

正式阈值为 `0.06848606218894322`，96 个 source-only 阈值点中没有通过全部门禁的点。

| 门禁 | 要求 | v5 | 结果 |
|---|---:|---:|---|
| 事件灵敏度 | ≥70.1930% | 70.2632% | 通过 |
| 误报降幅 | ≥20% | 16.7157% | **失败** |
| 占空比 | ≤10% | 1.0095% | 通过 |
| TCP-LE FPR 降幅 | ≥30% | 93.5531% | 通过 |

误报门禁对应不高于 34.4083 次/小时，v5 为 35.8209 次/小时，超出 1.4126 次/小时。因此 `source_gate_authorizes_separate_target=false`，fold 0 未访问。

## 7. v4/v5 融合诊断

在正式 v5 受控拒绝后，使用已经冻结的 v4、v5 source OOF 分数进行了只读 post-hoc 诊断，用于判断两类 episode 排序器是否互补。该诊断不属于正式 v5 门禁，不能授权 fold 0。

最好的全局 logit 融合为：

`0.48 × v4 logit + 0.52 × v5 logit`

局部加密后结果：

- 事件灵敏度：70.2632%；
- 误报：34.5907 次/小时；
- 误报降幅：19.5760%；
- 占空比：0.9751%；
- 距 20% 门禁仍差 0.1824 次/小时，约 117 个源域误报；
- 通过阈值数：0。

还验证了“TCP-LE 使用 v4、其他 montage 使用 v5”以及“TCP-LE 使用 v4、其他 montage 进行 50/50 融合”，误报分别为 36.3346 和 35.2511 次/小时，均失败。

融合显示 v4/v5 存在真实互补，但权重是在同一 source OOF 上后验扫描得到，且仍未通过门禁。为避免继续增加 source 过拟合，没有再搜索更多权重、网络宽度或阈值点，也没有把融合包装成可晋级结果。

## 8. 资源和吞吐

- 正式 v5 运行耗时：29.566 秒；
- 采样峰值 RSS 增量：487,362,560 B，约 464.8 MiB；
- 距 480 MiB 首选门禁余量：约 15.2 MiB；
- 480 MiB 首选门禁：通过；
- 512 MiB 硬门禁：通过；
- 新增参数：877；总参数：31,310；
- 候选点：445,869；保守端到端吞吐约 15,081 candidate/s；
- v5 在加载每个 fold 后立即用 71 维特征替换 57 维临时特征，避免同时长期保留两份完整候选矩阵。

## 9. 哈希与复现

最终 9 个 artifact 和 6 个代码/依赖哈希均已重新计算，零 mismatch。关键哈希：

- `result.json`：`edc781b47badfe27bf47d1c707ef057781c6c2baa97c64edd7b777cb023c50f3`
- `source_threshold_grid.json`：`c3e6275476df551f138346ca7b215c8f014dfddc41194ed5a50a62428a40b4cf`
- v5 core：`49169c9c4d8e5fa96baf9903a0d5696bd3bbb8154be75e9660ff398c89e16b70`
- v5 runner：`3fde762a13ee996f9ef27e5a66e2a481084006e02c11cca81d2ab4ecce30f27e`

独立只读复核结论为 P0=0、P1=0、P2=2，确认正式结果可作为 nonpromotable controlled-reject 交付。两个非阻断限制为：

- post-hoc fusion 没有发布独立 artifact、hash 和完整搜索表；复核只确认了给定数值的门禁算术以及 fusion 没有混入正式 v5 artifact。因此 fusion 必须继续只作为不可晋级诊断引用。
- RSS 使用 50 ms 采样，距 480 MiB 首选门禁仅约 15.2 MiB。后续只要运行环境、NumPy 或特征规模变化，就必须重新跑资源门禁，不能沿用本次结论。

此外，fold 0 未访问由静态无 target 分支、空 `TARGET_CACHE_SHA256`、结果字段和输出 artifact 共同证明；当前测试没有额外构造 runner 级 mock 去主动断言 fold0 loader 调用次数为零。这不影响本次 artifact 结论，但可作为未来测试增强项。

冻结合同：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  'Seizure_Detection/train_tusz_convnext1d_episode_ranker_mlp_source_v5.py' `
  --dry-run
```

使用新目录复现：

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  'Seizure_Detection/train_tusz_convnext1d_episode_ranker_mlp_source_v5.py' `
  --output 'output/convnext1d_episode_ranker_mlp/source_nested_v5_repro_seed43'
```

## 10. 最终判断

v5 证明轻量非线性 episode 模型能够恢复一部分短事件窗口并改善 TCP-AR/TCP-AR-A，但不能同时解决 TCP-LE 和事件级误报计数，单模型表现还略低于 v4。v4/v5 融合将误报降幅推到 19.5760%，但仍未达到冻结的 20% 目标，而且属于 post-hoc source 诊断。

因此当前最合理的工程结论是停止继续扩大 MLP/Transformer 容量，保持受控拒绝。若后续继续，应转向对剩余约 117 个门禁差额误报做 record/患者/伪迹类型归因，并设计可解释、预先冻结的少量 episode phenotype 特征；不应继续在同一 source OOF 上搜索模型权重。

本次没有提交或推送任何内容，也没有修改 README、共享入口或 v11–v16 文件。
