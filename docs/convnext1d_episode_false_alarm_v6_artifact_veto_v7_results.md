# ConvNeXt1D v6 误报归因与 v7 因果伪迹否决结果

## 结论先行

v7 在 TUSZ train 的 source folds 1/2/3 上保留了 v4/v5 固定融合的全部
801 个已检事件，同时把误报从 34.5907 降到 34.3284 次/小时。相对冻结的
source ConvNeXt 基线 43.0104 次/小时，误报下降 20.1859%，首次越过 20%
门槛；事件灵敏度仍为 70.2632%，占空比为 0.9678%，中位延迟为 1.0303 秒。

这个结果只接受为“路线证据”，不接受为正式晋级结果。两个伪迹特征是在看过
v6 source 误报归因后确定的，虽然每个数值阈值都严格使用另外两个 source fold
拟合，但特征路线本身仍有选择偏差。fold 0、outer held、TUSZ dev/eval 均未打开。

因此有两个不同层级的结论：

- source 路线门禁：通过。
- 原任务的正式验收：继续 `controlled_reject`，等待一次真正未触碰数据上的冻结验证。

## 范围与数据边界

- 仓库：`Artifact-Seizure` 子仓库，分支 `XGBoost`。
- 数据：仅 TUSZ train；只使用 source folds 1/2/3。
- 未读取：fold 0、outer-held、TUSZ dev/eval、Transformer 概率、XGBoost 分数、TCN 产物。
- 未修改：共享入口、README、v11-v16、TCN 文件和 XGBoost 文件。
- v6/v7 都是独立文件与独立输出；未提交、未推送。

## v6r1：固定融合误报归因

固定条件没有再次搜索：

- v4/v5 logit 权重：0.48 / 0.52。
- 通知阈值：0.075773125。
- 通知长度：1 秒。
- 合并间隔：0 秒。
- 不应期：30 秒。
- 事件容差：30 秒。

旧 v6 使用了仅用于占位的 TCP-LE 子组值。它不影响当时已经失败的总体误报门禁，
但会误导子组解释。v6r1 改为从完整负窗口轴计算真实 TCP-LE 基线与候选 FPR；
旧输出保留，不覆盖、不删除。

v6r1 结果：

| 指标 | 数值 |
|---|---:|
| 事件数 / 已检事件 | 1,140 / 801 |
| 事件灵敏度 | 70.2632% |
| 误报/小时 | 34.5907 |
| 占空比 | 0.9751% |
| 中位延迟 | 1.0303 秒 |
| ≤10 秒灵敏度 | 45.6897% |
| 10–30 秒灵敏度 | 70.8696% |
| 30–60 秒灵敏度 | 72.6496% |
| >60 秒灵敏度 | 83.0303% |
| 实际报警 / 误报 / 已检 / censored | 23,842 / 22,156 / 801 / 885 |

误报证据：

- 88.06% 的误报来自完全没有癫痫事件的 record，说明主要矛盾不是事件匹配容差。
- TCP-AR 占全部误报 73.54%，TCP-LE 占 10.20%，TCP-AR-A 占 16.25%。
- 70.35% 的误报发生在此前已经出现超过 10 个候选 episode 的记录阶段；
  57.93% 发生在最近 60 秒已有至少 4 个 episode 的高负荷阶段。
- 81.08% 的误报是候选 episode 的第一次通知，继续增加 Transformer 长程上下文
  不会直接解决这个通知入口问题。
- 跨三个 source fold 一致的空间表型包括：局部导联 RMS/线长极端、导联间幅度
  不均衡、common-mode 比例异常，以及相对 30 秒历史的线长异常。
- 误报集中度高：前 10% 活跃患者贡献 63.88% 误报，前 10% 活跃 record 贡献
  44.07% 误报。这提示需要患者/record 级稳健验证，不能只看 pooled 指标。

v6r1 输出：

- `output/convnext1d_episode_ranker_mlp/fusion_false_alarm_attribution_v6r1_seed43`
- manifest SHA-256：`8b2b57f674215314c59b9ea50dbf66aa52078463898c101f4d6d88eafba508e8`

## v7：两特征严格因果伪迹否决

v7 不再训练更大的网络，也不增加 Transformer。它只允许在 v4/v5 已选择某个
candidate episode 的第一次通知后，根据当前 2 秒窗口已有特征取消该通知；它不能
创建、提前或重排通知，被取消的同一 episode 不重试。

冻结特征：

1. `log_lead_rms_max_median_2s`：单导联 RMS 相对跨导联中位数的极端上尾，针对
   局部接触伪迹、单通道饱和或强不均衡。
2. `lead2_log_line_2s`：第 3 个 Ceribell 导联当前 2 秒线长的极端上尾，针对
   高频/陡变型局部伪迹。

每个 held source fold 的阈值只取另外两个 source fold 中“已检或 censored 报警”
的最大值，使用严格大于号否决；held fold 的特征和结局不参与阈值拟合：

| held fold | 训练 folds | RMS 不均衡阈值 | lead2 线长阈值 | 关联训练报警数 |
|---:|---|---:|---:|---:|
| 1 | 2, 3 | 3.2319317 | 5.7643237 | 1,036 |
| 2 | 1, 3 | 3.0030203 | 5.6995192 | 1,052 |
| 3 | 1, 2 | 3.2319317 | 5.7643237 | 1,284 |

这是一种折隔离的数值阈值拟合，但不是特征选择层面的全新验证。v6 已经观察过三个
source fold，因此 v7 manifest 明确标记 `posthoc_feature_route=true`、
`promotable=false`。

## v7 同口径结果

| 指标 | 冻结 v4/v5 融合 | v7 伪迹否决 | 变化 |
|---|---:|---:|---:|
| 已检事件 | 801 | 801 | 0 |
| 事件灵敏度 | 70.2632% | 70.2632% | 0 pp |
| 误报/小时 | 34.5907 | 34.3284 | -0.2623 |
| 占空比 | 0.9751% | 0.9678% | -0.0073 pp |
| 中位延迟 | 1.0303 秒 | 1.0303 秒 | 0 |
| ≤10 秒灵敏度 | 45.6897% | 45.6897% | 0 pp |
| 10–30 秒灵敏度 | 70.8696% | 70.8696% | 0 pp |
| 30–60 秒灵敏度 | 72.6496% | 72.6496% | 0 pp |
| >60 秒灵敏度 | 83.0303% | 83.0303% | 0 pp |

相对冻结的 source ConvNeXt 基线：

- 基线事件灵敏度：72.1930%；v7 下降 1.9298 个百分点，处于允许的 2 个百分点内。
- 基线误报：43.0104 次/小时；v7 降低 20.1859%，超过 20% 门槛。
- TCP-LE 负窗口 FPR 降低 95.0378%，超过 30% 门槛。
- 占空比 0.9678%，低于 10% 门槛。

三个 fold 共处理 445,869 个候选行，在 episode 通知层否决 441 个脉冲。按完整
时间轴重新执行 30 秒不应期后，实际减少 168 个误报，不损失已检事件。

## 与 80 维 XGBoost / TCN 的结论边界

v7 的门禁基线是同一 source 轴上的 ConvNeXt，不是正式 80 维 XGBoost 五折结果。
现有 XGBoost 诊断候选计划的 pooled 灵敏度约为 79.24%、误报约为 39.77 次/小时，
但它覆盖的折与 v7 source 路线不同，因此只能作为方向参考，不能声称同口径胜负。
就数值方向看，v7 误报更低，但灵敏度低约 8.98 个百分点，尚不能满足“相对 80 维
XGBoost 灵敏度非劣”的原始验收目标。

TCN 文件与结果属于并发任务边界，本分支没有读取或复用。v7 `result.json` 保留了
统一字段 `metrics`、`duration_sensitivity`、`window`、`patient_distribution`、
`resource`、`gate` 和访问审计标志，可由外部汇总器直接与 TCN 同字段比较。

## 资源与确定性

- v7 没有新增神经网络参数；只产生 3 个 held fold × 2 个标量阈值。
- 继承的 v4/v5 概率生产器总参数量为 31,310；v7 不重新推理或训练它们。
- source 运行耗时：9.931 秒。
- 445,869 个候选行的端到端处理吞吐约 44,900 行/秒，包括认证、mmap 读取、
  完整时间轴评估和逐患者统计。
- 采样峰值 RSS 增量：418,893,824 B；通过 480 MiB preferred 与 512 MiB hard 门禁。
- v7 核心额外工作内存由最大 fold 的两列特征、临时数值转换和布尔掩码构成，
  保守估算低于 6 MiB；总体 RSS 主要来自既有完整时间轴和特征 mmap 评估。
- v7 manifest SHA-256：
  `2aa678c8c41a6edebfbdb29f9a70f8ee724dc8ccaece5d61bc3a2f155cfe86e4`。
- 5 个输出 artifact 与 4 个本次代码/测试哈希独立复算，零 mismatch。

逐患者分布：420 人；误报/小时中位数 25.081，P25 8.480，P75 50.708，最大
119.531。这个长尾再次说明 pooled 门禁通过不等于正式泛化通过。

## 测试与复现

先失败测试、再实现；v7 新增测试 6 项。v4-v7 相关回归共 43 项通过：

```powershell
$py = 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe'

& $py -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_episode_notification_v4.py `
  tests/test_train_tusz_convnext1d_episode_notification_source_v4.py `
  tests/test_tusz_convnext1d_episode_ranker_mlp_v5.py `
  tests/test_train_tusz_convnext1d_episode_ranker_mlp_source_v5.py `
  tests/test_tusz_convnext1d_episode_false_alarm_attribution_v6.py `
  tests/test_diagnose_tusz_convnext1d_episode_fusion_false_alarms_v6.py `
  tests/test_tusz_convnext1d_episode_artifact_veto_v7.py `
  tests/test_train_tusz_convnext1d_episode_artifact_veto_source_v7.py
```

复现到新的、不可覆盖目录：

```powershell
& $py -u Seizure_Detection/diagnose_tusz_convnext1d_episode_fusion_false_alarms_v6.py `
  --output output/convnext1d_episode_ranker_mlp/fusion_false_alarm_attribution_v6r1_repro_seed43

& $py -u Seizure_Detection/train_tusz_convnext1d_episode_artifact_veto_source_v7.py `
  --v6r1-root output/convnext1d_episode_ranker_mlp/fusion_false_alarm_attribution_v6r1_seed43 `
  --output output/convnext1d_episode_ranker_mlp/source_artifact_veto_v7_repro_seed43
```

## v7 时点的下一步与停止条件

不再继续扩大 Transformer/CNN 容量。当时证据支持的最小下一步是：冻结 v7 的两个
特征、方向和拟合规则，再在一次真正未触碰的患者折上只评估一次。如果未触碰验证
损失任何事件，或误报降幅回落到 20% 以下，则受控拒绝，不再调整阈值后重测同一折。
在获得打开该未触碰折的明确授权前，保持封存。

## v8：fold 0 一次性冻结确认

在用户明确授权后，执行了一次 TUSZ train fold 0 冻结确认。运行前已经固定：

- v4/v5 logit 融合权重 0.48 / 0.52；
- 融合阈值 0.075773125；
- v7 两个特征及严格上尾方向；
- 目标阈值只用 source folds 1/2/3 的 1,686 个关联报警拟合，结果为
  3.2319317 和 5.7643237；
- 1 秒通知、0 秒合并、30 秒不应期、30 秒事件容差；
- 三个预声明 operating point：原始 ConvNeXt 候选基线、固定融合、固定融合+v7。

fold 0 没有参与模型拟合、Platt 校准、特征选择、融合权重、阈值或后处理选择。
它只用于最后一次评估，运行结束后 `further_target_tuning_allowed=false`。

### fold 0 结果

| 指标 | ConvNeXt 基线 | 固定融合 | 固定融合 + v7 |
|---|---:|---:|---:|
| 事件数 | 362 | 362 | 362 |
| 已检事件 | 294 | 288 | 288 |
| 事件灵敏度 | 81.2155% | 79.5580% | 79.5580% |
| 误报数 | 10,519 | 9,810 | 9,739 |
| 误报/小时 | 52.9939 | 49.4220 | 49.0644 |
| 占空比 | 15.6663% | 1.3889% | 1.3789% |
| 中位延迟 | -1.7573 秒 | 0.9248 秒 | 0.9248 秒 |
| ≤10 秒灵敏度 | 62.5000% | 50.0000% | 50.0000% |
| 10–30 秒灵敏度 | 78.7611% | 78.7611% | 78.7611% |
| 30–60 秒灵敏度 | 76.0870% | 76.0870% | 76.0870% |
| >60 秒灵敏度 | 89.3617% | 86.5248% | 86.5248% |

v7 的增量效果在未触碰 fold 上复现：它取消 227 个 episode 通知脉冲，完整重算
不应期后减少 71 个误报，即误报下降 0.3577 次/小时，并且不损失固定融合已经检测
到的 288 个事件。说明两特征伪迹否决本身具有可迁移性，但作用量很小。

正式 operating gate 仍失败：

- 相对同折 ConvNeXt 基线，最终误报只下降 7.4152%，低于 20% 门槛；
- 灵敏度下降 1.6575 个百分点，通过 2 个百分点非劣门槛；
- TCP-LE 负窗口 FPR 下降 98.4250%，通过 30% 门槛；
- 占空比 1.3789%，通过 10% 门槛；
- 资源门禁通过。

因此 v8 决策为
`controlled_reject_untouched_fold0_confirmation_failed_v8`。失败原因是固定融合在
fold 0 的总体误报控制没有泛化，而不是 v7 删除了真事件。fold 0 已经消费，禁止再
根据该结果调整规则后重跑。

fold 0 的逐患者误报/小时中位数为 39.461，P25 为 8.472，P75 为 61.567，最大
110.669，显示误报仍是广泛且明显的患者长尾问题，不能靠少量极端伪迹规则解决。

### v8 资源、测试和审计

- 目标候选行：206,907。
- 总运行时间：14.254 秒。
- 采样峰值 RSS 增量：420,442,112 B；480 MiB preferred 和 512 MiB hard 均通过。
- v4-v8 相关回归：49 项通过。
- 13 个输出 artifact 与 4 个本次代码/测试哈希复算：零 mismatch。
- v8 manifest SHA-256：
  `e2704f0c25a2c0f3799633f2f4d797527c0127b436b76478d2f9c70e611cc419`。
- 输出目录：
  `output/convnext1d_episode_ranker_mlp/target_fold0_artifact_veto_confirmation_v8_seed43`。
- 未读取 outer-held、TUSZ dev/eval、Transformer 概率、XGBoost 分数或 TCN 产物。

v8 后的停止结论：不继续优化 v7 阈值，不在 fold 0 做误报归因后回测，也不恢复
Transformer 扩容。若将来启动新一轮，应把 v7 规则作为预注册固定组件，在新的完整
patient-level nested OOF 中重新训练基础 ConvNeXt 的负样本/候选抑制目标；当前 v4-v8
链路不再晋级。
