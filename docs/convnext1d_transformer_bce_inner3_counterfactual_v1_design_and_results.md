# ConvNeXt1D + Transformer：inner3 BCE 同 cohort 反事实 v1

## 状态与用途

- 当前状态：正式运行与只读验收完成，artifact 已原子发布。
- 数据范围：仅 TUSZ train，outer2/inner3。
- 用途：在与 gamma2 focal 完全相同的 inner3 held cohort 上恢复原加权 BCE，隔离训练目标的影响。
- 统计地位：post-hoc diagnostic only。inner3 held 已在 focal 运行中评估过，因此无论结果好坏都永久不可晋级，也不得用于阈值、融合或模型权重选择。

## 唯一数值变量

| 项目 | focal 参考 | 本反事实 |
|---|---|---|
| 训练目标 | weighted focal，gamma=2 | 原加权 BCE |
| inner route | outer2/inner3 | 相同 |
| 训练患者 | 541 | 相同 |
| held 患者/records/rows | 19 / 426 / 239,779 | 相同 |
| 训练采样 | 12,346（3,398 positive / 8,948 negative） | 相同 |
| 架构/参数量 | ConvNeXt 30,433 + Transformer 74,689 | 相同 |
| seed | 43 | 相同 |
| 融合 | maximum | 相同 |
| 阈值 | 0.40237473249435424 | 相同 |
| 告警 | merge 0 秒，refractory 30 秒 | 相同 |

BCE 审计包装只调用原训练函数并给返回证据增加 objective/schema 字段，不修改 loss、batch、优化器、学习率、权重衰减或样本顺序。

## 冻结指纹

- fold manifest：`313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083`
- focal reference manifest：`3aa668de28088e10684ce3a43a2c1d4a5c61ac5ff9000709bf09fb82a9fce640`
- held row：`a4881823d34601bd02cb10cad4d4d3871797b3bab8e6b2fdf3aaa0d36eb0827f`
- sample row：`104e04fcd15b5ee1823562a5a6b3255d5ca4db7b2ff1f430f516ad7cc9f42444`
- sample weight：`df4392eab4150d312a9bc31944b101987bf9b52163fd07171202be8b58840c14`

## 隔离与门禁

- 不使用候选门禁，不读取 XGBoost 或 TCN。
- 不读取 outer-held 波形、分数或真值。
- 不读取 TUSZ dev/eval。
- 事件真值仅在两个模型全部评分后释放。
- 阈值只评估一次，不搜索。
- 性能参考门禁保持不变：事件灵敏度 ≥0.86124、误报/小时 ≤32.8292、占空比 ≤0.10。
- RSS 增量优选上限 480 MiB、硬上限 512 MiB。
- 即使性能门禁通过，post-hoc 状态仍禁止晋级。

## 验证

- 新 BCE counterfactual 测试：4 项通过。
- BCE + focal 相关组合回归：14 项通过。
- 干运行契约：通过；唯一变化为训练目标，post-hoc 和禁止访问标志均冻结。

## 可复现命令

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider tests/test_tusz_convnext1d_transformer_bce_inner3_counterfactual_v1.py

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m Seizure_Detection.train_tusz_convnext1d_transformer_bce_inner3_counterfactual_v1 --dry-run-contract

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_bce_inner3_counterfactual_v1
```

## 正式结果

发布目录：

`output/convnext1d_transformer/outer2_inner3_maximum_bce_counterfactual_v1_seed43`

### BCE 固定阈值结果

| 指标 | 结果 | 门禁 | 判定 |
|---|---:|---:|---|
| 事件灵敏度 | 0.403794（149/369） | ≥0.86124 | 失败 |
| 误报/小时 | 25.553260（1,532 次） | ≤32.8292 | 通过 |
| 占空比 | 0.017899 | ≤0.10 | 通过 |
| 中位事件延迟 | 10.0111 秒 | 报告项 | — |
| 窗口灵敏度 | 0.138996 | 报告项 | — |
| 窗口特异度 | 0.949306 | 报告项 | — |
| 窗口精确率 | 0.233163 | 报告项 | — |
| 窗口 F1 | 0.174166 | 报告项 | — |
| ROC AUC | 0.752103 | 报告项 | — |
| Average Precision | 0.215561 | 报告项 | — |
| Brier score | 0.111324 | 报告项 | — |

性能门禁仍为失败，因为事件灵敏度不足。并且本实验是已复用 inner3 held 的 post-hoc 诊断，即使门禁全部通过也不能晋级。

### 事件时长分层

| 时长 | 灵敏度 | 中位延迟 |
|---|---:|---:|
| ≤10 秒 | 0.089552 | -7.9337 秒 |
| 10–30 秒 | 0.233577 | 9.9961 秒 |
| 30–60 秒 | 0.474576 | 0.3636 秒 |
| >60 秒 | 0.839623 | 12.0000 秒 |

BCE 对 ≤30 秒短事件召回明显不足；≤10 秒漏检 61/67，10–30 秒漏检 105/137。

### 同 cohort BCE vs focal gamma2

两次运行使用相同 patient、record、row、sample、模型结构、seed、maximum 融合、阈值和告警配置。两边 Transformer 与 ConvNeXt 的 held row SHA-256 都是：

`a4881823d34601bd02cb10cad4d4d3871797b3bab8e6b2fdf3aaa0d36eb0827f`

| 指标 | BCE | focal gamma2 | focal − BCE |
|---|---:|---:|---:|
| 事件灵敏度 | 0.403794 | 0.766938 | +0.363144 |
| 误报/小时 | 25.553260 | 91.421290 | +65.868030 |
| 占空比 | 0.017899 | 0.167530 | +0.149631 |
| ≤10 秒灵敏度 | 0.089552 | 0.611940 | +0.522388 |
| 10–30 秒灵敏度 | 0.233577 | 0.832117 | +0.598540 |
| 30–60 秒灵敏度 | 0.474576 | 0.864407 | +0.389831 |
| >60 秒灵敏度 | 0.839623 | 0.933962 | +0.094340 |
| ROC AUC | 0.752103 | 0.702757 | -0.049346 |
| Average Precision | 0.215561 | 0.205220 | -0.010341 |
| Brier score | 0.111324 | 0.180700 | +0.069376（越低越好） |

gamma2 focal 大幅抬高固定阈值处的召回，同时破坏误报控制。BCE 的 ROC AUC、AP 和 Brier 均更好，说明 focal 的主要作用是改变输出尺度/校准并降低整体排序质量，而不是产生更优的可分性。

逐患者配对结果同样显示该变化具有普遍性：focal−BCE 的占空比增量中位数为 +0.14414，误报/小时增量中位数为 +55.46513。BCE 逐患者误报/小时中位数为 25.51858，占空比中位数为 0.01423。

### 资源与运行时

- 参数量：105,122。
- RSS 相对起点峰值：429,768,704 bytes（409.86 MiB），480 MiB 优选门禁与 512 MiB 硬门禁均通过。
- 总运行时：2,039.74 秒（约 34.00 分钟）。
- Transformer 训练：258.31 秒；评分：1,421.24 秒；168.71 decisions/s；未复用 checkpoint。
- ConvNeXt 训练：239.30 秒；评分：105.74 秒；2,267.54 decisions/s。
- 固定阈值评估：0.55 秒。

### 审计与 artifact

- 两个模型训练审计均记录 `training_objective=weighted_binary_cross_entropy_with_logits_v1`。
- 两个模型均训练 12,346 行，阳性 3,398、阴性 8,948，sample source 指纹一致。
- 两模型 `future_samples_read=0`。
- outer-held、XGBoost、TCN、TUSZ dev/eval 均未访问。
- 阈值只评估一次；事件真值在两模型完成评分后才加载。
- manifest SHA-256：`92903880b6bfc0780082b1a7915d0aea1c0a16bbd813d7bcdbf834ebbe84b5a5`
- result SHA-256：`f6cb577cd16fa73afff4a1714027dd6a5eea69359a4d1dc1a48d134430962809`
- comparison result SHA-256：`ce6884807628d06ebde736504b7ba2db63713e39d3986de110baeafbdea173eb`
- manifest 中 8 个 artifact 全部复算，0 mismatch；正式 stderr 为 0 bytes。

### 诊断结论

结论仍为 `controlled_reject`。原 BCE 提供了可接受的误报控制，但短事件召回严重不足；gamma2 focal 虽然改善短事件召回，却将概率尺度和误报推到不可接受范围，同时排序指标反而下降。

因此不应直接晋级 gamma2，也不应在已复用的 inner3 held 上搜索新阈值。下一轮若继续，只能作为 post-hoc 机制诊断：优先验证更温和的 gamma 或严格 train-OOF 学习的校准方法；任何正式结论都需要重新预注册并使用未见过的评估分区。
