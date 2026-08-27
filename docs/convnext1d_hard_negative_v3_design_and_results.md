# ConvNeXt1D v3 模型原生困难负例：设计与结果

## 1. 目标与边界

本阶段验证一个单一假设：事件均衡采样已覆盖 100% 阳性 run，但 inner1 仍有大量误报，是否可由 ConvNeXt 自身在 inner-train 完整时间轴上挖掘困难负例，在不使用 XGBoost 候选门禁的前提下降低 FA/h。

固定边界：

- 数据仅为 TUSZ train；outer fold 2、诊断 inner fold 1。
- fold/patient 元数据用于隔离认证；outer-held 行、波形、预测、阈值和指标均未使用。
- 教师、采矿、学生训练都不读取 XGBoost scores、candidate bitmap、candidate time 或 TCN artifact。
- 模型结构、1 Hz decision-end 语义、事件真值、合并、因果后处理和 30 秒不应期不变。
- 两个实验均为 `promotable=false`；任何门禁失败都停止在完整 outer2 之前。

基线根因证据：事件均衡模型在 inner1 的 155,281 个负窗口中产生 18,614 个阈值级假阳性，AP 为 0.1814；其 duty≤0.10 最高灵敏度点为 sensitivity 0.86603、FA/h 47.6673、duty 0.08664。阳性覆盖已为 1,293/1,293 run，因此本阶段只改变负例，不增加 epoch、不修改模型。

## 2. 严格 train-only 采矿

冻结教师为已认证的事件均衡 ConvNeXt artifact：

- manifest SHA-256：`5cceb87078c5a95ae29f5297d226553d14b862f6e65302b3e1e5e17998b0596f`
- state SHA-256：`66df1dfacc6f663e32dbe7cd7d931255609dd33f04dcc10c7bbf384a56255e9c`
- 参数量：30,433
- 教师拟合样本：3,874 阳性 + 9,140 阴性；未来样本读取为 0

教师只扫描 541 名 inner-train 患者的 4,472 条记录，精确覆盖 2,937,276 个 1 Hz 决策。采矿规则：

1. 只允许标签为 0 的 inner-train 行。
2. 排除发作前 30 秒和结束后 60 秒，避免惩罚早期检出和发作后信号。
3. 按教师概率降序选择；相同分数按 row index 固定排序。
4. 每 record 设置上限和最小间隔，减少同一长误报段的重复样本。
5. 保留事件均衡计划的全部阳性锚点；患者与 record 边界保持不变。

采矿输出：

- teacher row SHA-256：`3f37762fca1e6f5e9ac3f92f2a8d2df57ebcf328ab45b267d9b4ed29f164f699`
- teacher probability SHA-256：`b1c1f68b2013930832db52dcf3e6a971b33bad2e9540dbb9b7417d0f01a3fcad`
- 事件保护区排除负例：68,487 行
- 可选困难负例：约 279 万行

## 3. 实验 A：随机初始化学生，60% 预算替换

配置：保持 13,014 行总训练预算、3,874 个阳性和 9,140 个负例不变；将 5,484 个随机负例替换为困难负例，保留 3,656 个 record-diverse 背景负例。学生仍从固定随机种子初始化，1 epoch、batch 4、学习率 1e-3。

困难负例中位教师分数为 0.60368，背景负例中位数为 0.13850；困难负例来自 1,422 条 record。

结果：

| 指标 | 实验 A | v2 同 inner 参考 |
|---|---:|---:|
| duty≤0.10 最高 sensitivity | 0.94737 | 0.86124 |
| 对应 FA/h | 97.1430 | 32.8292 |
| 对应 duty | 0.05980 | 0.08816 |
| 达到参考 sensitivity 时最低 FA/h | 71.8487 | 32.8292 |
| FA/h≤36.112 时最高 sensitivity | 0.65550 | 0.86124 |
| sampled RSS delta | 607,764,480 B | — |

完整阈值网格中不存在 sensitivity≥0.86124、FA/h≤36.112 且 duty≤0.10 的联合可行点。全 inner-train dense score 的 Python 聚合还使 RSS 超过 512 MiB。

产物：`output/convnext1d_end_to_end/inner1_hard_negative_ablation_v3_seed43`

- manifest SHA-256：`7b7bfc7a761f952d47c4c21deb8baa9d27d4d83f11c66f49bbdb954c80b3f508`
- decision：`controlled_stop_before_complete_outer2`

## 4. 实验 B：教师 warm-start、低学习率微调

实验 A 表明，教师困难负例对随机初始化学生并非同分布的“当前错误”，并且替换 60% 背景使背景覆盖下降。最小修正不重新扫描 EDF，而是认证并复用实验 A 的完整 train-only teacher cache，同时从同一教师 state warm-start。

配置：

- 保留全部 3,874 个阳性锚点。
- 负例预算缩至原来的 40%：1,828 个困难负例 + 1,828 个 record-diverse 背景负例。
- 困难负例每 record 最多 4 个，间隔至少 10 秒。
- 1 epoch、batch 4、学习率 3e-4、weight decay 1e-4。
- 训练初始 state SHA 必须等于冻结教师 state SHA。

困难负例中位教师分数为 0.66559，背景中位数为 0.14201；困难负例来自 763 条 record。

结果：

| 指标 | 实验 B | v2 同 inner 参考 |
|---|---:|---:|
| 冻结 threshold sensitivity | 0.80861 | 0.83732 |
| 冻结 threshold FA/h | 51.6550 | 32.5047 |
| 冻结 threshold duty | 0.58043 | 0.07865 |
| duty≤0.10 最高 sensitivity | 0.84689 | 0.86124 |
| 对应 FA/h | 86.5477 | 32.8292 |
| 达到参考冻结 sensitivity 时最低 FA/h | 86.1768 | 32.5047 |
| FA/h≤35.755 时最高 sensitivity | 0.52153 | 0.83732 |
| sampled RSS delta | 520,114,176 B | — |
| elapsed | 290.96 s | — |

资源硬门限通过，但距离 512 MiB 只剩约 16 MiB，未达到偏好的 32 MiB安全余量；模型质量四项 continuation gate 中仅 resource 通过。

产物：`output/convnext1d_end_to_end/inner1_hard_negative_finetune_ablation_v3_seed43`

- manifest SHA-256：`2166bdb3405800179c2ec27e3304ab0aff5d14e0be7ebacd1a32c31dc5ac68e0`
- decision：`controlled_stop_before_complete_outer2`

## 5. 验证与结论

- 新增测试先以缺失模块失败，最终 hard-negative 定向测试 5/5 通过。
- v1/v2/v3/hard-negative 组合回归 43/43 通过。
- 两份新 artifact 的全部文件 hash 零 mismatch。
- inner-train 轴精确 2,937,276；inner-held 轴精确 175,525。
- 所有概率有限；保存指标独立复算最大绝对误差 1.11e-16。
- 两次运行 code/source start/end 完全一致，drift=false。
- 未读取 TUSZ dev/eval、outer-held 行/波形/预测、XGBoost scores 或 TCN artifact。

最终结论保持 `controlled_reject`。模型原生困难负例确实选中了高分负例，但无论随机初始化重训还是教师对齐微调，都没有形成“灵敏度非劣且误报受控”的阈值区域。根据预设停止规则，不运行完整 v3 outer2，也不运行正式 5×4 nested OOF。

## 6. 可复现命令

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe -m pytest tests/test_tusz_convnext1d_hard_negative_v3.py -q

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_hard_negative_ablation_v3.py

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_hard_negative_finetune_ablation_v3.py
```

所有输出目录都拒绝覆盖。实验 A 的全轴 cache 只能作为 train-only 非晋级诊断输入；实验 B 也不能被解释为完整 outer 或正式 nested OOF 结果。
