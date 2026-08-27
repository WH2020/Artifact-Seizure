# 纯 ConvNeXt1D v3 结果：可信流式门禁与受控停止

## 1. 最终结论

结论为 `controlled_reject / controlled_stop_before_complete_outer2`。

v3 已解决 v2 的两个工程门禁：fallback 来源现在由完整 train-only manifest 认证，dense scoring 不再复制完整 record，最长记录基准的 RSS 增量从 v2 正式运行的 545 MiB 降到约 23.8 MiB。失败证据也能同期绑定启动代码、固定数据和 trusted manifest。

但模型质量没有达到继续运行完整 outer2 的预先门槛：

- 两 epoch + 有界 shuffle 在同一 inner1 上的高灵敏度 Pareto 前沿弱于 v2。
- 事件均衡采样将训练事件覆盖率从 72.0% 提升到 100%，最高灵敏度略升，但 FA/h 明显恶化。
- 随后执行的两种纯 ConvNeXt 模型原生困难负例方案也失败：随机初始化学生在参考灵敏度下最低 FA/h 为 71.85 且资源超限；教师 warm-start 微调的冻结结果为 sensitivity 0.80861、FA/h 51.66、duty 0.58043。
- 因此没有启动新的四-inner OOF + outer-final，也没有启动正式 5×4 nested OOF。

这不是“XGBoost 候选门禁失败”。当前模型分支完全不使用 XGBoost 候选、record filter 或 candidate time；停止原因是纯 ConvNeXt 自身在同 inner train-only 对照中没有同时改善灵敏度和误报控制。

## 2. 数据与隔离

- 仓库：`Artifact-Seizure` 子仓库，分支 `XGBoost`。
- 数据：仅 TUSZ train。
- outer：2；诊断 inner：1。
- inner-held：19 名患者、175,525 个完整 1 Hz timeline rows。
- outer-held：fold/patient 元数据和完整 train timeline store 为隔离校验而认证；outer-held 行没有进入采样、波形读取、评分、阈值或指标。产物中的 `outer_held_accessed=false` 应按“outer-held rows/predictions not used”解释，不代表连 partition 元数据都未读取。
- TUSZ dev/eval：未访问。
- XGBoost scores：两次 v3 ablation 均未访问；v2 同 inner 概率只在 v3 预测和阈值完成后作事后参考。
- TCN：未访问、未修改。
- 未修改 v1/v2、README、共享入口或 v11–v16；未提交、未推送。

## 3. 可信 streaming source

### 完整 fallback 构建

| 项目 | 结果 |
|---|---:|
| trusted fallback records | 775 / 775 |
| raw bytes | 680,328,000 |
| build elapsed | 451.12 s |
| manifest SHA-256 | `5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945` |
| EDF/cache/signal mismatch | 0 |
| build code drift | 0 |
| scope | `complete_official_train_fallback` |

每条记录绑定 EDF SHA、v2 bundle SHA、causal 50 Hz signal SHA、raw SHA、identity、lead mask 和精确样本数。清单加载时复算全部 775 个 raw SHA；每次 slice 再检查 identity 与文件状态。

### 最长记录资源基准

对 fallback record 3987、1,800 秒 EEG：

| 项目 | 结果 |
|---|---:|
| 参数量 | 30,433 |
| 参数字节 | 121,732 B |
| 决策数 | 1,800 |
| scoring elapsed | 0.84193 s |
| dense decisions/s | 2,137.94 |
| EEG realtime multiple | 2,137.94× |
| 最大 source request | 4,583 samples / 146,656 B |
| sampled RSS delta | 24,997,888 B（约 23.8 MiB） |
| whole-record reads | 0 |
| future dependency samples | 0 |

纯端到端分支没有 candidate throughput；同口径工程指标是 dense 1 Hz decisions/s。候选吞吐在本方案中标记为 N/A，而不是用 XGBoost 候选数替代。

## 4. 受控 inner1 消融

### 4.1 训练充分度 / 有界 shuffle

配置保持同一 30,433 参数模型和 v2 采样计划，仅改为 2 epochs、batch 8、256 行有界 shuffle。

| 指标 | v3 | v2 同 inner 参考 |
|---|---:|---:|
| duty≤0.10 下最高 event sensitivity | 0.84211 | 0.86124 |
| 该点 FA/h | 35.8200 | 32.8292 |
| 该点 duty | 0.09489 | 0.08816 |
| ≥0.80 冻结阈值 | 0.435 | 0.355 |
| 冻结 event sensitivity | 0.80383 | 0.83732 |
| 冻结 FA/h | 30.3021 | 32.5047 |
| 冻结 duty | 0.06278 | 0.07865 |
| sampled RSS delta | 404,107,264 B | v2 正式峰值 571,473,920 B |
| elapsed | 682.70 s | — |

v3 在保守阈值下误报更少，但高灵敏度 Pareto 前沿被 v2 支配，因此停止。

冻结阈值时长分层：

| 时长 | v3 sensitivity | v2 sensitivity |
|---|---:|---:|
| ≤10 s | 0.5000 | 0.5000 |
| 10–30 s | 0.7879 | 0.7273 |
| 30–60 s | 0.8000 | 0.8333 |
| >60 s | 0.8214 | 0.8929 |

### 4.2 事件均衡采样

v2 inner1 训练计划只覆盖 931/1,293 个阳性事件段：

| 时长 | v2 训练事件覆盖率 |
|---|---:|
| ≤10 s | 49.64% |
| 10–30 s | 58.18% |
| 30–60 s | 83.52% |
| >60 s | 93.24% |
| pooled | 72.00% |

v3 为每个阳性 run 选择最多三个均匀 causal endpoint，用 3,874 个阳性样本覆盖 1,293/1,293 个 run；阳性数量与 v2 的 3,942 同量级，总训练行反而从 15,494 降至 13,014。训练仍为 v2 的 1 epoch、batch 4。

| 指标 | event-balanced v3 | v2 同 inner 参考 |
|---|---:|---:|
| duty≤0.10 下最高 event sensitivity | 0.86603 | 0.86124 |
| 该点 FA/h | 47.6673 | 32.8292 |
| 该点 duty | 0.08664 | 0.08816 |
| ≥0.80 冻结 event sensitivity | 0.80383 | 0.83732 |
| 冻结 FA/h | 39.1122 | 32.5047 |
| 冻结 duty | 0.05427 | 0.07865 |
| sampled RSS delta | 407,011,328 B | v2 正式峰值 571,473,920 B |
| elapsed | 396.05 s | — |

事件均衡使最高灵敏度增加 0.00478，但该点 FA/h 增加 45.2%，超过预先允许的 10% 恶化，故停止。冻结阈值下 ≤10 秒仍为 0.50，不能据此声称短事件问题已解决。

## 5. 原始 v2 outer2 同口径结论

v3 没有产生新的 outer-held 指标，因此正式模型质量结论仍来自已认证的 v2 train-only outer2：

| 指标 | pure ConvNeXt v2 | 80D XGBoost，同 decision-end 语义 |
|---|---:|---:|
| event sensitivity | 0.77346 | 0.93851 |
| FA/h | 38.1384 | 64.7937 |
| duty | 0.12810 | 0.03990 |
| median latency | 1.048 s | -2.152 s |
| FA/h reduction vs XGB | 41.14% | — |

误报下降目标通过，但灵敏度非劣目标失败；v3 两次 inner 消融没有提供足够证据重新运行 outer-held。

## 6. 测试与独立复算

- v3 TDD：最初因缺少 v3 模块而红；最终 8 项 v3 定向测试通过。
- v1/v2/v3/hard-negative 组合回归：43/43 通过。
- 覆盖：shape、未来扰动、missing-lead mask、患者/record 隔离、record 边界、确定性、阈值冻结、采样、resource、manifest/raw 篡改、失败同期哈希、stream/full 等价、事件 run 100% 覆盖。
- 775 条 manifest 可完整重新认证。
- 两个 ablation artifact hash mismatch：0。
- 两个 ablation 行轴：精确 175,525；概率全部有限。
- 代码/数据启动与结束哈希：完全一致；drift false。
- 从保存概率重新计算事件指标：最大绝对误差 `1.39e-17`。

Artifact manifest：

- 训练充分度 ablation：`04bc76d1eb63ed9df646438ccf5f5496894130fe64ff00d21db54016e7738d13`
- 事件均衡 ablation：`5cceb87078c5a95ae29f5297d226553d14b862f6e65302b3e1e5e17998b0596f`

## 7. 验收矩阵

| 门禁 | 状态 | 说明 |
|---|---|---|
| 严格因果 / 无未来样本 | 通过 | stream/full 等价，future dependency 0 |
| train-only / 患者与 record 隔离 | 通过 | 仅认证 outer-fold 隔离元数据；outer-held 行/波形/预测、dev、eval 均未访问 |
| 不使用 XGBoost 候选门禁 | 通过 | candidate gate、record filter、candidate time 均未使用 |
| fallback 来源认证 | 通过 | 775 条 EDF/cache/signal/raw 四重绑定 |
| 参数量与流式资源 | 通过 | 30,433 参数；最长记录 RSS delta 23.8 MiB |
| 训练 RSS ≤512 MiB | 通过 | 两次 ablation 分别约 385.4/388.2 MiB delta |
| inner 改进门禁 | 失败 | shuffle Pareto 退化；事件采样 FA/h 恶化 45.2%；两种模型原生困难负例均无联合可行阈值 |
| 相对 80D XGBoost 灵敏度非劣 | 失败 | 最近 outer2 仍为 0.77346 vs 0.93851 |
| FA/h 至少下降 20% | 通过（v2 outer2） | 下降 41.14% |
| 正式 nested OOF | 未运行 | 前置门禁失败，按要求受控拒绝 |

## 8. 可复现命令

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe -m pytest tests/test_tusz_convnext1d_end_to_end.py tests/test_tusz_convnext1d_end_to_end_v2.py tests/test_tusz_convnext1d_end_to_end_signal_cache_v2.py tests/test_run_tusz_convnext1d_end_to_end_single_fold_v2.py tests/test_tusz_convnext1d_end_to_end_v3.py -q

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/prepare_tusz_convnext1d_streaming_fallback_v3.py --output-dir output/convnext1d_end_to_end/train_streaming_fallback_v3_seed42

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/benchmark_tusz_convnext1d_end_to_end_streaming_v3.py output/convnext1d_end_to_end/train_streaming_fallback_v3_seed42/trusted_manifest.json --expected-manifest-sha256 5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945 --record-code 3987

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_inner_ablation_v3.py

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_event_sampling_ablation_v3.py
```

所有正式目标拒绝覆盖；重新运行时必须使用新的输出目录。不得把 smoke 或 single-inner artifact 晋升为正式模型结论。

## 9. 建议的后续路线

事件覆盖与模型原生困难负例已经联合验证，但随机初始化重训和教师 warm-start 微调都没有形成可用阈值区间。因此不建议继续调困难负例比例、追加 epoch 或直接运行完整 outer2。若以后继续纯 ConvNeXt，应先提出新的训练目标/校准假设，并使用多个未参与当前调参的 train-only inner split 做前置验证；不能继续在同一 inner1 上反复选超参数，也不能改用 XGBoost 候选门禁绕过失败。

在未完成该联合采样前，最终接受结论保持 `controlled_reject`。

## 10. 独立复核与剩余证据限制

独立只读复核未发现 P0/P1，确认 775/775 raw、两个 ablation 行轴、artifact hash、停止逻辑、train-only 患者隔离和资源数据均可复算。保留两项 P2：

1. 两个已发布 result 的 `outer_held_accessed=false` 字段命名过宽；实际含义已在第 2 节澄清。未发现 outer-held 行、波形、预测或指标参与计算。
2. fallback build 的同期 `code_sha256_at_start/end` 只覆盖五份直接实现，没有把 `convnext1d_end_to_end.py` timeline loader 及 EDF reader 的全部传递依赖加入构建证据。当前这些文件与 v2 冻结哈希一致，且 775 条原 EDF、v2 cache、signal、raw 已完整复核为零 mismatch，但“构建全过程的完整传递代码闭包”不能仅由该 build evidence 独立证明。按提速要求没有重复构建；后续若重建正式 source，应扩充 code path closure 后发布新版本，不能覆盖当前 manifest。

## 11. 模型原生困难负例续验

完整设计、两次实验配置、资源数据和阈值网格结论见 `docs/convnext1d_hard_negative_v3_design_and_results.md`。

- fresh student：5,484/9,140 负例替换为教师高分负例；duty≤0.10 最高 sensitivity 0.94737，但 FA/h 97.1430；RSS delta 607,764,480 B，受控停止。
- teacher warm-start：3,874 阳性 + 1,828 困难负例 + 1,828 背景负例，学习率 3e-4；冻结 sensitivity 0.80861、FA/h 51.6550、duty 0.58043；RSS delta 520,114,176 B，受控停止。
- 两份 artifact hash 零 mismatch，inner-train/inner-held 行轴分别精确 2,937,276/175,525，指标复算误差不超过 1.11e-16。
- manifest SHA-256：fresh `7b7bfc7a761f952d47c4c21deb8baa9d27d4d83f11c66f49bbdb954c80b3f508`；warm-start `2166bdb3405800179c2ec27e3304ab0aff5d14e0be7ebacd1a32c31dc5ac68e0`。
