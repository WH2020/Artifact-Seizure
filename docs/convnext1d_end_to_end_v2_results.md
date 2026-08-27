# 纯 1D ConvNeXt v2：严格因果 outer-2 诊断结果

## 1. 最终结论

本方案已按“不用 XGBoost 作为候选门禁”执行完成。ConvNeXt 在完整 TUSZ train 时间线上独立采样、训练和密集评分；启动时只核对预期 XGBoost manifest 的固定哈希，XGBoost score/row/metrics 在 ConvNeXt outer-held 评分完成后才载入，用作同一事件真值、后处理和决策可用时刻下的 80 维基线。

outer-2 单折结论为 `controlled_reject`，不运行正式 5×4 nested OOF：

- inner OOF 最大事件灵敏度为 `0.783622`，低于冻结门禁 `0.80`；阈值 `0.34` 只能作为不可晋级诊断阈值。
- outer-held 事件灵敏度为 `0.773463`，低于 XGBoost 的 `0.938511`，非劣失败。
- 误报从 `64.7937/h` 降到 `38.1384/h`，下降 `41.14%`，通过至少下降 20% 的目标。
- 占空比从 `3.99%` 升到 `12.81%`，虽不是原始硬门禁，但临床负担明显变差。
- 峰值 RSS 增量为 `571,473,920 B`（545 MiB），超过 512 MiB 门限 `34,603,008 B`（33 MiB），资源门禁失败。

正式诊断产物：

- `output/convnext1d_end_to_end/single_fold_outer2_diagnostic_v2_seed42/`
- manifest SHA-256：`27d8cb55ee864277173cdd899df4d8567eb5e744bebcf7af080cabd2acfb6b3f`
- schema：`convnext1d_end_to_end_single_fold_artifact_v2`
- 统一结果 schema：`unified_confirmation_result_v1`

## 2. v2 修正内容

v1 的模型主体保留不变，v2 修复独立复核发现的四项证据问题：

1. 不再按 XGBoost candidate-derived packed record union 过滤训练计划。五个训练阶段共采样 `71,932` 行，全部保留，保留率 `100%`。
2. 每个训练端点读取 `required_left_context_samples + 1 = 1,584` 个样本，与密集推理的分析感受野一致。
3. 第 `s` 秒窗口的输出只能从 `s + 1` 秒开始报警；record 末端严格裁剪，零长度报警丢弃。
4. 产物绑定 runner、模型、v2 核心、缓存、packed loader、EDF reader、metrics、postprocessing 及运行环境版本；运行结束复核源码与固定来源漂移。

XGBoost 的角色严格限定为：

```text
完整 train 时间线标签 + EEG
        │
        ├─ 4-inner OOF ── train-only 阈值冻结
        │
        └─ outer-final ── outer2 held 全时间线评分
                              │
                              └─ 完成后才载入 XGBoost outer2 分数作对照
```

未读取 TUSZ dev/eval 或历史 dev/eval 指标；未访问并行 TCN 实现；未修改 README、共享入口和 v11–v16；未提交或推送。

## 3. 模型、数据和资源设计

| 项目 | 值 |
|---|---:|
| 输入 | Ceribell 式 8 导联 EEG + lead mask |
| 采样率 | 50 Hz |
| 决策率 | 1 Hz |
| 局部分支 | 2 秒、5 秒 |
| 历史上下文 | 30 秒聚合；精确分析输入 1,584 samples |
| ConvNeXt block | causal depthwise Conv1d + LayerNorm + pointwise expansion + GELU + residual |
| 宽度 / depths | 24 / 2+2+2 |
| 参数量 | 30,433 |
| 参数内存 | 121,732 B（FP32） |
| 激活内存保守上界 | 10,881,592 B |
| 300 秒 dense smoke | 343.17× realtime，约 343 个 1 Hz 决策/s |
| dense chunk | 60 秒，带完整左重叠 |
| 训练 | 1 epoch，batch 4，AdamW |

波形来源覆盖全部 `5,057 records / 579 patients`：`4,282` 条使用只读 packed shards，其余 `775` 条使用按 record 原子发布的持久 EDF fallback cache。最终 fallback cache 为 `682,198,636 B`，避免四个 inner 和 outer-final 重复转换同一 EDF。packed 数据只作为字节缓存，不决定训练 record 或时间点。

## 4. 数据隔离与阈值冻结

- 来源仅为 TUSZ train。
- outer fold 固定为 2；患者不跨 outer/inner 分区。
- 四个 inner OOF 精确覆盖 outer-training 的 `3,112,801` 行，无重复、无遗漏、无 outer-held 行。
- outer-held 为 `19 patients / 262 records / 165,643 seconds`。
- 事件真值、0 秒事件合并、1/1 vote、1 秒最短报警、0 秒 alarm merge、30 秒 refractory、30 秒 early tolerance 与基线共用。
- 阈值扫描使用 `0.005` 固定步长加 101 个概率分位点，共 302 个候选，只访问 inner OOF。

阈值结果：

| 阈值 | inner OOF 灵敏度 | 误报/h | 占空比 | 结论 |
|---:|---:|---:|---:|---|
| 0.34 | 0.783622 | 45.479585 | 0.091013 | 未达到 0.80，诊断降级 |

原始运行在该门禁处受控停止，失败证据保留在：

`output/convnext1d_end_to_end/single_fold_outer2_diagnostic_v2_seed42.FAILED-bde7d4d4a6334ff692cc4fe62aae877e/`

续跑只读复用了四折 OOF；逐折复核行轴、概率、训练样本数、1,584 点上下文和 audit 中声明的无未来读取。首次运行的资源失败峰值被带入最终门禁，没有因新进程而重置。失败停止后立即记录了当时的源码哈希，但 FAILED 产物本身没有在失败时绑定这些哈希，因此这属于事后 provenance，不能称为完全认证恢复。

## 5. outer-2 同口径结果

### 5.1 事件级和验收

| 指标 | XGBoost 80D | ConvNeXt v2 | 差异/判定 |
|---|---:|---:|---|
| 事件灵敏度 | 0.938511 | 0.773463 | -0.165049，非劣失败 |
| 检出/总事件 | 290/309 | 239/309 | 少检出 51 个 |
| 误报/h | 64.793656 | 38.138367 | 下降 41.14%，通过 |
| false alarms | 2,494 | 1,468 | -1,026 |
| 占空比 | 0.039899 | 0.128102 | +0.088203 |
| 中位延迟 | -2.15155 s | 1.04800 s | ConvNeXt 更晚 3.20 s |
| RSS 增量 | 本进程不重测 | 571,473,920 B | 超 512 MiB 33 MiB，失败 |

XGBoost 使用既有 train-only OOF 冻结配置，但在 v2 中重新按 `window_end_available_time_no_backfill` 口径计算；它不参与 ConvNeXt 训练、阈值或候选生成。

### 5.2 事件时长分层

| 时长 | 事件数 | XGBoost 灵敏度 | ConvNeXt v2 灵敏度 | 差异 |
|---|---:|---:|---:|---:|
| ≤10 秒 | 25 | 0.880000 | 0.840000 | -0.040000 |
| 10–30 秒 | 105 | 0.942857 | 0.619048 | -0.323810 |
| 30–60 秒 | 62 | 0.967742 | 0.806452 | -0.161290 |
| >60 秒 | 117 | 0.982906 | 0.948718 | -0.034188 |

≤10 秒和 >60 秒差距相对较小，主要退化集中在 10–30 秒事件；因此当前模型不是单纯“短事件完全失效”，而是中短事件的持续覆盖和告警形态不足。

### 5.3 窗口与概率指标

| 指标 | XGBoost | ConvNeXt v2 |
|---|---:|---:|
| window sensitivity | 0.520183 | 0.677032 |
| precision | 0.321641 | 0.376195 |
| specificity | 0.785618 | 0.780624 |
| F1 | 0.397500 | 0.483649 |
| ROC AUC | 0.743292 | 0.794903 |
| average precision | 0.356679 | 0.434040 |
| Brier score | 0.170221 | 0.125057 |

窗口判别优于 XGBoost，但事件灵敏度仍更差，进一步说明主要问题位于事件级训练目标、连续报警形态和 refractory 交互，而不是窗口概率完全不可分。

### 5.4 逐患者分布

| 指标 | min | Q1 | median | Q3 | max |
|---|---:|---:|---:|---:|---:|
| 事件灵敏度 | 0.0000 | 0.8091 | 1.0000 | 1.0000 | 1.0000 |
| 误报/h | 0.0000 | 13.3037 | 25.8698 | 48.6648 | 65.3355 |
| 占空比 | 0.0001 | 0.0479 | 0.1401 | 0.2440 | 0.9111 |
| 中位延迟（18 名有限值） | -11.0764 s | -2.6700 s | 1.0000 s | 2.3750 s | 67.9782 s |

完整逐患者结果保存在 `result.json -> convnext1d_metrics_full.per_patient`。其中一个患者灵敏度为 0，两个患者的中位延迟超过 60 秒，且一个患者占空比达到 91.11%，显示患者间稳定性仍不足。

## 6. TDD、运行和复核证据

相关回归：`30 passed in 9.99s`，覆盖：

- shape、严格因果性和未来扰动不影响过去输出；
- 完整/分块密集评分等价；
- patient/record 隔离和序列边界；
- 缺导联 mask、有效前缀 mask 和确定性；
- 完整训练 sample plan，不存在 record filter API；
- 精确 1,584 点训练上下文与完整 record 同端点 logit 一致；
- 决策结束时刻报警、record 末端裁剪和零长度丢弃；
- train-only 阈值冻结、诊断 fallback 和 outer-held 禁入；
- 持久 EDF cache 的原子写入、身份/shape/dtype/hash 校验；
- 恢复运行保留首次资源失败峰值；
- 参数量、激活内存和资源上限。

发布后独立复核：

- 所有声明的 artifact SHA-256：0 mismatch；
- 当前 code SHA-256：0 mismatch；
- 固定 train-only source SHA-256：0 mismatch；
- 四 inner OOF：精确 `3,112,801` 行；
- outer 事件灵敏度、误报/h、占空比和中位延迟复算绝对差：全部 0；
- 冻结阈值行和 OOF provenance SHA-256：一致。

运行环境：Python 3.11.9、PyTorch 2.13.0+cpu、NumPy 1.26.4、SciPy 1.17.1、pyedflib 0.1.42、CPU 8 torch threads、deterministic algorithms 开启、`PYTHONHASHSEED=42`。完整 inner 首跑加恢复运行记录耗时 `5,830.58 s`（97.18 分钟）；恢复阶段 `1,079.02 s`（17.98 分钟）。

## 7. 可复现命令

在子仓库根目录执行：

```powershell
$py = 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe'
$env:PYTHONHASHSEED = '42'

& $py -m pytest -q `
  tests/test_tusz_convnext1d_end_to_end.py `
  tests/test_tusz_convnext1d_end_to_end_v2.py `
  tests/test_tusz_convnext1d_end_to_end_signal_cache_v2.py `
  tests/test_run_tusz_convnext1d_end_to_end_single_fold_v2.py

# 从头运行；必须给一个不存在的新输出目录。
& $py -u Seizure_Detection/run_tusz_convnext1d_end_to_end_single_fold_v2.py `
  --output-dir output/convnext1d_end_to_end/single_fold_outer2_diagnostic_v2_repro_seed42

# 当前发布产物使用的受控恢复命令；不会修改或删除 FAILED 证据。
& $py -u Seizure_Detection/run_tusz_convnext1d_end_to_end_single_fold_v2.py `
  --resume-inner-oof-dir output/convnext1d_end_to_end/single_fold_outer2_diagnostic_v2_seed42.FAILED-bde7d4d4a6334ff692cc4fe62aae877e
```

runner 拒绝覆盖已有输出。当前正式诊断目录已经存在，复跑必须指定新目录。

## 8. 下一步建议

不建议直接取消门禁并运行完整 5×4 nested OOF。当前失败同时发生在 inner 灵敏度、outer 非劣和 RAM 三处，扩大计算不会解决根因。建议按以下顺序继续：

1. 先建立预冻结的 fallback bundle/EDF manifest；cache hit 必须与可信 EDF 或可信 bundle 哈希比对。失败产物也必须在写出时绑定当时的 code/source hashes，禁止事后声明替代同期绑定。
2. 将 dense scoring 改为从 signal source 分块读取，避免 `read_record()` 对长 EDF 的整 record 拷贝，先把 RSS 峰值降到 480 MiB 以下。
3. 仍在 outer2 train-only 诊断范围内，将训练从 1 epoch 扩展到 3–5 epochs；epoch 只由 inner OOF 选择，禁止查看 outer-held。
4. 加入 patient-balanced sampling、事件起始加权和告警持续/间隔代理损失，重点改善 10–30 秒事件和患者间稳定性。
5. 保持模型规模和严格因果结构，不扩展到 Transformer/GNN/Mamba。
6. 只有 inner OOF 灵敏度达到 0.80、outer2 对 XGBoost 灵敏度非劣、误报下降 ≥20%、RSS 通过四项同时成立，才考虑完整 nested OOF。

TCN 对照尚未读取，保持并发边界。v2 已预留相同事件、窗口、时长分层、逐患者、资源和 acceptance 字段，可在 TCN 任务完成后直接做统一 schema 比较。

## 9. 证据等级与已知限制

独立只读终审没有发现实际缓存篡改、outer 泄漏、指标篡改或错误晋级，但确认两项 P1 provenance 限制：

- fallback cache hit 只验证 NPZ 的 identity/schema/signal 自哈希，并检查嵌入的 `edf_sha256` 是合法 64 位十六进制；它没有与预冻结 EDF/bundle 清单比对。因此可以证明缓存内部自洽，不能单凭当前产物证明其必然来自冻结原始 EDF。
- FAILED 的 `failure.json` 和 inner audit 没有在失败时写入 code SHA-256。恢复 runner 中的旧代码哈希是在失败后立即采集并硬编码，缺少 FAILED 产物自身的同期密码学绑定。因此可以证明恢复文件未变化、OOF 轴不含 outer2，但不能仅凭产物独立证明这些 OOF 正由声明代码生成。

另有一项 P2 表述限制：启动时已读取并哈希 XGBoost manifest；只有 XGBoost scores、row axis 和 metrics 是在 ConvNeXt outer scoring 后首次读取。该 manifest 完整性检查不参与模型、阈值或候选选择，未发现算法泄漏。

这些限制不会把当前失败结果变成通过，也不改变 `controlled_reject`；它们意味着本结果只能作为不可晋级诊断，不能作为正式临床或模型晋级证据。
