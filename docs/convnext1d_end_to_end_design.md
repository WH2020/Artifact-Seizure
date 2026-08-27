# 纯 1D ConvNeXt 癫痫检测：v1 历史诊断记录

> 本文保留 v1 原始证据。v1 后经独立复核发现训练 record 过滤、报警时间回填、训练上下文不足和依赖绑定不全，不能作为严格纯 ConvNeXt 结论。当前修正版和权威结论见 `docs/convnext1d_end_to_end_v2_results.md`；v2 已修复上述问题并仍为 `controlled_reject`。

## 1. 结论先行

本分支实现的是不使用 XGBoost 候选门禁的纯 1D ConvNeXt 全时间线检测：模型每秒输出一次候选确认概率，XGBoost 不进入模型输入、不筛选推理时间点，只在 ConvNeXt 完成 outer-held 评分后作为 80 维基线读取。

outer-2 train-only 单折诊断已完成并原子发布，结论为 `controlled_reject`：

- 误报从 XGBoost 的 65.0275/h 降到 31.8253/h，下降 51.06%，通过“至少下降 20%”目标。
- 事件灵敏度从 XGBoost 的 0.9385 降到 0.7864，下降 15.21 个百分点，未通过非劣目标。
- 峰值 RSS 差值 538,243,072 B（513.31 MiB），比 512 MiB 门限高 1,372,160 B（1.31 MiB），资源门禁也严格失败。
- 这是单 outer fold、单 epoch、训练信号覆盖不完整的不可晋级诊断，不能代替完整 5×4 nested OOF，也不能据此永久否定 ConvNeXt 架构。

正式产物：

- `output/convnext1d_end_to_end/single_fold_outer2_diagnostic_seed42/manifest.json`
- manifest SHA-256：`c71f47f9602a9929f2b8bb170914e23ddd6b63738c30222fb12658414e8507b8`
- `result.json`、四个 inner OOF 分数、冻结阈值证据、outer-final 分数与完整指标都包含在同一目录。

## 2. 范围与不可越界项

### 已实现

- TUSZ train-only，患者级 outer-2 + 四 inner OOF。
- Ceribell 式 8 导联，严格因果 50 Hz 输入。
- 2 秒、5 秒和 30 秒历史聚合。
- depthwise 1D convolution、pointwise expansion、GELU、LayerNorm、residual、layer scale。
- 每个 record 独立复位；短记录前缀只做左侧填充。
- 缺导联 mask 和有效样本 mask。
- 每个完整秒输出一个概率，不存在候选时间点筛选。
- inner OOF 冻结阈值后才计算 outer-held 指标。
- 与 XGBoost/TCN 对齐的事件、窗口、时长分层和逐患者结果结构。

### 明确未做

- 未读取 TUSZ dev/eval 或历史 dev/eval 指标。
- 未访问或修改并行 TCN 实现。
- 未修改 README、共享入口和 v11–v16 文件。
- 未引入 Transformer、GNN 或 Mamba。
- 未提交、未推送。
- 未写模型 checkpoint；失败配置不可被手工晋升。

## 3. 模型与因果性

默认模型配置如下：

| 项目 | 值 |
|---|---:|
| 输入导联 | 8 |
| 采样率 | 50 Hz |
| 每秒决策 | 1 |
| 局部聚合 | 2 秒、5 秒 |
| 历史聚合 | 30 秒 |
| 通道宽度 | 24 |
| blocks | 2 + 2 + 2 |
| depthwise kernel | 7 |
| dilation | 1、2、4 |
| pointwise expansion | 4 |
| 参数量 | 30,433 |
| 参数字节数（FP32） | 121,732 B |

每个 ConvNeXt block 使用显式左填充，不进行右填充。滚动均值也只覆盖当前点及其左侧历史。密集推理采用带左侧重叠的分块扫描，重叠长度覆盖完整分析感受野；任何未来样本扰动都不能改变过去输出。

缺导联先由二值 lead mask 置零。无效前缀由 valid mask 排除，避免 `NaN * 0` 仍为 NaN 的问题。每个 record 独立调用密集扫描，禁止跨 record 或跨患者继承上下文。

## 4. 数据流和隔离

```text
TUSZ train EDF / 已认证 packed 波形
        │
        ├─ 完整一秒标签轴（3,278,444 秒，5,057 records，579 patients）
        │
        ├─ outer-2 training patients ── 四 inner OOF ── 冻结阈值
        │                                      │
        │                                      └─ 不读取 outer-held 预测
        │
        └─ outer-2 final model ── 完整 held timeline ── 固定阈值评估
                                                       │
                                                       └─ 最后才读取 XGBoost 基线
```

冻结来源：

| 来源 | SHA-256 |
|---|---|
| timeline schema | `5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81` |
| patient fold manifest | `313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083` |
| train audit | `1e4a1062fc137953e8274cab6915eca7462db553b8945d58af943ca00a9aa1c8` |
| train durations | `f41ea429ae61c01e499973fe7eada72af48c5e535fff50125f1701e87c89cc53` |
| train events | `658c74269e23ba72be3459c7bec8d3befc1d7d4550c60b0bc45f2be1ecd67795` |
| packed waveform manifest | `a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34` |

为控制运行时间，单折训练只读取现有本地 packed 波形中的 sampled rows；完整标签轴先采样 71,932 行，保留 66,832 行，保留率 92.91%。推理不受此限制：packed 中不存在的 record 会直接从经过 train audit 绑定的 EDF 因果重采样，因此所有 held records 和所有完整秒都被评分。

packed 缓存最初来自 XGBoost candidate-bearing record union，但在本方案中只充当本地波形存储，XGBoost 分数、candidate bitmap 和 candidate 时间点都没有进入训练样本选择器或模型推理。由于训练波形覆盖仍非 100%，本次单折明确标记为不可晋级。

## 5. 阈值与后处理

共享固定后处理：

| 参数 | 值 |
|---|---:|
| artifact suppression | 0 |
| vote | 1/1 |
| minimum alarm | 1 秒 |
| merge gap | 0 秒 |
| refractory | 30 秒 |
| early tolerance | 30 秒 |

四个 inner OOF 恰好覆盖 outer-training 的 3,112,801 秒。42 个候选阈值只在这些 OOF 概率和 train 事件真值上评估，选择规则是：事件灵敏度至少 0.80，再最小化误报/h、占空比，最后偏好更高阈值。

冻结结果：

| 阈值 | inner OOF 灵敏度 | inner OOF 误报/h | inner OOF 占空比 |
|---:|---:|---:|---:|
| 0.3307530879974365 | 0.802929 | 60.715330 | 0.094936 |

outer-held 概率在阈值冻结完成后才生成。

## 6. TDD 和 smoke

开发时先观察到缺失端到端模块/API 的失败测试，再补实现。当前独立测试文件共 18 项，通过 `18 passed`，覆盖：

- 输出 shape 和每秒决策轴。
- 未来扰动不影响过去输出。
- 完整扫描与分块扫描一致。
- record 边界复位。
- 缺导联 mask。
- 确定性。
- 患者和 record 隔离。
- 候选无关的全时间线采样。
- sampled training 只读取当前决策时刻之前的切片。
- 完整 record 密集评分。
- 不完整 record 轴不能用于冻结阈值。
- 四-inner OOF 阈值冻结和 outer-held 禁入。
- 事件、窗口、时长分层和逐患者指标。
- timeline loader 不打开 `features.f32`。
- packed + EDF fallback 生命周期。
- 参数量、激活上界和 RSS 门禁。
- synthetic、资源和真实 train EDF smoke 不产生临床结论或 checkpoint。

阶段性实测：

| 阶段 | 结果 |
|---|---|
| synthetic smoke | 因果性通过；loss 0.94687 → 0.91643 |
| 300 秒资源 smoke | 343.17× realtime；RSS delta 18,538,496 B；通过 |
| 激活内存保守上界 | 10,881,592 B |
| single-fold metadata preflight | 3,278,444 rows；RSS delta 212,062,208 B；通过 |
| 真实 EDF signal smoke | 4 train records + 2 held records；496 decisions；RSS delta 236,367,872 B；通过 |
| 完整 outer-2 单折 | 4,145.52 秒（69.09 分钟）；RSS delta 538,243,072 B；严格失败 |

## 7. outer-2 同口径结果

### 事件级与资源验收

| 指标 | 80 维 XGBoost | 纯 ConvNeXt1D | 差异 | 判定 |
|---|---:|---:|---:|---|
| 事件灵敏度 | 0.938511 | 0.786408 | -0.152104 | 失败 |
| 误报/h | 65.027475 | 31.825272 | -51.06% | 通过 |
| 占空比 | 0.039877 | 0.106395 | +0.066518 | 仅报告；偏高 |
| 中位检测延迟 | -2.92195 s | 0.04800 s | 晚 2.96995 s | 仅报告 |
| 事件数 | 309 | 309 | 0 | 对齐 |
| 检出事件 | 290 | 243 | -47 | 失败证据 |
| 峰值 RSS delta | XGBoost 对照不在本进程重测 | 538,243,072 B | 超门限 1.31 MiB | 失败 |

### 事件时长分层

| 时长 | 事件数 | XGBoost 灵敏度 | ConvNeXt 灵敏度 | 差异 |
|---|---:|---:|---:|---:|
| ≤10 秒 | 25 | 0.880000 | 0.800000 | -0.080000 |
| 10–30 秒 | 105 | 0.942857 | 0.723810 | -0.219048 |
| 30–60 秒 | 62 | 0.967742 | 0.790323 | -0.177419 |
| >60 秒 | 117 | 0.982906 | 0.914530 | -0.068376 |

当前最大退化集中在 10–30 秒和 30–60 秒事件，不只是 ≤10 秒短事件。

### 窗口与概率指标

| 指标 | XGBoost | ConvNeXt |
|---|---:|---:|
| window sensitivity | 0.520183 | 0.583484 |
| precision | 0.321641 | 0.382607 |
| specificity | 0.785618 | 0.816015 |
| F1 | 0.397500 | 0.462162 |
| ROC AUC | 0.743292 | 0.783049 |
| average precision | 0.356679 | 0.415150 |
| Brier score（越低越好） | 0.170221 | 0.121307 |

窗口判别优于 XGBoost，但事件灵敏度明显更差，说明主要问题不是单个窗口完全不可分，而是连续告警形态、事件起始覆盖与固定 30 秒不应期共同作用后的事件级退化。

### 逐患者分布

19 名 outer-held 患者都包含事件。分布汇总：

| 指标 | min | Q1 | median | Q3 | max |
|---|---:|---:|---:|---:|---:|
| 事件灵敏度 | 0.0000 | 0.7841 | 0.9200 | 1.0000 | 1.0000 |
| 误报/h | 0.0000 | 9.2265 | 26.9659 | 44.9972 | 78.6996 |
| 占空比 | 0.0000 | 0.0466 | 0.1384 | 0.2240 | 0.8006 |
| 中位延迟（18 名有限值） | -12.0764 s | -2.4801 s | 0.4860 s | 5.7854 s | 193.6172 s |

完整逐患者行：

| 患者 | 事件 | 灵敏度 | 误报/h | 占空比 | 中位延迟/s |
|---|---:|---:|---:|---:|---:|
| tusz::aaaaaaac | 3 | 1.0000 | 78.6996 | 0.0908 | -12.0764 |
| tusz::aaaaabyy | 1 | 0.0000 | 26.9659 | 0.8006 | — |
| tusz::aaaaafjw | 22 | 0.8182 | 27.1017 | 0.2837 | -1.0000 |
| tusz::aaaaahxr | 1 | 1.0000 | 52.8169 | 0.3838 | -6.5480 |
| tusz::aaaaahyp | 52 | 0.8654 | 19.8792 | 0.2015 | -2.9550 |
| tusz::aaaaaike | 8 | 0.7500 | 61.8342 | 0.2489 | 5.8720 |
| tusz::aaaaajax | 10 | 1.0000 | 7.8530 | 0.0046 | 6.5683 |
| tusz::aaaaajnw | 1 | 1.0000 | 32.4639 | 0.0340 | 0.9720 |
| tusz::aaaaajqo | 89 | 0.6292 | 41.0633 | 0.0848 | -0.6487 |
| tusz::aaaaajrs | 2 | 1.0000 | 0.0000 | 0.2205 | -1.0555 |
| tusz::aaaaakbz | 4 | 1.0000 | 25.7479 | 0.1006 | 1.4400 |
| tusz::aaaaakfo | 50 | 0.9200 | 36.3819 | 0.1384 | 5.5257 |
| tusz::aaaaaksg | 25 | 0.6400 | 16.4057 | 0.1868 | 6.3359 |
| tusz::aaaaaocy | 1 | 1.0000 | 5.1355 | 0.0259 | 1.0000 |
| tusz::aaaaaoqf | 11 | 0.9091 | 72.7142 | 0.2275 | -8.7060 |
| tusz::aaaaapmd | 2 | 1.0000 | 10.5999 | 0.2046 | 0.0000 |
| tusz::aaaaaqbb | 15 | 0.9333 | 48.9310 | 0.0592 | -5.6989 |
| tusz::aaaaaqkh | 7 | 0.8571 | 7.2891 | 0.0203 | 71.4290 |
| tusz::aaaaarqt | 5 | 0.4000 | 0.0000 | 0.0000 | 193.6172 |

## 8. 受控拒绝诊断

outer-held 结果公布后，额外执行了不可晋级的 post-hoc 阈值扫描。203 个固定阈值和概率分位点中：

- 最大事件灵敏度只有 0.789644，阈值 0.345051，误报 29.8768/h，占空比 0.09550。
- 没有任何阈值达到 XGBoost 的 0.938511 事件灵敏度。
- 因而当前失败不能只靠移动阈值修复。
- inner OOF 阈值网格中的最大事件灵敏度也只有 0.808921。

结合窗口指标更好但事件指标更差的现象，当前证据支持“连续告警形态和训练目标不足”这一推断，而不是“窗口特征完全无效”。仍待验证的具体因素包括：

1. 单 epoch 欠训练。
2. sampled training 波形只覆盖 92.91%，且本地 packed record union 的来源与 XGBoost candidate-bearing records 有关。
3. 当前训练切片使用 30 秒原始输入，而密集推理为保持滚动历史特征的完整分析感受野使用约 31.66 秒左上下文，存在可消除的训练/推理上下文差异。
4. 普通窗口 BCE 没有直接约束事件起始、长告警持续时间和不应期内的重复事件覆盖。

## 9. 下一步建议

不建议立即运行正式 5×4 nested OOF。先保留纯 ConvNeXt 全时间线路线，做一个新的、仍不可晋级的 outer-2 修正版：

1. 从完整 5,057 records 构建与 XGBoost 无关的 train waveform cache，使训练 sampled rows 的信号覆盖达到 100%。
2. 将训练切片长度改为完整分析上下文，即当前配置下 `required_left_context_samples + 1 = 1,584` samples，消除训练/推理差异。
3. batch size 从 8 降到 4，目标是给 512 MiB 门限留出至少 32 MiB 余量。
4. 训练 3–5 epochs，并使用患者平衡、事件起始加权和 hard-negative sampling；仍只用 inner OOF 选择阈值和 epoch。
5. 保持相同 1/1 vote、0 秒 merge gap、30 秒 refractory，先证明 inner OOF 的事件灵敏度上界显著超过 0.81，再重跑 outer-2。
6. 只有修正版单折同时通过灵敏度、误报和资源门禁，才启动正式 5×4 nested OOF。

## 10. 可复现命令

在仓库根目录执行；下面的 Python 环境是本机本次实测环境：

```powershell
$py = 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe'

& $py -m pytest tests/test_tusz_convnext1d_end_to_end.py -q

& $py Seizure_Detection/train_tusz_convnext1d_end_to_end.py synthetic-smoke `
  --seed 42 `
  --output-json output/convnext1d_end_to_end/synthetic_smoke_seed42.json

& $py Seizure_Detection/train_tusz_convnext1d_end_to_end.py resource-smoke `
  --seed 42 --seconds 300 --chunk-seconds 10 --torch-threads 4 `
  --output-json output/convnext1d_end_to_end/resource_smoke_seed42.json

& $py Seizure_Detection/train_tusz_convnext1d_end_to_end.py single-fold-preflight `
  --timeline-store output/convnext1d_confirmation/train_columnar_v1 `
  --fold-manifest results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42/patient_fold_manifest.json `
  --train-audit results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_audit.json `
  --outer-fold 2 --seed 42 `
  --output-json output/convnext1d_end_to_end/single_fold_preflight_outer2_seed42.json

& $py Seizure_Detection/train_tusz_convnext1d_end_to_end.py signal-smoke `
  --timeline-store output/convnext1d_confirmation/train_columnar_v1 `
  --fold-manifest results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42/patient_fold_manifest.json `
  --train-audit results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_audit.json `
  --outer-fold 2 --seed 42 `
  --output-json output/convnext1d_end_to_end/signal_smoke_outer2_seed42.json

$env:PYTHONHASHSEED = '42'
$env:PYTHONPATH = 'Seizure_Detection'
& $py -u Seizure_Detection/run_tusz_convnext1d_end_to_end_single_fold.py
```

单折 runner 拒绝覆盖已有目标目录。重复运行前应指定一个新的 `--output-dir`，不要删除或覆盖已发布诊断证据。

## 11. 独立复核结果

发布后复算：

- 18 个已声明 artifact SHA-256 全部匹配。
- 当前三个绑定代码文件 SHA-256 与 manifest 匹配。
- 四-inner OOF 行轴恰好覆盖 3,112,801 行，无重复、无遗漏。
- outer-held 行轴恰好覆盖 165,643 行。
- 阈值网格选择结果精确复现。
- 选中阈值的 inner OOF 事件指标精确复算。
- outer 事件、窗口、时长分层、逐患者和 alarm 指标在绝对误差 `1e-12` 内复算一致。
- 资源门禁算术与 `controlled_reject` 判定一致。
