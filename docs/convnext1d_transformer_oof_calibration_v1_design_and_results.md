# ConvNeXt1D + CNN/Transformer train-OOF 交叉校准诊断 v1

日期：2026-08-25

## 1. 结论

本次实验完成了一个不依赖 XGBoost/TCN 候选门禁的、严格按目标 inner fold 留出的 train-OOF 交叉校准诊断。执行过程复用了四份已经发布的 `maximum(ConvNeXt, CNN+Transformer)` 逐窗口概率，没有重新训练、没有重新读取波形，也没有访问 TUSZ dev/eval 或 outer2-held 区间真值。

最终结论为：`controlled_reject_posthoc_nonpromotable`。

与相同四折概率在冻结阈值 `0.40237473249435424` 下的 pooled 参考工作点相比，交叉校准后的事件灵敏度从 `0.5593` 提高到 `0.7011`，但误报从 `37.05/h` 增加到 `54.46/h`，占空比从 `0.0593` 增加到 `0.1344`。误报不是下降 20%，而是上升约 47%；占空比也超过 0.10。因此，它没有解决当前最关键的误报控制问题。

这份结果只能用于诊断，不能晋级。原因有两个：

1. 四个 inner 分区都已经在此前实验中被观察过，本次路线属于 post-hoc；
2. 四折父模型的训练采样协议不完全相同，且患者分布严重不平衡，不能代表同一冻结训练配方的正式 OOF。

## 2. 范围与不可触碰边界

- 仓库：`E:\WorkSpace\Epilepsy Detection\Artifact-Seizure`
- 分支：`XGBoost`
- 数据：仅 TUSZ train
- outer fold：2，仅使用 outer2-training union
- inner folds：0、1、2、3
- 未读取模型 checkpoint
- 未读取 EEG 波形
- 未读取 TUSZ dev/eval 或其历史指标
- 未读取或使用 XGBoost 分数、TCN 分数、候选门禁
- outer2-held 记录未进入概率、标签、阈值或指标计算
- 事件 CSV 进行整体 SHA-256 身份认证，但只解析 outer2-training 记录的数值区间；outer2-held 数值区间不被转换或使用
- 无提交、无推送

## 3. 输入产物与轴审计

四份输入 manifest 均固定 SHA-256，并对 `result.json`、row axis 和 probability payload 重新验签。

| inner fold | 概率来源 | manifest SHA-256 | 患者 | records | rows | events | positive rows |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | fresh maximum | `ccf1cc3a9d56f3d3374e6a71311240f911e6d106527b6b947b931641e89236f6` | 503 | 3,625 | 2,429,395 | 592 | 30,287 |
| 1 | fixed late-fusion maximum | `f8a11d071b9df8529ca1d2a875978fe433a7244cbb7f11317024c8315bd423fe` | 19 | 323 | 175,525 | 209 | 20,244 |
| 2 | expanded-train maximum | `8156436f7556379def6156153618fdfdd1db04828aabc306066e4b0f47fbcbb4` | 19 | 421 | 268,102 | 332 | 17,861 |
| 3 | BCE counterfactual maximum | `92903880b6bfc0780082b1a7915d0aea1c0a16bbd813d7bcdbf834ebbe84b5a5` | 19 | 426 | 239,779 | 369 | 23,936 |

合并审计结果：

- 3,112,801 rows
- 560 patients
- 4,795 records
- 1,502 merged official events
- 四折 rows 零重叠
- 四折 patients 零重叠
- 每折覆盖完整 record，不截断序列
- 四折并集与 outer2-training timeline 完全相等
- outer2-held rows touched = 0

inner0 包含 503 名患者，而 inner1–3 各只有 19 名患者。这一不平衡是跨折校准漂移的主要风险证据之一，不应在正式实验中沿用。

## 4. 校准与阈值冻结方法

对每个目标折 `k`：

1. 只使用其余三个 source folds 的逐窗口概率和 train 标签拟合单调 Platt scaler：

   `p_cal = sigmoid(a * logit(p_raw) + b)`，约束 `a > 0`。

2. 在相同三个 source folds 上建立 17 个概率分位点加上下边界的紧凑阈值网格。
3. 使用与 ConvNeXt 分支相同的因果后处理：1-of-1 causal vote、merge gap 0 秒、minimum alarm 1 秒、refractory 30 秒、decision-at-window-end。
4. source threshold 选择优先满足：事件灵敏度 ≥ 0.80 且占空比 ≤ 0.10；可行点中选择误报/小时最低者。
5. 无可行点时，只在 source folds 上执行受控回退：占空比可行范围内最大化事件灵敏度，再最小化误报和占空比。
6. scaler 和 threshold 冻结后才应用到目标折。目标折不参与自己的校准或阈值选择。

校准是严格行级变换，不读取相邻时间点；对未来概率的扰动不会改变过去输出，也不会增加未来信号依赖。

## 5. 逐折结果

| target | source folds | Platt slope | threshold | source gate | target sensitivity | target FA/h | target duty | target latency median (s) | ≤10 s sensitivity |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 1,2,3 | 1.2774 | 0.115471 | pass | 0.6554 | 57.6816 | 0.1569 | -4.9551 | 0.4583 |
| 1 | 0,2,3 | 0.5886 | 0.030340 | fallback | 0.8900 | 46.7863 | 0.0764 | 0.0000 | 0.5000 |
| 2 | 0,1,3 | 0.5526 | 0.031980 | fallback | 0.7771 | 42.6408 | 0.0405 | 4.1975 | 0.6923 |
| 3 | 0,1,2 | 0.4332 | 0.028075 | fallback | 0.5989 | 37.8629 | 0.0343 | 7.0182 | 0.2239 |

只有 target fold 0 的 source folds 存在联合门禁可行点；target folds 1–3 均需要回退。四个 scaler 的斜率和冻结阈值相差明显，说明父模型概率尺度及分区分布不稳定。

## 6. pooled 同口径比较

| 指标 | 原始 maximum + 固定阈值 | cross-fit calibration | 变化 |
|---|---:|---:|---:|
| 事件灵敏度 | 0.5593 | 0.7011 | +0.1418 |
| 误报/小时 | 37.0471 | 54.4592 | +17.4121，增加约 47.0% |
| 报警占空比 | 0.0593 | 0.1344 | +0.0751 |
| 中位检测延迟 | 3.2047 s | 0.8800 s | -2.3247 s |
| ≤10 s 灵敏度 | 0.2576 | 0.3636 | +0.1061 |
| 10–30 s 灵敏度 | 0.4363 | 0.6248 | +0.1885 |
| 30–60 s 灵敏度 | 0.5920 | 0.7393 | +0.1472 |
| >60 s 灵敏度 | 0.7919 | 0.9045 | +0.1125 |
| window sensitivity | 0.1648 | 0.2880 | +0.1231 |
| window specificity | 0.8766 | 0.7401 | -0.1365 |
| window precision | 0.0392 | 0.0328 | -0.0065 |
| window F1 | 0.0634 | 0.0588 | -0.0046 |
| exact Brier | 0.09952 | 0.03749 | 改善 |

Brier 改善只说明概率向低患病率重新缩放后，逐窗口平方误差下降。它不能抵消事件工作点恶化：灵敏度提升主要来自更多、更长的报警，而不是更好的误报分离。由于资源精简版明确避免对 311 万行做全量排序，最终产物不重新计算 pooled ROC-AUC/AP；此前同 cohort 的 BCE/focal 实验已经给出了排序能力证据。

逐患者分布也显示不稳定：

- 560 patients
- FA/h 中位数 56.50，P25 29.36，P75 75.56，最大 117.63
- duty 中位数 0.0983，P75 0.3647，最大 0.9993
- 仅 137 名患者存在有限检测延迟统计

## 7. 资源与运行时间

最终资源精简复现：

- 运行时间：73.943 秒
- sampled peak RSS delta：311,554,048 bytes，约 297.12 MiB
- preferred limit：480 MiB，pass
- hard limit：512 MiB，pass
- 未复制 460 维矩阵
- 未训练、未打分模型、未读取波形
- 仅保留 row axis、cross-fitted probabilities、binary decisions 和紧凑 JSON

首个探索执行曾计算全量 pooled AUC/AP 并持久化全部报警明细，峰值约 523 MiB，超过 512 MiB，且 `result.json` 为 8.7 MB。该产物已被资源精简复现取代，不作为最终资源证据。精简后 `result.json` 为 230,495 bytes，事件决策指标逐项不变。

## 8. 最终产物与完整性

最终目录：

`output/convnext1d_transformer/outer2_oof_crossfit_calibration_final_v1_seed43`

Manifest SHA-256：

`5e6faec29ca360ae3f875ef1d0847624ecd1825ef85a71926a8e2701de5193cc`

发布后复核：

- 5 个 manifest-bound artifacts，0 hash mismatch
- `result.json` SHA binding pass
- `comparison_result.json` SHA binding pass
- row/probability/decision shape 全部为 `(3_112_801,)`
- row dtype `int64`，严格递增
- probability dtype `float32`，全部 finite 且位于 `[0,1]`
- decision dtype `uint8`，全部为 0/1
- 四折 decision 与各自冻结 threshold 逐行完全一致

## 9. 测试与复现命令

TDD 测试：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider tests/test_tusz_convnext1d_transformer_oof_calibration_v1.py
```

结果：`10 passed`。

与 focal/BCE 相关回归：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_transformer_oof_calibration_v1.py `
  tests/test_tusz_convnext1d_transformer_focal_inner3_confirmation_v1.py `
  tests/test_tusz_convnext1d_transformer_bce_inner3_counterfactual_v1.py
```

结果：`24 passed in 4.62s`。

查看冻结契约：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.calibrate_tusz_convnext1d_transformer_oof_v1 `
  --dry-run-contract
```

正式复现：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m `
  Seizure_Detection.calibrate_tusz_convnext1d_transformer_oof_v1 `
  --output-dir output/convnext1d_transformer/outer2_oof_crossfit_calibration_final_v1_seed43
```

执行器拒绝覆盖已存在目录；复现时应使用新的独立输出目录。

## 10. 接受/拒绝与下一步

正式接受：否。

诊断接受：否。

拒绝依据：

- 事件灵敏度相对本组 raw reference 非劣：通过；
- 误报/小时下降至少 20%：失败，实际增加约 47%；
- 占空比 ≤ 0.10：失败，实际为 0.1344；
- 资源 512 MiB：通过；
- 数据与患者隔离：机制检查通过；
- 可晋级性：失败，四折已观察且训练协议异构。

不建议继续在这四份已观察概率上搜索校准器或阈值。下一次有价值的实验应先冻结一个完全一致的 BCE 训练协议，重新生成患者更均衡的 inner OOF 概率，再进行同样的交叉校准；验证必须落在预注册、此前未查看的 train-only 保留分区。若要使用 outer2-held，则需重新获得明确授权，当前实现不会访问它。
