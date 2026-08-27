# Patient-balanced ConvNeXt1D + tiny Transformer nested OOF v1

## 结论

本轮结论为 **controlled reject**。

- patient-balanced 4-fold train-only OOF 已完整跑完：3,112,801 个一秒决策点、560 名 outer2-training 患者、4,795 条完整 record、1,502 个官方事件。
- pooled cross-fit 事件灵敏度为 `0.7390146471`，低于预注册门槛 `0.80`。
- 误报为 `45.92773054 /h`，占空比为 `0.0960666211`；占空比通过 `<=0.10`，但误报仍明显偏高。
- 四个 leave-one-inner-fold-out 来源阈值门禁全部失败；尤其 target fold 3 灵敏度仅 `0.4973262032`，说明患者分布间迁移不稳定。
- `<=10 s` 事件灵敏度仅 `0.4696969697`，是主要失败项；`>60 s` 为 `0.8726114650`。
- 资源、严格因果、完整行轴、患者/record 隔离、train-only 真值选择均通过。
- 按用户要求，本轮未访问 XGBoost、TCN、TUSZ dev/eval 或 outer2-held。因此原始“相对 80 维 XGBoost 非劣且 FA/h 下降 20%”比较门槛未评估，不能宣称达到该比较目标。

冻结的 all-OOF 最终阈值为 `0.03924568184`，但其来源门禁也失败（灵敏度 `0.7370173103`、占空比 `0.0924949313`），因此 artifact 标记为不可用于晋级；未执行 outer2-held 评分。

## 范围与隔离

本方案只使用：

- TUSZ `train`；
- outer fold 2 的 training patients；
- 四个互斥、完整 patient-held inner folds；
- 每个 target fold 只使用另外三个 folds 拟合 Platt 校准器和阈值；
- 2 秒、5 秒局部 ConvNeXt 分支以及最多 60 秒严格因果历史；
- 固定 `maximum` late fusion；
- 因果 `1-of-1` 后处理、`merge_gap=0 s`、`refractory=30 s`。

明确未使用：

- XGBoost candidate gate 或 XGBoost 分数；
- TCN 文件、模型或结果；
- TUSZ dev/eval；
- outer2-held 波形、标签或事件区间数值；
- 额外的大型 Transformer、GNN 或 Mamba 扩展（本轮仅保留既定的 tiny Transformer 分支）；
- 未来采样、回填或非因果滤波。

官方 train event CSV 被整体 SHA-256 认证，但仅为选中的 outer2-training records 解析数值区间。审计结果为：

- selected records：4,795；
- selected/merged events：1,502；
- skipped outer rows：309；
- `excluded_outer_truth_used=false`；
- `skipped_interval_values_used=false`。

## 独立实现

主要文件：

- `Seizure_Detection/optimized_pipeline/convnext1d_confirmation.py`
- `Seizure_Detection/optimized_pipeline/convnext1d_transformer_end_to_end.py`
- `Seizure_Detection/optimized_pipeline/convnext1d_balanced_inner_oof_v1.py`
- `Seizure_Detection/train_tusz_convnext1d_transformer_balanced_oof_v1.py`
- `Seizure_Detection/calibrate_tusz_convnext1d_transformer_balanced_oof_v1.py`
- `tests/test_train_tusz_convnext1d_transformer_balanced_oof_v1.py`
- `tests/test_calibrate_tusz_convnext1d_transformer_balanced_oof_v1.py`

未修改 README、共享入口、v11-v16 或 TCN 文件。

## 模型与资源

| 项目 | 数值 |
|---|---:|
| tiny CNN-Transformer 参数量 | 74,689 |
| ConvNeXt 参数量 | 30,433 |
| 合计参数量 | 105,122 |
| 既有同配置 activation estimate（batch 10） | 32,356,160 B |
| Transformer 全轴吞吐 | 89.34–98.76 decisions/s |
| ConvNeXt 全轴吞吐 | 1,104.17–1,415.59 decisions/s |
| 四折官方运行合计 | 39,564.28 s（10.9901 h） |
| 校准/阈值/pooled 评估 | 49.08 s |
| calibration peak RSS delta | 326,115,328 B（约 311.0 MiB） |
| calibration 估算峰值 | 70,052,778 B；完整概率矩阵复制数 0 |

逐 fold 资源：

| fold | patients | records | rows | Transformer decisions/s | ConvNeXt decisions/s | peak RSS delta | manifest SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 140 | 1,208 | 738,099 | 95.683 | 1,143.078 | 443,662,336 B | `96ce365820cc8d03701c32770d799d6cf6188fabc43085e06b1ad2f8a8c36dcf` |
| 1 | 140 | 1,278 | 781,921 | 90.907 | 1,116.394 | 436,989,952 B | `c8916613479fe531b8ec5a7bee74ca09254bc67a20913a4a8587db18b14522bb` |
| 2 | 140 | 1,206 | 818,455 | 89.343 | 1,104.175 | 437,362,688 B | `6e4e4858273b3b12765826b96bcb007cdd27f351fc3a117b65c0e2afb6fc76c5` |
| 3 | 140 | 1,103 | 774,326 | 98.764 | 1,415.595 | 459,059,200 B | `7e659e16829138255a7019cac04aae9aff8cadf5613f5e123f670973e8309b4d` |

四折均通过 `<512 MiB` 硬门禁，且 `future_dependency_samples=0`。

## 患者平衡与采样

| fold | patients | records | rows | positive rows | positive runs |
|---:|---:|---:|---:|---:|---:|
| 0 | 140 | 1,208 | 738,099 | 23,521 | 362 |
| 1 | 140 | 1,278 | 781,921 | 22,791 | 386 |
| 2 | 140 | 1,206 | 818,455 | 22,400 | 380 |
| 3 | 140 | 1,103 | 774,326 | 23,616 | 374 |

训练采样使用完整 train timeline 标签，最多每个阳性 run 取 3 个 endpoint，并限制每 record 的负样本；outer-held 标签不进入采样索引。四折实际训练计划为 10,935–11,514 行，均采用 weighted BCE。

## Cross-fit 结果

每个 target fold 的 Platt scaler 和阈值只由另外三个 folds 生成。

| target fold | threshold | source sensitivity | source duty | source gate | target sensitivity | target FA/h | target duty | median latency (s) |
|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| 0 | 0.03858366 | 0.722807 | 0.089010 | fail | 0.801105 | 45.6436 | 0.117641 | 1.7866 |
| 1 | 0.03968756 | 0.717742 | 0.092112 | fail | 0.829016 | 48.6333 | 0.119674 | 0.9290 |
| 2 | 0.04166246 | 0.715686 | 0.097052 | fail | 0.826316 | 62.4168 | 0.096731 | -0.9503 |
| 3 | 0.03765268 | 0.790780 | 0.090884 | fail | 0.497326 | 25.9772 | 0.050955 | 3.0000 |

负延迟来自事件指标允许的 30 秒 onset 容差匹配，不代表模型读取未来；模型决策时间仍是当前窗口结束时刻，无回填。

### Pooled 事件与窗口指标

| 指标 | 结果 |
|---|---:|
| events / detected | 1,502 / 1,110 |
| event sensitivity | 0.7390146471 |
| false alarms | 38,534 |
| false alarms/hour | 45.92773054 |
| alarm duty cycle | 0.0960666211 |
| median detection latency | 1.0 s |
| window sensitivity | 0.3465579239 |
| window specificity | 0.8092537162 |
| window precision | 0.0526144430 |
| window F1 | 0.0913587896 |
| Brier score | 0.0286304277 |

窗口混淆计数：TP 31,997、FN 60,331、FP 576,144、TN 2,444,329。资源受限运行未执行全轴排序 AUC/AP；未把未执行的排名指标声明为通过。

### 事件时长分层

| duration | events | detected | sensitivity | median latency (s) |
|---|---:|---:|---:|---:|
| <=10 s | 132 | 62 | 0.4696969697 | -4.5642 |
| 10–30 s | 573 | 409 | 0.7137870855 | 0.9928 |
| 30–60 s | 326 | 248 | 0.7607361963 | 0.02545 |
| >60 s | 471 | 411 | 0.8726114650 | 0.9501 |

### 逐患者分布

全部 560 名患者的 FA/h：min 0、P25 19.096、median 43.649、P75 72.157、max 112.370。全部患者的 duty：P25 0.02161、median 0.05373、P75 0.17496；少量患者存在接近全程报警的退化行为（max 0.99923）。

将无事件患者与有事件患者分开后：

| group | patients | event sensitivity P25 / median / P75 | FA/h P25 / median / P75 | duty P25 / median / P75 |
|---|---:|---|---|---|
| event-bearing | 152 | 0.6083 / 1.0000 / 1.0000 | 22.730 / 43.751 / 67.773 | 0.02825 / 0.05637 / 0.14626 |
| no-event | 408 | N/A | 17.998 / 43.138 / 74.072 | 0.01928 / 0.05179 / 0.19009 |

有事件患者中 138 名具有有限延迟：P25 -8.1835 s、median -0.11005 s、P75 6.9322 s。

## 恢复缺陷与修复

inner2 首次恢复时受控停止，根因不是模型质量，而是 checkpoint JSON 将 Python tuple 序列化为 list，恢复代码却直接比较 Python 对象，导致数值相同的配置被误判为 contract drift。

采用 TDD 修复：

1. 先加入 tuple/list JSON round-trip 失败测试；
2. 将恢复比较改为与落盘格式一致的 canonical JSON bytes 比较；
3. 保留真实数值/哈希漂移拒绝；
4. 旧 checkpoint 保存在 `inner2.resume-v1.pre-json-contract-normalization-20260826`，未删除、未冒充兼容；
5. inner2 在修复后重新训练，并生成可真实恢复的新 checkpoint。

## 接受/拒绝矩阵

| 门槛 | 结果 | 判定 |
|---|---:|:---:|
| pooled event sensitivity >=0.80 | 0.739015 | fail |
| pooled duty <=0.10 | 0.096067 | pass |
| 四个 source threshold gates 全通过 | 0/4 | fail |
| 完整 patient-disjoint outer-training OOF | 560 patients / 3,112,801 rows | pass |
| hard RSS <512 MiB | 最大 fold 459,059,200 B delta | pass |
| strict causal / future dependency | 0 samples | pass |
| XGBoost candidate gate | 未使用 | pass（范围约束） |
| 相对 XGBoost 非劣且 FA/h -20% | 未访问基线 | not assessed |

最终决策：`controlled_reject_balanced_oof_model_only_gate`。

不得用当前已观察四折继续手工调阈值并宣称 nested OOF 改善。后续若要尝试学习型 late fusion、短事件辅助头或新的误报抑制，必须先写独立 v2 协议并在未用于选型的新 patient-held partition 上验收；outer2-held 仍应保持未触碰，除非用户明确授权一次性最终评估。

## 可复现命令

在子仓库根目录运行，Python 环境为 `E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe`：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest tests\test_prepare_tusz_convnext1d_balanced_inner_manifest_v1.py -q
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_balanced_oof_v1 --inner-fold 0
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_balanced_oof_v1 --inner-fold 1
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_balanced_oof_v1 --inner-fold 2
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_balanced_oof_v1 --inner-fold 3
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.calibrate_tusz_convnext1d_transformer_balanced_oof_v1
```

正式 cross-fit 输出：

- `output/convnext1d_transformer/balanced_oof_crossfit_calibration_v1_seed43`
- manifest SHA-256：`c16e0f12710db692bcf22139164dd5eeee7c23e9cb86cf317aba5233021ff79d`
- 发布 artifact 哈希复算：0 mismatch。

本任务未 commit、未 push。
