# ConvNeXt1D + Tiny Transformer fresh-inner0 固定确认 v1

状态：正式 train-only fresh-inner 确认已完成并原子发布。结论为 `controlled_reject_fresh_inner_confirmation_failed`，未访问 outer-held，不能晋级。

## 1. 目的与结论边界

本实验确认在 outer fold 2 的一个全新 inner fold 上，两个独立因果父模型的固定 `maximum` 融合是否能复现 inner1 上观察到的误报改善。它不是 outer-fold 验收，也不能直接晋级。

- 数据：仅 TUSZ train。
- fresh held：outer2 / inner0。
- 路线来源：outer2 / inner1 的固定 late-fusion 诊断。
- 永久属性：`promotable=false`，无论结果通过或失败都不自动读取 outer-held。
- 禁止输入：XGBoost 分数、候选 bitmap、候选 record filter、TCN artifact、TUSZ dev/eval。

## 2. 运行前冻结项

| 项目 | 冻结值 |
|---|---:|
| outer fold | 2 |
| fresh inner fold | 0 |
| seed | 43 |
| 融合算子 | `maximum` |
| 数值阈值 | `0.40237473249435424` |
| 阈值评估次数 | 1 |
| alarm merge gap | 0 s |
| refractory | 30 s |
| 最低事件灵敏度 | 0.86124 |
| 最高误报/小时 | 32.8292 |
| 最高占空比 | 0.10 |
| preferred RSS 增量 | <= 480 MiB |
| hard RSS 增量 | < 512 MiB |

没有阈值网格、分位数阈值、校准器或 fresh-inner 回退选择。

## 3. 分区与采样

冻结 patient manifest 确定的 inner0 分区：

- inner-train：57 名患者；
- fresh inner-held：503 名患者、3,625 条记录、2,429,395 个一秒决策点；
- outer-held：19 名患者；
- 三个患者集合及其 record 集合两两不相交。

两个父模型共享同一个 event-balanced 训练计划：

- 6,881 行；
- 阳性 2,726 行，阴性 4,155 行；
- row SHA-256：`dca69ad14322ce365bcf26df568b08c07b3fc9f9895b8b6d199c67e888293994`；
- weight SHA-256：`ba5c3fd12aba7f9f583efba36bdd7c3f3cff4b01f100b4ac02b0271e0d28b147`。

inner0 极不均衡：训练患者只有 57 名，而 held 患者有 503 名。因此本实验同时考验跨患者泛化和小训练患者集稳定性；若失败，不能直接归因于融合公式本身。

## 4. 模型与因果约束

父模型 A 为纯 ConvNeXt1D event-sampling-v3：

- Ceribell 式 8 导联，50 Hz；
- 2 秒与 5 秒局部分支，60 秒历史；
- 30,433 个参数；
- 1 epoch，batch 4，AdamW，学习率 `1e-3`，weight decay `1e-4`；
- 数学输出严格因果；离线 dense scorer 使用 60 秒有界 chunk 预读，此物理预取边界单独保留在证据中。

父模型 B 为 CNN + Tiny Transformer v2：

- 同样的 8 导联、50 Hz、2/5 秒局部尺度与 60 秒历史；
- attention 只作用于 1 Hz、最多 60 个历史 token；
- 74,689 个参数；
- 1 epoch，batch 8，shuffle buffer 128，AdamW，学习率 `1e-3`，weight decay `1e-4`；
- 每条 record 只读取当前一秒并更新历史，未来物理读取为 0；
- 推理 batch 16 仅为等价执行提速，不改变模型、输入历史或融合公式。

两个模型串行训练和评分，避免并行峰值内存。第一路概率先写入 staging，再释放模型；最终通过只读 memmap 进行融合。

## 5. 真值时序与验收

训练所需的 `timeline/labels.i8` 在训练前认证并读取；完整事件真值（train audit、duration map、event CSV）只能在两路完整评分均完成后首次认证和加载。

固定阈值只执行一次统一评估，输出：

- 事件灵敏度、误报/小时、占空比和延迟；
- window sensitivity/precision/F1/specificity、ROC AUC、AP；
- 逐患者分布；
- `<=10 s`、`10–30 s`、`30–60 s`、`>60 s` 分层；
- 参数量、RSS 增量、训练/评分耗时和吞吐。

联合通过条件为：事件灵敏度 `>=0.86124`、误报/小时 `<=32.8292`、占空比 `<=0.10`、RSS 增量 `<512 MiB`，且两路 future dependency 均为 0。

- 通过：`fresh_inner_confirmation_pass_nonpromotable`，只表示可设计完整 train-only nested 验证；仍不得访问 outer-held。
- 未通过：`controlled_stop_no_outer_access` / `controlled_reject_fresh_inner_confirmation_failed`。

## 6. 可复现命令

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -m Seizure_Detection.train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1 `
  --dry-run-contract

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -u -m Seizure_Detection.train_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1

# 仅当原长跑已经完成两路评分、且末端因冻结 fold manifest 路径移动而安全失败时使用：
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -u -m Seizure_Detection.finalize_tusz_convnext1d_transformer_fresh_inner0_recovery_v1
```

相关最小回归：

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1.py `
  tests/test_tusz_convnext1d_transformer_resumable_scoring_v1.py `
  tests/test_tusz_convnext1d_transformer_fresh_recovery_v1.py `
  tests/test_tusz_convnext1d_transformer_late_fusion_v1.py `
  tests/test_tusz_convnext1d_transformer_end_to_end.py `
  tests/test_train_tusz_convnext1d_transformer_inner_ablation_v1.py
```

最终相关回归：81 passed。

## 7. 正式结果

### 7.1 总体结果与联合门禁

固定阈值 `0.40237473249435424` 只评估一次，没有阈值搜索、回退阈值或校准。

| 项目 | 实测 | 门限 | 结果 |
|---|---:|---:|---|
| 事件灵敏度 | 0.484797 | >= 0.86124 | 失败 |
| 误报/小时 | 38.607930 | <= 32.8292 | 失败 |
| alarm duty cycle | 0.066764 | <= 0.10 | 通过 |
| preferred RSS 增量 | 506,494,976 B（约 483.03 MiB） | <= 503,316,480 B | 失败，非硬门禁 |
| hard RSS 增量 | 506,494,976 B | < 536,870,912 B | 通过 |
| 两路 future dependency | 0 sample | 0 sample | 通过 |

总体事件结果：592 个事件中检出 287 个、漏检 305 个；产生 25,729 个误报，非发作时长 666.417492 小时。中位检测延迟为 -2.0366 秒。负延迟表示在允许的 30 秒 early-detection tolerance 内，告警早于标注起点出现；不表示读取未来信号或向过去回填告警。

联合门禁未通过，正式决定为：

```text
decision = controlled_stop_no_outer_access
promotion_status = controlled_reject_fresh_inner_confirmation_failed
promotable = false
```

### 7.2 事件时长分层

| 时长 | 事件数 | 检出数 | 灵敏度 | 中位延迟/s |
|---|---:|---:|---:|---:|
| <=10 s | 48 | 19 | 0.395833 | -9.7120 |
| 10–30 s | 230 | 90 | 0.391304 | -2.0615 |
| 30–60 s | 153 | 72 | 0.470588 | -8.42885 |
| >60 s | 161 | 106 | 0.658385 | 1.25895 |

模型在长事件上相对更好，但 `<=10 s` 和 `10–30 s` 灵敏度都低于 0.40，未达到本任务强调的短事件目标。分层表中的误报/小时和 duty 使用同一完整告警流，因此不按事件时长重复拆分。

### 7.3 Window 与概率指标

共评估 2,429,395 个一秒窗口，其中阳性 30,287、阴性 2,399,108。

| 指标 | 实测 |
|---|---:|
| window sensitivity | 0.127910 |
| precision | 0.011721 |
| F1 | 0.021474 |
| specificity | 0.863849 |
| ROC AUC | 0.519077 |
| average precision | 0.012680 |
| Brier score | 0.095846 |

### 7.4 逐患者分布

- 共 503 名 fresh-inner held 患者，其中 95 名含发作事件，408 名无发作事件。
- 含发作患者的事件灵敏度：均值 0.694379，中位数 1.0，IQR 0.333333–1.0，范围 0–1.0。
- 全部患者误报/小时：均值 38.850372，中位数 33.382758，IQR 15.032460–59.529229，范围 0–104.296875。
- 全部患者 duty cycle：均值 0.121788，中位数 0.033552，IQR 0.012645–0.099388，范围 0–0.999214。
- 79 名存在可计算检测延迟的患者：中位数 -3.524 秒，IQR -16.28685–7.220625 秒。

逐患者明细保留在 `result.json -> model_metrics.per_patient`，没有用 pooled 均值替代个体分布。

### 7.5 参数量、运行时间和资源

- 纯 ConvNeXt1D：30,433 参数。
- CNN + Tiny Transformer：74,689 参数。
- 两路合计：105,122 参数。
- Transformer 训练：203.348 秒。
- Transformer 完整评分的 artifact 时间上界：25,382.316 秒，约 7 小时 3 分；对应吞吐约 95.71 decisions/s。
- ConvNeXt 训练加评分的 artifact 时间上界：1,480.708 秒，约 24 分 41 秒。
- 原正式进程直到末端安全失败：27,108.286 秒，约 7 小时 31 分 48 秒。
- 恢复收尾：177.453 秒，其中 ConvNeXt 确定性训练审计 152.489 秒、固定阈值评估 2.888 秒。
- 原正式进程峰值 RSS 增量：506,494,976 B；通过 512 MiB 硬门禁，但超过 480 MiB preferred limit 约 3.03 MiB。

CNN + Transformer 实际保存模型在同一 fresh-inner 患者的 504 个决策点上完成 batch 10/16 复核：最大绝对概率差为 0，固定阈值决策逐点一致，future dependency 为 0。

## 8. 末端路径漂移与恢复证据

原长跑完成 32/32 个 Transformer 患者组、纯 ConvNeXt 完整评分、固定 `maximum` 融合和事件评估后，在末端重算小型来源哈希时发现原路径下的 `patient_fold_manifest.json` 已不存在。异常位置发生在结果发布前，因此原 runner 正确执行了安全失败和句柄关闭，没有发布不完整目标。

随后在仓库内的失败运行归档中找到两个副本，其 SHA-256 均为：

```text
313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083
```

该值与原运行开始时记录的 fold manifest SHA-256 完全一致，证明是路径移动而不是内容变化。恢复器没有恢复或修改共享 v16 路径，而是：

1. 将字节级一致副本快照到独立 staging；
2. 认证原 failure context、原代码哈希和其余冻结来源哈希；
3. 逐组复算 32 个 Transformer 断点的行轴、概率和来源摘要；
4. 验证 staged Transformer 概率与 resume raw 逐点一致；
5. 按完整 record 边界验证 2,429,395 行轴；
6. 分块重算 `maximum(convnext, transformer)` 并与融合文件逐点一致；
7. 确定性重做仅 152.489 秒的 ConvNeXt 训练审计，得到与原模型完全相同的模型 SHA-256；
8. 再次认证 train-only 完整事件真值并重算固定阈值指标；
9. 保留原失败目录，向新 staging 写入结果后原子发布。

模型内容 SHA-256：

- ConvNeXt：`51267bfc171ed6bebdd2fb08cd0b6d673ba2406790ecb58802546e85aa0a22e6`
- CNN + Transformer：`0ca92f197cfac7a55c7deff7ce94af5d5fbd01d0532e6f1f8d416904037bd1e9`

最终 manifest SHA-256：

```text
ccf1cc3a9d56f3d3374e6a71311240f911e6d106527b6b947b931641e89236f6
```

Manifest 绑定 14 个 artifact；发布后全部重算，0 mismatch。`result.json`、`comparison_result.json` 和 `recovery_evidence.json` 的绑定均通过。

## 9. 与 XGBoost / TCN 的结论边界

本次 fresh-inner 运行按用户授权取消 XGBoost 候选门禁，执行完整 timeline dense scan；`xgboost_accessed=false`、`candidate_gate_used=false`、`candidate_record_filter_used=false`。因此结果反映 CNN + Transformer 路线本身，而不是上游候选召回上限。

此前已认证但不可晋级的 XGBoost 候选诊断汇总为事件灵敏度 0.792380、误报/小时 39.771840、duty 0.061374；其 fold 汇总范围与本次 outer2/inner0 fresh held 不完全相同，不能当作严格同 fold 显著性比较。即使只作诊断性参照，本次融合灵敏度 0.484797 明显更低，误报/小时仅从 39.771840 降至 38.607930，约下降 2.93%，远未达到 20% 目标。

TCN 属于并行任务边界，本实验没有读取其文件或指标，统一 `causal_seizure_confirmation_comparison_v1` schema 已保留直接对接字段。当前不能虚构 CNN + Transformer 对 TCN 的胜负结论。

## 10. 最终接受/拒绝结论

拒绝当前 CNN + Tiny Transformer 固定 maximum 路线进入 outer-held 或正式 nested OOF。理由不是资源硬门禁，也不是 XGBoost 候选召回限制，而是 fresh-inner 模型质量本身：

- 总体事件灵敏度仅 0.484797；
- 短事件灵敏度不足 0.40；
- 误报/小时 38.607930，仍高于 32.8292；
- 相对既有 XGBoost 诊断参照的误报下降约 2.93%，未达到 20%；
- window ROC AUC 0.519077，接近随机排序；
- outer2/inner0 只有 57 名训练患者，说明当前一次失败同时受小训练患者集和模型泛化能力影响，不能仅归因于融合算子。

所有结论保持 `promotable=false`，未读取 TUSZ dev/eval、outer-held 波形/分数/真值、XGBoost 分数或 TCN artifact；未提交、未推送。
