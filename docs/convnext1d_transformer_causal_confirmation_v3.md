# ConvNeXt1D + Transformer 因果候选确认 v3

## 1. 结论先行

本实验已完成 TUSZ `train` 内、outer 2 训练区的 source-only 嵌套 OOF
门控和 inner fold 0 诊断评估。最终结论为：

`controlled_reject_stage_a_proxy_failed`

v3 严格保持了 fold 0 基线事件灵敏度 `0.8011049724`，但误报仅从
`45.64359957 FA/h` 降到 `45.32621030 FA/h`，相对下降 `0.6955%`；占空比
仍为 `0.11351294`。这远低于至少 `20%` 的误报降幅，也没有通过
`duty <= 0.10`、Transformer-only 误报下降至少 `40%`、TCP-LE 负窗 FPR
下降至少 `30%` 三项门禁。因此不得据此启动昂贵波形重训，也不得晋级
outer-held 或 TUSZ dev/eval。

## 2. 数据边界与可晋级性

- 数据源仅为 TUSZ `train`。
- outer fold 固定为 2，但 outer-held 波形、标签和事件区间均未读取。
- source inner folds 为 1/2/3；目标诊断 inner fold 为 0。
- source 阈值使用 1/2/3 内部再次交叉拟合的 OOF 结果；fold 0 不参与
  模型拟合或阈值选择。
- 未读取 XGBoost、TCN、模型 checkpoint 或波形。
- `require_guard_present=false`；没有重新引入 require guard。
- inner fold 0 已在历史实验中见过，因此本结果始终
  `same_fold_posthoc_diagnostic=true`、`promotable=false`。
- 未修改共享入口、README、v11-v16 或任何 TCN 文件。

## 3. 模型与确认语义

门控输入只来自已认证的 ConvNeXt1D 与 Transformer OOF 分数，特征全部
为当前或历史值：

- 两分支当前 logit、最小/最大值和分歧；
- 3 秒、5 秒 record 内尾随均值；
- 只看过去 60 秒的稳健归一化；
- record 边界无条件复位；
- 历史覆盖比例。

线性门控仅增加 16 个参数（15 个权重和 1 个偏置）。最终总参数口径为
复用的 105,122 个分支参数加 16 个门控参数，即 105,138。

v3 的关键约束为“只确认、不新增”：

```text
最终告警候选 = 原最大融合候选 AND (门控分数 >= 冻结阈值)
```

因此门控只能删除原候选。实际 fold 0 新增负窗候选数为 0。

## 4. 采样与阈值冻结

门控训练包含全部正窗，以及最多 80,000 个负窗：

- 60% 为高分硬负样本；
- TCP-LE 至少占负样本的 22%；
- Transformer-dominant 至少占 35%；
- 每患者最多 600 个负窗；
- 每 record 最多 100 个负窗；
- 类别质量权重恢复原始时间轴类别质量。

最初的 300/patient、40/record 上限在多名患者仅有 1-2 个 record 的实际
分布下，理论容量只有 39,381-50,205，低于 72,000 的最小填充量。修正后
三种两折训练组合均可抽满 80,000；TCP-LE 实际占比 22.99%-25.71%，
三折最终训练为 36.14%。这项调整不改变模型或验收门槛。

source 1/2/3 的候选基线先在 source 内嵌套生成，其事件灵敏度为
`0.7017543860`。确认门控的 source 非劣下限因此冻结为 `0.6817543860`
（允许下降最多 0.02），占空比上限仍为 0.10。最终 source 阈值
`0.02339795344`，选择点为：

- 事件灵敏度：`0.7043859649`
- FA/h：`44.30467023`
- 占空比：`0.08896664043`

阈值选择全过程未使用 fold 0。

## 5. fold 0 同口径结果

| 指标 | 最大融合基线 | 因果确认 v3 | 变化/判定 |
|---|---:|---:|---|
| 事件灵敏度 | 0.8011049724 | 0.8011049724 | 非劣通过 |
| FA/h | 45.64359957 | 45.32621030 | 下降 0.6955%，未达 20% |
| 占空比 | 0.1176408734 | 0.1135129389 | 未达 <=0.10 |
| 中位检测延迟（秒） | 1.7866 | 1.2651 | 改善 |
| <=10 秒灵敏度 | 0.6250 | 0.6250 | 不变 |
| 10-30 秒灵敏度 | 0.7345132743 | 0.7345132743 | 不变 |
| 30-60 秒灵敏度 | 0.7173913043 | 0.7173913043 | 不变 |
| >60 秒灵敏度 | 0.9361702128 | 0.9361702128 | 不变 |

误报代理门禁：

| 门禁 | 要求 | 实际 | 判定 |
|---|---:|---:|---|
| Transformer-only 负窗减少 | >=40% | 3.2084% | 失败 |
| TCP-LE 负窗 FPR 减少 | >=30% | 0.7363% | 失败 |
| 最终 FA/h | <=36.7422 | 45.3262 | 失败 |
| 新增基线外负窗候选 | 0 | 0 | 通过 |

逐 montage 负窗 FPR：

| Montage | 基线 | v3 | 相对下降 |
|---|---:|---:|---:|
| 01_tcp_ar | 0.14416088 | 0.14124121 | 2.0253% |
| 02_tcp_le | 0.63891695 | 0.63421277 | 0.7363% |
| 03_tcp_ar_a | 0.13981028 | 0.13641517 | 2.4284% |

## 6. 误报根因判断

已证实：

1. 原最大融合误报高度集中于 Transformer-only 分支和 TCP-LE montage。
2. v2 将门控当作独立分类器时，会产生大量基线外新候选；事后阈值
   `0.03017018` 下新增 47,311 个负窗，虽保持约 0.796 的事件灵敏度，
   FA/h 仍为 41.56，仅下降约 8.94%。
3. v3 强制候选确认后，新候选归零，但门控为了保持事件灵敏度，只能删除
   约 1.54% 的基线阳性负窗；Transformer-only 和 TCP-LE 的大多数误报
   分数与真事件仍重叠。
4. 因此当前瓶颈不是阈值或“是否允许新增告警”，而是仅凭两个分支分数及
   其短历史，缺少区分 TCP-LE 假阳性与真实癫痫形态的信息。

基于证据的推断：下一阶段若继续，应引入波形级形态或质量信息，而不是继续
调整线性分数门控阈值。该推断尚未通过新的冻结外折验证。

## 7. 资源基准

完整 fold 0 smoke：

- 738,099 行、15 个特征；
- 特征提取 0.577 秒；
- 峰值 RSS 增量 270,946,304 B（约 258.4 MiB）；
- 资源门禁通过。

完整 v3 代理：

- 总运行时间 36.58 秒；
- fold 0 门控推理吞吐约 8,048,106 行/秒；
- 峰值 RSS 增量 500,940,800 B（约 477.7 MiB）；
- 480 MiB 推荐门限与 512 MiB 硬门限均通过。

v2 曾因 source 大数组在最终拟合期间仍驻留而达到 540,143,616 B；v3 在
阈值冻结后立即释放这些数组，降低约 37.4 MiB（39.2 MB），并通过资源门禁。

## 8. 产物与复现

主要产物：

- `output/convnext1d_transformer/outer2_inner0_causal_gate_proxy_smoke_v2_seed43`
- `output/convnext1d_transformer/outer2_inner0_causal_confirmation_proxy_v3_seed43`

正式 v3 manifest SHA-256：

`25cfe070dd964bc49af888f341be39d2598bb84cd71be5fc3951f7d52b2944cc`

相关测试：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest `
  tests\test_tusz_convnext1d_transformer_causal_gate_v2.py `
  tests\test_train_tusz_convnext1d_transformer_causal_gate_fold0_v2.py -q
```

查看冻结契约（不会创建输出）：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.train_tusz_convnext1d_transformer_causal_gate_fold0_v2 `
  --dry-run-contract
```

重新跑 smoke 或完整代理时必须指定新目录，因为运行器拒绝覆盖已有证据：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.train_tusz_convnext1d_transformer_causal_gate_fold0_v2 `
  --smoke --output-dir output\convnext1d_transformer\causal_gate_smoke_rerun

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.train_tusz_convnext1d_transformer_causal_gate_fold0_v2 `
  --output-dir output\convnext1d_transformer\causal_confirmation_v3_rerun
```

## 9. 下一步门槛

本轮停止，不执行波形重训。若要开启新的、明确授权的阶段，建议只考虑一个
最小波形级方案：在原最大融合候选上加入 montage-aware 的严格因果波形
确认器，显式使用当前/历史 EEG 的形态和信号质量特征；仍以 source-only
嵌套 OOF 冻结阈值，并先要求单折达到：

- 事件灵敏度相对基线下降不超过 0.02；
- FA/h 至少下降 20%；
- 占空比不超过 0.10；
- TCP-LE FPR 至少下降 30%；
- 资源小于 512 MiB。

在这五项同时通过前，不运行正式 outer nested OOF，不读取 outer-held 或
TUSZ dev/eval。
