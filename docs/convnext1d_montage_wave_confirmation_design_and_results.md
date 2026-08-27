# ConvNeXt1D 导联组合感知波形确认：设计与结果

## 1. 结论

本分支完成了“ConvNeXt1D-only 候选 + 严格因果、导联组合感知的波形确认”诊断，但最终结论为 **controlled reject**，不授权正式 nested OOF。

- ConvNeXt-only fold 0 基线：事件灵敏度 `0.8121547`，误报 `52.99393/h`，占空比 `0.1566626`。
- v1 逐窗口波形确认：灵敏度升至 `0.9033149`，占空比降至 `0.0761873`，但误报升至 `54.96880/h`。
- v2 候选段内严格因果 running-max：灵敏度 `0.8121547`，误报 `50.18277/h`，仅下降 `5.30%`，占空比仍为 `0.1421135`。
- v3 连续确认锁存上界：4 个连续时长 × 8 个冻结 source 阈值，共 32 个目标辅助组合；没有组合同时满足灵敏度非劣和占空比不高于 10%，验收全通过组合为 0。

因此，当前主要矛盾不再是 Transformer 或波形特征不足，而是 ConvNeXt 候选段的事件化结构：逐窗口删除会产生告警碎片，而段内锁存又会保留过多长伪候选。继续堆叠 Transformer 或确认状态机没有足够证据支持。

## 2. 数据与隔离边界

- 数据源仅为 TUSZ `train`。
- 固定 outer fold 为 2；inner folds `1/2/3` 仅用于拟合、校准和阈值冻结，inner fold `0` 只做一次同折诊断。
- 560 名患者在四个 inner fold 中两两不重叠，每折 140 名患者。
- 未读取 TUSZ dev/eval、outer-held 数据或历史 dev/eval 指标。
- 未打开 XGBoost、TCN、Transformer 概率或模型文件。
- 没有修改共享入口、README、TCN 文件或 v11–v16 文件。
- 所有结论均为 non-promotable same-fold diagnostic。

使用的冻结输入：

- timeline schema SHA-256：`5021493c578fdb702e81542be9002133de0a2ebfb4d347d7f11c82ced3fbdd81`
- packed signal manifest SHA-256：`a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34`
- trusted fallback manifest SHA-256：`5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945`
- v1 结果 manifest SHA-256：`12a9c8c43bb3a18609126741b51a21f410c0ba0ec25db082a9ce3afdb20662fc`

## 3. 方案设计

### 3.1 ConvNeXt-only 候选

候选来源只使用既有严格因果 ConvNeXt1D 分支：8 导联、50 Hz、2 秒与 5 秒局部分支、30 秒历史上下文，参数量 30,433。Transformer 文件不参与哈希、读取、融合或阈值选择。

source inner folds 使用 nested 路由：

- 验证 fold 1：folds 2/3 拟合 Platt 校准器和候选阈值。
- 验证 fold 2：folds 1/3 拟合。
- 验证 fold 3：folds 1/2 拟合。
- fold 0：folds 1/2/3 拟合和冻结候选阈值。

候选阈值选择沿用同一事件真值、1-of-1 因果后处理、0 秒合并间隔和 30 秒不应期。source 目标为事件灵敏度至少 0.80、占空比不高于 0.10；无可行点时使用既有受控 fallback 策略。

fold 0 产生 206,907 个候选窗口；四折合计 652,776 个候选窗口。

### 3.2 49 维严格因果波形特征

每个候选终点只读取当前及历史 EEG，不读取未来，也不回填过去输出。

每导联 5 个特征，共 40 维：

- 2 秒 log RMS。
- 2 秒 RMS / 30 秒历史 RMS。
- 2 秒 log line length。
- 2 秒 line length / 30 秒历史 line length。
- 导联有效 mask。

全局 9 维：

- 30 秒历史覆盖比例。
- common-mode RMS / 导联中位 RMS。
- 导联 RMS 最大值 / 中位值。
- 中位过零率。
- 中位曲率 / RMS。
- 3 维 montage one-hot：`01_tcp_ar`、`02_tcp_le`、`03_tcp_ar_a`。
- 校准后的 ConvNeXt logit。

特征提取按 record 隔离；缺失导联置零并由 active flag 标识。每次最多读取 1,500 个采样点（30 秒），工作内存最多覆盖 3,000 点（30 秒历史 + 30 秒当前组）。四折审计均为 `future_samples_read = 0`。

差分、过零和曲率计算由逐采样循环改为等价向量化。2,048 候选 smoke 的端点特征 SHA-256 完全不变，耗时由 36.281 秒降至 1.067 秒，约 34 倍提速。

### 3.3 轻量确认模型

确认器为 montage-aware robust scaling + L2 线性 logistic model：

- 增量参数 50，总参数 30,483。
- 负样本上限 50,000。
- hard-negative 比例 60%。
- TCP-LE 最低比例 22%。
- 每患者最多 600 个负样本，每 record 最多 100 个。
- 所有正候选保留。

最初 80,000 负样本预算在 source folds 2/3 上受 record 上限约束，最多可取得 50,080 个；因此冻结为 50,000。该修改只使用 source 折的可行性证据，未使用 fold 0 指标。

### 3.4 v2 与 v3 因果状态

v2 在每个连续 ConvNeXt 候选段内输出历史 running-max：

- 当前确认后，候选段后续不因低分而被切断。
- 非候选窗口或 record 边界立即复位。
- 不回填触发前的历史窗口。
- 不会把非候选窗口变为阳性。

v3 要求确认分数连续超过阈值 2/3/4/5 秒后才锁存到候选段结束。v3 仅用于目标辅助可行性上界，不允许作为部署选择或正式 OOF 的依据。

## 4. 结果

### 4.1 fold 0 同口径指标

| 方案 | 事件灵敏度 | 误报/h | 占空比 | 中位延迟/s | 窗口灵敏度 | 窗口特异度 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| ConvNeXt-only 候选基线 | 0.8122 | 52.9939 | 0.1567 | -1.7573 | 0.5589 | 0.7288 | 参考 |
| v1 波形逐窗口确认 | 0.9033 | 54.9688 | 0.0762 | 0.0000 | 0.5104 | 0.8153 | 拒绝：误报增加 3.73% |
| v2 候选段 running-max | 0.8122 | 50.1828 | 0.1421 | -0.0211 | 0.5429 | 0.7594 | 拒绝：误报仅下降 5.30%，占空比失败 |

验收门槛：相对基线灵敏度下降不超过 0.02、误报至少下降 20%、占空比不高于 0.10、TCP-LE 负窗 FPR 至少下降 30%。

### 4.2 事件时长分层

| 方案 | ≤10 秒 | 10–30 秒 | 30–60 秒 | >60 秒 |
|---|---:|---:|---:|---:|
| ConvNeXt-only 基线 | 0.6250 | 0.7876 | 0.7609 | 0.8936 |
| v1 波形确认 | 0.8750 | 0.8850 | 0.8696 | 0.9504 |
| v2 running-max | 0.5625 | 0.7876 | 0.7717 | 0.8936 |

按 10–30、30–60、>60 秒三个 stratum 的事件数加权，v1 的 >10 秒灵敏度为 `(100 + 80 + 134) / (113 + 92 + 141) = 0.9075`；该口径下误报仍为 `54.9688/h`。v2 的对应值为 `(89 + 71 + 126) / 346 = 0.8266`，误报为 `50.1828/h`。

### 4.3 误报根因

v1 的负类阳性窗口从 193,762 降到 131,970，减少 31.89%，且没有新增非候选阳性窗口。这说明波形特征确实能删除大量伪阳性窗口。

按 montage：

| Montage | 基线负窗 FPR | v1 负窗 FPR | 相对下降 |
|---|---:|---:|---:|
| 01_tcp_ar | 0.2060 | 0.1597 | 22.49% |
| 02_tcp_le | 0.7149 | 0.4299 | 39.87% |
| 03_tcp_ar_a | 0.1756 | 0.1004 | 42.84% |

但 v1 误报告警数约从 10,519 增至 10,911。逐窗口删除把原候选段切成更多短段，在相同 30 秒不应期下形成更多独立告警：v1 阳性段数为 40,960，高于基线候选的 38,456。

v2 将阳性段数降到 35,638，误报相对基线下降 5.30%，但为了保持灵敏度保留了 171,944 个负类窗口，占空比回升到 14.21%，TCP-LE 负窗只下降 8.48%。因此“防碎片”和“删伪窗”在当前分数上不能同时满足门槛。

v3 进一步验证了这一结构性矛盾：2/3/4/5 秒连续确认 × 8 个冻结 source 阈值共 32 点，目标折上连“灵敏度非劣 + 占空比 ≤10%”的组合都为 0；即使允许目标辅助排序，也不存在验收点。

### 4.4 逐患者分布（v1）

- 140 名患者。
- 误报/h：P25 `35.28`，中位 `54.51`，P75 `74.63`，最大 `111.73`。
- 占空比：P25 `0.0248`，中位 `0.0469`，P75 `0.1273`，最大 `0.9096`。
- 事件灵敏度：中位 `0.0`，P75 `0.6`；该统计包含无事件患者，因此需与事件患者子集结合解释。
- 有有限延迟的 37 名患者：延迟中位 `-2.49` 秒，P25 `-12.71` 秒，P75 `9.01` 秒。

## 5. 资源与吞吐

### 5.1 向量化真实信号 smoke

- 候选：2,048。
- 特征：`(2048, 49)`，401,408 B。
- 特征耗时：1.067 秒，1,919 候选/秒。
- 峰值 RSS 增量：355,561,472 B，约 339.1 MiB。
- 严格因果：未来读取 0；最大单次读取 1,500 samples。
- 资源门禁：通过。

### 5.2 完整 v1 诊断

- 总耗时：181.255 秒。
- 候选路由：22.054 秒。
- 四折特征提取：137.154 秒。
- 最终线性模型拟合：0.683 秒。
- fold 0 特征吞吐：4,580 候选/秒。
- fold 0 线性推理：1,478,602 候选/秒。
- 四折特征缓存：127,944,096 B，约 122.0 MiB。
- 峰值 RSS 增量：499,699,712 B，约 476.6 MiB。
- 首选 480 MiB 与硬上限 512 MiB 门禁均通过。

## 6. 测试与验证

新增测试覆盖：

- 特征 shape、dtype、有限值和只读输出。
- 未来扰动不影响过去输出。
- record 隔离、record re-entry 拒绝和序列边界。
- 缺导联 mask。
- 有界读取和有界工作集。
- 确定性、montage 分层 hard-negative 采样和患者/record 上限。
- 线性确认器确定性。
- confirmation-only，不新增非候选窗口。
- source/target 患者隔离、阈值冻结和 non-promotable 运行契约。
- running-max 严格因果、碎片数单调不增。
- 连续确认锁存、不回填、record 复位和非法参数。
- v3 目标辅助上界显式禁止部署晋级。

最终相关回归：`27 passed`。

## 7. 可复现命令

在子仓库根目录执行：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest `
  tests\test_tusz_convnext1d_montage_wave_confirmation_v1.py `
  tests\test_train_tusz_convnext1d_montage_wave_confirmation_fold0_v1.py `
  tests\test_tusz_convnext1d_montage_wave_episode_v2.py `
  tests\test_evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2.py `
  tests\test_tusz_convnext1d_montage_wave_latch_v3.py `
  tests\test_diagnose_tusz_convnext1d_montage_wave_latch_feasibility_v3.py -q

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.train_tusz_convnext1d_montage_wave_confirmation_fold0_v1 `
  --smoke `
  --output-dir output\convnext1d_montage_wave_confirmation\fold0_smoke_vectorized_v1_seed43

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.train_tusz_convnext1d_montage_wave_confirmation_fold0_v1

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.evaluate_tusz_convnext1d_montage_wave_episode_fold0_v2

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m `
  Seizure_Detection.diagnose_tusz_convnext1d_montage_wave_latch_feasibility_v3
```

所有正式输出采用拒绝覆盖和原子发布；重复运行需指定新的 `--output-dir`。

## 8. 后续建议

不建议继续 Transformer、线性波形确认器或更多候选段锁存规则。若继续研发，应把改动前移到 ConvNeXt 的训练目标和候选事件定义：

1. 使用 source nested OOF 的事件/告警段级目标，而不是继续优化逐窗口分类。
2. 对每个候选段学习“是否值得发出一次通知”和首次可确认时刻，直接约束误报通知数。
3. 按 TCP-LE、长伪候选和高误报患者做 source-only hard-negative episode 采样。
4. 在任何新训练前先证明 source folds 上存在“灵敏度非劣、占空比 ≤10%、误报下降 ≥20%”的可行点；否则继续 controlled reject。

正式结论保持：**不接受，不晋级，不运行正式 nested OOF。**
