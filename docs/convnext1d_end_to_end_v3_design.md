# 纯 ConvNeXt1D v3：可信流式信号与同期证据设计

## 1. 结论与范围

v3 不改变已发布的 v1/v2 文件或结果。它用独立文件修复 v2 复核中确认的两个证据缺口，并将 dense scoring 改为严格有界的因果分块读取：

1. v2 fallback NPZ 只能证明“内部自洽”，不能独立证明来自冻结 EDF；v3 必须重新读取 TUSZ train EDF，并将 EDF、v2 bundle、重采样信号和 raw 文件四类 SHA-256 绑定到外部冻结清单。
2. v2 失败恢复目录没有在失败发生时保存代码/数据哈希；v3 在任何训练或打分之前冻结依赖哈希，失败证据同时保留启动值和失败时复算值。
3. v2 dense scoring 会先复制完整 record；v3 每次只读取“本 chunk + 完整解析左上下文”，禁止调用 whole-record 接口。

本阶段不读取 TUSZ dev/eval，不使用 XGBoost 选择记录、窗口或候选时刻，不访问或修改 TCN 实现。XGBoost 仅保留为最终 outer-held 后的同口径基线。

## 2. 需求映射

| 需求 | v3 设计 | 验收证据 |
|---|---|---|
| 严格因果 | 每个 body chunk 仅读取 `[body_start-left_context, body_stop)`；输出只取 `(body_start, body_stop]` 的决策点 | 与 v2 full-record 输出逐点等价；未来依赖样本数为 0 |
| train-only | 清单固定 `source_split=train`；正式构建复用冻结 timeline、train audit、duration/event 与 packed manifest 哈希 | manifest source snapshot 与启动代码哈希 |
| 来源可信 | 原 EDF 重读结果必须与 v2 bundle 逐位一致，再发布 little-endian float32 raw | EDF、bundle、signal、raw 四类 SHA-256 |
| 资源有界 | raw 通过只读 mmap 读取一个因果 slice；不保留 persistent mmap | 最大 slice 样本/字节、RSS delta、吞吐 |
| 可恢复证据 | 训练前冻结 code/source/cache manifest；失败时复算并报告 drift | `convnext1d_end_to_end_failure_evidence_v3` |
| 并发隔离 | 所有新增实现使用 v3 独立文件；不修改 v1/v2、TCN、README、共享入口或 v11–v16 | 工作区状态与代码哈希 |

## 3. 模块与数据流

### 3.1 可信 fallback preparer

文件：`Seizure_Detection/prepare_tusz_convnext1d_streaming_fallback_v3.py`

对 packed store 未覆盖的 775 条记录，按冻结 timeline 的 record code 顺序执行：

1. 验证 v2 NPZ 的 schema、record/patient 身份、样本数、lead mask、signal SHA 和 bundle SHA。
2. 从冻结 train audit 解析 EDF 路径，复算 EDF SHA。
3. 调用正式 Ceribell8 reader，严格因果重采样到 50 Hz，允许缺失导联。
4. 要求重读 lead mask 与 signal 与 v2 NPZ 逐位一致。
5. 原子写入 `records/record-xxxxx.f32`，再复算 raw SHA 与字节数。
6. 全部记录完成后原子发布 canonical `trusted_manifest.json`；正式全量 scope 才标记 `promotable=true`，prefix smoke 永远为 false。

目标已存在时拒绝覆盖。失败保留唯一 staging 目录和同期 `FAILED.json`，不会伪装成完整目标。

### 3.2 可信流式 source

文件：`Seizure_Detection/optimized_pipeline/convnext1d_end_to_end_signal_source_v3.py`

`TrustedFallbackRawSourceV3` 要求调用方提供：

- 预期 manifest SHA-256；
- 精确 expected record-code universe；
- 正式运行还要提供预期 scope 和 promotable 状态。

构造阶段验证 canonical JSON、完整记录集合、安全相对路径、raw size/SHA、signal/raw SHA 一致性和文件状态。每次 `read_slice` 再验证 record/patient 身份与文件状态，只复制请求区间，并在 Windows 上立即关闭 mmap。

`StreamingHybridSignalSourceV3` 将已有 4,282 条 packed 记录和 775 条 trusted fallback 记录合并，但只公开 bounded `read_slice`；`read_record` 明确报错。

### 3.3 流式 dense scorer

文件：`Seizure_Detection/optimized_pipeline/convnext1d_end_to_end_single_fold_v3.py`

设分块主体长度为 `B`，模型解析左上下文为 `L`。第 k 个主体区间为 `[s,e)`，实际读取范围为：

`[max(0, s-L), e)`

模型只保留结束点落在 `(s,e]` 的 1 Hz 输出。由于 ConvNeXt block、历史聚合和局部分支全部严格因果，`L=required_left_context_samples` 足以使结果与完整 record 扫描一致。每条 record 独立重置；跨 chunk 要求 lead mask 与 EDF fingerprint 不变。

峰值信号请求复杂度为 `O(8 × (B+L))`，与 record 总时长无关。

### 3.4 同期失败证据

文件：`Seizure_Detection/optimized_pipeline/convnext1d_end_to_end_evidence_v3.py`

`freeze_run_provenance_v3` 必须在训练前执行，保存代码、固定数据源和 trusted manifest 的启动 SHA。`build_failure_evidence_v3` 不覆盖启动 SHA，而是追加失败时复算 SHA、异常类型/消息、资源状态、耗时与 drift 标志。

## 4. TDD 与门禁

v3 首次测试按预期以 `ModuleNotFoundError` 失败，之后实现转绿。定向测试覆盖：

- manifest/raw/identity 绑定与篡改拒绝；
- EDF 重读和 causal 50 Hz signal 逐位一致；
- bounded scorer 不调用 `read_record`；
- 流式结果与 v2 full-record 结果逐点等价；
- chunk 最大请求不超过 `chunk_samples + required_left_context_samples`；
- 启动哈希保留与失败时源码漂移报告。

既有 v1/v2 测试继续承担模型 shape、未来扰动、患者/record 隔离、边界、缺导联 mask、确定性、阈值冻结、采样、事件/窗口/患者/时长分层指标等回归。

后续模型原生困难负例阶段继续按 TDD 执行：先因缺少独立模块失败，再覆盖预算保持、阳性锚点保持、患者隔离、事件前后保护区、确定性、教师 artifact 篡改拒绝以及 warm-start 微调计划。最终组合回归为 43/43。

### 资源门禁

- 最大 sampled process RSS delta：512 MiB。
- 在启动任何新训练前，要求 source/provenance smoke 和真实 record streaming benchmark 均通过。
- 正式 5×4 nested OOF 仍禁止；当前只允许 train-only outer2 诊断。

## 5. 已完成的真实 smoke 与完整 source 门禁

2026-08-23 对正式 fallback record code 7 执行 train-only 重读和发布：

- 记录时长：306 秒；raw：489,600 字节。
- smoke manifest SHA-256：`039ce5ed328d5e2a7f113894bbeba9947ee937bfc0aa03c0ec016bbea87f9582`。
- 默认模型参数：30,433；参数字节：121,732。
- 解析左上下文：1,583 samples；60 秒 chunk 最大请求：4,583 samples / 146,656 字节。
- 306 个决策打分耗时：0.17695 秒，约 1,729 EEG 秒/墙钟秒。
- sampled RSS delta：23,805,952 字节（约 22.7 MiB），通过 512 MiB 门禁。
- whole-record read：0；future dependency samples：0。

该 smoke scope 为 `official_train_fallback_prefix_smoke` 且 `promotable=false`，不能代替 775 条完整清单。

完整 trusted fallback 随后已发布：

- 775/775 条记录；raw 总字节 680,328,000；构建耗时 451.12 秒。
- 完整 manifest SHA-256：`5e8e7fc71bbc180544cad37a1c5a898cdb4ba7cb9c8d8a5fc4cd5b8fe1171945`。
- scope：`complete_official_train_fallback`；promotable：true。
- 构建前后五份关键实现哈希一致；零 EDF、lead mask 或重采样 signal mismatch。
- 全 manifest 重认证耗时 1.34 秒。
- 对最长 1,800 秒 fallback record 3987：打分 0.842 秒，约 2,138 倍实时；RSS delta 24,997,888 字节；最大读取仍为 146,656 字节；whole-record read 为 0。

训练微基准使用同一 inner1 的 512 条 train-only 样本：

| 训练方式 | 样本/秒 | 优化器步数 | sampled RSS delta |
|---|---:|---:|---:|
| v2 batch 4 | 52.98 | 128 | 105,594,880 B |
| v3 batch 8 + buffer 256 | 66.81 | 64 | 85,028,864 B |
| v3 batch 16 + buffer 256 | 67.85 | 32 | 140,488,704 B |
| v3 batch 32 + buffer 512 | 59.02 | 16 | 376,893,440 B |

当时的训练充分度消融采用 batch 8，而不是只追求更大 batch：它接近最高吞吐，内存最低，并在两个 epoch 下保持与 v2 单 epoch 相同数量级的优化器更新。

## 6. 可复现命令

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe -m pytest tests/test_tusz_convnext1d_end_to_end_v3.py -q

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/prepare_tusz_convnext1d_streaming_fallback_v3.py --output-dir output/convnext1d_end_to_end/train_streaming_fallback_v3_smoke1_seed42 --limit-records 1

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/benchmark_tusz_convnext1d_end_to_end_streaming_v3.py output/convnext1d_end_to_end/train_streaming_fallback_v3_smoke1_seed42/trusted_manifest.json --expected-manifest-sha256 039ce5ed328d5e2a7f113894bbeba9947ee937bfc0aa03c0ec016bbea87f9582

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/prepare_tusz_convnext1d_streaming_fallback_v3.py --output-dir output/convnext1d_end_to_end/train_streaming_fallback_v3_seed42

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_hard_negative_ablation_v3.py

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe Seizure_Detection/train_tusz_convnext1d_hard_negative_finetune_ablation_v3.py
```

## 7. 验收状态

v3 当前只修复来源认证、内存和失败证据，不改变 v2 已发布的模型指标。因此模型质量结论仍是 `controlled_reject`：v2 outer2 sensitivity 0.773463，低于 80 维 XGBoost 的 0.938511；虽然 FA/h 降低 41.14%，但不满足灵敏度非劣要求。

完整可信清单、训练充分度、事件均衡采样以及两种模型原生困难负例方案均已完成。四类 inner1 诊断都没有同时满足灵敏度与误报门禁；其中 fresh hard-negative 方案还超过资源上限。因此不再启动独立 v3 outer2，任何现有 smoke/single-inner artifact 均不得晋级。

## 8. 模型原生困难负例设计决策

困难负例由已冻结的事件均衡 ConvNeXt 在完整 inner-train 时间轴上产生，不使用 XGBoost candidate。选择器排除发作前 30 秒和结束后 60 秒，按教师概率降序、record 限额和最小间隔采样，并保留全部阳性 run 锚点。

第一种方案保持原 13,014 行预算并替换 60% 负例，从随机初始化训练；它提高了最高灵敏度但使达到参考灵敏度时最低 FA/h 升至 71.85，RSS delta 为 607,764,480 B。第二种方案认证并复用同一 train-only teacher cache，从教师 state warm-start，以 3e-4 学习率在 3,874 阳性、1,828 困难负例和 1,828 背景负例上微调；冻结结果 sensitivity 0.80861、FA/h 51.6550、duty 0.58043。

两种方案均不存在满足参考灵敏度、误报上限和 duty≤0.10 的联合阈值。详细证据见 `docs/convnext1d_hard_negative_v3_design_and_results.md`。
