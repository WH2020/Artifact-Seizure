# 轻量因果 ConvNeXt1D 候选二级确认设计

## 1. 目标、边界与结论状态

本分支只做 XGBoost 候选报警后的 EEG 序列二级确认。主输入为候选时刻及其之前
30–60 秒的 Ceribell 式 8 导联 EEG；局部分支固定为 2 秒与 5 秒。任何输入窗口的
最后一个采样点都是决策时刻，禁止读取右侧未来数据。

当前已实现正式 candidate store 契约、固定 epoch 的完整 5×4 nested OOF evaluator、
逐 fold 概率/provenance 保存、共享事件后处理与指标，以及真实训练步资源门禁。由于工作区
仍没有满足契约的原始 TUSZ train 候选 EEG store，也没有执行昂贵的真实 5×4 训练，当前
验收结论仍必须为 `controlled_reject`（证据不足），不能用 synthetic 指标替代正式结果。

明确非目标：端到端替换 XGBoost、Transformer/GNN/Mamba、持续概率/负荷附加头、
读取 TUSZ dev/eval、复用历史 dev/eval 指标，以及复制全量 460 维矩阵。

## 2. 数据流与严格因果性

候选数据流：

1. 上游 XGBoost 仅产生候选时刻；候选确认器不改变候选生成逻辑。
2. `CandidateSequenceDataset` 以 `(patient_id, record_id)` 精确寻址 ndarray/memmap。
3. 只切取 `[candidate-history, candidate]`；record 开头不足部分在左侧补零，并产生
   `valid_mask`。不从相邻 record 借样本。
4. `lead_mask` 在 stem 前屏蔽缺失导联；被屏蔽导联的数值不会影响输出。`lead_mask` 与
   `valid_mask` 必须有限、严格二值，且每个候选至少有一个有效导联和一个有效采样。
   mask 外的 NaN/Inf 使用 `torch.where` 安全置零；任一有效导联、有效时刻交集内的
   非有限 EEG 均立即拒绝，避免 `NaN * 0` 继续传播。
5. 所有 depthwise 卷积使用显式左填充；无对称 padding。
6. 2 秒、5 秒和历史分支均采用只在当前时刻左侧滚动的 mask-aware mean。
7. pointwise expansion、GELU、LayerNorm、residual 和最终 head 都只在同一时刻进行。

candidate store 只接受 `convnext1d_candidate_store_v2`。独立 `candidate_store.json` 绑定
`source_split=train` 与 manifest SHA-256，只保留配置以及 records/events；不再接受 v1 中
逐行的 `candidates`/`timeline` JSON。record 元数据含 patient/record、lead mask、时长、
事件和可空 signal path。每条有候选的 record 使用独立 EEG `.npy`。

`candidate_columns` 引用 7 个固定 dtype 的一维 `.npy`：`record_index:int32`、
`end_sample:int64`、`start_seconds:float64`、`label:uint8`、
`artifact_probability:float32`、`timeline_index:int64`、
`xgb_oof_outer_fold_id:int8`。`timeline_columns` 引用 `record_index:int32`、
`issuance_seconds:float64`、`label:uint8`、`artifact_probability:float32`、
`candidate_index:int64`，其中 `-1` 表示非候选。所有数组强制 `allow_pickle=False`、
`mmap_mode=r`，相对路径经 resolve 后必须仍在 store 根目录内。

`CandidateTable`/`TimelineTable` 是 memmap 的轻量 `Sequence` 视图；只有 Dataset 访问某个
candidate 时才生成单个临时 dict 并切取单个 EEG history。加载和正式评估均不构造全量
timeline Python dict。timeline 与 candidate 必须按 record index 分组，加载时预计算
O(records) slices；outer fold 仅拼接 held records（约 1/5）的 issuance/label/artifact 数值
数组。零 candidate record 不需要 signal，也仍保留完整 timeline、事件与监测时长。

store provenance 还必须包含 `dataset_id/dataset_sha256`、`record_universe_sha256`、
`event_truth_sha256`、`candidate_generator_id/candidate_generator_sha256`、
`signal_content_sha256`、`candidate_axis_sha256` 和 `timeline_sha256`。加载器逐个 `.npy`
以固定大小块流式计算文件 SHA-256；candidate/timeline provenance 对排序后的列名、相对
路径、文件 SHA-256、文件字节、dtype 和 shape 做 canonical 汇总。generator
代码/配置指纹与实际输出 axis 指纹分离。正式 CLI 不信任 store 自声明，强制从独立
`--expected-provenance` JSON 读取全部期望字段并逐项比较。每个 candidate 还记录
`xgb_oof_outer_fold_id`，必须等于 validated manifest 对该患者的 outer assignment。

另有 `model_input_contract_sha256`，canonical 覆盖采样率、导联数、历史秒数、2/5 秒局部
窗口、决策窗口秒数、`candidate_axis_sha256`、`timeline_sha256`，以及逐 record 的
patient/record、lead mask 和 signal presence。
因此即使 EEG/候选/timeline 内容本身未变，lead mask 或历史输入定义漂移也会 fail closed。

零 candidate record 允许 `signal_path=null`，不会打开 mmap；一旦 candidate 指向该
record 则拒绝。有 candidate 的 record 必须提供独立且内容已绑定的 `.npy` mmap。
不同 record 不得解析到同一个 signal path；EEG dtype 强制为 float32；
`duration_seconds * sample_rate_hz` 必须为整数且与 signal samples 精确相等。文件先流式
hash，再打开做 shape/dtype/有限值检查，随后重算 digest/size/stat；验证期间发生替换或
写入即按 TOCTOU 变化拒绝。

store 还必须提供完整的 held window timeline 列：record index、window issuance time、
label、artifact probability、candidate index。timeline 在每个
record 内冻结为从 `window_seconds` 开始、以 `window_seconds` 为步长，并覆盖所有满足
`issuance <= duration` 的决策时刻，因此恰好位于 record duration 的末窗也必须进入窗口
指标和候选映射；加载器校验预期行数、首尾和逐点值，截断
前缀或后缀均拒绝。确认概率只回填 candidate
位置，非 candidate 位置明确置 0，再交给共享因果投票/合并/不应期；报警 onset 使用
`end_sample / sample_rate` 的 issuance time，而不是 feature window start，因此延迟不提前。
共享后处理产生的报警 end 会裁剪到 record duration，裁剪后零长度报警丢弃，再进入事件
指标，避免末窗把监测时间外区间计入占空比或事件重叠。
当 `duration < window_seconds` 时允许该 record 有零 timeline 行；fold 指标仍必须从
manifest held 患者与完整 record universe 纳入其 truth 和 duration。阳性短 record 计为
missed event，阴性短 record 进入 nonseizure hours，fold 与 pooled 使用同一口径。

`forward_sequence` 返回每个采样点的概率，便于用“扰动未来、比较过去”的测试直接
证明因果性；候选模式 `forward` 只取最后一个有效采样点。

## 3. 模型与资源

默认模型：8 导联、50 Hz、30 秒历史、宽度 24，三个 dilation stage，每 stage 两个
ConvNeXt block。每个 block 为：

`causal depthwise conv -> LayerNorm -> pointwise expand -> GELU -> pointwise project -> residual`

最终拼接当前表征、2 秒、5 秒和 30 秒历史表征。参数量、参数字节、逐层输出张量体积、
输入字节、运行时间和候选吞吐由 `benchmark_candidate_model` 实测/计算。CPU 上报告的
`hook_tensor_volume_upper_bound_bytes` 是保守的“单次 forward 所有叶子层输出体积之和 +
输入”上界估计，不等同于峰值内存。另报告进程 `rss_before_bytes`、`rss_after_bytes` 和
`rss_delta_bytes`；它只是前后快照，明确标记为 `before_after_not_peak`。CUDA 时同步计时，
但当前 smoke 使用 CPU。

资源门禁默认值：参数不超过 250k、估算激活不超过 256 MiB、候选吞吐不少于
1 candidate/s。除 inference hook volume/吞吐外，必须从 candidate mmap slice 经真实
`DataLoader` 完成至少一次 forward、backward 和 AdamW step，并以 1 ms 轮询记录 CPU
RSS sampled peak。另限制训练 peak RSS 增量不超过 512 MiB、打开 mmap 不超过 2048，
两者均可配置收紧。psutil 不可用时标记 `unavailable_fail_closed` 并判失败，前后近似
不能通过。正式 evaluator 还核对资源报告与 store 当前实际打开的 mmap 数一致；失败时
在任何 inner/outer 模型调用前退出。

store loader 在打开列文件前先保证门限至少容纳固定的 12 个列 mmap；验证列文件后，使用
预计算 record slices 统计 candidate-bearing records，再保证“12 个列 + 有候选 EEG”不超过
`max_open_mmaps`，之后才打开 EEG。任一 hash、dtype、长度、范围、身份、双向映射、完整
首尾或信号验证失败，异常路径都会显式关闭已经打开的所有 memmap。正式 runner 将同一个
`ResourceLimits.max_open_mmaps` 同时传给 loader 和训练资源门禁。

`benchmark_columnar_candidate_store_load` 分开报告 JSON parse seconds、完整验证/load
seconds、1 ms sampled peak RSS delta、open mmaps、candidate/timeline bytes 和门禁结论。
测试固定生成 100,000 timeline rows 与 50,000 candidates；timeline 5 列总有效载荷为
2,500,000 bytes，candidate 7 列为 1,700,000 bytes，并在 benchmark 返回后
立即删除列文件验证 Windows 句柄已释放。默认 load 门禁为 RSS delta 不超过 128 MiB、
load 不超过 30 秒、mmap 不超过 2048；缺少 RSS 测量时 fail closed。

正式 5×4 启动前另运行 `benchmark_formal_plan`：按 record slices 只构建当前 outer 的
数值索引，inner 使用后释放；不保留 20 组 fold 数组，不构造全量 patient/record Unicode
数组、candidate Python int list 或 outer-position dict。它以 1 ms 采样 peak RSS，默认
限制规划峰值增量 128 MiB、运行 30 秒。`formal_plan_resource_report.passed` 不为 true 时
在第一次 evaluator、即全部 25 个模型启动前 fail closed。
基准与正式训练共用 `sample_store_training_indices`：仅在已排序 train 数值索引内按
record 分组采样，不执行 Unicode identity 拼接、全轴 `flatnonzero` 或逐 record 全轴扫描；
generic `sample_candidate_indices` 仅保留给小型非 store 工具。正式 inner fold 逐个构建、
评估并释放，不同时保留四组 inner 索引。
DataLoader 的 `Subset` 直接持有 NumPy 数值索引，不转换为 Python list；外部 evaluator
只收到不可写索引视图，恶意或意外原地修改会立即失败且不污染 planner 状态。50k 门禁
执行与正式路径相同的数值 sampling，并计入 outer、当前 inner、sampled train 的真实
同时存活索引生命周期。

## 4. 数据隔离、fold 与阈值

正式证据升级为 `convnext1d_candidate_store_v3`：公共 records/signals 之外必须提供 5 个
`outer_views`。每个 view 独立绑定 candidate/timeline 列和 `NestedViewAudit`；四路
outer-train 候选只能来自对应 inner-OOF，outer-held 候选只能来自 `outer_final`。
每个 view 的 audit 由 4 个 inner-OOF `StageAudit` 和 1 个 outer-final `StageAudit`
组成，而不是用一个 view 级模型摘要代替五个独立上游模型。每个 stage 独立绑定：
model artifact SHA-256、fit/scored patient、fit/scored source identity SHA-256、fit/scored
完整 timeline label axis SHA-256 与正负/总行数、完整 scored upstream-score axis
SHA-256、冻结 candidate-rule config SHA-256、selection bitmap SHA-256 和唯一 audit index。
25 个 model artifact hash 禁止复用。任一 fit/scored 污染、错误 inner assignment、label/
score/bitmap 漂移、缺 view 或 view/audit fold 不一致均 fail closed。全局 v2 候选轴仅保留
synthetic/store smoke，official formal 明确拒绝其 selection leakage。

`StageAudit` 同时声明安全相对的 `model_artifact_path`、`training_audit_path` 及两份文件
各自 SHA-256；25 个 stage 的 50 个 resolved path 不能复用或 alias。loader 对实际文件
执行流式 SHA-256，并比较 hash 前后 size/mtime，拒绝 TOCTOU 漂移。training-audit 必须是
无额外空白的 canonical JSON，逐字段包含并匹配 stage/fold/audit index、model artifact、
model config/source、fit/scored source identity、label digest/count、upstream score axis、
candidate rule 和 bitmap，不能只在 candidate-store JSON 内填写随机 hash。

official `--expected-provenance` 是独立三层绑定，且缺一不可：`outer_views` 绑定五份底层
store provenance；`outer_view_audit_sha256` 绑定五份 canonical `NestedViewAudit`；
`stage_artifact_sha256` 以 `<outer>:<audit_index>` 绑定 25 组实际 model/training artifact
hash。loader 对 store 内部声明、实际文件和独立 expected 三方比对。因此即使复制 global
score/candidate 后同步重算内部 audit，也不能自行修改独立 expected 来伪装正式证据。

每个 v3 view 还包含 candidate/timeline 两组逐行 selection 列：
`evaluation_outer_fold_id`、`upstream_stage`、`upstream_inner_fold_id` 和
`upstream_audit_index`。outer-train 的每一行必须指向该患者由 frozen manifest 指定的
inner-OOF audit；outer-held 的每一行必须指向唯一 outer-final audit。candidate 对应的
timeline 行必须四列完全一致，零 candidate record 的 timeline 行也执行相同校验。五个
view 之间禁止复用 candidate、timeline 或 selection 文件的 resolved path；candidate 和
timeline audit axis SHA-256 必须分别唯一，selection 文件组的内容轴也必须分别唯一。
因此仅改相对路径、复制同一 selection 列或复用另一 outer 的候选轴均会在训练前拒绝。

每个 view 另有一列覆盖完整 timeline 的只读 `float32 upstream_score` mmap，以及精确的
冻结规则 `{type: score_gte, threshold, version: 1}`。loader 以 65,536 行分块重新计算
`score >= threshold` bitmap，要求它与 timeline `candidate_index >= 0` 完全相等，再按
stage 的 scored patient universe 重算 score axis 与 bitmap hash；因此不能复制一个
global score axis 后只重标 outer/inner token。正式路径逐块向量化校验，不构造全轴
Python row 或全量 bitmap。

公共 signal metadata 按五个 view 的 candidate record union 决定：某 record 只要任一
view 有候选就必须提供 signal，其他无候选 view 允许保留该公共 signal；只有五个 view
全部无候选时才强制 `signal_path=null`。这避免同一 record 在 outer A 有候选、outer B 无
候选时因 B 错误丢弃正式评估仍需的 EEG。

- 数据源字段只能是精确的 `train`；其他值 fail closed。
- 正式 runner 必须校验冻结 manifest：
  `results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42/patient_fold_manifest.json`。
- 冻结 SHA-256：
  `313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083`。
- 正式路径只能由 `load_and_validate_fold_manifest` 返回的已验证对象，经
  `fold_indices_from_manifest` 映射为实际 patient/record 行索引；候选患者全集必须与
  manifest 的 579 位患者完全相同。已验证对象另有 canonical 结构指纹，加载后在内存中
  被改写也会拒绝。随机 fold helper 仅供 synthetic smoke，不得用于正式结果。
- outer test 患者/record 与 outer train 严格隔离；inner validation 与 inner train 同样
  隔离，调用共享 `nested_validation.assert_patient_record_isolation` 验证。
- 阈值只能由完整 inner-OOF 概率拟合。`FrozenThreshold` 为不可变对象，绑定
  `outer_fold_id`、完整 manifest SHA-256 及全部 inner-OOF 患者的 64 位单向哈希；缺少
  任一来源字段、患者覆盖不完整或每行 inner fold ID 与 manifest assignment 不一致时
  拒绝拟合，禁止 outer test 重新选阈值。synthetic smoke 只报告明确标记为
  `synthetic_threshold_not_frozen` 的诊断阈值，不能构造正式 `FrozenThreshold`。
- 候选采样保留全部正例，负例在 `(patient, record)` 内确定性限额抽样。短事件候选
  不设为忽略标签，特别是 `<=10s` 必须正常进入训练和分层验收。
- 每个 outer 的四个 inner 模型均使用固定 epoch，不读取 outer held。四份 validation
  概率必须无重复、无缺失地覆盖完整 outer-train，随后才拟合 `FrozenThreshold`；再在完整
  outer-train 训练一个 final 模型，outer held 只推理一次。不存在 outer early-stop。
- record/timeline 必须覆盖 manifest 的完整 patient/record universe，但 patient 或 record
  可以没有任何 XGBoost candidate。fold index 只映射实际 candidate rows；outer held 的
  patient/record、事件和监测时长则由 manifest held patient 集合与 store record ownership
  决定。零候选阳性 record 必须计为 missed event，零候选阴性 record 仍进入 nonseizure
  hours 与 duty-cycle 分母。`FrozenThreshold` 的概率行只要求完整覆盖所有有候选的 inner
  OOF rows，但 provenance 另绑定完整 manifest outer-train 患者哈希集合。

## 5. 事件口径与统一 schema

正式对照复用共享 `postprocessing.AlarmConfig/build_alarm_intervals` 以及
`metrics.event_metrics/window_metrics/probability_metrics`，并与冻结基线使用相同 outer
folds、候选事件真值、因果投票、不应期和报警合并配置。持续时间分层计算时，非当前层的
真事件作为 `ignored_events` 传入，避免其上的报警被错误计为 false alarm。

真值事件 merge 语义必须在每次运行中显式记录为以下之一，禁止默认混用：

- `overlap_only`：仅合并重叠区间；
- `gap_le_1s`：重叠或间隔不超过 1 秒时合并。

单 fold/跨方案轻量结果仍使用 `candidate_confirmation_comparison_v1`；全局 v2 store 的
synthetic evaluator 使用 `formal_candidate_confirmation_oof_v2`。正式 outer-specific
store 使用 `formal_candidate_confirmation_oof_v3`，避免把五个冻结阈值伪装成单阈值，
并额外携带每个 outer view 的 audit SHA-256、资源报告和 planning 报告。v3 至少含：

- 事件灵敏度、误报/小时、占空比、延迟；
- window metrics；
- 逐患者指标；
- `le_10s`、`10_30s`、`30_60s`、`gt_60s` 四个持续时间分层；
- fold、冻结阈值与模型名。
- manifest 来源、显式事件 merge 语义、完整 `AlarmConfig`、资源报告和验收决定。
- `pooled_oof`：合并 5 个互斥 held fold 的 alarms、全部 truth/durations 后重新调用共享
  事件指标；报告四时长层和全患者。窗口 TP/TN/FP/FN 按各 fold 冻结阈值判定后求和，
  `threshold_policy=per_outer_frozen`、`unified_threshold=null`；AUC/AP/Brier 仅保留 per-fold。

该 schema 不依赖具体序列模型，可供 80 维 XGBoost 基线及另一候选确认方案直接生成
同口径 JSON。accuracy/AUC/F1 只能作为窗口辅助指标，不能代替事件级验收。

## 6. 验收与故障模式

正式 evaluator 虽已实现，但 `assess_acceptance` 仍被硬锁为 `controlled_reject`；即使手工
构造完整 evidence bundle 也不能返回 `accept`，结果 schema 同样拒绝写入 `accept`。只有
真实 TUSZ train-only 运行、可信聚合和独立复核完成后，才可另行启用接受判定。以下条件
是启用前的门禁定义，不代表当前可接受：

1. 完成严格 TUSZ train-only 患者级 nested OOF；
2. 事件灵敏度不低于 80 维 XGBoost 冻结基线（默认 margin 0）；
3. 误报/小时相对基线下降至少 20%；
4. 已校验 manifest 对应完整 5 outer × 4 inner 网格；
5. outer held 患者与 manifest 一致，且全集中每位患者恰好覆盖一次；
6. 每 fold 阈值来源和 manifest 一致、资源门禁通过，事件真值、merge 与 AlarmConfig
   协议在所有 fold 完全相同；
7. 结果 schema 完整且所有数值有限、范围合法、患者与持续时间分层非空。

当前或未来任一条件不满足均为 `controlled_reject`，保留 fold 概率、冻结阈值、资源报告
和分层诊断。结果构造直接复用共享 `postprocessing.AlarmConfig` 校验全部字段和范围；
duration `events` 必须是非负整数，资源失败绝不能与接受结论并存。
关键故障模式包括：候选窗口跨 record、manifest 漂移、outer test 调阈值、未来 padding、
缺导联未 mask、短事件被忽略、两套 event merge 语义混用，以及内存中全量复制特征。

## 7. 可复现命令

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q tests/test_tusz_convnext1d_confirmation.py

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode synthetic-smoke

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode resource-benchmark

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode columnar-store-smoke --candidate-store '<TRAIN_STORE>\candidate_store.json' --expected-provenance '<INDEPENDENT>\expected_convnext_store_provenance.json' --output output/convnext1d_confirmation/columnar_store_benchmark.json

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode nested-store-smoke --candidate-store '<TRAIN_STORE>\candidate_store_v3.json' --expected-provenance '<INDEPENDENT>\expected_convnext_store_v3_provenance.json' --output output/convnext1d_confirmation/nested_store_benchmark.json

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode validate-manifest

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' Seizure_Detection/train_tusz_convnext1d_confirmation.py --mode formal --candidate-store '<TRAIN_STORE>\candidate_store_v3.json' --expected-provenance '<INDEPENDENT>\expected_convnext_store_v3_provenance.json' --epochs 5 --batch-size 8 --formal-output-dir output/convnext1d_confirmation/formal_oof_v3 --output output/convnext1d_confirmation/formal_oof_v3_summary.json
```

`validate-manifest` 只读取 fold 元数据并校验哈希和 5×4 患者分区，不读取历史指标。
`formal` 明确拒绝 v2，首先验证 frozen manifest、五个 outer view 及独立 provenance。
随后依次只打开一个 view 完成真实训练步和 numeric planning 资源预检并立即关闭；只有
五个 view 全部通过才重新逐 view 打开、启动对应四个 inner 模型和一个 final 模型并关闭。
因此任一后续 outer 的资源门禁失败时，全部 25 个 evaluator 调用仍为零。每个 outer 保存候选 index、概率、label
的 `.npz` 与独立 provenance JSON。正式 target 必须不存在；先写唯一 staging，成功后
生成包含 run ID、配置、provenance、资源报告及全部 artifact SHA-256 的
`formal_result.json`，将其 SHA-256 纳入 `run_manifest.json`，最后目录原子 rename；因此
发布 target 自包含全部指标，不依赖可选 CLI summary 副本。失败不污染 target，并在 staging 留
`FAILED.json`，后续可用新 staging 安全重跑。当前未提供真实 train store，所以尚无正式
数值结果，不得给出接受结论。
资源门禁显式统计每个打开 view 的 8 个 selection mmap（candidate/timeline 各 4）和
1 个完整 upstream-score mmap；它们与基础 store mmap 一起接受总 mmap 上限检查。
`open_outer_view` 在打开任何基础 column/signal 前先为这 9 个 v3 mmap 预留预算：总预算
小于最低 21 时立即拒绝，否则只把 `max_open_mmaps - 9` 传给底层 v2 loader，避免基础
store 占满预算后再打开 selection。正式 `run_nested_formal_oof` 在所有 evaluator 前还会
完整执行 `benchmark_nested_selection_validation`，默认 30 秒/256 MiB sampled-peak
fail closed；报告写入 `formal_result.json` 与 `run_manifest.json`。
50k candidate + 100k timeline × 5 view 的 synthetic sampled-peak 基准实测为：总验证
21.03 秒、RSS 峰值增量 122,880 bytes、基础 22 mmap、selection 8 mmap、score 1 mmap、
总峰值 31 mmap，门禁通过。该结果只证明工程资源路径，不是 TUSZ 效能证据。
`run_manifest.json` 还绑定四个 ConvNeXt 交付文件的 SHA-256，以及 Python、PyTorch、
NumPy 和平台版本，便于正式证据审计与复现。正式执行在任何训练前冻结四个交付文件及
实际导入的 `nested_validation.py`、`metrics.py`、`postprocessing.py` 哈希；聚合结束和
原子 rename 前均重新流式哈希，任一源码漂移即 fail closed。manifest 保存启动时快照。

CLI 的 `--output` 汇总 JSON 同样使用同目录临时文件：写入后 flush、`fsync`、关闭句柄，
再通过 `os.replace` 原子替换目标；异常时清理临时文件，不暴露半写 summary。

## packed whole-record signal backend

`packed_signal_shards_v1` 是与 legacy v2/v3 signal `.npy` 路径并列的显式后端，不能混用或
隐式降级。每个 candidate-bearing record 只存一次完整的 `(8, N)`、50 Hz、float32 信号；
单条 record 不跨 shard，shard 上限 256 MiB。固定 dtype 索引保存 patient/record code、shard、
byte offset、samples 和 8 位 lead mask。`PackedSignalSource` 同时最多映射一个 raw shard，返回
只读 record view；切片仍由 `CandidateSequenceDataset` 按绝对 `end_sample` 完成，2 s、5 s 与
60 s 历史使用同一个 record，不为 826,973 个候选复制波形。source 关闭后所有读取 fail closed。

加载前校验 manifest/source-index canonical bytes、完整 SHA-256、固定 dtype/shape、路径不逃逸、
artifact 不别名、offset 对齐/不重叠/不越界、record union 恰等于五个 view 的 candidate-bearing
record union、duration×50 与 samples 一致、lead mask 二值非空，以及 raw signal 分块 finite。
所有 stat/hash 在返回 live source 前复核；验证异常会关闭 mmap，支持 Windows 立即 rename/unlink。
完整 union、真实 prefix smoke 与 injected synthetic 使用三个互斥 scope；默认 loader 只接受
`non_promotable_diagnostic_packed_signals_v1`，并强制冻结 candidate plan/audit/durations、完整
4,282-record union 与交付源码哈希。prefix/synthetic 必须显式开启非正式读取，不能冒充完整 backend。
Dataset 通过 source 的锁内 bounded slice-copy 读取候选历史；直接 record lookup 返回安全只读 snapshot，
所以切换 shard、激活失败或并发 DataLoader 不会留下指向已关闭 mmap 的数组。

## 8. 当前可执行边界与拒绝条件

正式 candidate gate 已在 ConvNeXt 训练前失败：outer 0 在 `alarm duty <= 0.10` 下的最佳事件灵敏度约为
0.737，低于冻结下限 0.80；不可晋级 diagnostic plan 的 pooled XGBoost 基线为事件灵敏度
0.79238、39.77184 false alarms/hour、alarm duty 0.061374。该 diagnostic plan 只用于定位短事件与误报
问题，不能替代正式可行候选计划。

packed held union 为 4,282 records，而严格 held+inner-OOF 候选需要 4,554 records，缺少 272 records；
逐 outer 缺口为 `26 / 93 / 87 / 99 / 134`。因此现阶段明确禁止正式 ConvNeXt nested OOF、阈值拟合、
事件比较和接受判定。允许的下一步只有：完整认证 non-promotable packed target、运行单 outer 的真实
resource-only smoke，并让 v3 diagnostic builder 以结构化 gap evidence 在 staging 前拒绝。

资源 smoke 使用正式默认 `ConvNeXt1DConfig`，只读取候选结束点之前 60 秒波形，执行一次无 optimizer
backward 与有界 held inference；所有模型参数在前后 SHA 必须一致。输出不含临床指标或 checkpoint，
并固定 `promotable=false`、`acceptance_conclusion=controlled_reject`。后续若补齐 272 条 OOF record 并
重新通过 formal XGBoost gate，才可另行授权正式 5x4 训练；本次任务不会自动扩大到 Transformer、GNN
或 Mamba，也不会读取或复用并行 TCN 实现。

## 9. 2026-08-21 最终诊断交付与结论

在用户明确授权“以提速为主，减少不必要校验”后，显式 `--fast-resume` 从只读检查点
`packed_signals_diagnostic_v1_seed42.partial-resume4-b60ffa1c316a4a3ab85969cb116dab7a`
完成并原子发布 train-only packed backend：

- records：4,282；patients：由冻结 held union 决定；shards：18；signal bytes：4,565,182,400；
- 构建 manifest SHA-256：
  `a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34`；
- 构建主流程：1,949.11 s（32.49 min）；RSS sampled peak delta：300,695,552 B，
  小于 536,870,912 B 门禁；
- 2,577 条 closed records 使用 checkpoint shard SHA + 单次 EDF SHA/header metadata 恢复，证据明确
  记录 `closed_signal_content_reverified=false`；剩余 1,705 条由当前严格因果 reader 重新生成；
- 原 `signals-010.raw` 作为 `packed/orphan_signals-010.raw` 保留，不索引、不续写；原 partial 未改写；
- stderr 为空，manifest SHA 独立复算一致。正式 loader 在资源 smoke 中又完成初次/末次完整认证，
  分别耗时 7.94 s / 7.88 s。

单 outer 2、8 train candidates + 8 held candidates、batch 2 的不可晋级资源 smoke 已发布为
`packed_resource_diagnostic_outer2_seed42.json`，SHA-256 为
`8b877229c6659820f18b40f1c2c53c16a6de5b5d8fc9e8f1204b8e9cfda0694a`：

| 项目 | 实测 | 门禁 | 结果 |
|---|---:|---:|---|
| 参数量 | 30,433（121,732 B） | ≤250,000 | 通过 |
| activation upper bound | 38,040,000 B | ≤268,435,456 B | 通过 |
| sampled RSS delta | 428,077,056 B | ≤536,870,912 B | 通过 |
| held throughput | 50.194 candidates/s | ≥1.0 | 通过 |
| open mmap peak / after close | 6 / 0 | ≤8 / 0 | 通过 |
| future samples read | 0 | =0 | 通过 |
| Windows rename probe | true | true | 通过 |
| checkpoint / clinical metrics | 未写 / 未发出 | 必须均不产生 | 通过 |

模型初末参数 SHA 相同；只执行一次无 optimizer backward。正式默认模型为 30 秒历史、2/5 秒局部
分支、30,433 参数；dataset 提供的因果上下文上限为 60 秒。该结果证明资源和后端工程路径，不是
癫痫效能证据。

同口径状态如下：

| 方案 | 事件灵敏度 | FA/h | duty | ≤10 s | 10–30 s | 30–60 s | >60 s | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 80D XGBoost 不可晋级 diagnostic | 0.79238 | 39.77184 | 0.061374 | 0.63694 | 0.70354 | 0.90979 | 0.93197 | formal gate 已失败 |
| ConvNeXt1D | 未运行 | 未运行 | 未运行 | 未运行 | 未运行 | 未运行 | 未运行 | controlled reject |
| 因果 TCN | 统一 schema 已预留；本任务未读取并行实现或结果 | — | — | — | — | — | — | 待独立任务交付 |

ConvNeXt 临床指标未运行不是数据缺失后的静默跳过，而是两道先验门禁的受控拒绝：

1. 正式 XGBoost candidate plan 的 outer 0 在 duty ≤0.10 时最佳 sensitivity 约 0.737，低于 0.80；
2. 当前 packed held union 为 4,282 records，而 held+inner-OOF 需要 4,554，缺 272。diagnostic v3
   builder 已在创建 store 前返回 `non_promotable_nested_candidate_packed_gap_v1`；逐 outer OOF 缺口为
   `26 / 93 / 87 / 99 / 134`，没有创建 `diagnostic_store_v3_seed42`。

上述覆盖缺口已原子固化为机器可读文件 `diagnostic_store_v3_seed42_gap.json`，SHA-256 为
`70586ff1e2370cf684f57bea75bade4c378912f0d7e2c9e4c21cea1b6601104b`。复核耗时 17.60 s；文件绑定
candidate manifest `dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702`
和 packed manifest `a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34`，明确记录
`status=failed`、`promotable=false`、`acceptance_conclusion=controlled_reject`。CLI 仍以失败退出，
不会把 coverage gap 伪装成成功，也没有创建 store 或 staging/FAILED 目录。新增定向 TDD 为
**3 passed + 2 subtests**，并通过 `py_compile`。

因此“事件灵敏度相对 80D XGBoost 非劣、FA/h 至少下降 20%”无法在无泄漏 nested OOF 下验收，最终
结论必须保持 **controlled_reject**。不运行正式 ConvNeXt nested OOF，不手工补写 accuracy/AUC/F1
代替事件指标，也不读取或复用并行 TCN 文件。若未来正式 candidate gate 先通过并补齐 272 条记录，
可直接沿 `formal_candidate_confirmation_oof_v3` schema 生成 XGBoost / ConvNeXt / TCN 同口径结果。

资源 benchmark 的 direct-script CLI 还暴露了两个仅影响入口的包路径问题；现统一在包模式
`Seizure_Detection.optimized_pipeline...` 失败且缺失项恰为 `Seizure_Detection` 时，回退到脚本模式
`optimized_pipeline...`，source path 直接来自同一已导入模块的 `__file__`。其他 import error 不吞掉。
对应 benchmark 测试完整结果为 **23 passed + 4 subtests**，`py_compile` 通过。
