# ConvNeXt1D train-only nested store 与 XGBoost stage 设计

## 范围与当前结论

当前实现提供三个后续训练前置能力：

1. 将 TUSZ train 的压缩 80 维 NPZ 以低 RAM 方式转换为可 memmap 的列式文件；
2. 将单个 train EDF 转换为严格因果、50 Hz、8 导联 float32 EEG；
3. 以冻结配置构建单个 XGBoost stage，或原子编排完整 5×(4 inner + 1 outer-final)
   的 25-stage 上游概率 bundle。

当前仍不选择候选阈值、不生成 raw candidate store、不实现正式 ConvNeXt OOF，也不产生
最终接受结论。25-stage bundle 只解决冻结 manifest 下的上游 XGBoost 概率来源。

## 来源绑定

正式输入固定为 train-only 三件套：

- `tusz_v2_0_6_train_ceribell8_windows.npz`
- `tusz_v2_0_6_train_ceribell8_audit.json`
- 冻结的 `patient_fold_manifest.json`

转换前验证：

- audit `split` 及每条 record `split` 必须为 `train`；
- feature schema 必须为 `ceribell8_robust80_v1`，80 维、1 秒窗口；
- audit record ranges 的窗口总和必须与 retained rows 完全相等；
- patient/record 身份非空，record 全局唯一；
- manifest 必须是 5 outer × 4 inner，患者全集与 audit 完全一致；
- 每个 outer 的 held/training 患者集合必须构成全集无交集分区，并与 assignment 一致；
- 每个 outer 的 4 个 inner fold 必须各自完整分割 outer-train，fold ID 严格为整数且恰为
  `0..3`；5 个 outer ID 同理必须唯一且恰为 `0..4`；
- NPZ 中的 patient/record 字符串和 starts 必须逐块匹配 audit 推导的 record ranges；
- 三个正式来源绑定固定 SHA-256（NPZ `afa0...be28`、audit `1e4a...1c8`、manifest
  `313d...083`）；输入在转换开始和原子发布前各复核一次，阻止中途替换；
- 只有固定来源且全量行转换才标记 `complete_official_train/promotable=true`；record-prefix
  和测试注入的自定义 fingerprint 一律显式为 `non_promotable`。公开 API 默认拒绝自定义
  fingerprint，synthetic 测试必须显式开启 `allow_non_frozen_*`，CLI 不提供该开关；
- 输出数据列、`records.jsonl` 与 `patients.json` 均记录 SHA-256；validator 还会重建
  record ranges、patient/record code 和 outer fold 映射，不能只靠文件大小通过。

## 压缩 NPZ 流式读取

`NpyZipMemberReader` 直接打开 NPZ ZIP member，解析 NPY magic、版本、header length、
dtype、shape 和 order；拒绝 object dtype、Fortran order、非法 shape 和尾随 payload。
NPY header、dtype itemsize 和 member payload 有显式上限，header 解析异常会关闭 ZIP 句柄。
数据按固定行数读取，不调用 `np.load` 读取大成员。

正式列式文件：

| 文件 | dtype | 形状/语义 |
|---|---|---|
| `features.f32` | little-endian float32 | `(rows, 80)` |
| `labels.i8` | int8 | binary label |
| `patient_code.u16` | uint16 | patient dictionary code |
| `record_code.u16` | uint16 | contiguous record code |
| `starts.f64` | float64 | record-local window start |
| `outer_fold.i8` | int8 | frozen outer assignment |
| `records.jsonl` | JSONL | record range、EDF path、duration、codes |
| `patients.json` | JSON | patient code 与 outer fold |
| `schema.json` | JSON | schema、来源/输出 SHA、资源证据 |

Unicode identity member只分块解码并验证，不以膨胀后的 Unicode 数组落盘。`max_rows`
smoke 只允许停在完整 record 边界，不能切断 record。输出先写唯一 sibling staging 目录，
全部列大小、hash 和 fold 值验证通过后才原子发布；失败时只清理由本次调用创建的 staging。

资源报告使用 psutil 每 10 ms 采样进程 RSS，字段为 `sampled_peak_rss_bytes`，不是操作系统
级精确峰值。默认块 32,768 行约含 10 MiB feature payload；block bytes 和 sampled RSS
delta 都有可执行门禁。RSS 以转换阶段及 validator/末次输入 hash 阶段两段采样的绝对峰值
合并后再决定是否发布；EDF 读取另有单 record source-sample 上限。

## 严格因果 50 Hz 时间契约

`causal_resample_ceribell8` 输入为 `(source_samples, 8)`，输出为 `(8, output_samples)`
float32。处理顺序：

1. 验证 lead mask 有限、二值且至少一个有效导联；
2. mask 外 NaN/Inf 使用 `np.where` 安全置零；有效导联中的非有限 EEG 立即拒绝；
3. 使用奇数长度低通 FIR 和零初态 `lfilter`；每次函数调用即一个 record，状态不跨 record；
4. 输出 `k` 的名义时间为 `k / 50`；只选取
   `floor(k * source_rate / 50)` 对应的已滤波源采样；
5. 不删除 FIR 启动瞬态，不补偿群延迟。

metadata 显式提供 `valid_from_output_sample`（需要完整 FIR 历史的第一个 output sample）。
source index 采用无正容差的 floor，并以 source timestamp 不晚于 output timestamp 的后置
条件再次校验。

因此输出 `k` 只依赖该 source index 及更早输入。测试通过修改未来源样本并逐位比较安全
输出验证因果性。群延迟以 `nominal_group_delay_source_samples` 写入 metadata，后续模型
延迟报告必须保留该影响。

EDF reader 独立解析必要电极、物理单位并构造以下导联：

`FP1-F7, F7-T7, T7-P7, P7-O1, FP2-F8, F8-T8, T8-P8, P8-O2`

默认缺电极即拒绝；显式允许时，对受影响 lead 输出 mask=0 和全零信号。当前 reader 按
record 整体读取。EDF API/CLI 必须同时提供固定 SHA 的 train audit；传入路径只有与
`data_root + edf_relative_path` 中某一 train record 精确匹配才允许读取，同时复核采样率与
duration。EDF 读取前后复核 size/mtime/file-id 和内容 SHA-256，检测路径绑定后发生的文件
替换；内容 SHA 写入 metadata。T7/P7/T8/P8 规范化为 T3/T5/T4/T6，别名归一后重复电极会拒绝。该 API 适合作为
第一阶段单 record API；正式批量转换需按 record 顺序执行并
使用原子 record shard。

## CLI

```powershell
# 只验证 train 来源、record ranges 与冻结患者分区
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode validate --train-npz <train.npz> --train-audit <audit.json> `
  --fold-manifest <patient_fold_manifest.json>

# 100k 上限 smoke；实际停在不超过上限的完整 record 边界
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode convert-columnar --train-npz <train.npz> --train-audit <audit.json> `
  --fold-manifest <patient_fold_manifest.json> --output-dir <new-dir> `
  --max-rows 100000

# 单个真实 train EDF，不写波形，只报告 shape、时序与资源
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode raw-record-smoke --train-audit <audit.json> --edf <train-record.edf>

# 单个 nested stage smoke；不生成候选阈值
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode xgb-stage-smoke --columnar-store <train_columnar_v1> `
  --fold-manifest <patient_fold_manifest.json> --output-dir <new-stage-dir> `
  --outer-fold 2 --stage inner_oof --inner-fold 0 `
  --num-boost-round 10 --seed 42

# 正式冻结 v1；模型参数不从命令行覆盖
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode xgb-stage-build --columnar-store <train_columnar_v1> `
  --fold-manifest <patient_fold_manifest.json> --output-dir <new-formal-stage-dir> `
  --outer-fold 2 --stage inner_oof --inner-fold 1

# 完整正式 25-stage；不接受任何单-stage坐标或XGBoost参数覆盖
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode xgb-nested-build --columnar-store <train_columnar_v1> `
  --fold-manifest <patient_fold_manifest.json> `
  --output-dir <new-xgb-nested-stages-v1-dir>

# 正式冻结候选计划与同口径 XGB train-only nested OOF 基线
python Seizure_Detection/prepare_tusz_convnext1d_nested_store.py `
  --mode xgb-candidate-plan-build --columnar-store <train_columnar_v1> `
  --nested-stages <xgb_nested_stages_v1_seed42> `
  --fold-manifest <patient_fold_manifest.json> `
  --train-durations <tusz_v2_0_6_train_ceribell8_durations.json> `
  --train-events <tusz_events_train.csv> `
  --output-dir <new-xgb-candidate-plan-v1-dir>
```

正式完整转换时省略 `--max-rows`。输出目录必须不存在，禁止覆盖或续写来源不明的目录。

## XGBoost 单 stage 数据流与门禁

单 stage 核心实现一个 manifest 指定 stage：

- `inner_oof(k)`：fit 为 evaluation outer 的 inner-k training patients，score 为同一 inner-k
  held patients；
- `outer_final`：fit 为 evaluation outer training patients，score 为 outer held patients；
- 每次都完整解析冻结 5×4 manifest，患者、record 和 row range 必须互斥；columnar 患者全集、
  manifest SHA 和 store provenance 必须一致；
- 每个 fit patient 使用 `SHA256(seed, patient_id)` 派生 RNG，确定性无放回采样最多 500 行；
- 若患者源行同时含正负类，抽样结果确定性保底两类；全局 fit sample 必须 `0/1` 均非空，
  否则在构建 DMatrix 前 fail closed。audit 保存每名 fit patient 的 total/positive/negative；
- XGBoost 3.2.0 使用固定 `hist/binary:logistic` 参数和 `QuantileDMatrix(DataIter)`，训练
  feature batch 不超过配置上限；可显式选择 `ExtMemQuantileDMatrix`，但不自动绕过 RSS 门禁；
- score axis 是所有 scored records 的源 row index，按 record code 严格递增；每次最多读取
  25,000 行。feature 使用连续 run 的 `seek/read`，避免对全量 feature memmap 做 fancy
  indexing 后把大量映射页累计进 RSS；
- 输入 schema/data/identity/manifest 在使用前固定 stat/hash，评分结束后逐项复核；模型、
  fit axis、score axis 和 scores 均记录 SHA-256；score 必须覆盖完整 axis、finite 且在 `[0,1]`；
- stage 写入唯一 sibling staging，资源、覆盖、隔离、TOCTOU 任一门禁失败均不发布目录。

stage 输出为：`model.json`、`fit_source_row_index.i64`、
`score_source_row_index.i64`、`scores.f32`、`training_audit.json`。这里的分数只是上游
inner-OOF 概率；本阶段明确不选择候选阈值、不生成 raw candidate store。
`xgb-stage-smoke` 无论输入是否 frozen 均强制
`scope=non_promotable_resource_smoke, promotable=false`。独立的 `xgb-stage-build`
只接受 frozen formal v1 配置与 complete official train store，成功结果为
`scope=formal_frozen_train_stage_v1, promotable=true`；两条路径不能互相晋升。

真实 outer2/inner0 resource smoke 首次用 feature memmap fancy score 时被 512 MiB 门禁拒绝：
QuantileDMatrix 与 ExtMem 的 sampled RSS delta 分别约 925.8 MB 和 919.0 MB。根因是该
inner held 集包含 503 patients、2,429,395 scored rows，评分触页约 0.78 GB feature。
改为 run-based bounded read 后，原始 256-bin QuantileDMatrix 配置通过：57 fit patients、
1,170 fit records、28,500 sampled fit rows；503 scored patients、3,625 scored records、
2,429,395 scored rows。双类别/scope 修复后 10 trees 用时约 4.39 秒，sampled RSS 从
168,017,920 增至 352,931,840 bytes，delta 184,913,920 bytes。资源数据受文件缓存影响，正式多 stage
仍须逐 stage 保留同一门禁。

额外资源探测显示 outer2/inner1 在 500 rows/patient 下，即使 ExtMem 或降低 max-bin 到
32–64，仍约 514–601 MiB 并被拒绝；300 rows 约 496.4 MiB 勉强通过，250 rows 约
472.8 MiB 通过。后续正式候选建议从 250 rows/patient 评估，但必须经正式配置冻结与
所有 stage 资源验证，不能把该建议或当前 smoke 直接晋升。
修复后 outer2/inner1 的 250 rows/patient 复跑为 541 fit patients、135,250 fit rows，
19 scored patients、175,525 scored rows；用时约 3.26 秒，sampled RSS delta
492,548,096 bytes，仍通过 512 MiB 门禁但余量较小。

## Formal XGBoost stage v1

冻结 v1 配置为：300 trees、depth 3、learning rate 0.05、min child weight 5、
subsample/column sample 0.8、max-bin 256、L2 1、2 threads、seed 42、每患者最多 250 行、
train block 4,096、score block 25,000、RSS delta 上限 512 MiB。`scale_pos_weight` 不由
CLI 指定，而是严格使用该 stage 抽样后的 `negative / positive`，写入 model config 和 audit。
任一参数覆盖（包括 `--extmem`）都会因 frozen config 不匹配而在训练前拒绝。

正式输入额外强制：完整 3,278,444 行、`complete_official_train/promotable=true`、三个
official source SHA、冻结 manifest SHA。`training_audit.json` 使用无尾随换行的 canonical
JSON，分别记录 fit/scored source identity、label、combined digest，逐患者抽样计数、
model/config/source/axis/artifact 路径与 SHA，并提供直接的 `stage_audit_mapping`。发布前独立
verifier 从冻结 manifest、record ranges、seed 和配置精确重建 fit 抽样轴及完整 held-record
score 轴，再验证 label digest、scale weight、model config、概率范围和所有文件 hash；正式
训练及全部 verifier pass 的绝对 sampled RSS 峰值合并后才允许原子发布。

唯一执行的正式 stage 为 outer2/inner1：541 fit patients、4,472 fit records、135,250
fit rows（132,461 negative / 2,789 positive），19 scored patients、323 records、175,525
rows。derived scale weight 为 47.4940839。300 trees、精确轴重建及全部发布验证的返回 elapsed
为 8.86 秒，完整 CLI 墙钟为 10.81 秒；sampled RSS 从 169,185,280 到 665,030,656 bytes，
delta 495,845,376 bytes，通过 512 MiB 门禁。model SHA 为
`b68af55d2582c742529c8e0feee32f1adf978e5d13b482054ef056a46a882cba`，scores SHA 为
`9323a14b8d18b16ebe913127ca0a91a0fbe25b178df50344f853ed093fbdea33`，canonical audit SHA 为
`f61cea8529ac4024aadf71612ffa382edf56d2367a87fcc541ad7714f022774a`。model 内嵌
config/source/fit/scored provenance hashes；发布前及发布后 verifier 都从 model 重算完整
score axis 并与 `scores.f32` 逐位一致。未运行其余 24 个 stage。

## 正式 25-stage 原子编排

`xgb-nested-build` 固定按 outer `0..4` 顺序执行；每个 outer 先执行 inner `0..3`，再执行
`outer_final`。CLI 只能使用 `FORMAL_XGB_STAGE_CONFIG_V1`，拒绝 stage 坐标、树数、seed、
block、RSS、ExtMem 等全部覆盖。Python 的 executor/verifier 注入只用于 synthetic TDD，任一
注入都会强制根 bundle 为 `non_promotable_nested_orchestrator_test`，不能成为正式证据。

正式流程在唯一 sibling staging 中以 `sys.executable` 和当前脚本绝对路径、`shell=false`，
顺序启动 25 个隔离 child；每个 child 只调用相同的 formal stage core，任何时刻并发数为 1。
child stdout 必须是唯一 JSON 对象且 stderr 必须为空；非零退出、600 秒超时、协议损坏或资源
证据不一致均 fail closed。超时时通过 psutil 递归终止 child process tree 并 reap。父进程随后
对每个 stage 再调用相同独立 verifier。初始 source validation/snapshot、每 stage 后 stat 检查、最终全 source hash、
125 个 stage artifact 的最终 hash，以及整体独立 nested verifier 都纳入资源和发布门禁。
第一次整体 verifier 的 sampled peak 合并回 canonical manifest；正式默认路径随后对最终字节执行
第二次完整 verifier，且其绝对峰值不得超过已记录 peak，之后只允许原子 rename。
stage 或整体 verifier、512 MiB RSS、输入漂移、artifact 漂移任一失败时，正式 target 保持
不存在，staging 原子改名为 `.FAILED-<uuid>` 并保存 `FAILED.json`；成功时才 `os.replace`。

`nested_stage_manifest_v1.json` 使用 canonical JSON，包含固定配置/来源 snapshot、严格有序且
唯一的 25 个 stage 坐标与相对路径、每个 model/scores/fit-axis/score-axis/audit SHA、fit 与
scored 的患者/record/row 数、逐 stage resource、125 项扁平 artifact hash、
`build_elapsed_before_bundle_verification_seconds`、parent sampled peak 与 max child peak/delta。完整 wall elapsed 在 CLI
返回值中于原子 rename 后计算，避免把 verifier 前冻结值误称总耗时。独立 verifier 重建
25-stage 网格，复核所有 artifact、每个正式 stage、
来源 snapshot 和资源算术；资源 `passed` 不能替代 delta、固定 limit 与 measurement ID 校验。
manifest 的 `memory_accounting` 明确分开 child 与 parent：逐 stage child 各自执行 512 MiB delta
门禁并报告 max child peak/delta；parent 以独立 10 ms monitor 报告自身 RSS，measurement ID
明确 children excluded，不能把 parent 数值称作整体进程树内存。任一失败的 `FAILED.json`
持久化 parent start/end/peak/delta/limit/measurement；已完成 stage audit 保留 child 资源证据。

首次真实 in-process 25-stage 尝试完成所有 stage 后在 parent top-level RSS 门禁受控拒绝：
25 个 stage 均各自通过，最大 child-local delta 为 481,988,608 bytes，但旧实现未把 parent
top-level report 写入 FAILED，无法给出其精确超限值。正式 target 未生成，旧 FAILED 仅保留为
诊断证据且禁止晋升；下一次正式运行必须使用本节的顺序隔离后端。

顺序隔离修复后的正式重跑成功原子发布全部 25 stage：child build 与逐 stage 验证完成后为
339.168 秒，含两轮 bundle verifier 与 rename 的完整墙钟为 498.997 秒。parent sampled RSS
从 116,207,616 到 peak 286,515,200 bytes，delta 170,307,584 bytes；最大 child peak 为
674,807,808 bytes，最大 child delta 为 512,245,760 bytes（`outer2_outer_final`），parent 与
全部 child 均通过固定 512 MiB delta 门禁。bundle 共 225,458,227 bytes，包含 25 stage、
125 项 artifact hash、2,316,000 fit rows 与 16,392,220 scored rows。canonical nested manifest
SHA-256 为 `1301edffc17418b589c36b2fa06c7549ce6e3ae36a67daf03d633f526d02a0e2`；发布后再次
运行独立 full verifier，得到相同 SHA、`stages=25/promotable=true/passed=true`。

## 冻结候选计划与 XGB train-only 基线

`xgb-candidate-plan-build` 只接受完整 official train column store、精确冻结 patient manifest、
已发布且 full-verified 的 25-stage bundle、train durations 和原始 train event CSV。正式 provenance
绑定 25-stage manifest SHA `1301ed...a0e2`、duration SHA `f41ea4...cc53` 与 event SHA
`658c74...7795`。event CSV 必须恰为 frozen 10-column schema、observed split 唯一为 `train`、
patient/record 属于完整 columnar universe；正式事件 truth 只合并实际重叠区间（gap=0），不从
`labels.i8` 反推事件，也不把短事件改成负标签。`labels.i8` 仅用于窗口指标与 identity/label 审计。
event CSV 与 duration JSON 均只读取一次 bytes，对同一 bytes 计算 SHA 并解析，避免“hash 一份、解析
另一份”的 TOCTOU；event 的 record→patient、coverage、class 与 record-local ordinal 也逐行校验。

每个 outer 的 AlarmConfig 只由该 outer training view 的 4 路 inner-OOF 完整 score axis 冻结，
调用共享 `select_seizure_only_alarm_config`；outer held score 只从相应 `outer_final` 读取一次，不参与
阈值或后处理选择。候选规则固定为当前决策窗 `XGB score >= 本 outer AlarmConfig.seizure_threshold`，
不使用 top-k、record quantile、未来窗、因果 vote 后结果或 event truth。vote、merge、refractory 只
用于同一冻结 AlarmConfig 的 XGB alarm baseline。候选 bitmap 因而是 baseline threshold-positive
window 的等集；threshold equality 明确为候选。

每个 outer 输出完整 held timeline 的 source axis、score、label、candidate bitmap、outer-final
provenance，以及候选 source axis；同时输出完整 outer-training OOF axis、score 与逐行 inner fold。
manifest 把每个 provenance code 映射到 canonical stage audit SHA。零候选 record/patient 仍保留在
timeline、record universe 与 metrics。所有数组为固定 dtype flat column file/memmap；不复制 80-D
feature 矩阵，也不复制 60 秒 EEG context。未来 raw store 使用 record shard + candidate row reference，
manifest 同时报告这种去重估算与“每候选复制60秒”的禁止方案估算。

基线结果包含 outer-specific frozen config、窗口 confusion/AUC/AP/Brier、事件 sensitivity、FA/h、
duty、latency、完整 per-patient 行，以及 `<=10 / 10-30 / 30-60 / >60` 四层；计算某一层时其他 seizure
event 作为 ignored event，而所有 held records 仍计入 duration universe。alarm 末窗裁剪到真实 record
duration，未定义 latency 规范化为 JSON `null`，禁止 NaN。pooled schema 固定为
`convnext1d_confirmation_comparison_v1`，供后续 ConvNeXt confirmation 直接对照。

builder 使用唯一 sibling staging、输入 stat/hash 前后复核、全部 artifact SHA、512 MiB sampled RSS
delta 门禁和原子 rename。失败 target 不存在，staging 改名 `.FAILED-<uuid>` 并保留资源/完成fold证据。
独立 verifier 会重新运行 full nested verifier，按 manifest 重建 4 路 OOF 和 outer-final axis，逐位复核
score/label/inner provenance/audit token，重新选择 AlarmConfig、重建 causal alarms、outer/per-patient/
zero-record/四层/pooled metrics，再验证 threshold bitmap/candidate axis、5-fold held row 恰覆盖一次、
根 timeline 必须逐位等于 5 outer 拼接结果和全部 hash。source snapshot 还包含 125 个 nested stage
artifact 的 stat/hash，发布前末次复核以封闭 stage TOCTOU。首次 exact verifier 有独立 RSS report，
与 build peak 合并写回 manifest；最终 canonical bytes 再执行第二次 exact verifier，若超过已记录绝对
peak 或 512 MiB delta 则受控拒绝。source full-verifier 在内的任何早期失败也会保留 FAILED evidence。
synthetic/injected verifier 路径始终 non-promotable。
两段 verifier 即使抛异常，也会在 `finally` 中合并各自 sampled peak 到 FAILED resource；exact
verifier 返回后若 hook 改写 candidate manifest，紧邻 rename 的 manifest SHA 复核会拒绝发布。

真实 `outer0`、完整冻结 selection 网格的 non-promotable TEMP resource smoke 已执行并受控拒绝：
完整 25-stage 来源复验与 inner-OOF 拼接均通过，但在冻结约束 `minimum event sensitivity=0.800`、
`maximum alarm duty cycle=0.100` 下没有可选 AlarmConfig；duty-feasible 最佳 event sensitivity 仅
`0.737`。复跑用于保留异常路径资源证据，总耗时 79.719 秒；RSS 从 109,293,568 bytes 到 sampled
peak 397,115,392 bytes，delta 287,821,824 bytes，通过 512 MiB 资源门禁。TEMP artifact 已删除，
未创建正式 `xgb_candidate_plan_v1_seed42` target，也未运行其他 4 个 outer。不得通过放宽灵敏度、
占空比或改变候选规则来晋升；当前结论为 candidate-plan `controlled_reject`，保留本证据供下一轮
协议决策。

### 非晋升约束诊断 v1

`xgb-candidate-plan-diagnostic-build` 是与 formal runner 隔离的诊断模式。它仍绑定同一 complete
official train column store、25-stage manifest、patient manifest、duration/event SHA 以及完全相同的
共享冻结网格、overlap-only event truth 和因果后处理。每个 outer 仍只在四路 inner-OOF 上选择，
outer-held 仅评估；候选规则仍为当前窗 `score >= outer-specific threshold`，不放宽网格、事件口径、
duty 约束或后处理。

若共享 formal 选择器存在满足 sensitivity>=0.8 且 duty<=0.1 的点，诊断使用该原选择；否则只在
duty<=0.1 的集合中按 `(-sensitivity, FA/h, duty, canonical AlarmConfig tuple)` 确定性选择。每 outer
记录 duty-feasible 最佳 sensitivity、相对 0.8 的 gap，以及达到 sensitivity>=0.8 所需的最小 duty、
对应 FA/h/config（不存在则为 `null`）。完整 timeline、bitmap、provenance、held metrics、pooled、
per-patient、duration strata、候选密度、资源与 hash/原子/FAILED 语义与 formal builder 相同，但 scope
固定为 `non_promotable_constraint_diagnostic_v1`、`promotable=false`。formal verifier 明确拒绝该
scope；诊断 verifier 也拒绝 formal/synthetic scope，不能由诊断产物恢复为正式证据。
builder 在发布前自动运行两轮分区 diagnostic verifier；发布后可调用公开 Python API
`verify_xgb_candidate_plan_diagnostic_artifact(candidate_dir, columnar_store, nested_stages,
fold_manifest, train_durations, train_events)` 独立复验。

首次真实 5-fold diagnostic 构建完成了 5/5 outer，但在发布前 top-level 资源门禁受控拒绝：
274.959 秒，RSS start 121,683,968、peak 754,421,760、delta 632,737,792 bytes，超过固定
536,870,912-byte delta 门禁；正式 diagnostic target 未创建，FAILED staging 保留。根因证据指向每个
outer training axis 曾通过 Python string list 构造约 2.6M 个 record identity，再生成整轴 Unicode，
释放后 allocator pages 跨 fold 保留。低 RAM 修复将 record identity 保持为 `u16`，只为每个 record
生成一个短 token；formal/diagnostic 都使用与共享 selector 逐值等价的相同网格和共享 `_choose_candidate`。
每个 outer 返回后显式关闭/删除临时数组并 `gc.collect()`，manifest/FAILED 记录逐 outer sampled peak、
进入 outer 前与 fold GC 后 allocator baseline；总进程 512 MiB 门禁不降低。50k/100k synthetic 已逐值
对照共享 selector 的 AlarmConfig 和 event metrics，small fixture 的 threshold/bitmap/hash 仍由完整
artifact verifier 逐位复验。
top-level resource 会取自身 sampler 与全部 outer sampler 的绝对 peak 最大值，再以 build 初始 RSS
重算 delta；verifier 强制 top peak 覆盖每个 outer peak。即使 outer 在返回 entry 前异常，`finally`
仍记录该 fold 的 `status=failed`、peak/baseline 并合并到 FAILED top resource。verifier 的 held coverage
使用单个 `u8` seen bitmap，不跨 fold 保留完整 int64 axes；alarms 只在五折完成后从已逐位验证的 JSON
artifact 汇总，避免与选择期临时数组跨 fold 重叠。小数据多 threshold/vote/min/gap/refractory 网格也与
共享 selector 的 config/metrics 逐值一致。
第一次低 RAM 修复后的第二次真实构建仍完成 5/5 outer 后受控拒绝：267.169 秒，top RSS
start 122,056,704、peak 676,900,864、delta 554,844,160 bytes，距离门禁仍差 17,973,248 bytes，
但较首次 delta 已减少 77,893,632 bytes。逐 outer 证据把峰值定位到 outer0；后四折绝对峰均约
530–535 MB。最后的最小修复不再创建 full-train 临时 score/inner memmap 后复制 OOF view，而是按
最终 OOF axis 将四路 stage score 直接 scatter 到最终 `oof_scores.f32` / `oof_inner_fold.i8` memmap，
同时检查轴越界、重复和四路完整覆盖。小 fixture 逐位复核 stage score/axis，selector 异常后可在
Windows 立即 rename 映射文件，证明句柄已关闭。

最终第三次真实 5-fold 重跑仍在发布前受控拒绝，因此诊断结论保持 non-promotable 且没有正式 target。
运行完成 5/5 outer，用时 269.189 秒；top RSS start 121,913,344、peak 674,471,936、delta
552,558,592 bytes，仍比固定 536,870,912-byte 门禁高 15,687,680 bytes。outer0 绝对峰
674,459,648 bytes；outer1–4 绝对峰分别为 520,343,552、515,477,504、515,399,680、
519,356,416 bytes，所有单 outer local delta 均通过，但 top 初始基线口径正确拒绝整体晋升。最终
`xgb_candidate_plan_diagnostic_v1_seed42` 与 formal `xgb_candidate_plan_v1_seed42` 均不存在；三轮
FAILED 证据均保留。按冻结协议没有降低门禁或继续同进程微调；逐 outer 顺序隔离后端现已实现并通过
synthetic TDD，但尚未执行下一次真实重跑，因此当前结论仍为 `controlled_reject_resource_gate`，不得
从 FAILED staging 手工晋升。

官方 diagnostic CLI 现在只允许 `sequential_isolated_subprocess`：parent 用 `sys.executable` 与当前
脚本绝对路径、`shell=False`/隐藏窗口严格按 outer0..4 串行启动五个 child，任何时刻并发数固定为 1。
child stdout 必须是单个 canonical JSON，stderr 必须为空；非零退出、900 秒超时、协议/token/path/hash
漂移均 fail closed，超时递归终止进程树。每个 outer child 独立执行固定 512 MiB sampled RSS delta
门禁并写自己的 resource；parent 的 RSS 单独标为 children-excluded，manifest 同时记录 max child
peak/delta、concurrency=1，不能把 parent 数值称作整体进程树内存。

五个 outer 完成后，初验和终验各拆成严格串行的 outer0..4 verifier child，再运行一个 pooled verifier
child，即每轮 `5+1`、两轮共 12 个独立 verifier child，并发数始终为 1。outer verifier 只读取 root
manifest、自身 artifacts 和冻结输入，独立重建该 outer 的轴、AlarmConfig、bitmap、alarms、metrics 与
candidate counts；pooled verifier 必须先验证五份 outer evidence 的顺序、token、root SHA 和 artifact hash，
再流式重建 held coverage 与 pooled/per-patient/strata 指标。旧的整 bundle full-verifier child 在正式模式
被明确禁用，避免其跨五折同时持有 OOF/held 中间量。

初验的 6 份 child resource 写入 manifest；终验每个对应 child 的 peak/delta 均不得超过已记录上界，
parent 在两轮 verifier 期间的 RSS 单独按 children-excluded 口径门禁。随后重新校验全部 artifact/source
hash，并在紧邻 rename 处核对 manifest SHA。任一 outer/verifier 失败时 target 保持不存在，父 FAILED
固定收集 outer0..4、initial/final outer verifier 与 pooled verifier 的精确失败 evidence，并保留绑定
contract token/hash。每个 verifier child 启动前就在父 attempt 列表登记 phase/kind/fold；成功立即记录
verified resource，contract/evidence 前置失败也由 child monitor 写精确 FAILED，timeout 则明确记录
`resource_status=unavailable_due_timeout`，不会丢失该轮此前已完成 child 的资源。发布顺序为末次 hash 后先
原子 rename，成功后才 best-effort 删除 sibling orchestration contract；rename 失败会从已认证的 contract
bytes cache 恢复 FAILED SHA/token，cleanup 失败则报告 `contract_cleanup_passed=false` 而不反转已完成发布。
原子 rename 提交后返回预提交时已经精确验证的 manifest SHA 与预先解析的 output 绝对路径，不再重新读取
target、解析路径或执行其他可失败 I/O。
child stdout 必须是 canonical JSON object；list/scalar 即使是合法 canonical JSON 也按 protocol rejection
记录。child FAILED 中的 resource 只有在 scope/token/phase/kind/fold 完整匹配且通过统一 512 MiB resource
validator 后才标记 `measured_failed_child`，伪造或残缺证据记为
`invalid_failed_child_resource_evidence` 且不采信数值；算术正确的真实超限证据允许 `passed=false`，仍保留
其 peak/delta 作为受控拒绝依据，而成功路径继续强制 `passed=true`。
通用 core 的 in-process diagnostic 只保留显式私有测试钩子，正式 CLI 无法选择。

首次 official isolated 真实重跑完成 5/5 outer 后，初验旧 full verifier 受控拒绝并保留
`xgb_candidate_plan_diagnostic_v1_seed42.FAILED-7c52771d7069433782cea6ac5358cc7d`；target 仍不存在。
资源证据为 verifier RSS delta 546,426,880 bytes，超过固定门禁 9,555,968 bytes。更关键的精确重算失败
来自跨进程 Python hash iteration 改变 duration mapping 的插入/求和顺序：alarm intervals、score、threshold、
events/durations/source hashes 均一致，但 `alarm_duty_cycle` 出现约 `1e-17` 的末位差异，canonical JSON 零容差
比较正确拒绝。所有交给共享 metrics/event_metrics 的 duration mapping 均按 canonical patient/record 顺序插入，
events、alarms、strata 与 per-patient 遍历也稳定排序；但共享 `_intersection_duration` 内部仍会遍历 record-key
集合，故仅稳定输入顺序不足以冻结真实跨进程浮点归约顺序。

随后使用分区 verifier 的 official 真实运行完成 5/5 outer，在 initial outer0 精确验算处受控拒绝并保留
`xgb_candidate_plan_diagnostic_v1_seed42.FAILED-bdeff9887b46490496b19f1bbf4f5300`；target 仍不存在。
outer0 的冻结 AlarmConfig、tie-break tuple、score/label/event/duration/axis hashes 全部一致，唯一差异仍是
selection evidence 中 duty 的浮点末位：落盘 `0.07894834332123964`，不同 hash seed 的重算可为
`0.07894834332123965` 或 `0.07894834332123966`。修复没有修改共享 metrics，也没有使用容差，而是把正式
candidate child process protocol 的 `PYTHONHASHSEED` 冻结为字符串 `42`。outer build、outer verify、pooled
verify 均继承父环境后强制覆盖该值；child 在读取 contract 或任何数据前检查环境，不匹配即 fail closed。
contract、config、source snapshot、root manifest、outer entry、两轮 verifier evidence、stdout protocol 与
FAILED attempt 都绑定该 seed，父进程逐项复核。两个不同 parent `PYTHONHASHSEED` 启动同一 fixture 时，
实际 child selection evidence/metrics 的 canonical bytes 逐字节一致。
失败审计把冻结期望值与实际观察值分为 `expected_candidate_child_pythonhashseed` 和
`observed_candidate_child_pythonhashseed`：child 在 contract I/O 前因错误 seed 退出时 observed 明确为 null，
不会伪装成已认证的 42。outer attempt 在启动前登记；正确 seed 下产生的精确 `outerN.FAILED.json` 只有在
scope/fold/token/seed/resource 全部通过认证后才保留 observed 与 peak，缺失或伪造证据分别标记 unavailable
或 invalid。outer stdout 与 verifier stdout 都要求 canonical JSON object，合法 JSON 的 list/scalar 也按
protocol rejection 受控拒绝。

冻结 seed 修复经独立 review 清零后完成 official 真实重跑并原子发布
`output/convnext1d_confirmation/xgb_candidate_plan_diagnostic_v1_seed42`。运行严格完成 5 个 outer build、
initial `5+1` 和 final `5+1` 分区 verifier，耗时 983.578 秒；manifest SHA256 为
`dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702`。parent children-excluded RSS
start/peak/delta 分别为 123,875,328 / 446,013,440 / 322,138,112 bytes；所有 child 的最大 sampled RSS
delta 为 514,129,920 bytes，低于 536,870,912-byte 门禁 22,740,992 bytes，并发数为 1。发布后对 manifest
列出的 59 个 artifact 逐一重算 SHA，mismatch 为 0；5 份旧 FAILED 保持原样，成功 target 无 partial。

诊断候选共 826,973 个，完整 train timeline 910.679 小时，908.084 candidates/hour。outer0/1 的 inner OOF
在 duty<=0.1 下未达到 0.8 sensitivity，分别冻结 diagnostic fallback（0.7367/0.07895 duty 与
0.7784/0.07117 duty）；outer2/3/4 使用共享 formal selector。held pooled XGB baseline 的事件 sensitivity
为 0.79238、FA/h 39.77184、duty 0.06137；按事件时长 sensitivity 为 <=10s 0.63694、10–30s
0.70354、30–60s 0.90979、>60s 0.93197。该 bundle 的 scope 仍固定为
`non_promotable_constraint_diagnostic_v1`、`promotable=false`，这些诊断指标不能作为 formal acceptance，
也不能从旧 FAILED 或当前 diagnostic target 手工晋升。

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\prepare_tusz_convnext1d_nested_store.py `
  --mode xgb-candidate-plan-diagnostic-build `
  --columnar-store output\convnext1d_confirmation\train_columnar_v1 `
  --nested-stages output\convnext1d_confirmation\xgb_nested_stages_v1_seed42 `
  --fold-manifest results\optimized\tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42\patient_fold_manifest.json `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --train-events results\optimized\tusz_v2_0_6_integration_audit\tusz_events_train.csv `
  --output-dir output\convnext1d_confirmation\xgb_candidate_plan_diagnostic_v1_seed42
```

## 已执行实测

- 73 项 synthetic/攻击/资源单测：流式 block、原子发布、identity mismatch、record-boundary prefix、严格
  因果、缺导联 mask、有效区非有限拒绝、record reset、冻结 fingerprint、完整 5x4
  分区、raw train audit path binding、metadata 篡改与资源门禁；候选路径还覆盖两个不同
  `PYTHONHASHSEED` 的 canonical bytes 一致性、冻结 child seed 环境继承/覆盖、错误 seed 入口前拒绝、
  stdout seed 伪造与 JSON 非对象拒绝、outer FAILED seed/resource 精确认证、严格 `5+1+5+1` verifier 顺序、outer evidence
  token/hash/fold 漂移、legacy full child 禁用、超时进程树清理、前置校验资源证据、部分 verifier 失败
  attempt 保留、non-object JSON、伪造与真实超限 FAILED resource、post-commit hash/resolve I/O、publish
  rename/contract cleanup 故障注入和 official fixture 的完整发布生命周期。
- P1 修复后的最终真实 100k 上限 smoke：99,997 rows、152 records、内部转换耗时约
  1.04 秒；进程 RSS 从 124,469,248 增至 sampled peak 181,342,208 bytes，增量
  56,872,960 bytes（含 memmap validator 与末次来源 hash 的两阶段合并门禁）。
  这是 `non_promotable_train_record_prefix_smoke`，不可提升为正式完整 store。
- 真实 train EDF smoke：301 秒、250 Hz、75,250 source samples，输出 `(8, 15,050)`；
  8 leads 有效，加入 EDF 前后 SHA 复核后的最终复跑耗时约 0.54 秒（受网络缓存影响），
  sampled peak RSS 从 111,583,232 增至 138,604,544 bytes，增量 27,021,312 bytes；
  audit/EDF fingerprint、patient 与 record identity 已写入报告。

实测时间受文件系统缓存和网络状态影响，只作为资源门禁证据，不能直接外推正式总耗时。

## 第六阶段：packed raw backend（当前工程状态）

新增 CLI `--mode build-packed-signals`。正式输入只接受 SHA-256 为
`dc99d3ae1fdf2c2955c2757f4b78f54cd30a2f5c37272fbbc5aa5ab96c2eb702`
的已发布 diagnostic candidate plan、`complete_official_train` columnar store、冻结 train audit、
冻结 durations 与 audit 中完全相同的 EDF root。五个 outer 的 `timeline_source_row_index.i64` 与
`candidate_bitmap.u8` 按块读取，通过全局 `record_code.u16` 得到数值 union；不读取 80D features。
当前只读认证实测 union 为 4,282 records（全体 5,057 records 中其余 775 不写 signal）。
认证只读取 identity/axis/bitmap 列，不读取 80D features；audit/durations 从同一份已哈希 bytes 解析，
所有 mmap 输入读取后和发布前再次核对 state+SHA，防止 hash-to-use 漂移。

writer 一次只读一个 EDF，复用严格因果 FIR 50 Hz reader（record 状态重置、不补偿群延迟、缺导联
置零并保留 mask），逐 record 写入不超过 256 MiB 的 raw shard。发布目录先做精确 signal bytes+
512 MiB margin 的磁盘预检；唯一 staging 内逐 shard fsync/hash，固定列与 canonical source index
也纳入 artifact hash map。512 MiB sampled RSS 门禁通过后才原子 rename；读取/资源/写入失败时
target 不存在，staging 改名 `.FAILED` 并保留 `FAILED.json`。完整输出 scope 固定为
`non_promotable_diagnostic_packed_signals_v1`、`promotable=false`，不能用于正式接受结论。
prefix smoke 使用独立 `non_promotable_diagnostic_packed_signals_prefix_smoke_v1`，synthetic 使用
`synthetic_packed_signals_test_fixture_v1`。RSS 证据为两阶段采样：第一阶段覆盖 EDF、固定列、source
index 和首次来源复核，第二阶段覆盖全部 artifact rehash 与紧邻发布的末次来源复核；报告取两阶段
绝对 peak 的最大值。official source/disk preflight 前即创建唯一 staging，因此 early failure 也保留
`.FAILED/FAILED.json`，但不会创建 target。

loader 采用 `complete_official`、`prefix_official`、`synthetic` 三态 scope。前两者都严格验证冻结
candidate plan、columnar 四项 hash、audit/duration、代码 hash 和 EDF root；prefix 只放宽实际载荷为
`smoke_prefix_records`。完整模式额外硬编码实际记录数、`record_union_count` 与
`full_record_union_count` 均为 4,282，拒绝内部自洽的缩短 bundle 冒充完整 union。

合成测试已覆盖 record 不拆分、跨 shard round-trip、2/5/60 秒边界、record 头左补零、末样本、
lead mask、union/offset/bounds/dtype/hash 攻击、单 mmap 生命周期、Windows close/unlink、磁盘门禁与
reader 中途失败原子证据。独立 review 已以 P0/P1/P2 均为 0 放行真实 prefix；4.565 GB 全量构建仍不
在本阶段执行，也不会把 prefix smoke 晋升为完整 union artifact。

最新 100-record synthetic multi-shard smoke（每 record 60 s）写入 TEMP 后删除：10 shards、
9,600,000 signal bytes，两阶段 sampled RSS 从 109,232,128 到 peak 113,893,376 bytes，
增量 4,661,248 bytes，512 MiB 门禁通过。该结果只验证 writer/rehash/resource 路径，
不是 EDF I/O 或完整 4.565 GB 构建基准。
两份 ConvNeXt 专属测试当前合计 126 项，完整回归 71.738 秒全部通过。另以真实冻结
candidate-plan/columnar/audit/durations 贯通 official wrapper、注入一条 301 s synthetic signal 的
prefix smoke：1 record、1 shard、481,600 bytes；该集成路径使用 official parent+two-phase RSS
门禁，并验证 prefix official provenance 与自洽篡改拒绝。这仍未读取真实 EDF，只证明 official
source/union/scope/atomic 路径可执行。

review 清零后完成 1-record 真实 train EDF TEMP prefix：患者 `tusz::aaaaaaac`，record
`s001_2002::02_tcp_le::aaaaaaac_s001_t000.edf`，EDF SHA-256
`b86055af48ebc30e6fd730516ed6c0aca4d9567b86ef761b0eaed1ab20fc1df2`。原始采样率 250 Hz、
duration 301 s，经严格因果 reader 得到 `(8, 15050)` float32，8 个 lead mask 全为 1；单 shard
481,600 bytes。完整 wrapper elapsed 1.460 s，official parent+two-phase RSS 从 125,190,144 到
sampled peak 206,098,432 bytes，delta 80,908,288 bytes，512 MiB 门禁通过。prefix loader 独立认证
manifest SHA-256 `8dc17e8d85906610b9467dfbfa6ab2b78370c7048bedbb25d11b11a67756f930`，输出全有限且
只读；close 后 open mmap 为 0，Windows shard rename 成功。TEMP 输出已删除并确认不存在。

随后以 16 MiB shard 上限运行 canonical union 前 100 条真实 train EDF：100/100 成功、0 失败，
覆盖 28 个患者；source rate 分布为 250 Hz ×69、256 Hz ×1、400 Hz ×30，总 duration 67,201 s，
输出 3,360,050 samples、107,521,600 bytes。实际生成 7 shards，最大 16,753,600 bytes；100 条记录
的 lead mask 均为 `11111111`，无缺失导联。wrapper elapsed 202.388 s（0.494 records/s），RSS 从
109,060,096 到 sampled peak 309,555,200 bytes，delta 200,495,104 bytes，512 MiB 门禁通过。
manifest SHA-256 为 `1474894ba058d54edec494964d9ac08583d79f6de82b563b1c4f59cd56b8f497`。
独立 prefix loader 对首/中/末记录完成逐条全有限、只读 shape/hash 复验；从 shard 0 切换到 shard 6 后
首记录 snapshot hash 保持不变。close 后 open mmap 为 0，全部 7 个 shard 的 Windows rename probe
成功；TEMP 目录及同名前缀 staging/FAILED 均已删除并确认不存在。

## 下一阶段缺口

- 完整 3,278,444 行 `train_columnar_v1` 已存在并通过正式 stage 的独立来源校验；
- 尚未写正式 raw record shards；
- 完整 25-stage 正式 XGBoost 上游概率 bundle 已生成并通过发布后独立验证；
- formal 候选计划因冻结约束不可行保持 controlled reject；non-promotable diagnostic 的逐 outer 隔离
  builder 与分区 verifier 已实现并通过 73 项测试；冻结 child hash seed 后的真实 5-fold 已完成两轮
  分区复验并以 `promotable=false` 发布，正式验收结论仍为 controlled reject；
- 尚未生成只引用 raw record shard、不复制候选波形的 candidate store；
- 尚未运行正式 ConvNeXt nested OOF 与事件级验收。

## 第七阶段：中断 packed build 的严格恢复（2026-08-18）

首次完整 diagnostic packed build 被外部中断，target 与 `FAILED.json` 均未生成；只保留
`packed_signals_diagnostic_v1_seed42.partial-3eb5c96d1e8c4f949d03ea21ec3e5e68`。
恢复逻辑不信任最后一个活动 shard，也不凭文件长度直接发布。冻结 candidate union 的 deterministic
record 顺序为 4,282 条，union SHA-256 为
`14b9620b5c163c995467f1479a424874e8904b70cb4bea00eb1ad9e44dfa77ef`。只读边界审计结果如下：

| shard | observed bytes | deterministic record range | 判定 |
|---|---:|---:|---|
| `signals-000.raw` | 266,300,800 | `[0, 272)` | 精确 record 边界 |
| `signals-001.raw` | 266,796,800 | `[272, 543)` | 精确 record 边界 |
| `signals-002.raw` | 268,412,800 | `[543, 828)` | 精确 record 边界 |
| `signals-003.raw` | 160,812,800 | 未认证活动片段 | 只能保留为 orphan，不得索引 |

只读复算的当前 SHA-256 依次为
`48241b8738098f6d5b076f676bc64ebb3071f78be4fc061ffebbb8ec9c4c41b5`、
`86f0ffc6f198496e0aa3d8b101c7155825a61d01d9b3eefcf334f9ca6ec7e340`、
`3c60f9330292e089c813738e0a188152535fa943f12dce61d0b578bf3d4cd8d2` 和
`4410f4c39cf5ce414142afa6cf7f029ae22eca771d1a865f60c68ce6753e1318`；失败的真实
EDF 抽样没有改变这些文件的 size、mtime 或 hash。

当前恢复实现增加 `--resume-partial`，并执行以下 fail-closed 流程：

1. 重新认证 frozen diagnostic candidate plan、complete train columnar identity、train audit、train
   durations 和 train-only EDF root；不读取 80D/460D feature matrix。
2. 由 record duration、8 channels、50 Hz、float32 和 256 MiB greedy packing 重新推导所有 closed
   shard 边界；长度、顺序或对齐任一不一致即拒绝。
3. 在创建 recovery staging 或复制任何 partial 文件之前，使用当前严格因果 EDF reader 逐条重算前 828 条记录，并以每条
   record 的 SHA-256 对比 closed shard 对应字节；同时重建实际 lead mask 与 EDF SHA，且在每次读取
   内执行 EDF stat/hash/stat 检查。由此当前 `code_sha256` 能真实绑定已复用的 closed 内容，而不是
   假设旧代码与当前代码语义相同。
4. closed shards 全部重验后，在 output 同级创建由本进程唯一拥有的 `.resume-<UUID>` staging；将
   closed shards 分块复制并 fsync/hash，将原活动片段复制为 `orphan_signals-003.raw`。原 interrupted
   partial 全程只读且继续保留 `signals-003.raw`，因此续写失败或进程再次中断仍可从同一证据重试。
   orphan 的 path/size/SHA 纳入 `packed_signal_resume_v1` evidence 和 `artifacts_sha256`，但不进入
   signal shard index；continuation 从 staging 内新的 `signals-003.raw` 开始。
5. 完成固定列、canonical source index、全部 shard 后，执行 artifact 全 hash、candidate/source/code
   漂移复核、真实 parent RSS gate；写 provisional manifest 后再执行第二阶段全 artifact rehash 与来源
   复核，最终资源 measurement 固定为
   `psutil_sampled_process_rss_10ms_official_parent_plus_two_phase`。
6. loader 只允许 complete official scope 携带严格 schema 的 resume evidence；它重新认证 closed
   descriptors、closed record count 和 orphan fingerprint，并要求 artifact map 精确包含 orphan。没有
   closed shard 时允许 `completed=0/closed_shards=[]`，但仍从 record 0 重建全部 signal，活动片段只作
   orphan 证据。
7. 任何可捕获失败只把本进程明确持有的 UUID staging 写为 `.FAILED/FAILED.json`；不以 glob 猜测
   attempt 归属，不会改写并发进程的 staging。最终 resource/elapsed manifest 重写后，再次执行全部
   artifact、source、code 与最终 manifest hash 认证，随后才原子发布。
8. 最后一个活动 shard 是完全不可信的 opaque orphan，可为 0 bytes 或非 float32 对齐的截断字节；
   只有 closed shard 必须正长度、4-byte 对齐并精确落在 deterministic record 边界。

此前的草案恢复函数会生成 loader 必然拒绝的 source snapshot（缺少
`smoke_prefix_records/full_record_union_count/code_sha256`，且把单阶段 RSS 错标为两阶段）。该路径未运行
于真实 partial；现已由回归测试覆盖并替换。合成端到端恢复测试验证：closed record 字节重算一致、篡改
拒绝、活动片段原字节保留、continuation 不覆盖 orphan、canonical manifest、artifact hash map 与原子发布。
独立 reviewer 最终结论为 P0=0、P1=0；已覆盖失败后重试、并发 attempt 所有权、最终 manifest 写入窗口
同尺寸篡改、parent-low/final-high 资源失败证据、zero-closed 与 opaque orphan。两份 ConvNeXt 专属测试
最终为 **133 tests + 23 subtests 全通过**，耗时 73.76 秒。

manifest 的 `elapsed_seconds` 在最终 resource/elapsed bytes 写入时冻结，因此不包含随后最后一次约
4.5 GB publication rehash；正式资源基准必须使用 CLI 外层 wall-clock，manifest 字段只表示发布前主流程
时间。该口径避免为了更新时间再次改写已复核 manifest 而形成无法终止的“写入后再复核”循环。

真实 partial 的六条边界记录抽样在读取第一条 EDF 前由 SMB 身份验证阻断：服务器
`192.168.31.24:445` 可达，但 Windows 返回 `WinError 1326`；现有 Credential Manager 条目只有用户名，
没有可供非交互进程使用的密码。该失败未改名、写入或发布 partial。只有恢复该 train EDF share 的有效
会话并先验证首/末边界记录后，才可运行：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\prepare_tusz_convnext1d_nested_store.py `
  --mode build-packed-signals `
  --candidate-plan output\convnext1d_confirmation\xgb_candidate_plan_diagnostic_v1_seed42 `
  --columnar-store output\convnext1d_confirmation\train_columnar_v1 `
  --train-audit results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_audit.json `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --edf-root '\\192.168.31.24\home\TUH_EEG\TUSZ\v2.0.6\edf' `
  --output-dir output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42 `
  --resume-partial output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42.partial-3eb5c96d1e8c4f949d03ea21ec3e5e68
```

该 packed artifact 即使完成也固定为 `promotable=false`。formal XGBoost candidate gate 已因 outer 0
不可行而失败，因此不得运行或宣称正式 ConvNeXt nested OOF；最终接受结论继续为
`controlled_reject`。恢复完成后仅允许构建同样不可晋级 scope 的 v3 diagnostic store，并运行 smoke/
单 fold 资源与诊断比较。

## 第八阶段：v3 diagnostic store 与真实 packed 资源门禁

新增的 `convnext1d_diagnostic_store.py` 与
`build_tusz_convnext1d_diagnostic_store.py` 只接受冻结 diagnostic candidate plan、
`complete_official_train` columnar store 和精确 SHA 绑定的完整 packed manifest。builder 不打开
`features.f32`，而是按 outer 分块认证 held 与 inner-OOF source-row axis、冻结阈值和完整 record
universe；发布 store 的每个数组都携带 path/size/dtype/shape/SHA descriptor，loader 必须由调用方再次
给出预期 store manifest SHA。五个 outer 的 patient ownership、全局 held bitmap 与局部 scatter、零候选
record、candidate/timeline 双向映射以及最终 manifest 写后 artifact rehash 均 fail closed。

独立复算显示，五个 outer-held 候选的波形 union 为 **4,282 records**；严格 nested 训练还需要每个
outer 的 inner-OOF 候选。应用同一冻结 `score >= threshold` 规则后，held+OOF 合并 union 为
**4,554 records**，当前 packed 计划缺 **272 records**。逐 outer 的 OOF 缺口为
`26 / 93 / 87 / 99 / 134`。因此当前 held-only packed artifact 完成后，v3 builder 必须在创建 staging
前返回结构化 coverage gap；不能把缺失 record 静默过滤，也不能据此运行正式 5x4 nested OOF。

新增 `benchmark_tusz_convnext1d_packed_diagnostic.py` 仅做单 outer 的
`resource_only_backward_no_optimizer_no_checkpoint`：从 official backend 读取
`[max(0, end-3000), end)`，禁止整 record 副本和候选结束点后的任何读取；运行一次无 optimizer 的
backward 和有界 held inference，然后关闭全部 mmap、执行 Windows rename probe，并在 probe 后再次用
official loader 完整认证。输出固定为 `promotable=false`、`controlled_reject`，不写 checkpoint、预测或
临床指标。资源门禁显式覆盖参数量、forward-output activation estimate、10 ms sampled RSS、候选吞吐和
open mmap 数；同时记录模型配置、初末参数 hash、Python/NumPy/Torch 确定性 seed、Torch 与源码 hash、
backward/总测量时间。该资源结果只能决定是否允许继续工程诊断，不能晋升正式验收。

diagnostic store 与 packed resource benchmark 的独立终审结论为 **P0=0、P1=0**。两套新增测试为
**54 passed + 6 subtests**；连同原模型、nested store 和 recovery 测试的当前相关回归为
**187 passed + 29 subtests**。真实 4.565 GB target 发布后按以下顺序执行，`<PACKED_SHA256>` 必须替换为
发布 manifest 的实测 SHA：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\build_tusz_convnext1d_diagnostic_store.py build `
  --candidate-plan output\convnext1d_confirmation\xgb_candidate_plan_diagnostic_v1_seed42 `
  --packed-signals output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42 `
  --columnar-store output\convnext1d_confirmation\train_columnar_v1 `
  --expected-packed-manifest-sha256 <PACKED_SHA256> `
  --output-dir output\convnext1d_confirmation\diagnostic_store_v3_seed42 `
  --gap-evidence-json output\convnext1d_confirmation\diagnostic_store_v3_seed42_gap.json

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\benchmark_tusz_convnext1d_packed_diagnostic.py `
  --candidate-plan output\convnext1d_confirmation\xgb_candidate_plan_diagnostic_v1_seed42 `
  --columnar-store output\convnext1d_confirmation\train_columnar_v1 `
  --packed-manifest output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42\packed_signal_manifest.json `
  --expected-packed-manifest-sha256 <PACKED_SHA256> `
  --outer-fold 2 --train-candidates 8 --held-candidates 8 --batch-size 2 `
  --output-json output\convnext1d_confirmation\packed_resource_diagnostic_outer2_seed42.json
```

### 长恢复内存失败与有界 EDF reader 修复

真实恢复首先完整重认证了 7 个旧 closed shard（1,827 records），随后安全关闭新 shard 7 和 8，
累计到 **2,322/4,282 records**。活动 `signals-009.raw` 写入 113,316,800 bytes（126 条完整
record）后，下一条 `record_code=2866`、300 秒、256 Hz EDF 在旧 reader 的
`np.zeros((76800, 8), float64)` 处申请 4.69 MiB 失败。该轮 parent RSS 从 129,081,344 bytes
达到 sampled peak 623,558,656 bytes，delta 494,477,312 bytes；虽未超过固定 512 MiB delta
上限，但主机已无法满足小额新分配，因此 wrapper 受控写入 FAILED，正式 target 始终不存在。
第二次恢复同样受控失败于 1.02 MiB、shape `(134000,)` 的 float64 分配；其 RSS start/peak/delta
为 128,458,752 / 578,392,064 / 449,933,312 bytes。两份失败证据均保留，不能把
`resource.passed=true` 误解为系统仍有可用提交内存。

代码检查确认了一个直接的峰值放大因素：旧 EDF montage 先保留全部 8 个双极导联数组，再延迟申请
完整 8-channel `source`；因果重采样还对全导联 float64 输入无条件构造整矩阵 `np.where` 副本。
现改为在首个有效导联读取前分配唯一目标矩阵，各导联缩放后原位相减并立即写入对应列；全导联
float64 输入直接作为 `lfilter` 输入，仅在类型转换或缺导联清零时复制。严格因果时间索引、FIR
状态重置、50 Hz 输出、缺导联 mask、EDF stat/hash/stat 与 packed 字节认证语义不变。修复后的
preparer SHA-256 为
`27750d2761333b9f758af3616b6613deada42a9296550dd4ed57f4b034208151`。

TDD 新增两条内存路径测试：目标矩阵必须早于任何 `readSignal` 调用分配；全导联 float64 输入必须
与滤波输入共享同一对象。项目 Python 3.11 的定向结果为 **2 passed**，preparer 完整结果为
**84 passed + 6 subtests**，四个 ConvNeXt 专属测试文件合计 **189 passed + 29 subtests**；另有
Python 3.12 `py_compile` 与无 SciPy AST 运行检查通过。

2026-08-20 权限恢复后，使用此前失败的同一条真实 train EDF
`train/aaaaanrp/s005_2013/01_tcp_ar/aaaaanrp_s005_t004.edf`（300 s、256 Hz）重新运行
`raw-record-smoke`。输出为 `(8, 15000)` float32、全有限，8 个 lead mask 均为 1，EDF SHA-256 为
`c63a47fbef11001ef7c2823a5e2c1bd1c3d54ed70ac7ea9b5bdeb5e3ebc099d0`；elapsed 57.406 s，
RSS start/peak/end 为 128,303,104 / 147,247,104 / 137,449,472 bytes，sampled peak delta
**18,944,000 bytes**。这证明新 reader 已在真实失败记录上消除旧路径的峰值放大，但不替代完整
4,282-record 构建资源验收。

随后从只读 partial
`packed_signals_diagnostic_v1_seed42.partial-resume3-1241b5b8548f47e094a0d25ea7a27ebd`
启动独立恢复进程，stdout/stderr 分别写入
`packed_resume4_20260820T154312.stdout.log` 与 `packed_resume4_20260820T154312.stderr.log`。
本轮仍须用当前源码逐字节重验全部 2,322 条 closed records，之后才复制 closed shards、保留
`signals-009.raw` 为 orphan，并从 record 2,322 继续。正式 target/manifest 在最终全量认证与资源
门禁之前保持不存在；任何中途进度都不得解释为发布成功。

该恢复进程随后完成 9 个旧 closed shard 的 **2,322/2,322 records** 全量重验，并关闭新增
`signals-009.raw`：268,380,800 bytes、255 records、SHA-256
`9b6a0693a24dc0ff4095a4471277c74cd79851283cd90d86eec826d3b5783383`，累计 closed records 为
**2,577/4,282**。进程之后被外部终止，stderr 为空、target/manifest 仍不存在；活动
`signals-010.raw` 为 12,867,200 bytes，虽按 duration 字节累加恰好包含 12 条完整 records，仍严格
按不可信 orphan 处理。0–8 号 shard 的 SHA-256 已独立复算并与上一 partial 全部一致。

唯一 staging 已原子重命名为可恢复检查点
`packed_signals_diagnostic_v1_seed42.partial-resume4-b60ffa1c316a4a3ab85969cb116dab7a`，没有删除旧
partial、FAILED 或日志。下一轮恢复启动后在首条 closed EDF stat 处收到 Windows
`WinError 1326`，wrapper 正确保留
`packed_signals_diagnostic_v1_seed42.resume-66be3f694de147b0bba8cb1d088b807d.FAILED`；没有修改
新 partial 或创建 target。当前 Windows Credential Manager 虽列出服务器 `192.168.31.24` 的
HMK001 条目，但非交互 `net use` 仍要求用户名并以 1223 取消。恢复前必须由用户在 Windows 中重新
建立可用的 SMB 会话；不得把凭据写入脚本、日志或仓库。

SMB 会话恢复后的下一轮尝试又在 closed reverification 早期遇到 `WinError 1231`（网络位置不可达）。
该错误与 1326 不同：它是可恢复的传输层中断，但旧实现会立即受控失败，从而丢失本轮尚未达到 shard
边界的重验时间。现增加 packed official reader 专用的有界瞬时网络重试包装：仅允许 Windows error
`53/59/64/121/1222/1231`，默认 480 次、间隔 30 秒，最长 4 小时；1326、权限错误、普通 OSError、
EDF 内容/来源校验和非 OSError 均立即失败。每次重试与恢复打印结构化日志。reader 只有在一条完整、
已认证 record 返回后才允许 writer 追加字节，因此失败尝试不能形成半条 record。

该变更按 TDD 完成：新增测试先因 helper 不存在出现 5 failures；实现后定向结果为 **3 passed + 6
subtests**，resume 回归 **5 passed**，preparer 完整回归 **87 passed + 12 subtests**，四个 ConvNeXt
专属文件合计 **192 passed + 35 subtests**。`py_compile` 与 `git diff --check` 通过。当前 preparer
SHA-256 为 `35ecf03213c4e65addc2b2e912ee9baa2fc21015fd4d3fe272f8fe7167378755`，测试文件 SHA-256 为
`f854e897ac747f84c30dd945c41066a1d2bd63cf0b06525269b6eb638047eb81`。源码 hash 已变化，下一轮仍须用
新代码重新逐字节认证 2,577 条 closed records，不能直接晋升旧证据。

### 2026-08-21：显式快速恢复（用户授权的非晋级诊断路径）

用户明确要求“以提速为主，减少不必要的校验”。因此新增显式 `--fast-resume`，严格恢复仍为默认，
两者的证据不能互换。快速模式只允许当前 `complete_official`、`promotable=false` 的诊断 packed
artifact，不能用于正式晋级，也不改变已经失败的 formal XGBoost candidate gate 或最终
`controlled_reject` 结论。

快速模式保留的门禁：

1. 冻结 train-only candidate union、patient/record 身份、duration 与 deterministic greedy shard
   boundary；最后一个 `signals-010.raw` 始终作为不可信 orphan，不续写、不索引。
2. 每个 closed shard 在开始时执行一次 SHA-256，并在复制后对目标执行一次 SHA-256；closed EDF
   逐记录执行一次内容 SHA-256、header/stat 检查并重建真实 lead mask、采样率和 source index。
3. continuation 仍使用严格因果左历史 reader 与 50 Hz causal FIR，不读取未来信号；缺导联 mask、
   record reset、患者/record 隔离和有限值检查保持不变。
4. staging 内全部 artifact 在发布前只执行一次完整 SHA-256 复核，同时复核冻结 candidate/source/code；
   随后只做廉价 file-state 防漂移、manifest SHA 和同级目录原子发布。
5. loader 只接受精确配对的快速证据：
   `closed_signal_content_reverified=false` 与
   `reverification_method=checkpoint_shard_sha256_plus_single_pass_edf_header_metadata_v1`；任何把该
   方法伪装成 `true`、或把严格方法标成 `false` 的组合均拒绝。

快速模式移除的重复工作：closed record 不再重读 8 导联波形、重滤波并逐记录与 packed 字节比较；
已认证 audit JSON 不再为每条 EDF 重读和线性扫描；EDF 不再在一次读取内做第二遍全文件 SHA；
四导联链的共享电极只读取一次，使单记录从 16 次 `readSignal` 降为 10 次；发布阶段不再做三遍
全 artifact rehash。该取舍被如实记录为“closed signal content 未由当前 reader 重算”，因此只能作为
不可晋级的资源/诊断证据。

真实 train EDF `aaaaanrp_s005_t004.edf`（300 s、256 Hz）在当前 SMB 会话下：header + 单次 SHA
为 **0.459 s**；快速完整因果读取为 **0.294 s**，输出 `(8, 15000)` float32、全有限、8 个 lead
mask 全为 1，EDF SHA 与此前严格 smoke 完全一致。不同时间的网络缓存状态会影响绝对耗时，不能把
该单条结果外推为正式全量基准。TDD 首先观察到 3 个 fast-resume failures 和 2 个 reader 优化
failures；实现后定向测试通过，当前 preparer 完整回归为 **91 passed + 12 subtests**，两份主要
ConvNeXt 测试在 reader 优化前的相关全回归为 **142 passed + 31 subtests**，且 reader 优化后的
preparer 全回归再次通过。`py_compile` 通过。当前源码 SHA-256：

- preparer：`f24f0e87521013d117c444171d31a865dc6d1f2d17cf952f586c97e1ccb42856`
- core loader：`cf3d0b38f0dd6da279f41eaeec20c9c48b4aa1568b9c3f106e0252b622e04b71`

恢复命令固定为：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' `
  Seizure_Detection\prepare_tusz_convnext1d_nested_store.py `
  --mode build-packed-signals `
  --candidate-plan output\convnext1d_confirmation\xgb_candidate_plan_diagnostic_v1_seed42 `
  --columnar-store output\convnext1d_confirmation\train_columnar_v1 `
  --train-audit results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_audit.json `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --edf-root '\\192.168.31.24\home\TUH_EEG\TUSZ\v2.0.6\edf' `
  --output-dir output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42 `
  --resume-partial output\convnext1d_confirmation\packed_signals_diagnostic_v1_seed42.partial-resume4-b60ffa1c316a4a3ab85969cb116dab7a `
  --fast-resume
```

首次 fast-resume 在完成 9/10 个 closed shard（2,322/2,577 records）后，SMB 文件流在 `_sha256`
中返回裸 `OSError(errno=22, Invalid argument)`；没有 `winerror`，因此原瞬时网络白名单未重试。
wrapper 已受控保留 `.FAILED`，target 不存在且原 partial 哈希未变。该现象限定在 UNC 文件流短读路径，
现增加独立的窄策略：只有 UNC path 且 `errno=22`、`winerror in {None,87}` 时最多快速重试 3 次，
间隔上限 1 秒；本地 EINVAL 立即失败，持续 EINVAL 在第三次失败，不进入 4 小时网络重试。普通
`53/59/64/121/1222/1231` 仍沿用原 480×30 秒策略，权限、认证、内容和来源失败仍不重试。
新增 TDD 覆盖“一次后恢复、最多三次、本地不重试”；重试定向为 **5 passed + 6 subtests**，
fast-resume/严格恢复/reader 定向回归为 **4 passed**，`py_compile` 通过。

重启后 closed metadata 10/10 shards、2,577/2,577 records 完成，随后重新生成 1,705 records，
最终发布 18 shards、4,565,182,400 signal bytes。manifest SHA-256 为
`a955694de2c67e2a72bd143db37e5941fd3220136f718a82ddd54345687f6f34`；elapsed 1,949.11 s，
sampled RSS delta 300,695,552 B / 536,870,912 B，资源门禁通过。原 partial 保留，原活动
`signals-010.raw` 被复制为不索引的 `packed/orphan_signals-010.raw`。资源 smoke 的正式 loader
前后两次完整认证均通过，Windows rename probe 通过且关闭后 mmap=0。

diagnostic store coverage gate 随后按预期拒绝：packed held union 4,282，combined held+OOF 4,554，
缺 272 records，逐 outer 缺口 `26 / 93 / 87 / 99 / 134`；输出目录未创建。单 outer 2 资源结果
为 30,433 parameters、38,040,000 B activation upper bound、428,077,056 B sampled RSS delta、
50.194 candidates/s、future samples read=0、open mmap peak/after close=6/0，resource gate 通过，
但结论固定为 `controlled_reject`。
