# TUSZ v16 全栈患者级 Nested OOF 校准与稳健负荷通知设计

## 1. 目标与结论边界

v16 的目标是在不读取 TUSZ dev 和 eval 的条件下，建立完整患者隔离的
nested OOF 选择与审计程序，并针对 v15 的两个失败项进行低自由度优化：

1. 使用交叉拟合的截距校正降低连续 300 秒负荷输出的总体正偏差；
2. 使用交叉事件平衡、OOF hard-negative 采样和因果 K-of-W 证据累计，
   提升 30% 负荷通知的灵敏度/误报前沿和患者间稳定性。

v16 只产生 train-only 内部开发证据。即使全部门槛通过，也不得表述为外部
泛化、临床有效性或临床可部署性已经得到验证。当前 TUSZ dev 已受 v12–v15
实验影响，在 v16 中退役；TUSZ eval 继续保持不可访问。

## 2. 已证实事实、推断和待验证假设

### 2.1 已证实事实

- v15/v2 的连续输出完全继承 v12，dev bias 为 `0.0153198413`。
- dev 中目标负荷为 0 的秒占 `93.252%`；这些秒的平均预测为
  `0.024681`，对总体 bias 贡献 `+0.023015`。目标负荷不低于 0.1 的秒
  整体为低估，合计抵消约 `-0.00796`。
- v12 回归器以每患者相同总权重优化平方误差，而验收 bias 按完整时间线
  每秒等权统计，训练权重和验收统计口径不同。
- v15 train OOF 的 tier30 工作点为阈值 `0.82`、严格连续 `75 s`：
  `24/359=0.0668524`，假通知 `581` 个，`0.637986/h`。
- 上述工作点的五折灵敏度分别为
  `0.0946, 0.0225, 0.0769, 0.0641, 0.0909`；假通知率分别为
  `0.387, 0.636, 0.900, 0.710, 0.519/h`。聚合通过存在明显折间抵消。
- train-only 只读可行性扫描中，阈值 `0.84`、90 秒窗口内至少 75 秒达标
  的 K-of-W 状态机得到 `27/359=0.075209`、`0.613828/h`。该结果仍来自
  非完全嵌套的历史 OOF，只能证明候选值得进入 v16，不能作为正式性能结论。
- v13/v15 的 tier OOF 上游 v11 概率没有在 tier 外层患者折中完全嵌套，
  因而不能继续扩大历史 OOF 上的搜索并将其当作无偏证据。

### 2.2 基于证据的推断

- 连续输出的主要可操作问题是大量零负荷秒被系统性抬高，以及训练权重与
  micro 秒级验收口径不一致；这不等于高负荷输出过高。
- tier30 的主要问题是事件交叉附近概率证据不稳定、严格连续确认对短暂
  概率跌落敏感、当前工作点缺少统计余量，而不是只差一个更细的阈值。
- 继续查看 dev 或根据 dev 超限量直接减常数，会形成明确的开发集调参泄漏。

### 2.3 待验证假设

- 由患者隔离 OOF 残差得到的 intercept-only 校正可以减少零负荷背景偏差，
  同时通过高负荷 MAE guardrail 避免简单压低全部输出。
- 在相同误报约束下，K-of-W 比严格连续确认更能容忍瞬时概率跌落。
- 交叉事件边界样本和 OOF hard-negative episode 能帮助 tier30 头学习真实
  30% 负荷交叉时刻，并减少过早通知。

## 3. 范围与非目标

### 3.1 必须实现

- 独立的 v16 train-only CLI，不包含任何 dev/eval 参数。
- 固定且可审计的五外折、四内折患者划分。
- 外层 held-out 患者从 v11、校准器、连续头、tier 头、采样、模型选择和
  时序参数选择的全部训练路径中排除。
- 连续输出 identity/intercept-only 两候选的交叉拟合选择。
- tier30 baseline/episode-hard-negative 两候选和预注册 K-of-W 网格的内层选择。
- 完整外层时间线计分、逐折结果、逐患者结果、患者 cluster-bootstrap、
  Wilson/Poisson 置信界和稳定性检查。
- 只有外层门槛全部通过时才训练全 train 最终模型并冻结。
- 冻结代码、输入、fold manifest、配置、环境版本、模型、OOF 输出和选择审计。

### 3.2 建议实现

- 先运行一个外层折的资源基准，再决定全量任务的并行度和磁盘缓存策略。
- 对患者、事件和误报 episode 输出诊断表，便于后续判断失败来自哪些分层。

### 3.3 明确不做

- 不读取或传入 TUSZ dev/eval。
- 不根据 v15 dev 的 `0.0003198413` 超限量设置校正值。
- 不放宽现有六项点估计门槛。
- 不引入 RNN、Transformer 或新的端到端深度网络。
- 不把 tier hard output 融入连续负荷显示。
- 不修改 v11–v15 历史脚本、模型或结果目录。
- 不在本阶段引入伪迹模型或更改 Ceribell 八导联输入。

## 4. 输入、输出与数据约束

### 4.1 输入

正式输入从现有 TUSZ train 准备产物和事件审计表读取：

- train 460 维窗口：
  `results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_windows.npz`
- train 记录时长：
  `results/optimized/tusz_v2_0_6_ceribell8_official/tusz_v2_0_6_train_ceribell8_durations.json`
- train 事件：
  `results/optimized/tusz_v2_0_6_integration_audit/tusz_events_train.csv`

历史 v11–v15 产物只作为基准对照和实现复用证据，不作为 v16 外层 held-out
预测。若读取历史协议，必须绑定其 terminal manifest 哈希和 rejected/accepted
状态，并明确标记为 `experimental_baseline_dependency`。

### 4.2 数据约束

- 患者、记录、时间戳和特征行必须一一对齐。
- 同一患者只能属于一个外层折；在某一外层训练集合中，同一患者只能属于
  一个内层折。
- 记录内时间必须按 1 秒递增；患者、记录变化或时间间隔不连续时，所有
  时序状态必须重置。
- 概率和连续负荷必须为有限数并位于 `[0,1]`。
- tier 最终输出必须满足 `p10 >= p30 >= p90`。
- 事件仍按既有规则合并，并排除不超过 10 秒的事件对负荷目标的贡献。

### 4.3 输出

正式输出目录固定为：

`results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42`

至少包含：

- `patient_fold_manifest.json`
- `nested_oof_continuous_predictions.npz`
- `nested_oof_tier_probabilities.npz`
- `nested_oof_selection.json`
- `nested_oof_metrics.json`
- `per_fold_metrics.csv`
- `per_patient_metrics.csv`
- `continuous_calibration.json`
- `tier10_classifier.ubj`
- `tier30_classifier.ubj`
- `tier90_classifier.ubj`
- `direct_burden_regressor.ubj`
- `frozen_protocol.json`
- `run_manifest.json`

若外层门槛失败，不生成最终四个模型；仍保留 fold manifest、OOF 预测、选择、
指标、拒绝协议和 manifest。

## 5. 患者折生成与冻结

### 5.1 外层折

使用五个外层患者折。先按患者计算：

- 30% 参考通知数；
- 10% 参考通知数；
- 总记录秒数；
- 记录数。

患者按以下键降序排列：

`(tier30_reference_count, tier10_reference_count, duration_seconds, record_count)`

完全相同时按 `patient_id` 升序。每个患者依次分配给使下列折状态元组最小
的折：

`(tier30_total, tier10_total, duration_total, patient_count, fold_id)`

该算法无随机种子搜索。`random_state=42` 只用于模型和确定性抽样，不改变
患者折。fold manifest 在任何模型训练前写入并冻结。

### 5.2 内层折

每个外层训练集合独立使用相同算法生成四个内层患者折。排序和分配只使用
该外层训练集合的信息。外层 held-out 患者不得出现在内层 manifest、输入
索引、事件表切片或缓存文件中。

### 5.3 泄漏断言

程序必须对以下交集逐项断言为空：

- outer-train 与 outer-held-out 患者和记录；
- inner-train 与 inner-held-out 患者和记录；
- 每个 outer-held-out 的 v11、校准器、continuous、tier 训练审计患者集合；
- threshold/state selection 的输入患者与 outer-held-out 患者。

任何一项失败都在训练阶段立即拒绝，且不得继续生成模型。

## 6. Nested OOF 数据流

对每个外层折执行以下流程：

1. 从完整 train 时间线切出 outer-train 和 outer-held-out。
2. 在 outer-train 内生成四折 v11 OOF raw probability；每个内折模型只使用
   其余内折患者。
3. v11 Platt 校准器采用交叉拟合：某内折的校准概率只能由其他内折 OOF
   raw probability 和标签拟合的校准器产生。
4. 使用 outer-train 的 raw OOF 概率构造 tier 13 维因果历史特征；使用
   cross-fitted calibrated OOF 概率构造 continuous 13 维历史特征。
5. 在 outer-train 内交叉拟合 continuous 和 tier 候选并完成候选选择。
6. 用全部 outer-train 重训 v11；Platt 校准器只使用 outer-train 的 OOF
   raw probability 与标签拟合。
7. continuous/tier outer 模型使用 outer-train OOF 上游特征训练；
   outer-held-out 特征由只见过 outer-train 的 v11 与校准器产生。
8. outer-held-out 只执行推理、因果后处理和计分，不参与任何选择。

所有外折完成后拼接 outer-held-out 预测，形成每个 train 患者恰好一次的
全栈 nested OOF 预测。

## 7. 连续负荷校正

### 7.1 基础模型

连续基础模型保持 v12 的 13 维因果概率历史输入、300 秒 trailing occupancy
目标和 XGBoost 回归结构。模型仍输出 `[0,1]` 连续负荷，不与 tier 通知硬融合。

### 7.2 候选

只允许两个候选：

1. `identity`：`y_hat = clip(base_prediction, 0, 1)`；
2. `intercept_only`：`y_hat = clip(base_prediction + delta, 0, 1)`。

`delta` 是训练残差 `target - base_prediction` 的 micro 秒级均值。为避免自身
拟合偏乐观，内层 held-out 的 delta 只能由其他内折预测残差计算。某外层的
最终 delta 使用该 outer-train 的完整 cross-fitted 预测计算；全 train 最终
delta 使用所有 outer OOF 预测计算。

不搜索 affine slope、isotonic knot、dev-derived offset 或患者专属 offset。

### 7.3 选择和 guardrail

内层候选首先必须满足：

- micro `MAE <= 0.060`；
- micro `|bias| <= 0.010`；
- `target_burden >= 0.30` 行的 MAE 相对 identity 恶化不超过 `0.005`；
- 所有预测有限且在 `[0,1]`。

满足门槛后优先选择 micro MAE 更低者；差异不超过 `1e-6` 时选择 identity。
五个外层内选择中，同一候选必须至少出现四次，否则 v16 拒绝。

## 8. Tier 模型与事件对齐采样

### 8.1 保持不变的部分

- tier10/tier30/tier90 标签仍分别为 trailing target 不低于
  `0.10/0.30/0.90`。
- 三头仍使用 XGBoost binary logistic，tier10 和 tier90 的训练结构不改变。
- tier10 继续使用 v15 的预注册细网格；tier90 保持诊断层。
- 三级 raw probability 仍使用逐行 L2 isotonic/PAVA 投影满足顺序约束。

### 8.2 Tier30 训练候选

候选 A `baseline_sampler`：保持 v13/v15 的每患者最多 1000 行、近似保持
患者内类别比例和 balanced `scale_pos_weight`。

候选 B `episode_hard_negative_sampler`：每患者最多 1500 行，按以下优先级
确定性选取，重复行先去重：

1. 对每个真实 30% 向上交叉时刻，选取 `[crossing-120 s, crossing+180 s]`
   内的有效行；患者内超过 900 行时按时间等距保留 900 行。
2. 用 outer-train 内 cross-fitted baseline tier30 probability 挖掘
   hard-negative：`target<0.30` 且 `p30>=0.80`。按概率降序、时间升序保留
   最多 300 行。
3. 从尚未选取的 `target>=0.30` 行中按时间等距补充，直到正样本不少于
   `min(300, available_positive_rows)`。
4. 剩余配额从普通负样本中使用 `random_state=42 + outer_fold*100 + inner_fold`
   无放回抽样补足。

若优先样本超过 1500 行，保留顺序为交叉邻域、hard-negative、其他正样本；
同一优先级内部按时间等距缩减。候选 B 仍在最终选中行上计算 balanced
`scale_pos_weight`，不增加额外连续 sample weight。

hard-negative 必须来自相应训练集合的 cross-fitted baseline tier30 输出，
不得使用 in-sample 最终头概率，也不得使用 outer-held-out 预测。

## 9. Tier30 K-of-W 因果状态机

### 9.1 预注册网格

- threshold：`0.80, 0.82, 0.84`
- window：`60, 75, 90 s`
- K/W：`0.8, 0.9, 1.0`
- `K = ceil(window * ratio)`

`ratio=1.0` 表示严格连续候选。固定参数：最小历史 60 秒、回滞复位比例
0.8、通知冷却 300 秒、参考匹配容差 10 秒。

### 9.2 状态语义

对每个连续患者/记录/1 秒时间段独立维护状态：

- 当前窗口只包含当前秒及其之前最多 `window-1` 秒，禁止未来信息；
- `evidence_count` 为窗口内 `p30 >= threshold` 的秒数；
- 只有 `evidence_count >= K`、当前 `p30 >= threshold*0.8`、最小历史满足、
  状态已 armed 且冷却结束时才发出通知；
- 发出通知后 disarm；出现 `p30 < threshold*0.8` 后 rearm；
- 患者、记录或时间间隔变化立即清空窗口、armed、冷却和历史状态。

### 9.3 内层选择

每个 tier30 模型候选与所有状态机候选联合计分。必须保持
`t10 <= t30 <= t90`，并在完整内层 held-out 时间线而非采样行上计算通知。

候选排序：

1. 满足 tier10/tier30 点估计门槛；
2. 最大化 tier30 sensitivity 的患者 cluster-bootstrap 10%分位数；
3. 最小化 tier30 false/h 的患者 cluster-bootstrap 90%分位数；
4. 最大化 pooled tier30 sensitivity；
5. 最小化 pooled tier30 false/h；
6. 选择更简单状态：`ratio=1.0`、较短 window、较高 threshold；
7. 模型候选仍相同时选择 baseline_sampler。

五个外层内选择中，同一 tier30 模型候选和完全相同的
`threshold/window/K` 必须至少出现四次，否则 v16 拒绝。

## 10. 指标、置信界与验收

### 10.1 点估计门槛保持不变

- continuous：`MAE <= 0.060`、`|bias| <= 0.015`；
- tier10：sensitivity `>=0.25`、false escalation `<=1.5/h`；
- tier30：sensitivity `>=0.061`、false escalation `<=0.65/h`；
- tier90：仅诊断，不设最低 sensitivity。

v16 不允许放宽这些门槛。

### 10.2 v16 新增稳健门槛

- continuous pooled outer OOF：`|bias| <=0.010`；
- continuous 患者 cluster-bootstrap 的双侧 90% bias 区间必须完整位于
  `[-0.015, 0.015]`；
- tier30 sensitivity 的单侧 90% Wilson 下界必须 `>=0.061`；
- tier30 false/h 的单侧 90% Poisson 上界必须 `<=0.65/h`；
- tier30 患者 cluster-bootstrap 的 sensitivity 10%分位数必须 `>=0.061`，
  false/h 90%分位数必须 `<=0.65/h`；
- 五个外折均必须包含 tier30 参考通知并至少检出一次，禁止通过空折或零检出
  折的聚合抵消获得通过。

Wilson 使用单侧 `z=1.2815515655`。Poisson 上界使用
`0.5 * chi2.ppf(0.90, 2*(false_count+1)) / recording_hours`。
患者 cluster-bootstrap 固定 2000 次、seed 42；每次有放回抽取与原患者数
相同的患者，并以抽中患者的完整时间线、参考通知、预测通知和记录小时重算。

只有所有点估计、置信界、稳定性、隔离和数值检查同时通过，状态才可为
`accepted_on_nested_train_oof`。

## 11. 最终全 Train 重训与冻结

外层 OOF 通过后：

1. 使用完整 train 的既定患者折生成 v11 cross-fitted raw probability；
2. 拟合全 train Platt 校准器；
3. 按外层稳定选择确定 continuous candidate、tier30 sampler 和状态机；
4. 在完整 train OOF 上游特征上训练 continuous/tier 最终头；
5. 从完整 outer OOF 残差确定最终 delta；
6. 写入所有模型、选择审计和冻结协议；
7. 重新计算代码、输入、环境、模型和输出指纹；
8. 结束运行，不加载 dev/eval。

冻结协议必须包含：

- fold manifest 和分层统计；
- 所有候选、排序规则、停止规则和最大候选数；
- 输入、源码及传递依赖的 SHA-256；
- Python、NumPy、scikit-learn、SciPy、XGBoost 版本；
- 模型、OOF 预测、选择表、指标表的 SHA-256；
- 上游历史基准的 protocol、terminal manifest、status 和角色；
- 完整命令行、random state、运行时长、峰值内存和 eval/dev 未访问审计。

## 12. 失败处理

- 输出目录非空：启动前拒绝。
- 输入、事件、时长、患者或记录身份不一致：写最小拒绝 manifest 后停止。
- 任一折类别为空、概率非有限、范围越界或患者泄漏：立即停止。
- 内层无候选满足点估计门槛：该外层标记失败，仍完成可安全计算的诊断，
  不用 outer-held-out 反向选择新候选。
- 外层门槛或稳定性不通过：状态为 `rejected_on_nested_train_oof`，不训练
  最终模型，不加载 dev/eval。
- 冻结后源码、输入或依赖指纹变化：拒绝最终模型生成。
- 所有 JSON 使用 `allow_nan=False`；未知或不可计算指标使用 `null` 并附原因。

## 13. 测试与验证

### 13.1 单元测试

- 确定性患者分层和折平衡；
- 外折、内折患者/记录隔离；
- cross-fitted Platt 和 delta 不读取 held-out 标签；
- identity/intercept clip、有限性和高负荷 guardrail；
- episode sampler 的边界、去重、配额、确定性和 hard-negative 来源；
- K-of-W 的因果性、窗口边界、严格连续等价、回滞、冷却、间隙重置；
- ordinal projection 和阈值顺序；
- Wilson、Poisson 和 cluster-bootstrap 的已知数值；
- 候选稳定性和排序 tie-break；
- CLI 不包含 dev/eval；
- 拒绝路径不生成最终模型；
- 冻结 token、源码/输入/模型/环境指纹。

### 13.2 集成测试

- 使用小型合成患者数据跑通完整双层折流程；
- 注入患者泄漏、缺失记录、时间间隙、NaN、哈希变化并验证拒绝；
- 验证 outer-held-out 患者从每个训练审计集合中排除；
- 验证最终 OOF 每行恰好评分一次；
- 验证输出概率有序、有限且位于 `[0,1]`。

### 13.3 正式执行顺序

1. 聚焦测试；
2. 现有全仓库回归；
3. 一个外折的资源基准，仅记录时间、CPU、内存和临时磁盘；
4. 独立代码与协议复核；
5. 全量 nested OOF 正式运行；
6. 程序化指标、指纹、隔离和未访问 dev/eval 断言；
7. 全仓库新鲜回归；
8. 最终独立复核。

## 14. 计算、存储和终止预算

完整 nested OOF 需要重复训练 v11、continuous 和 tier 模型，成本显著高于
v15。正式运行前不承诺固定时长；一个外折资源基准必须给出实测结果，再据此
估算全量时间和磁盘。默认顺序执行外折，除非资源基准证明并行不会导致内存或
NAS I/O 竞争。

预注册候选预算：

- continuous 候选 2 个；
- tier30 sampler 候选 2 个；
- tier30 状态机候选 27 个；
- 不增加第二轮自适应阈值网格；
- 不搜索随机 seed；
- 外层 OOF 失败后停止，不打开任何其他数据分区。

## 15. 验收后的下一步

若 v16 train-only nested OOF 通过，只能说明内部患者级交叉验证证据达到预注册
门槛。下一步应使用新的封存患者集合或独立外部数据集进行一次性确认。当前
TUSZ dev 不恢复为确认集；TUSZ eval 只有在另行明确授权、协议冻结和外部评审
完成后才可能进入独立任务，本设计不包含该权限。
