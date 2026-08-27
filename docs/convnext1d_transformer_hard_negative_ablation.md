# CNN+Tiny Transformer 稀疏硬负样本与患者均衡微调

## 结论状态

- 当前状态：实现、TDD、真实训练计划预检、资源 smoke 和单 fold 指标实验均已完成。
- 固定范围：TUSZ train 的 outer2/inner1，同一 inner 的不可晋级诊断。
- 无论结果如何，输出均保持 `promotable=false` 和 `controlled_stop_no_outer_access`。
- 最终结论：`controlled_reject_no_pareto_improvement`。灵敏度下降、误报增加，Pareto 明确恶化；不继续扩大运行。

## 动机与路线选择

已验证的 CNN+Tiny Transformer v2 在 inner1-held 上达到事件灵敏度 0.88038、55.3182 FA/h、占空比 0.09157。灵敏度和占空比通过，但误报门禁失败，302 个阈值点中没有联合可行点。

完整 inner-train 模型原生挖掘需要评分 2,937,276 个端点，按当前吞吐估算约 8.35 小时，不符合“提速优先”。因此本轮只评分冻结 event-balanced 训练计划中的 9,140 个负样本，不扫描完整 inner-train 时间轴。

## 数据边界

训练与挖掘只允许：

- outer2/inner1 的 541 位 inner-train 患者；
- 冻结 event-balanced 计划的 13,014 行，其中 3,874 行正样本、9,140 行负样本；
- v2 教师的 `manifest.json`、`result.json` 和 `model_state.pt`。

明确禁止：

- 把 inner-held 的 row/probability payload 用于挖掘、采样、权重或训练；
- 读取 outer-held waveform、score 或把 outer-held truth 用于评价；
- TUSZ dev/eval 和历史 dev/eval 指标；
- XGBoost candidate、score、bitmap 或模型输入；
- TCN 文件或结果；
- 修改 README、共享入口和 v11–v16。

完整 train truth 文件只在挖掘、微调和 waveform 评分全部完成后用于来源认证；随后立即过滤为 19 位 inner-held 患者的 323 条 records 和 209 个事件，并释放完整事件轴。

## 教师认证

warm-start 固定绑定：

- v2 manifest SHA-256：`32e94008cba86f7b43cc1203122b82bb740c1abd527e1035a8b8668670b6a2fd`
- model artifact SHA-256：`877ef1288e8ed5275118aa229db01b7b03d587daabd5ad4a03fa103c49ad3d5e`
- model state SHA-256：`2004f029722152a525b515540264dd4100db4edec2a527667538b279188d700a`
- 原训练 row axis：13,014 行，SHA-256 `d00547d12586498d10d07dc82616b6706bf6a00ed812b2fd92da5ab7e3fee70b`

加载器验证 manifest、result、model artifact、state/config、outer2/inner1、严格因果训练标记和 held 隔离标记。它不打开教师目录中的 `row_indices.i64.npy` 或 `probabilities.f32.npy`。

## 稀疏挖掘

1. 用 seed 43 重建与 v2 完全一致的 event-balanced 计划，并校验 row axis hash。
2. 取其中全部 9,140 个负样本作为唯一 teacher 候选池。
3. 每个候选调用严格因果 endpoint 输入构造；source 的 `stop` 等于当前决策 endpoint，不预取未来样本。
4. 排除每个阳性 run 开始前 30 秒和结束后 60 秒的负标签。
5. 每患者最多选 2 个 hard negatives，优先跨 record；每 record 最多 2 个，同 record 间隔至少 10 秒。
6. 每患者最多另取 2 个确定性背景负样本；不能与 hard 重叠，也不能从保护区回填。
7. 保留全部 3,874 个正样本。

真实计划无波形预检结果：

| 项目 | 数值 |
|---|---:|
| teacher 候选 | 9,140 |
| 保护区排除 | 2,509 |
| 无安全负样本患者 | 1 |
| hard negatives | 875 |
| background negatives | 498 |
| 保留正样本 | 3,874 |
| 微调总行数 | 5,247 |

## 患者均衡权重

对类别 `y` 中患者 `p` 的选中样本数记为 `n[p,y]`，该类别非零患者计数中位数记为 `m[y]`：

```text
b[p,y] = clip((m[y] / n[p,y])^0.5, 0.5, 2.0)
```

原始权重：

- 正样本：沿用事件时长权重 1.0 / 1.5 / 2.0；
- 背景负样本：1.5；
- hard negative：1.5 × 1.5。

最终：

```text
w = clip(raw_weight × b[p,y], 0.5, 4.0)
```

真实计划预检得到 patient factor 范围 0.5–1.4142，最终 sample weight 范围 0.5–3.182，均值 0.9934。

## 微调参数

- 教师参数总数：74,689
- 冻结 `stem` 和 `conv_blocks`：30,144 参数
- 可训练 token projection、position/BOS、Transformer、norm、head：44,545 参数
- epochs：1
- batch size：8
- shuffle buffer：128
- learning rate：`1e-4`
- weight decay：`1e-4`
- dropout：0
- seed：43

训练后必须证明冻结部分逐 tensor hash 不变、可训练部分 hash 已改变、优化初始 hash 与认证教师一致。

## 评价与判定

最终仍完整评分 inner1-held 的 175,525 个一秒端点，使用与 v2 相同的：

- 302 点阈值网格；
- 事件合并、因果后处理和不应期；
- 事件灵敏度、FA/h、占空比、延迟、窗口指标、逐患者分布和四个事件时长分层。

联合门禁保持：

- 事件灵敏度 `>= 0.86124`
- FA/h `<= 32.8292`
- 占空比 `<= 0.10`
- sampled RSS delta `<= 480 MiB` 为首选，必须 `< 512 MiB`

另外直接比较两条 Pareto 诊断：

- 在灵敏度门禁及占空比可行条件下的最小 FA/h；
- 在 FA/h 门禁及占空比可行条件下的最大灵敏度。

同一个 inner 已被多轮查看，所以任何改善仍是诊断证据，不能解释为泛化结果。

## TDD 与 smoke 证据

- 新测试先因模块不存在产生 RED；实现后 16/16 通过。
- 与既有 CNN+Transformer 测试合跑：47/47 通过。
- 覆盖隔离、候选轴、30/60 秒保护区、10 秒间距、patient/record 配额、确定性、权重裁剪、严格 endpoint 读取、资源上限、教师防篡改及冻结层 hash。
- 32 行真实 waveform smoke：0.582 秒，54.99 行/秒，RSS delta 328,015,872 B，future dependency 0。

## 可复现命令

聚焦测试：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q tests/test_tusz_convnext1d_transformer_end_to_end.py tests/test_train_tusz_convnext1d_transformer_inner_ablation_v1.py tests/test_benchmark_tusz_convnext1d_transformer_v1.py tests/test_train_tusz_convnext1d_transformer_hard_negative_inner_ablation_v2.py
```

合同检查：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m Seizure_Detection.train_tusz_convnext1d_transformer_hard_negative_inner_ablation_v2 --dry-run-contract
```

单 fold 诊断：

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_hard_negative_inner_ablation_v2
```

## 实验结果

输出：

```text
output/convnext1d_transformer/
  outer2_inner1_hard_negative_patient_balanced_v2_seed43/
```

Manifest SHA-256：

```text
aacb7771b6ceb2a1a40156c26a5ad3d9133f0e832590f8382fa548d947f0ccd2
```

8/8 manifest artifact hash 独立复算一致，provenance drift 为 false。175,525 行评分轴严格递增、恰好覆盖 inner1-held、无 outer-held 重叠；概率为有限 float32，范围 0.26617–0.68326。9,140 行 mining 轴按顺序精确等于冻结 base plan 的全部负样本，hard/background 重建结果逐行一致。

### 与 v2 教师同口径比较

| 指标 | v2 教师 | 硬负样本微调 | 变化 |
|---|---:|---:|---:|
| 事件灵敏度 | 0.88038 | 0.82775 | -0.05263 |
| 检出事件 / 总事件 | 184 / 209 | 173 / 209 | -11 个 |
| FA/h | 55.3182 | 79.6851 | +24.3669，+44.05% |
| 占空比 | 0.09157 | 0.09707 | +0.00550 |
| 选中阈值 | 0.3300 | 0.60954 | — |
| 窗口灵敏度 | 0.28458 | 0.31214 | +0.02756 |
| 窗口精确率 | 0.15830 | 0.09231 | -0.06599 |
| 窗口 F1 | 0.20344 | 0.14248 | -0.06096 |
| ROC AUC | 0.54005 | 0.42621 | -0.11385 |
| Average Precision | 0.13069 | 0.09445 | -0.03624 |

新模型没有灵敏度门禁可行且占空比可行的阈值点，因此“灵敏度门禁下最小 FA/h”不存在。FA/h 门禁下最大灵敏度从 0.72727 降至 0.38278；两者的联合可行点均为 0，但新 Pareto 明显更差。

### 事件时长分层

| 时长 | 事件数 | v2 灵敏度 | 微调后灵敏度 |
|---|---:|---:|---:|
| <=10 秒 | 4 | 0.75000 | 0.50000 |
| 10–30 秒 | 33 | 0.87879 | 0.60606 |
| 30–60 秒 | 60 | 0.81667 | 0.83333 |
| >60 秒 | 112 | 0.91964 | 0.90179 |

仅 30–60 秒分层略升；短事件、10–30 秒和 >60 秒均下降。整体中位检测延迟为 -7.924 秒；负值来自既有早检容差定义，不代表读取未来信号。

### 逐患者分布

| 指标 | 中位数 | P25 | P75 | 最大值 |
|---|---:|---:|---:|---:|
| FA/h | 70.2059 | 45.9297 | 84.7339 | 102.0927 |
| 占空比 | 0.05968 | 0.04089 | 0.10695 | 0.23663 |

相比 v2，逐患者 FA/h 中位数从 64.6974 上升到 70.2059，最大值从 82.0511 上升到 102.0927。占空比最大值下降，但这是以整体灵敏度和误报 Pareto 恶化为代价，不能接受。

### 资源与耗时

| 阶段 | 实测 |
|---|---:|
| 9,140 行稀疏挖掘 | 162.96 秒 |
| 5,247 行微调 | 67.28 秒 |
| 175,525 行完整评分 | 2,532.84 秒，69.30 decisions/s |
| 302 点阈值评价 | 104.52 秒 |
| 总耗时 | 2,904.51 秒，48.41 分钟 |
| sampled peak RSS delta | 401,326,080 B，约382.73 MiB |

资源同时通过 480 MiB 首选门禁和 512 MiB 硬门禁。训练确认 `future_samples_read=0`；冻结的 30,144 参数 hash 不变，可训练的 44,545 参数 hash 已变化。

### 最终判定

- 事件灵敏度门禁：失败。
- FA/h 门禁：失败。
- 占空比门禁：通过。
- 资源门禁：通过。
- Pareto 改善：失败。
- 决策：`controlled_stop_no_outer_access`。
- 探索结论：`controlled_reject_no_pareto_improvement`。

本结果否定的是“当前稀疏候选池、当前权重和一次冻结前端微调”这组配置，并不证明所有 hard-negative 方法无效。但同一个 inner1 已经被重复用于诊断，继续针对它调配额、学习率或权重会加重选择偏差；因此本路线到此停止，不运行 outer-held 或 nested OOF。
