# ConvNeXt1D + Transformer：inner3 焦点损失确认 v1

## 结论状态

- 当前阶段：正式单折已完成并原子发布。
- 结果性质：TUSZ train-only、outer2/inner3 诊断确认，永久不可晋级。
- 最终判定：`controlled_reject`。事件灵敏度、误报/小时和占空比三个性能门禁全部失败；资源门禁通过。未访问 outer-held。

## 本轮唯一变量

本轮只把两个父模型的加权二元交叉熵替换为加权二元焦点损失：

`weighted BCE(logit, y) × (1 - p_t)^2`

其中 `gamma=2.0`，并保留原有候选采样权重，包括短事件与中等时长事件权重。模型结构、参数量、训练轮数、随机种子、采样计划、最大值融合、固定阈值、因果后处理和不应期均不改变。`gamma=0` 已通过与原加权 BCE 逐位相等测试。

选择焦点损失而不是继续强化难负样本，是因为 inner2 已通过误报/小时门禁，当前主要缺口是事件灵敏度；继续增加难负样本更可能压低召回。

## 冻结范围

- 数据：仅 TUSZ train。
- outer fold：2，仅用于确定 outer-training；outer-held 波形、分数和真值均禁止访问。
- inner fold：3。
- seed：43。
- inner-train：541 patients。
- inner-held：19 patients、426 records、239,779 个一秒决策行。
- 训练样本：12,346 行，其中阳性 3,398、阴性 8,948。
- 模型：30,433 参数因果 ConvNeXt1D + 74,689 参数轻量因果 CNN-Transformer。
- 融合：`maximum`。
- 阈值：`0.40237473249435424`，只评估一个冻结阈值。
- 告警：0 秒事件合并间隔、30 秒不应期、窗口结束时刻才允许产生告警。
- 候选策略：无候选门禁，完整 inner-held 时间线稠密扫描。
- XGBoost：不作为模型输入、候选生成或门禁。
- TCN：不访问。

### Packed 构建源码兼容

首次启动在训练前被 packed loader 拦截。复核证明 manifest、索引、shard、preparer 与 nested loader 均未漂移；唯一差异是 packed 构建完成后 `convnext1d_confirmation.py` 又加入了加载/恢复逻辑，运行时源码哈希不再等于 manifest 中的构建时哈希。

本轮采用显式、仅 focal 入口生效的历史 builder 哈希兼容参数。默认加载器仍要求当前源码精确匹配；focal 作用域退出后原加载函数立即恢复。兼容路径仍保留 manifest 指纹、构建时三文件指纹、所有索引与 shard 指纹、记录范围、finite 扫描及 TOCTOU 校验，不改写 packed manifest，也不跳过数据完整性检查。

## 冻结指纹

- fold manifest SHA-256：`313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083`
- inner-train patient SHA-256：`21f79477c274d310e572f0e1a71c9b9e2b78d1c4f0d9cda7987b7e5ccbfc6e0f`
- inner-held patient SHA-256：`f525ed5408337c9a845f8e7bb47c9f1530cde063025d558dfeffa6b9fb730de7`
- outer-held patient SHA-256：`fcb4e0b2769192cead7b0a7cc6080ba7e2404c91a9e51715ca231db806552d38`
- held row SHA-256：`a4881823d34601bd02cb10cad4d4d3871797b3bab8e6b2fdf3aaa0d36eb0827f`
- sample row SHA-256：`104e04fcd15b5ee1823562a5a6b3255d5ca4db7b2ff1f430f516ad7cc9f42444`
- sample weight SHA-256：`df4392eab4150d312a9bc31944b101987bf9b52163fd07171202be8b58840c14`

## 验收门禁

正式单折必须同时满足：

- 事件灵敏度不低于 `0.86124`。
- 误报/小时不高于 `32.8292`。
- 占空比不高于 `0.10`。
- RSS 增量硬上限 512 MiB，优选上限 480 MiB。
- 未来依赖样本数为 0；不得访问 outer-held、TUSZ dev/eval、XGBoost 或 TCN。
- 固定阈值只评估一次，不进行阈值搜索。

即使全部通过，本结果仍是不可晋级的 train-only inner 确认；下一阶段需要预先设计新的 nested OOF 协议，不能从该结果直接跳到 outer-held。

## 验证记录

- 焦点损失 TDD：9 项通过。
- fresh/recovery/expanded/focal 组合回归：46 项通过。
- 干运行契约：通过；冻结计数、哈希、唯一阈值和禁止访问标志均一致。
- 历史 builder 兼容 TDD 合入后，focal 测试 10 项通过；packed/源码漂移定向回归 4 项及 3 个子测试通过。
- 首次正式启动：训练前受控停止，失败证据被保留；没有模型更新、评分或 outer-held 访问。

## 可复现命令

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest -q -p no:cacheprovider tests/test_tusz_convnext1d_transformer_focal_inner3_confirmation_v1.py

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m Seizure_Detection.train_tusz_convnext1d_transformer_focal_inner3_confirmation_v1 --dry-run-contract

& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -u -m Seizure_Detection.train_tusz_convnext1d_transformer_focal_inner3_confirmation_v1
```

## 正式结果

发布目录：

`output/convnext1d_transformer/outer2_inner3_maximum_focal_confirmation_v1_seed43`

### 冻结阈值结果

| 指标 | 结果 | 门禁 | 判定 |
|---|---:|---:|---|
| 事件灵敏度 | 0.766938（283/369） | ≥ 0.861240 | 失败 |
| 误报/小时 | 91.421290（5,481 次；59.9532 非发作小时） | ≤ 32.8292 | 失败 |
| 告警占空比 | 0.167530 | ≤ 0.10 | 失败 |
| 事件延迟中位数 | -3.3533 秒 | 报告项 | — |
| 窗口灵敏度 | 0.811288 | 报告项 | — |
| 窗口特异度 | 0.475758 | 报告项 | — |
| 窗口精确率 | 0.146478 | 报告项 | — |
| 窗口 F1 | 0.248152 | 报告项 | — |
| ROC AUC | 0.702757 | 报告项 | — |
| Average Precision | 0.205220 | 报告项 | — |

负延迟来自冻结的 30 秒 early-detection tolerance：告警可在事件起点前被匹配，但算法本身仍只读取当前及历史信号，不读取未来。

### 时长分层

| 事件时长 | 检出/总数 | 灵敏度 | 中位延迟 |
|---|---:|---:|---:|
| ≤10 秒 | 41/67 | 0.611940 | -4.9666 秒 |
| 10–30 秒 | 114/137 | 0.832117 | -2.1909 秒 |
| 30–60 秒 | 51/59 | 0.864407 | -8.5436 秒 |
| >60 秒 | 99/106 | 0.933962 | -8.2422 秒 |

短事件仍是主要召回缺口：≤10 秒漏检 26 个；10–30 秒漏检 23 个。

### 逐患者分布

19 名 inner-held 患者均包含事件：

| 指标 | min | Q1 | median | Q3 | max |
|---|---:|---:|---:|---:|---:|
| 事件灵敏度 | 0.000000 | 0.890878 | 1.000000 | 1.000000 | 1.000000 |
| 误报/小时 | 0.000000 | 58.405021 | 92.988666 | 96.966088 | 106.568833 |
| 占空比 | 0.078963 | 0.125277 | 0.171554 | 0.290450 | 0.941671 |
| 中位延迟（18 名有有限值） | -23.4669 | -11.5865 | -6.8880 | 0.5040 | 2.0435 |

13/19 名患者事件灵敏度为 1，1/19 为 0；但只有 1 名患者零误报。高逐患者误报与占空比表明 pooled 失败并非单一患者离群导致。

### 资源与运行时

- 参数量：105,122（ConvNeXt 30,433；CNN-Transformer 74,689）。
- RSS 相对起点峰值：433,442,816 bytes，优选 480 MiB 与硬上限 512 MiB 均通过。
- 总运行时：3,691.58 秒（约 61 分 32 秒）。
- Transformer 训练：293.41 秒；评分：2,775.69 秒；86.39 decisions/s。
- ConvNeXt 训练：453.61 秒；评分：127.12 秒；1,886.24 decisions/s。
- 固定阈值评估：7.28 秒。
- Transformer checkpoint：本轮新训练，未复用 BCE 模型；评分 2/2 组完成。

### 训练、因果与隔离审计

- 两个父模型均记录 `training_objective=weighted_binary_focal_loss_with_logits_v1`、`focal_gamma=2.0`。
- 两个父模型均训练 12,346 行，阳性 3,398、阴性 8,948；sample source 指纹一致。
- 两个父模型 `future_samples_read=0`；Transformer 与 ConvNeXt 评分轴 SHA-256 均为 `a4881823d34601bd02cb10cad4d4d3871797b3bab8e6b2fdf3aaa0d36eb0827f`。
- 阈值只评估一次；未进行阈值搜索。
- outer-held 波形、分数、真值均未访问；XGBoost、TCN、TUSZ dev/eval 均未访问。
- 事件真值只在两套模型全部评分完成后加载。
- 运行期间代码与小型来源未漂移。

### Artifact 验证

- manifest SHA-256：`3aa668de28088e10684ce3a43a2c1d4a5c61ac5ff9000709bf09fb82a9fce640`
- result SHA-256：`1c695de001c48a9d5d615b72093320fef06835c4c8e1f86ea0c369951643506e`
- comparison result SHA-256：`1df909380a4aeb0e0a68e23cd00e1f9f57e4d9274028c6713634bbc44bab9c8f`
- manifest 中 8 个 artifact 全部重新计算，0 mismatch。
- 正式 stderr 为 0 bytes。

### 与既有诊断的受限比较

| 诊断 | held 范围 | 事件灵敏度 | 误报/小时 | 占空比 |
|---|---|---:|---:|---:|
| inner0 BCE | inner0：503 patients | 0.484797 | 38.607930 | 0.066764 |
| inner2 expanded BCE | inner2：19 patients | 0.674699 | 32.455378 | 0.028718 |
| inner3 focal gamma2 | inner3：19 patients | 0.766938 | 91.421290 | 0.167530 |

这些 held 患者集合不同，不能把差值解释为焦点损失的因果增益。相对 inner2，inner3 focal 的灵敏度高 0.09224，但误报/小时高 58.96591、占空比高 0.13881；它只说明 gamma2 在本次新 held 上呈现明显的召回/误报失衡。由于没有同一 inner3 的 BCE 对照，本轮不能单独归因于 loss。

XGBoost 不作为候选、输入或门禁；TCN 属于并发边界且未访问。因此本结果只通过统一 `causal_seizure_confirmation_comparison_v1` schema 预留可比字段，不声称已有同 cohort 的 XGBoost/TCN 直接对照。

### 接受/拒绝结论

结论为 `controlled_reject_fresh_inner_confirmation_failed`：不运行 outer-held，不启动正式 nested OOF，不晋级。资源和因果实现合格，但 gamma2 + 原短事件权重 + maximum 融合在冻结阈值下产生过多高概率假阳性，窗口特异度仅 0.4758，无法满足误报控制目标。
