# ConvNeXt1D + Tiny Transformer expanded-train inner2 确认 v1

状态：正式 train-only 运行已完成并原子发布。结论为 `controlled_reject_fresh_inner_confirmation_failed`；仅事件灵敏度门禁失败，未访问 outer-held。

## 1. 实验问题

outer2/inner0 的固定 `maximum` 融合仅用 57 名患者训练，在 503 名 held 患者上得到 0.484797 事件灵敏度和 38.607930 次/小时误报。该结果不能区分模型能力不足与训练患者覆盖不足。

本轮只改变一个变量：将训练患者从 57 名扩大到 outer2/inner2 路线的 541 名；模型架构、seed、采样策略、融合算子、阈值、告警后处理和门禁完全不变。inner2 此前未用于该路线的模型/阈值选择或确认。

## 2. 冻结合同

| 项目 | 冻结值 |
|---|---:|
| outer / inner | 2 / 2 |
| seed | 43 |
| inner-train | 541 名患者 |
| fresh inner-held | 19 名患者、421 records、268,102 rows |
| 训练计划 | 12,183 rows：3,505 positive / 8,678 negative |
| 融合 | `maximum` |
| 阈值 | `0.40237473249435424`，仅一次 |
| merge / refractory | 0 s / 30 s |
| 参数量 | 105,122 |
| 最低事件灵敏度 | 0.86124 |
| 最高误报/小时 | 32.8292 |
| 最高 duty | 0.10 |
| hard RSS 增量 | <512 MiB |

冻结哈希：

- fold manifest：`313ddec93bc7137c8eacae5c464bcd4eb8251f952051728d1929564943d30083`
- sample rows：`85f79b80f74cb603e3bd99c2a80d9e62de99652b518ed47c77d37e3f67a4d834`
- sample weights：`42fe10bf77160ff95e9e713471d9fb46a030845124b91d718b2a2b42f972631c`
- held row axis：`d5e370c934ee82898e99a53830e26a299746d8a45e075bfda6077d036e66fde5`

禁止阈值搜索、inner2 回退选择、XGBoost 候选/分数/record filter、TCN artifact、outer-held 和 TUSZ dev/eval。结果永久 `promotable=false`。

## 3. 执行与恢复

独立入口在一个作用域上下文中配置已验证的 fresh runner，退出后恢复旧 inner0 常量，不修改旧 runner。Transformer 训练模型和每 16 名患者的评分组写入独立 resume root；只允许一个 writer。

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -m Seizure_Detection.train_tusz_convnext1d_transformer_expanded_train_inner2_confirmation_v1 `
  --dry-run-contract

E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -u -m Seizure_Detection.train_tusz_convnext1d_transformer_expanded_train_inner2_confirmation_v1
```

相关测试：

```powershell
E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe `
  -m pytest -q -p no:cacheprovider `
  tests/test_tusz_convnext1d_transformer_expanded_train_inner2_confirmation_v1.py `
  tests/test_tusz_convnext1d_transformer_fresh_inner0_confirmation_v1.py `
  tests/test_tusz_convnext1d_transformer_resumable_scoring_v1.py `
  tests/test_tusz_convnext1d_transformer_fresh_recovery_v1.py
```

运行前分区/恢复回归为 42 passed；模型、融合和历史回归为 47 passed，共 89 项相关测试通过。

## 4. 正式结果

### 4.1 联合门禁

固定阈值 `0.40237473249435424` 只评估一次。

| 项目 | inner2 实测 | 门限 | 结果 |
|---|---:|---:|---|
| 事件灵敏度 | 0.674699 | >=0.86124 | 失败 |
| 误报/小时 | 32.455378 | <=32.8292 | 通过 |
| alarm duty cycle | 0.028718 | <=0.10 | 通过 |
| preferred RSS 增量 | 436,326,400 B（约 416.11 MiB） | <=480 MiB | 通过 |
| hard RSS 增量 | 436,326,400 B | <512 MiB | 通过 |
| future dependency | 两路均为 0 sample | 0 | 通过 |

332 个事件中全局匹配检出 224 个、漏检 108 个；2,256 个误报，非发作时长 69.510821 小时，中位检测延迟 5.0 秒。联合门禁只剩事件灵敏度未通过：

```text
decision = controlled_stop_no_outer_access
promotion_status = controlled_reject_fresh_inner_confirmation_failed
promotable = false
```

### 4.2 事件时长分层

| 时长 | 事件数 | 分层检出数 | 灵敏度 | 中位延迟/s |
|---|---:|---:|---:|---:|
| <=10 s | 13 | 7 | 0.538462 | -13.1200 |
| 10–30 s | 173 | 104 | 0.601156 | 6.16605 |
| 30–60 s | 54 | 43 | 0.796296 | 5.9320 |
| >60 s | 92 | 73 | 0.793478 | 2.4650 |

分层会针对每个事件子集重新执行匹配，因此分层检出数不与全局匹配数简单相加。短事件仍是最弱项，尤其 `<=10 s` 灵敏度只有 0.538462。

### 4.3 Window、概率与逐患者分布

共评估 268,102 个一秒窗口，其中阳性 17,861、阴性 250,241。

| 指标 | 实测 |
|---|---:|
| window sensitivity | 0.208835 |
| precision | 0.168893 |
| F1 | 0.186752 |
| specificity | 0.926651 |
| ROC AUC | 0.670083 |
| average precision | 0.128826 |
| Brier score | 0.099136 |

inner2 的 19 名患者均包含事件：

- 逐患者事件灵敏度：均值 0.729861，中位数 0.894737，IQR 0.535294–1.0，范围 0–1.0；
- 逐患者误报/小时：均值 38.624015，中位数 39.341249，IQR 19.872756–56.367732，范围 1.193078–95.769861；
- 逐患者 duty：均值 0.088271，中位数 0.024250，IQR 0.013830–0.061105，范围 0.000414–0.541136。

### 4.4 与 inner0 的对照

| 指标 | inner0：57 train / 503 held | inner2：541 train / 19 held | inner2-inner0 |
|---|---:|---:|---:|
| 事件灵敏度 | 0.484797 | 0.674699 | +0.189901 |
| 误报/小时 | 38.607930 | 32.455378 | -6.152552 |
| duty | 0.066764 | 0.028718 | -0.038045 |
| <=10 s 灵敏度 | 0.395833 | 0.538462 | +0.142628 |
| 10–30 s 灵敏度 | 0.391304 | 0.601156 | +0.209852 |
| 30–60 s 灵敏度 | 0.470588 | 0.796296 | +0.325708 |
| >60 s 灵敏度 | 0.658385 | 0.793478 | +0.135093 |

扩大训练覆盖与所有主要指标改善一致，说明 inner0 的 57 名训练患者很可能是重要限制因素。但这不是严格的“只改变训练人数”的因果实验：inner0 与 inner2 的 held 患者、事件构成和时长不同，inner2 仅有 19 名患者且全部含事件。因此不能把全部增益都归因于训练患者从 57 增至 541。

此前不可晋级的 XGBoost 诊断汇总为灵敏度 0.792380、误报/小时 39.771840；本次相对该误报参考约下降 18.40%，仍未达到 20%，且灵敏度更低 0.117681。两者评估 fold 范围不同，这只能作为诊断性参照，不是严格同 fold 结论。TCN 文件与指标未读取。

### 4.5 资源、运行时间和产物认证

- Transformer 训练：402.650 秒；完整评分：3,026.664 秒，88.58 decisions/s。
- ConvNeXt 训练：442.317 秒；完整评分：272.496 秒，983.88 decisions/s。
- 固定阈值评估：10.017 秒。
- 端到端：4,184.993 秒，约 69 分 45 秒。
- Transformer 模型 SHA-256：`d99eeb4253421288e3795e874304063b3a6a32bae13c254f89143bbf0109b017`。
- ConvNeXt 模型 SHA-256：`6429226e4576e1f66d82f41dab164e0c0b1b04e48752755a1fb3f7f8628ff28f`。
- 融合概率 SHA-256：`b2c11b5e9a6024c3a77b9bc0b219f035bec441cece4b895e0d66d84ecc9d9bc7`。
- Manifest SHA-256：`8156436f7556379def6156153618fdfdd1db04828aabc306066e4b0f47fbcbb4`。
- Manifest 绑定 8 个 artifact；发布后全部复算，0 mismatch。

完整事件 truth 在两路评分都完成后才首次认证和加载。最终证据为 `outer_held_accessed=false`、`outer_held_truth_used=false`、`xgboost_accessed=false`、`tcn_accessed=false`、`dev_eval_accessed=false`、`threshold_search_used=false`。

## 5. 最终决定

拒绝当前 expanded-train CNN + Tiny Transformer 路线进入 outer-held 或正式 nested OOF。扩大训练覆盖使误报、duty、AUC和各时长灵敏度都明显改善，且误报与资源门禁已经通过；但事件灵敏度 0.674699 仍比 0.86124 门限低 0.186541，短事件灵敏度也不足。

下一轮若继续，应在不再使用 inner2 做选择的前提下，将优化集中在训练目标本身，例如 train-only 患者级 hard-negative/focal-loss 消融，并把 inner3 保留为新的单次确认集。不能在 inner2 上搜索阈值或挑选融合参数。
