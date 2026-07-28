# Artifact-Seizure Beginner Knowledge Base Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Chinese Markdown knowledge base that lets a beginner understand the repository's EEG artifact-detection and seizure-detection code without changing the original algorithms.

**Architecture:** Add a self-contained `docs/knowledge-base/` documentation set with one navigation entry and ten focused topic pages. Each page progresses from an intuitive explanation to source-backed code details, uses repository-relative links, and labels code facts, explanations, risks, and items requiring experimental verification.

**Tech Stack:** Markdown, Mermaid, repository-relative links, PowerShell validation, Git.

## Global Constraints

- Target readers are beginners who know basic Python but do not yet understand EEG, digital signal processing, or machine-learning evaluation.
- Create documentation only under `docs/knowledge-base/`; do not modify algorithm code, environment files, notebooks, datasets, or generated pipelines.
- Use current source commit `73b9bdf` as the code-reference baseline and state that line numbers may drift after source changes.
- Use the labels **代码事实**, **解释**, **风险**, and **待验证** consistently.
- Do not download TUAR, CHB-MIT, NEDC tools, or model artifacts.
- Do not claim that paper results, environments, training runs, or datasets have been reproduced.
- Explain every abbreviation on first use and add it to `10-术语表.md`.
- Prefer minimal code excerpts; link to the source file and identify the function or relevant line instead of copying long blocks.
- Mermaid diagrams must use quoted node labels when a label contains punctuation.
- Source links must be relative to the knowledge-base page, using the `../../Artifact_Detection/...` or `../../Seizure_Detection/...` form.
- Keep algorithm defects as documented findings only; do not fix them in this work.

---

## Planned File Structure

| File | Single responsibility |
| --- | --- |
| `docs/knowledge-base/README.md` | Entry point, reading routes, evidence labels, global pipeline, navigation |
| `docs/knowledge-base/01-项目概览.md` | Explain the two tasks and their relationship |
| `docs/knowledge-base/02-EEG与机器学习基础.md` | Supply the minimum domain and ML foundation needed by later pages |
| `docs/knowledge-base/03-仓库结构.md` | Map directories, entry scripts, support modules, notebooks, and outputs |
| `docs/knowledge-base/04-伪迹检测流程.md` | Explain TUAR ingestion through TPOT-exported tree pipelines |
| `docs/knowledge-base/05-癫痫检测流程.md` | Explain CHB-MIT ingestion through XGBoost validation |
| `docs/knowledge-base/06-关键代码导读.md` | Walk through core functions, calls, shapes, and parameters |
| `docs/knowledge-base/07-运行与复现实验.md` | Give environment, path, command, artifact, and troubleshooting guidance |
| `docs/knowledge-base/08-指标与结果解读.md` | Explain metrics, imbalance, post-processing, and interpretation boundaries |
| `docs/knowledge-base/09-已知问题与风险.md` | Record verified defects and evidence-backed experimental risks |
| `docs/knowledge-base/10-术语表.md` | Map Chinese terms, English terms, abbreviations, and code names |

---

### Task 1: Build the entry point and beginner foundations

**Files:**
- Create: `docs/knowledge-base/README.md`
- Create: `docs/knowledge-base/01-项目概览.md`
- Create: `docs/knowledge-base/02-EEG与机器学习基础.md`
- Reference: `README.md`
- Reference: `Artifact_Detection/README.md`
- Reference: `Seizure_Detection/README.md`

**Interfaces:**
- Consumes: The approved design in `docs/superpowers/specs/2026-07-28-code-knowledge-base-design.md`.
- Produces: Stable chapter titles and terminology that every later page links to.

- [ ] **Step 1: Verify the three target files do not already exist**

Run:

```powershell
$files = @(
  'docs/knowledge-base/README.md',
  'docs/knowledge-base/01-项目概览.md',
  'docs/knowledge-base/02-EEG与机器学习基础.md'
)
$existing = $files | Where-Object { Test-Path -LiteralPath $_ }
if ($existing) { throw "Knowledge-base targets already exist: $($existing -join ', ')" }
```

Expected: exit code `0` and no output.

- [ ] **Step 2: Write `README.md` as the navigation and reading-contract page**

Include these exact sections:

```markdown
# Artifact-Seizure 代码知识库
## 这套知识库适合谁
## 先看懂全局流程
## 推荐学习路线
## 如何阅读证据标记
## 章节导航
## 使用边界
## 代码版本基线
```

Content requirements:

- State that basic Python is expected but EEG/ML background is not.
- Add a Mermaid flow from raw EEG → window/label → DWT/FFT → artifact or seizure classifier → metrics.
- Define the four evidence labels.
- Provide three reading routes: first-time learner, reproduction-oriented reader, and risk reviewer.
- Link all ten numbered pages.
- State that the documentation explains the repository but does not prove paper reproduction.
- State source baseline `73b9bdf` and the line-number drift warning.

- [ ] **Step 3: Write `01-项目概览.md`**

Include:

- Learning outcome and prerequisite page.
- What EEG artifact detection answers.
- What seizure detection answers.
- A comparison table with dataset, input, channels, labels, features, model family, and outputs.
- A Mermaid branch diagram showing the shared preprocessing concept and separate training paths.
- A plain-language example explaining why artifact rejection can reduce seizure false alarms without claiming that this code implements a single integrated runtime pipeline.
- A “仓库实际提供/没有提供” table. Explicitly list Python experimental scripts, exported tree pipelines, notebooks, and plotting code as provided; list real-time acquisition, firmware, embedded inference, deployment API, and ready-to-run datasets as absent.
- Source links to the root README and both component READMEs.
- Three review questions with answers hidden under HTML `<details>` blocks.

- [ ] **Step 4: Write `02-EEG与机器学习基础.md`**

Explain in this order:

1. EEG signal, electrode, channel, bipolar montage, and EDF.
2. Sampling rate with a 256 Hz numeric example.
3. Windowing with 1/2/4/8-second examples and `N = fs × seconds`.
4. Sample-level versus window-level labels.
5. DWT with Haar level 4 as multi-scale time-frequency energy.
6. FFT and the repository's high-frequency-above-80-Hz feature.
7. Feature matrix `X` and label vector `y`.
8. Decision trees, Extra Trees, Gradient Boosting, XGBoost, and TPOT.
9. Train/validation/test split and why nearby windows or the same patient can leak information.
10. Confusion matrix and the names of the five metrics used by the code.

Use one sampling table, one shape table, one confusion-matrix table, and no mathematical derivation beyond formulas needed in later chapters.

- [ ] **Step 5: Validate the foundation pages**

Run:

```powershell
$files = @(
  'docs/knowledge-base/README.md',
  'docs/knowledge-base/01-项目概览.md',
  'docs/knowledge-base/02-EEG与机器学习基础.md'
)
foreach ($file in $files) {
  if (-not (Test-Path -LiteralPath $file)) { throw "Missing $file" }
  $text = Get-Content -Raw -LiteralPath $file
  if ($text.Length -lt 1000) { throw "$file is unexpectedly short" }
}
$index = Get-Content -Raw -LiteralPath 'docs/knowledge-base/README.md'
1..10 | ForEach-Object {
  $prefix = $_.ToString('00')
  if ($index -notmatch [regex]::Escape("$prefix-")) { throw "README navigation misses chapter $prefix" }
}
```

Expected: exit code `0`.

- [ ] **Step 6: Commit the foundation**

```powershell
git add -- 'docs/knowledge-base/README.md' 'docs/knowledge-base/01-项目概览.md' 'docs/knowledge-base/02-EEG与机器学习基础.md'
git commit -m "docs: add beginner knowledge base foundation"
```

---

### Task 2: Document repository structure and the Artifact Detection pipeline

**Files:**
- Create: `docs/knowledge-base/03-仓库结构.md`
- Create: `docs/knowledge-base/04-伪迹检测流程.md`
- Reference: `Artifact_Detection/TPOT_search.py`
- Reference: `Artifact_Detection/data_making/create_dataset.py`
- Reference: `Artifact_Detection/data_making/make_features.py`
- Reference: `Artifact_Detection/data_making/unroll_data.py`
- Reference: `Artifact_Detection/data_making/utils/data_loading.py`
- Reference: `Artifact_Detection/data_making/utils/feature_extraction.py`
- Reference: `Artifact_Detection/exported_pipelines/`
- Reference: `Artifact_Detection/plotting/`

**Interfaces:**
- Consumes: Terms and evidence labels established by Task 1.
- Produces: Artifact pipeline names, shapes, and source links consumed by Tasks 4–6.

- [ ] **Step 1: Verify the Artifact source inventory before writing**

Run:

```powershell
$required = @(
  'Artifact_Detection/TPOT_search.py',
  'Artifact_Detection/data_making/create_dataset.py',
  'Artifact_Detection/data_making/make_features.py',
  'Artifact_Detection/data_making/unroll_data.py',
  'Artifact_Detection/data_making/utils/data_loading.py',
  'Artifact_Detection/data_making/utils/feature_extraction.py'
)
$missing = $required | Where-Object { -not (Test-Path -LiteralPath $_) }
if ($missing) { throw "Missing Artifact sources: $($missing -join ', ')" }
```

Expected: exit code `0`.

- [ ] **Step 2: Write `03-仓库结构.md`**

Include:

- A compact tree containing every Python file outside generated pipeline variants, both YAML files, both notebooks, and the two component READMEs.
- A “从哪里开始读” list: root README → foundations → data creation → feature code → training → metrics/results.
- A responsibility table for each core file.
- Separate labels for entry scripts, utility modules, generated examples, plotting scripts, notebooks, and environment files.
- Explain that `exported_pipelines/*.py` contains TPOT-generated templates with placeholder CSV paths, not a complete production inference service.
- Explain that `scores_for_all_datasets.ipynb` is a notebook even though an README sentence calls it a `.py` script.
- Note that `mmc_extra_plot.py` is mentioned in an README command list but is absent from the checked-out tree.

- [ ] **Step 3: Write the first half of `04-伪迹检测流程.md`**

Sections:

```markdown
# 伪迹检测：从 TUAR 到树模型
## 学习目标与前置知识
## 一条记录如何进入代码
## 第一步：读取 EDF 和标注
## 第二步：筛选或调整采样率
## 第三步：构造三种标签
```

Required facts:

- TUAR v2.0.0 and external NEDC EDF reader requirement.
- `create_dataset.py` arguments: frequencies `250`, `250_1000`, `256`, `256_512`, `all`; modes `binary`, `multi_binary`, `multioutput`.
- `get_data()` returns channel-by-sample data with a 22-channel assumption.
- `get_labels()` reads electrode, start time, end time, and classification; classification value `6` is treated as clean and other classes as artifact in the binary mapping.
- Explain direct decimation for 1000→250 and 512→256 and interpolation-to-250 behavior for `all`, labeling anti-aliasing concerns as risk.
- Use a table for approximate shapes: raw `X=(C,N)`, binary `y=(N,)`, channel-wise labels `y=(C,N)`.

- [ ] **Step 4: Complete `04-伪迹检测流程.md`**

Add:

```markdown
## 第四步：把连续信号切成窗口
## 第五步：提取 DWT 和 FFT 特征
## 第六步：展开通道数据
## 第七步：用 TPOT 搜索分类管线
## 输出文件如何对应
## 一次完整实验的调用链
## 本章自检
```

Required facts:

- Non-temporal path uses 22 channels; temporal path uses channel indices `[1, 2, 5, 6]`.
- DWT uses Haar wavelet, level 4, and four detail-band energy values per channel/window.
- FFT feature uses energy above 80 Hz up to Nyquist, with no window function or normalization visible in the function.
- `unroll_features()` assumes five columns per channel; `unroll_labels()` stacks channels; multioutput label codes are remapped by `process_labels()`.
- `TPOT_search.py` creates train/validation/test subsets and optimizes accuracy; temporal standardization occurs before split and is recorded as a risk.
- Explain `BI`, `MB`, and `MO` naming.
- Add a Mermaid pipeline with script names on nodes.
- Include a filename-decoding table for examples such as `x_train_250.npy` and `exported_pipeline_250_BI_10_100_5.py`.

- [ ] **Step 5: Validate links and mandatory Artifact terms**

Run:

```powershell
$files = @('docs/knowledge-base/03-仓库结构.md', 'docs/knowledge-base/04-伪迹检测流程.md')
foreach ($file in $files) {
  if (-not (Test-Path -LiteralPath $file)) { throw "Missing $file" }
}
$artifact = Get-Content -Raw -LiteralPath 'docs/knowledge-base/04-伪迹检测流程.md'
$terms = @('TUAR', 'NEDC', 'get_data', 'get_labels', 'Haar', '80 Hz', 'TPOT', 'BI', 'MB', 'MO')
foreach ($term in $terms) {
  if ($artifact -notmatch [regex]::Escape($term)) { throw "Artifact chapter misses $term" }
}
```

Expected: exit code `0`.

- [ ] **Step 6: Commit the structure and Artifact chapters**

```powershell
git add -- 'docs/knowledge-base/03-仓库结构.md' 'docs/knowledge-base/04-伪迹检测流程.md'
git commit -m "docs: explain repository and artifact pipeline"
```

---

### Task 3: Document the Seizure Detection pipeline

**Files:**
- Create: `docs/knowledge-base/05-癫痫检测流程.md`
- Reference: `Seizure_Detection/make_data.py`
- Reference: `Seizure_Detection/utils/feature_processing.py`
- Reference: `Seizure_Detection/train_xgboost.py`
- Reference: `Seizure_Detection/train_xgboost_LOOCV.py`
- Reference: `Seizure_Detection/train_xgboost_RFCV.py`
- Reference: `Seizure_Detection/train_xgboost_WFCV.py`
- Reference: `Seizure_Detection/utils/metrics_EEG.py`

**Interfaces:**
- Consumes: EEG/window/DWT/FFT concepts from Task 1.
- Produces: Seizure pipeline terminology and validation-method definitions consumed by Tasks 4–6.

- [ ] **Step 1: Capture source facts used by the chapter**

Run:

```powershell
$patterns = @(
  'data_dir', 'data_save', 'seconds =', 'ch_names',
  'train_test_split', 'XGBClassifier', 'train_and_evaluate_model'
)
Get-ChildItem -LiteralPath 'Seizure_Detection' -Recurse -Filter '*.py' |
  Select-String -Pattern $patterns |
  ForEach-Object { "$($_.Path):$($_.LineNumber):$($_.Line.Trim())" }
```

Expected: output includes path placeholders, the four window lengths, channel selection, XGBoost calls, and validation scripts. Save no generated output file.

- [ ] **Step 2: Write the data and feature half of `05-癫痫检测流程.md`**

Sections:

```markdown
# 癫痫检测：从 CHB-MIT 到 XGBoost
## 学习目标与前置知识
## CHB-MIT 数据在这里如何使用
## 第一步：读取患者和发作记录
## 第二步：选择四个双极导联
## 第三步：生成 1、2、4、8 秒窗口
## 第四步：生成 DWT、FFT 特征和窗口标签
```

Required facts:

- Dataset version and the role of `RECORDS-WITH-SEIZURES` plus patient summary files.
- Channel names `F7-T7`, `T7-P7`, `F8-T8`, `T8-P8`.
- Signal scaling by `1e6`.
- The code assumes 256 Hz when turning seizure seconds into sample indices and in FFT processing.
- Per-file arrays are merged into per-patient global arrays and then repository-wide global arrays.
- Explain that no explicit patient-level split occurs in `make_data.py`.
- Show shape progression `EDF → (samples,C) → (W,4C)` for DWT when all four channels are present, and mark actual shapes as data-dependent.

- [ ] **Step 3: Write the training and validation half**

Add:

```markdown
## 第五步：训练全局 XGBoost 模型
## 第六步：运行患者内交叉验证
## 第七步：计算指标和后处理预测
## 输出结果如何读取
## 三种验证方法对比
## 一次完整实验的调用链
## 本章自检
```

Required facts:

- Global model uses random `train_test_split(test_size=0.25, random_state=0)`.
- Global XGBoost uses `max_depth=15`, `n_estimators=complexity`, `scale_pos_weight=weight`, and a weight sweep.
- Explain LOOCV here as leaving one trial out, RFCV as a rolling recent-trial window, and WFCV as training on history and testing the next trial; avoid presenting them as patient-level leave-one-subject-out unless the code does so.
- Explain `metric_calc()`, `drop_anomaly()`, and centered majority smoothing.
- Mark use of `y_test` inside `drop_anomaly()` as label leakage.
- Mark centered smoothing's `i+1` access as future information and unsuitable for strict online use.
- Explain that results are pickled tables and viewed via `read_results.ipynb`; no trained model deployment artifact is produced by the shown global script.
- Add one Mermaid end-to-end flow and one validation comparison table.

- [ ] **Step 4: Validate mandatory Seizure content**

Run:

```powershell
$file = 'docs/knowledge-base/05-癫痫检测流程.md'
if (-not (Test-Path -LiteralPath $file)) { throw "Missing $file" }
$text = Get-Content -Raw -LiteralPath $file
$terms = @('CHB-MIT', 'F7-T7', 'T7-P7', 'F8-T8', 'T8-P8', 'LOOCV', 'RFCV', 'WFCV', 'drop_anomaly', '标签泄漏')
foreach ($term in $terms) {
  if ($text -notmatch [regex]::Escape($term)) { throw "Seizure chapter misses $term" }
}
```

Expected: exit code `0`.

- [ ] **Step 5: Commit the Seizure chapter**

```powershell
git add -- 'docs/knowledge-base/05-癫痫检测流程.md'
git commit -m "docs: explain seizure detection pipeline"
```

---

### Task 4: Build the source-oriented code walkthrough

**Files:**
- Create: `docs/knowledge-base/06-关键代码导读.md`
- Reference: all non-generated Python files under `Artifact_Detection/`
- Reference: all Python files under `Seizure_Detection/`

**Interfaces:**
- Consumes: File responsibilities from Task 2 and both pipeline vocabularies from Tasks 2–3.
- Produces: A source navigation map linked from running, metrics, and risk chapters.

- [ ] **Step 1: Generate a read-only function inventory**

Run:

```powershell
Get-ChildItem -Recurse -Filter '*.py' |
  Where-Object { $_.FullName -notmatch '\\exported_pipelines\\' } |
  Select-String -Pattern '^(def|class)\s+|^if __name__' |
  ForEach-Object {
    $relative = $_.Path.Substring((Get-Location).Path.Length + 1)
    "$relative:$($_.LineNumber):$($_.Line.Trim())"
  }
```

Expected: output includes Artifact entry functions, feature helpers, Seizure feature helpers, metric helpers, and the global training helper.

- [ ] **Step 2: Write the Artifact code walkthrough section**

For each core file, include:

- Responsibility.
- Entry point or main functions.
- Inputs and outputs.
- Important constants or assumptions.
- Next caller/callee in the pipeline.
- Source link with function name and current line reference.

Cover:

- `create_dataset.py::main`
- `data_loading.py::get_data`
- `data_loading.py::get_labels`
- `feature_extraction.py::fft_power_calc`
- `feature_extraction.py::dwt_calc`
- `feature_extraction.py::make_labels`
- `unroll_data.py::unroll_labels`
- `unroll_data.py::unroll_features`
- `unroll_data.py::process_labels`
- `TPOT_search.py::main`
- The five plotting scripts as a grouped “result visualization” subsection.

- [ ] **Step 3: Write the Seizure code walkthrough section**

Cover:

- Top-level phases of `make_data.py`.
- `feature_processing.py::dwt_calc`
- `feature_processing.py::make_labels`
- `feature_processing.py::fft_power_calc`
- `train_xgboost.py::train_test_model`
- The top-level loop in `train_xgboost.py`.
- LOOCV, RFCV, and WFCV top-level loops.
- `metrics_EEG.py::metric_calc`
- The three majority-window functions.
- `metrics_EEG.py::drop_anomaly`
- `metrics_EEG.py::train_and_evaluate_model`

Add two call graphs and a shape ledger table. The shape ledger must distinguish code-confirmed axes from dimensions inferred from loops.

- [ ] **Step 4: Add a “how to trace one value” tutorial**

Trace:

1. A seizure start time in a CHB-MIT summary.
2. Its sample-index conversion.
3. Its sample-level label.
4. Its window-level label.
5. Its DWT feature row.
6. Its XGBoost prediction.
7. Its raw and smoothed metrics.

At every step, link the responsible source file/function and label any data-dependent shape as **待验证**.

- [ ] **Step 5: Verify core function coverage**

Run:

```powershell
$file = 'docs/knowledge-base/06-关键代码导读.md'
$text = Get-Content -Raw -LiteralPath $file
$functions = @(
  'get_data', 'get_labels', 'fft_power_calc', 'dwt_calc', 'make_labels',
  'unroll_labels', 'unroll_features', 'process_labels', 'train_test_model',
  'metric_calc', 'drop_anomaly', 'train_and_evaluate_model'
)
foreach ($function in $functions) {
  if ($text -notmatch [regex]::Escape($function)) { throw "Code guide misses $function" }
}
```

Expected: exit code `0`.

- [ ] **Step 6: Commit the code walkthrough**

```powershell
git add -- 'docs/knowledge-base/06-关键代码导读.md'
git commit -m "docs: add source-oriented code walkthrough"
```

---

### Task 5: Add execution, metrics, risks, and glossary references

**Files:**
- Create: `docs/knowledge-base/07-运行与复现实验.md`
- Create: `docs/knowledge-base/08-指标与结果解读.md`
- Create: `docs/knowledge-base/09-已知问题与风险.md`
- Create: `docs/knowledge-base/10-术语表.md`
- Reference: `Artifact_Detection/TPOT.yml`
- Reference: `Seizure_Detection/XGBoost.yml`
- Reference: all READMEs and core scripts

**Interfaces:**
- Consumes: Stable names, flows, and source links from Tasks 1–4.
- Produces: Operational guidance and the final reference pages linked by the index.

- [ ] **Step 1: Write `07-运行与复现实验.md`**

Include:

- Prerequisites table for Python/Conda, TUAR v2.0.0, CHB-MIT 1.0.0, and the external NEDC reader.
- Separate Linux-origin environment creation commands for TPOT and XGBoost.
- A warning that the YAML files contain platform-specific resolved dependencies and may need adaptation on Windows.
- Exact path configuration locations:
  - `Artifact_Detection/data_making/create_dataset.py`
  - `Artifact_Detection/data_making/make_features.py`
  - `Seizure_Detection/make_data.py`
  - all four Seizure training scripts.
- Explain that `data_dir = #CHANGEME` and similar lines are syntactically invalid until replaced with quoted paths.
- Correct CLI syntax based on `argparse`, using named flags such as:

```powershell
python create_dataset.py --frequencies 250 --mode binary
python make_features.py --frequencies 250
python TPOT_search.py --frequencies 250 --mode BI --generations 10 --pop_size 100 --CV 5 --unroll Yes
```

- Explain the working-directory assumptions for `../data` and `utils/test_params.txt`.
- Provide expected output file patterns after each stage.
- Separate “static checks possible without data” from “requires external dataset and compute.”
- List known README command/name mismatches.

- [ ] **Step 2: Write `08-指标与结果解读.md`**

Include:

- Confusion matrix.
- Accuracy, sensitivity, specificity, precision, and F1 formulas, matching the code's percentage convention.
- A small numeric example with explicit TP/TN/FP/FN and calculated results.
- Why seizure imbalance makes accuracy insufficient.
- How `scale_pos_weight` changes training emphasis.
- Raw prediction, anomaly-filtered prediction, and majority-smoothed prediction sequence.
- Difference between window-level metrics and clinically meaningful event-level false alarms or detection latency.
- Explain that TPOT optimizes accuracy and that the repository does not demonstrate a complete event-level evaluation pipeline.
- Mark metrics affected by true-label filtering as invalid for unbiased deployment evaluation.

- [ ] **Step 3: Write `09-已知问题与风险.md`**

Use a severity table with columns:

```markdown
| 级别 | 位置 | 代码事实 | 触发条件 | 影响 | 建议 |
```

Include at least:

- Seizure path placeholders causing syntax errors.
- README/file-name mismatches.
- Linux environment portability.
- Missing explicit anti-alias filtering in direct decimation.
- `make_labels()` threshold using `fs/2` for multi-second windows.
- Hard-coded channel counts and channel indices.
- Unsorted file concatenation and data-dependent array shapes.
- Sample/window random split leakage.
- Temporal standardization before split.
- Test-label use in `drop_anomaly()`.
- Future information in centered smoothing.
- Short-sequence boundary risk in extended smoothing.
- Absence of model persistence/deployment/real-time validation.

For every row, provide a relative source link and identify whether the finding is verified statically or requires data-based confirmation.

- [ ] **Step 4: Write `10-术语表.md`**

Use columns:

```markdown
| 中文 | English | 缩写/代码名 | 新手解释 | 主要出现位置 |
```

Include at least:

- EEG, EDF, electrode, channel, bipolar montage.
- Sampling rate, Nyquist frequency, decimation, interpolation.
- Window, feature, label, DWT, FFT.
- Artifact, seizure, TUAR, CHB-MIT.
- TP, TN, FP, FN, sensitivity, specificity, precision, F1.
- Decision tree, Extra Trees, Gradient Boosting, XGBoost, TPOT.
- Cross-validation, LOOCV, RFCV, WFCV.
- Class imbalance, `scale_pos_weight`, data leakage, online inference.
- `X`, `y`, `fs`, `C`, `N`, `W`, `F`, `BI`, `MB`, `MO`.

- [ ] **Step 5: Validate the four reference pages**

Run:

```powershell
$files = @(
  'docs/knowledge-base/07-运行与复现实验.md',
  'docs/knowledge-base/08-指标与结果解读.md',
  'docs/knowledge-base/09-已知问题与风险.md',
  'docs/knowledge-base/10-术语表.md'
)
foreach ($file in $files) {
  if (-not (Test-Path -LiteralPath $file)) { throw "Missing $file" }
  if ((Get-Content -Raw -LiteralPath $file).Length -lt 1000) { throw "$file is unexpectedly short" }
}
$riskText = Get-Content -Raw -LiteralPath 'docs/knowledge-base/09-已知问题与风险.md'
$requiredRisks = @('语法', '抗混叠', 'fs/2', '数据泄漏', 'drop_anomaly', '未来')
foreach ($risk in $requiredRisks) {
  if ($riskText -notmatch [regex]::Escape($risk)) { throw "Risk chapter misses $risk" }
}
```

Expected: exit code `0`.

- [ ] **Step 6: Commit the reference pages**

```powershell
git add -- 'docs/knowledge-base/07-运行与复现实验.md' 'docs/knowledge-base/08-指标与结果解读.md' 'docs/knowledge-base/09-已知问题与风险.md' 'docs/knowledge-base/10-术语表.md'
git commit -m "docs: add reproduction metrics and risk guides"
```

---

### Task 6: Cross-link, audit, and finish the knowledge base

**Files:**
- Modify: `docs/knowledge-base/README.md`
- Modify: `docs/knowledge-base/01-项目概览.md`
- Modify: `docs/knowledge-base/02-EEG与机器学习基础.md`
- Modify: `docs/knowledge-base/03-仓库结构.md`
- Modify: `docs/knowledge-base/04-伪迹检测流程.md`
- Modify: `docs/knowledge-base/05-癫痫检测流程.md`
- Modify: `docs/knowledge-base/06-关键代码导读.md`
- Modify: `docs/knowledge-base/07-运行与复现实验.md`
- Modify: `docs/knowledge-base/08-指标与结果解读.md`
- Modify: `docs/knowledge-base/09-已知问题与风险.md`
- Modify: `docs/knowledge-base/10-术语表.md`

**Interfaces:**
- Consumes: All eleven pages created in Tasks 1–5.
- Produces: A navigable, source-backed, internally consistent knowledge base meeting the approved design.

- [ ] **Step 1: Add consistent previous/index/next navigation**

At the bottom of every numbered page, add:

```markdown
---

[← 上一章](previous-file.md) · [返回知识库首页](README.md) · [下一章 →](next-file.md)
```

For chapter 01, omit the previous link; for chapter 10, omit the next link. Ensure labels and targets match the actual adjacent filenames.

- [ ] **Step 2: Validate all local Markdown links**

Run:

```powershell
$root = (Resolve-Path 'docs/knowledge-base').Path
$errors = @()
Get-ChildItem -LiteralPath $root -Filter '*.md' | ForEach-Object {
  $file = $_
  $text = Get-Content -Raw -LiteralPath $file.FullName
  [regex]::Matches($text, '\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)') | ForEach-Object {
    $target = $_.Groups[1].Value
    if ($target -match '^(https?://|mailto:)') { return }
    $resolved = Join-Path $file.DirectoryName ([uri]::UnescapeDataString($target))
    if (-not (Test-Path -LiteralPath $resolved)) {
      $errors += "$($file.Name) -> $target"
    }
  }
}
if ($errors) { $errors | ForEach-Object { Write-Error $_ }; throw 'Broken local Markdown links found' }
```

Expected: exit code `0`.

- [ ] **Step 3: Validate chapter inventory, headings, evidence labels, and Mermaid fences**

Run:

```powershell
$files = Get-ChildItem -LiteralPath 'docs/knowledge-base' -Filter '*.md'
if ($files.Count -ne 11) { throw "Expected 11 Markdown files, found $($files.Count)" }
foreach ($file in $files) {
  $text = Get-Content -Raw -LiteralPath $file.FullName
  if ($text -notmatch '^# ') { throw "$($file.Name) has no H1 heading" }
  $fenceCount = ([regex]::Matches($text, '```')).Count
  if ($fenceCount % 2 -ne 0) { throw "$($file.Name) has unbalanced code fences" }
}
$all = ($files | ForEach-Object { Get-Content -Raw -LiteralPath $_.FullName }) -join "`n"
foreach ($label in @('代码事实', '解释', '风险', '待验证')) {
  if ($all -notmatch $label) { throw "Knowledge base never uses evidence label $label" }
}
```

Expected: exit code `0`.

- [ ] **Step 4: Validate source references against current files**

Run:

```powershell
$requiredSources = @(
  'Artifact_Detection/data_making/create_dataset.py',
  'Artifact_Detection/data_making/utils/data_loading.py',
  'Artifact_Detection/data_making/utils/feature_extraction.py',
  'Artifact_Detection/TPOT_search.py',
  'Seizure_Detection/make_data.py',
  'Seizure_Detection/utils/feature_processing.py',
  'Seizure_Detection/utils/metrics_EEG.py',
  'Seizure_Detection/train_xgboost.py'
)
$docs = (Get-ChildItem -LiteralPath 'docs/knowledge-base' -Filter '*.md' |
  ForEach-Object { Get-Content -Raw -LiteralPath $_.FullName }) -join "`n"
foreach ($source in $requiredSources) {
  if (-not (Test-Path -LiteralPath $source)) { throw "Source file missing: $source" }
  $name = Split-Path $source -Leaf
  if ($docs -notmatch [regex]::Escape($name)) { throw "Knowledge base never references $name" }
}
```

Expected: exit code `0`.

- [ ] **Step 5: Check for unfinished text and unrelated modifications**

Run:

```powershell
$unfinishedPatterns = @(
  'T' + 'ODO',
  'T' + 'BD',
  '待' + '补充',
  '以后' + '再写',
  'lorem' + ' ipsum'
)
Get-ChildItem -LiteralPath 'docs/knowledge-base' -Filter '*.md' | ForEach-Object {
  $text = Get-Content -Raw -LiteralPath $_.FullName
  foreach ($pattern in $unfinishedPatterns) {
    if ($text -match [regex]::Escape($pattern)) { throw "$($_.Name) contains unfinished marker $pattern" }
  }
}
$unexpected = git status --short | Where-Object {
  $_ -notmatch 'docs/knowledge-base/' -and
  $_ -notmatch 'docs/superpowers/plans/2026-07-28-code-knowledge-base.md'
}
if ($unexpected) { $unexpected; throw 'Unexpected files modified' }
git diff --check
```

Expected: exit code `0` and no unexpected paths.

- [ ] **Step 6: Review facts against the approved design**

Check each design requirement in `docs/superpowers/specs/2026-07-28-code-knowledge-base-design.md` against a concrete chapter:

- Goals and audience → `README.md`.
- Domain foundations → `02-EEG与机器学习基础.md`.
- File inventory → `03-仓库结构.md`.
- Artifact pipeline → `04-伪迹检测流程.md`.
- Seizure pipeline → `05-癫痫检测流程.md`.
- Function/shape walkthrough → `06-关键代码导读.md`.
- Environment and commands → `07-运行与复现实验.md`.
- Metrics and boundaries → `08-指标与结果解读.md`.
- All listed risks → `09-已知问题与风险.md`.
- Term/code-name mapping → `10-术语表.md`.

If a requirement is absent, add it to the named chapter and repeat Steps 2–5.

- [ ] **Step 7: Commit final navigation and audit fixes**

```powershell
git add -- 'docs/knowledge-base'
git commit -m "docs: finalize beginner knowledge base"
```

- [ ] **Step 8: Run final verification**

Run all commands from Steps 2–5 again, then:

```powershell
git status --short --branch
git log -6 --oneline
```

Expected:

- Link, inventory, fence, evidence-label, source-reference, unfinished-text, and diff checks exit `0`.
- Working tree is clean.
- Recent history contains the knowledge-base commits from Tasks 1–6.
