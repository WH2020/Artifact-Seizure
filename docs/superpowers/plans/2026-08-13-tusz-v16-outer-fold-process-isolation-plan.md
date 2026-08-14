# TUSZ v16 Outer-Fold Process Isolation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute the frozen TUSZ v16 five-fold train-only experiment with peak RAM bounded to one outer fold and unchanged statistical semantics.

**Architecture:** The formal parent launches one fresh worker per outer fold, accepts only atomic NPZ/JSON transactions with canonical hashes, and combines compact provenance rather than retaining raw row lists. Workers are sequential, fail closed, and report their own RSS; final model training remains in the formal parent only after all gates pass.

**Tech Stack:** Python 3.11, NumPy, XGBoost, `subprocess`, JSON, SHA-256, pytest, Windows process/resource APIs.

## Global Constraints

- Use only TUSZ train inputs; never read dev/eval or historical evaluation metrics.
- Formal `random_state` is exactly 42 and the output directory remains `results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42`.
- Preserve the 5x4 patient split, 2x2x27 candidate protocol, notification state 60/0.8/300/10, acceptance gates, and four-model publication rule.
- Do not modify v11-v15 scripts, historical models, or historical result directories.
- Do not use pickle or object-dtype NumPy arrays.
- Do not commit, stage, branch, or push; the user explicitly authorized work in the current dirty workspace.
- Formal five-fold execution is forbidden until the train-only two-fold RAM gate passes.

---

### Task 1: Compact outer-fold transport contract

**Files:**
- Modify: `Seizure_Detection/optimized_pipeline/nested_oof_v16.py`
- Modify: `Seizure_Detection/train_tusz_nested_oof_v16.py`
- Test: `tests/test_train_tusz_nested_oof_v16.py`

**Interfaces:**
- Produces: `compact_outer_fold_result(result, manifest, total_rows) -> dict`
- Produces: `_write_outer_fold_transaction(staging: Path, fold: int, compact: dict, identity: dict) -> dict`
- Produces: `_load_outer_fold_transaction(staging: Path, fold: int, expected: dict) -> dict`

- [ ] **Step 1: Write transaction and compact-audit RED tests**

Add tests that create a production-shaped `OuterFoldResult`, assert exactly 29 audit rows are compacted, and prove the compact result contains no `fit_indices`, `scored_indices`, `fit_source_indices`, or `scored_source_indices` lists while retaining recomputable count/SHA-256 provenance.

- [ ] **Step 2: Run RED tests**

Run:

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest tests\test_train_tusz_nested_oof_v16.py -k 'compact_outer_fold or outer_fold_transaction' -q
```

Expected: failures because the compact/transaction interfaces do not exist.

- [ ] **Step 3: Implement minimal compact and atomic transport**

Implement fixed-schema NPZ/JSON writing, a completion marker written last, immutable-snapshot loading, `allow_pickle=False`, object-array rejection, byte/member limits, exact fold keys, and SHA-256/length checks. Reuse the canonical source-identity digest algorithm already used by frozen-protocol verification.

- [ ] **Step 4: Add tamper and schema RED/GREEN cases**

Cover modified payloads, swapped fold IDs, duplicate/noncanonical keys, object arrays, truncated NPZ, oversized members, missing audit components, wrong multiplicity, and path escape. Run the focused selector until all cases pass.

---

### Task 2: Private single-fold worker

**Files:**
- Modify: `Seizure_Detection/train_tusz_nested_oof_v16.py`
- Test: `tests/test_train_tusz_nested_oof_v16.py`

**Interfaces:**
- Produces: `_run_prepare_worker(args) -> int`
- Produces: `_run_outer_fold_worker(args) -> int`
- Produces private CLI options: `--prepare-worker`, `--outer-fold-worker`, `--outer-fold`, `--outer-fold-staging`, `--expected-input-token`, `--expected-manifest-token`

- [ ] **Step 1: Write worker RED tests**

Use subprocess tests to require direct-script private mode dispatch, mutual exclusion of prepare/fold modes, exact seed/fold/path validation, parent fingerprint matching, one and only one `run_outer_fold` call, one transaction, and no formal models/protocol writes. The prepare worker must perform full input validation, write one manifest transaction, and exit before any fold worker starts.

- [ ] **Step 2: Run RED tests**

Run the focused worker selector and confirm failures are caused by the absent worker mode.

- [ ] **Step 3: Implement the worker**

The worker validates train-only inputs, verifies parent tokens, starts a mandatory RSS monitor, runs one fold, compacts and writes its transaction, stops the monitor, releases objects, and exits. It must not parse or expose dev/eval/history inputs.

- [ ] **Step 4: Verify worker failure semantics**

Add cases for fingerprint drift, monitor failure, algorithm failure, transaction failure, and monitor-stop plus primary failure. Require direct single-error propagation and primary-first exception grouping for multiple failures.

---

### Task 3: Sequential formal orchestrator and compact combine

**Files:**
- Modify: `Seizure_Detection/optimized_pipeline/nested_oof_v16.py`
- Modify: `Seizure_Detection/train_tusz_nested_oof_v16.py`
- Test: `tests/test_train_tusz_nested_oof_v16.py`

**Interfaces:**
- Produces: `combine_compact_outer_fold_results(results: list[dict], manifest: dict) -> dict`
- Produces: `_run_isolated_nested_oof(args, baseline, manifest, monitor) -> dict`

- [ ] **Step 1: Write compact-combine RED tests**

Require exact folds 0..4, every source row scored once, patient/record isolation, ordinal finite probabilities, exact 29-audit multiset per fold, source digest recomputation, unchanged pooled metrics, and byte-identical diagnostic arrays relative to the current in-process combiner on a deterministic fixture.

- [ ] **Step 2: Implement compact combine**

Factor shared row/metric validation out of `combine_outer_fold_results` and consume compact audit rows without reconstructing raw index lists. Reject mixed raw/compact schemas.

- [ ] **Step 3: Write orchestrator RED tests**

Use fake worker subprocesses to assert folds run strictly in order, no overlap exists, the parent releases `inputs` before the first worker, a later failure prevents subsequent folds, partial transactions never combine, and rejection removes all model artifacts.

- [ ] **Step 4: Implement sequential orchestration**

Launch `sys.executable` with `CREATE_NO_WINDOW` on Windows, capture capped stdout/stderr, validate the transaction after exit 0, record per-worker RSS, and clean only the verified `.outer-fold-staging` directory. Reload train inputs only for accepted final-model fitting.

- [ ] **Step 5: Preserve frozen protocol semantics**

Bind worker commands, transaction hashes, resource peaks, compact audit summaries, and the same access audit into the protocol token. `verify_frozen_protocol` must reject any retokened worker/audit tampering.

---

### Task 4: Regression and static verification

**Files:**
- Modify: `Seizure_Detection/benchmark_tusz_nested_oof_v16.py` only if the two-fold resource harness requires the shared isolated runner
- Modify: `tests/test_train_tusz_nested_oof_v16.py`
- Modify: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-7-report.md`
- Modify: the existing v16 progress ledger referenced by Task 7

- [ ] **Step 1: Run focused tests**

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest tests\test_train_tusz_nested_oof_v16.py -q
```

- [ ] **Step 2: Run the established nine-file regression set**

Use the exact nine-file command recorded in the Task 7 report and require zero failures.

- [ ] **Step 3: Run the full test suite and compile checks**

```powershell
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m pytest tests -q
& 'E:\WorkSpace\Epilepsy Detection\.venv-ggn\Scripts\python.exe' -m py_compile Seizure_Detection\train_tusz_nested_oof_v16.py Seizure_Detection\benchmark_tusz_nested_oof_v16.py Seizure_Detection\optimized_pipeline\nested_oof_v16.py tests\test_train_tusz_nested_oof_v16.py
```

- [ ] **Step 4: Append fresh evidence**

Record RED/GREEN counts, regression counts, compile status, changed-file scope, and explicit dev/eval/history non-access. Keep Task 7 open until the resource gate and formal terminal verification pass.

---

### Task 5: Actual train-only two-fold RAM gate

**Files:**
- Create runtime output only under: `tmp/tusz_v16_isolated_outer01_benchmark_seed42`
- Modify: Task 7 report and progress ledger after measurement

**Interfaces:**
- Consumes the same registered train NPZ, duration JSON, event CSV, seed 42, and model parameters as formal execution.
- Produces: a benchmark JSON with parent/worker peaks, available-RAM floor, post-fold residuals, fit counts, transaction hashes, and access audit.

- [ ] **Step 1: Check pre-run RAM and paths**

Require at least 7.0 GiB available physical RAM, canonical input fingerprints, empty benchmark output, and no prior v16 training process.

- [ ] **Step 2: Run folds 0 and 1 sequentially**

Do not run final models and do not write formal output. Monitor parent and worker processes for their entire lifetimes.

- [ ] **Step 3: Assert resource and protocol gates**

Require both exit 0, exact fold transactions, worker RSS at most 9.0 GiB, minimum available RAM at least 1.0 GiB, parent residual growth at most 512 MiB, and no dev/eval/history access.

- [ ] **Step 4: Append benchmark evidence**

Hash the benchmark JSON and record elapsed time, sample counts, peaks, floor, transaction hashes, and gate result. If any gate fails, do not run formal five-fold.

---

### Task 6: Resume and verify formal seed-42 five-fold run

**Files:**
- Output: `results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42`
- Modify: Task 7 report and progress ledger

- [ ] **Step 1: Archive the protected-stop partial output**

Resolve the exact formal directory, verify it contains no model artifacts, and move only its partial manifest/staging files to a timestamped directory under `tmp/failed-formal-archive`. Record SHA-256 before launching.

- [ ] **Step 2: Launch the registered formal command**

Use seed 42 and the three registered train-only inputs. Capture stdout, stderr, exit code, and full-lifetime resource monitoring.

- [ ] **Step 3: Verify the terminal state**

Valid outcomes are exit 0 with `accepted_on_nested_train_oof` and exactly four models, or exit 1 with `rejected_on_nested_train_oof` and zero models. Any traceback, missing terminal manifest, protocol drift, or residual staging file is invalid.

- [ ] **Step 4: Recompute all assertions independently**

Check access audit, fold isolation, every-row-once scoring, finite/ordinal probabilities, Wilson/Poisson/bootstrap values, pooled/per-fold/per-patient metrics, stable-selection gates, artifact fingerprints, protocol token, and accepted/model equivalence without reading dev/eval.

- [ ] **Step 5: Complete Task 7 only on fresh evidence**

Append final command, environment, result, hashes, metrics, resource measurements, verification results, limitations, and remaining risks. Clean only verified temporary runtime artifacts after evidence is persisted.
