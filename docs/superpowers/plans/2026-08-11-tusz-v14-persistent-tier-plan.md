# TUSZ v14 Persistent Tier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a train-only persistent tier-notification experiment that reuses v13 OOF probabilities and opens dev only after a feasible protocol is frozen.

**Architecture:** A new v14 module imports stable v13 feature/model helpers but owns the persistent state machine, train OOF grid selection, freeze audit, final tier-head training, and iterative dev evaluation. Historical scripts and outputs remain immutable.

**Tech Stack:** Python 3.11, NumPy, XGBoost 3.2, unittest/pytest.

## Global Constraints

- Do not modify v7, gate80, v11, v12, v13 scripts or historical result directories.
- Use ordered v13 OOF probabilities satisfying `p10 >= p30 >= p90`.
- Preserve 60-second minimum history, 0.8 hysteresis, 300-second cooldown, and record/gap-local causal state.
- Train gate: tier10 sensitivity >= 0.25 and false escalations <= 1.5/h; tier30 sensitivity >= 0.061 and false escalations <= 0.65/h.
- Threshold order must satisfy `t10 <= t30 <= t90`.
- Dev is an iterative development benchmark opened only after freeze; eval is unsupported and never accessed.
- Continuous burden remains the unchanged v12 regressor and is not fused with tier outputs.

---

### Task 1: Persistent notification and joint-selection primitives

**Files:**
- Create: `Seizure_Detection/train_tusz_tiered_burden_persistence.py`
- Create: `tests/test_tusz_tiered_burden_persistence.py`

**Interfaces:**
- Produces: `build_persistent_probability_notifications`, `_build_persistent_probability_notifications_many`, `persistent_threshold_metric_table`, `select_persistent_joint_working_point`.

- [ ] **Step 1: Write failing tests** for exact persistence timing, future-prefix invariance, record/gap reset, hysteresis/cooldown, multi-configuration equivalence, and rejection of zero-sensitivity work points.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_tusz_tiered_burden_persistence.py` and verify import/behavior failures are caused by missing v14 functions.
- [ ] **Step 3: Implement minimal causal state-machine functions** using 1-second rows. A notification fires only after `persistence_seconds` consecutive values at or above threshold; falling below threshold clears the consecutive counter; falling below `0.8 * threshold` rearms; cooldown is 300 seconds.
- [ ] **Step 4: Implement train-only joint selection** over tier-specific threshold/persistence tables with the global constraints above.
- [ ] **Step 5: Re-run the focused tests** and verify all pass.

### Task 2: Frozen v14 train/dev experiment entry

**Files:**
- Modify: `Seizure_Detection/train_tusz_tiered_burden_persistence.py`
- Modify: `tests/test_tusz_tiered_burden_persistence.py`

**Interfaces:**
- Consumes: v11 frozen classifier/OOF, v12 frozen direct regressor, v13 frozen OOF probabilities.
- Produces: v14 tier models, train selection JSON, frozen protocol, dev predictions, metrics, and run manifest.

- [ ] **Step 1: Write failing protocol tests** for v13 lineage mismatch, no eval CLI, train rejection without dev access, fingerprint mutation, and dev acceptance status.
- [ ] **Step 2: Run focused tests** and verify expected failures.
- [ ] **Step 3: Implement v13 lineage validation and train selection.** Default grids: tier10 thresholds 0.05–1.00 step 0.05 with persistence 1; tier30 thresholds 0.80–0.85 step 0.01 with persistence 45–90 step 5; tier90 thresholds 0.85–1.00 step 0.05 with persistence 1.
- [ ] **Step 4: If train gate passes, fit three final XGBoost heads** using the same v13 raw-feature and patient-sampling contract, save models, and freeze all input/model/source/config/selection fingerprints before dev access.
- [ ] **Step 5: Implement one-shot iterative dev evaluation** with ordered probabilities and frozen persistence settings; retain v12 continuous metrics and original six acceptance checks.
- [ ] **Step 6: Run** `python -m pytest -q tests/test_tusz_tiered_burden_persistence.py tests/test_tusz_tiered_burden_heads.py tests/test_tusz_direct_burden_regression.py`.
- [ ] **Step 7: Run the full suite** with `python -m pytest -q` and record actual results.

### Task 3: Formal execution and verification

**Files:**
- Create runtime artifacts only under `results/optimized/tusz_v2_0_6_tiered_burden_persistence_v14_seed42/`.

- [ ] **Step 1: Execute v14 with the frozen v11/v12/v13 train artifacts.**
- [ ] **Step 2: If train gate rejects, verify dev/eval were not loaded and stop.**
- [ ] **Step 3: If train gate passes, verify dev metrics, prediction bounds/order, freeze token, artifact hashes, patient isolation, and eval non-access.**
- [ ] **Step 4: Compare v14 against v11, v12, and v13 using the same metric definitions and explicitly retain the iterative-development limitation.**
