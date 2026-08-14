# TUSZ v15 10%层细阈值与短持续确认 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a train-only v15 experiment that searches a finer tier10 threshold/persistence grid while preserving the v14 train/dev/eval freeze protocol.

**Architecture:** Import v14 causal notification and v13 model helpers through stable module boundaries. v15 owns its candidate grid, joint selection, frozen audit, final-head fit, and one-shot dev benchmark. Historical scripts and result directories remain immutable.

**Tech Stack:** Python 3.11, NumPy, XGBoost 3.2, pytest.

## Global Constraints

- Do not modify v7, v11, v12, v13, or v14 scripts or historical result directories.
- Use only v13 ordered train OOF probabilities for working-point selection.
- tier10 grid is thresholds 0.760..0.820 step 0.005 with persistence 1,2,3,5,8,10,15,20 seconds.
- tier30 grid is thresholds 0.80..0.85 step 0.01 with persistence 45..90 step 5 seconds.
- tier90 grid is thresholds 0.85..1.00 step 0.05 with persistence 1 second.
- Preserve 60-second history, 0.8 hysteresis, 300-second cooldown, record/gap reset, and threshold order t10<=t30<=t90.
- Train gate remains tier10 sensitivity>=0.25 and error<=1.5/h; tier30 sensitivity>=0.061 and error<=0.65/h.
- eval is unsupported and never loaded; dev opens only after freeze and is an iterative development benchmark.

---

### Task 1: Candidate grid and selection tests

**Files:**
- Create: `Seizure_Detection/train_tusz_tiered_burden_fine_search.py`
- Create: `tests/test_tusz_tiered_burden_fine_search.py`

**Interfaces:**
- `_default_configurations()` returns deterministic tier-specific `(threshold, persistence_seconds)` pairs.
- `select_fine_joint_working_point(metric_tables)` returns a selected ordered combination or `None`.

- [ ] Write failing tests for exact v15 grid bounds, threshold ordering, gate rejection, and the known OOF feasible combination `(tier10 .82/1, tier30 .82/75, tier90 .85/1)`.
- [ ] Run focused tests and confirm the missing v15 import fails.
- [ ] Implement grid and selection by reusing v14 notification metrics and the original gates.
- [ ] Re-run focused tests and confirm they pass.

### Task 2: Frozen train/dev entry point

**Files:**
- Modify: `Seizure_Detection/train_tusz_tiered_burden_fine_search.py`
- Modify: `tests/test_tusz_tiered_burden_fine_search.py`

**Interfaces:**
- CLI consumes v11/v12/v13 directories, official train/dev NPZ, durations, and split event CSVs.
- Output is limited to `results/optimized/tusz_v2_0_6_tiered_burden_fine_search_v15_seed42/`.

- [ ] Add failing protocol tests for v13 lineage mismatch, no eval argument, train rejection without dev access, and freeze-token mutation detection.
- [ ] Implement train-only OOF loading, target consistency checks, metrics, and rejection manifest.
- [ ] If selection passes, fit three final heads using v13 13-D raw probability-history features, freeze fingerprints, then load dev exactly once.
- [ ] Save dev metrics/predictions only after freeze and preserve v12 continuous burden as an independent output.
- [ ] Run focused v15, v13, and v14 tests.

### Task 3: Formal execution and verification

**Files:**
- Create runtime artifacts only under `results/optimized/tusz_v2_0_6_tiered_burden_fine_search_v15_seed42/`.

- [ ] Run v15 with the frozen v11/v12/v13 lineage.
- [ ] Verify selected train metrics, model/input/source fingerprints, patient isolation, and eval non-access.
- [ ] If train gate passes, inspect the one-shot dev benchmark; if it rejects, retain the rejection status and do not inspect eval.
- [ ] Run `python -m pytest -q` and record the actual result.
