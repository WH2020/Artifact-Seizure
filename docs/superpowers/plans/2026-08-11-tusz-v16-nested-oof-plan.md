# TUSZ v16 Nested OOF Calibration and Robust Burden Notification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone train-only v16 pipeline that evaluates the complete v11 → continuous/tier stack with patient-isolated nested OOF, selects intercept-only continuous calibration and robust tier30 evidence accumulation without dev/eval access, and freezes final models only when all pre-registered robustness gates pass.

**Architecture:** Four focused library modules own nested validation, continuous calibration, tier evidence, and full-stack orchestration. A train-only CLI produces formal artifacts; a separate one-fold benchmark CLI measures resources without creating a formal result. Five outer patient folds audit the complete selection procedure, while four inner folds select the two continuous candidates, two tier30 samplers, and 27 causal tier30 state configurations.

**Tech Stack:** Python 3.11, NumPy 2.4.6, SciPy, scikit-learn, XGBoost 3.2.0, pytest; existing TUSZ 460-D timeline readers, XGBoost factories, burden target construction, PAVA projection, notification matching, and streaming SHA-256 utilities.

## Global Constraints

- The binding specification is `docs/superpowers/specs/2026-08-11-tusz-v16-nested-oof-design.md`.
- Do not modify v11–v15 scripts, models, or historical result directories.
- Work in the current dirty `main` workspace already authorized by the user; preserve all unrelated changes.
- Do not commit, stage, push, or create a branch. Replace every normal plan commit checkpoint with an SDD report and ledger update.
- The v16 train CLI and benchmark CLI must expose no dev or eval argument and must never read TUSZ dev/eval or historical dev/eval metrics.
- Formal input is TUSZ train only: the official 460-D train NPZ, train durations JSON, and train events CSV named in the specification.
- Outer folds: 5. Inner folds per outer training set: 4. The deterministic stratification algorithm and tie-break order must exactly match the specification.
- Continuous candidates are exactly `identity` and `intercept_only`; no affine, isotonic, per-patient, or dev-derived calibration.
- Tier30 model candidates are exactly `baseline_sampler` and `episode_hard_negative_sampler`.
- Tier30 state grid is exactly thresholds `{0.80,0.82,0.84}`, windows `{60,75,90}`, ratios `{0.8,0.9,1.0}`, with `K=ceil(window*ratio)`.
- Preserve 60-second minimum history, 0.8 reset ratio, 300-second cooldown, 10-second matching tolerance, record/gap reset, and `p10 >= p30 >= p90` projection.
- Preserve point gates; additionally enforce the nested-OOF and confidence gates in specification section 10.2.
- Patient cluster bootstrap uses exactly 2,000 samples and seed 42. Wilson uses one-sided `z=1.2815515655`; Poisson uses the specified chi-square upper bound.
- A configuration/candidate must be selected in at least 4 of 5 outer inner-selection results to be stable.
- On nested OOF rejection, do not train or save final model files.
- Formal output directory is `results/optimized/tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42` and must be absent or empty before execution.
- All JSON writes use `allow_nan=False`; all probabilities and burdens must be finite and in `[0,1]`.
- Freeze source, transitive dependencies, inputs, fold manifest, environment versions, OOF artifacts, selection, models, command, and access audit with streaming SHA-256.

---

## File Structure

- Create `Seizure_Detection/optimized_pipeline/nested_validation.py` — deterministic patient folds, isolation assertions, confidence bounds, patient aggregation/bootstrap, and stable-choice logic.
- Create `Seizure_Detection/optimized_pipeline/continuous_calibration.py` — intercept fitting/application, cross-fitted candidate predictions, candidate metrics, and selection.
- Create `Seizure_Detection/optimized_pipeline/tier_evidence.py` — tier30 episode/hard-negative sampling, causal K-of-W notifications, metric tables, and candidate ranking.
- Create `Seizure_Detection/optimized_pipeline/nested_oof_v16.py` — upstream and downstream nested-fold orchestration with injectable model factories and complete provenance audits.
- Create `Seizure_Detection/train_tusz_nested_oof_v16.py` — formal train-only CLI, gates, final retraining, artifact writing, fingerprints, and rejection handling.
- Create `Seizure_Detection/benchmark_tusz_nested_oof_v16.py` — one-outer-fold resource benchmark; never produces formal models.
- Create `tests/test_tusz_nested_validation.py`.
- Create `tests/test_tusz_continuous_calibration_v16.py`.
- Create `tests/test_tusz_tier_evidence_v16.py`.
- Create `tests/test_tusz_nested_oof_v16.py`.
- Create `tests/test_train_tusz_nested_oof_v16.py`.
- Create `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/progress.md` and one task report per implementation task during execution.

---

### Task 1: Deterministic nested folds and statistical gates

**Files:**
- Create: `Seizure_Detection/optimized_pipeline/nested_validation.py`
- Create: `tests/test_tusz_nested_validation.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-1-report.md`

**Interfaces:**
- Consumes: patient IDs and per-patient tier10/tier30 reference counts, seconds, and record counts.
- Produces:
  - `stratified_patient_assignment(patient_statistics: dict[str, dict], folds: int) -> dict[str, int]`
  - `row_fold_ids(patient_ids: np.ndarray, assignment: dict[str, int]) -> np.ndarray`
  - `build_nested_fold_manifest(patient_statistics: dict[str, dict], outer_folds: int = 5, inner_folds: int = 4) -> dict`
  - `assert_patient_record_isolation(train_patients: set[str], held_patients: set[str], train_records: set[str], held_records: set[str], context: str) -> bool`
  - `assert_training_audit(expected_training_patients: set[str], actual_training_patients: set[str], held_patients: set[str], context: str) -> bool`
  - `wilson_lower_bound(successes: int, trials: int, confidence: float = 0.90) -> float | None`
  - `poisson_rate_upper_bound(count: int, exposure_hours: float, confidence: float = 0.90) -> float`
  - `aggregate_patient_statistics(rows: list[dict]) -> dict`
  - `patient_cluster_bootstrap(rows: list[dict], samples: int = 2000, random_state: int = 42) -> dict`
  - `stable_choice(outer_choices: list[dict], required: int = 4) -> dict | None`

- [ ] **Step 1: Write RED tests for exact fold ordering and deterministic allocation.**

```python
def test_stratified_assignment_uses_exact_lexicographic_balance():
    stats = {
        "p0": {"tier30": 8, "tier10": 12, "seconds": 100, "records": 1},
        "p1": {"tier30": 7, "tier10": 13, "seconds": 200, "records": 2},
        "p2": {"tier30": 2, "tier10": 9, "seconds": 300, "records": 3},
        "p3": {"tier30": 1, "tier10": 8, "seconds": 400, "records": 4},
    }
    assignment = stratified_patient_assignment(stats, folds=2)
    assert assignment == {"p0": 0, "p1": 1, "p2": 1, "p3": 0}
    assert assignment == stratified_patient_assignment(stats, folds=2)


def test_nested_manifest_never_places_outer_holdout_in_inner_manifest():
    stats = {
        f"p{value}": {
            "tier30": 6 - value, "tier10": 6 + value,
            "seconds": 100.0 + value, "records": 1,
        }
        for value in range(6)
    }
    manifest = build_nested_fold_manifest(stats, outer_folds=3, inner_folds=2)
    for outer in manifest["outer_folds"]:
        assert not set(outer["held_out_patients"]) & set(outer["inner_assignment"])
```

- [ ] **Step 2: Run the exact RED tests.**

Run:

```powershell
python -m pytest -q tests/test_tusz_nested_validation.py -k "stratified or nested_manifest"
```

Expected: collection fails because `optimized_pipeline.nested_validation` does not exist.

- [ ] **Step 3: Implement deterministic folds exactly as specified.**

```python
def stratified_patient_assignment(patient_statistics, folds):
    ordered = sorted(
        patient_statistics,
        key=lambda patient: (
            -int(patient_statistics[patient]["tier30"]),
            -int(patient_statistics[patient]["tier10"]),
            -float(patient_statistics[patient]["seconds"]),
            -int(patient_statistics[patient]["records"]),
            str(patient),
        ),
    )
    totals = [dict(tier30=0, tier10=0, seconds=0.0, patients=0) for _ in range(folds)]
    assignment = {}
    for patient in ordered:
        fold = min(
            range(folds),
            key=lambda value: (
                totals[value]["tier30"], totals[value]["tier10"],
                totals[value]["seconds"], totals[value]["patients"], value,
            ),
        )
        assignment[patient] = fold
        row = patient_statistics[patient]
        totals[fold]["tier30"] += int(row["tier30"])
        totals[fold]["tier10"] += int(row["tier10"])
        totals[fold]["seconds"] += float(row["seconds"])
        totals[fold]["patients"] += 1
    return assignment
```

`build_nested_fold_manifest` must create five outer entries and recompute four inner folds only from each outer training patient set. Store sorted patient lists and per-fold totals.

- [ ] **Step 4: Add RED isolation tests for patient, record, row, and audit provenance.**

```python
def test_isolation_rejects_patient_or_record_overlap():
    with pytest.raises(ValueError, match="patient overlap"):
        assert_patient_record_isolation(
            train_patients={"a"}, held_patients={"a"},
            train_records={"r1"}, held_records={"r2"}, context="outer-0",
        )
    with pytest.raises(ValueError, match="record overlap"):
        assert_patient_record_isolation(
            train_patients={"a"}, held_patients={"b"},
            train_records={"r1"}, held_records={"r1"}, context="outer-0",
        )


def test_training_audit_must_equal_declared_training_patients():
    with pytest.raises(ValueError, match="audit patient set"):
        assert_training_audit({"a", "b"}, {"a"}, held_patients={"c"}, context="v11")
```

- [ ] **Step 5: Implement fail-closed isolation functions and rerun the fold/isolation tests.**

Expected: all fold and isolation tests pass; missing, extra, or overlapping patients/records fail with the fold/component name.

- [ ] **Step 6: Add RED numerical tests for Wilson, Poisson, aggregation, bootstrap, and stable choice.**

```python
def test_confidence_bounds_match_reference_formulas():
    assert wilson_lower_bound(28, 359) == pytest.approx(0.062, abs=0.002)
    expected = 0.5 * scipy.stats.chi2.ppf(0.90, 2 * (560 + 1)) / 910.6788888889
    assert poisson_rate_upper_bound(560, 910.6788888889) == pytest.approx(expected)


def test_cluster_bootstrap_is_seeded_and_resamples_complete_patients():
    rows = [
        {"patient_id": "p0", "reference": 4, "detected": 1, "false": 2,
         "hours": 2.0, "error_sum": 0.2, "absolute_error_sum": 0.5,
         "points": 10, "high_error_sum": 0.1, "high_points": 2},
        {"patient_id": "p1", "reference": 2, "detected": 1, "false": 0,
         "hours": 1.0, "error_sum": -0.1, "absolute_error_sum": 0.3,
         "points": 5, "high_error_sum": 0.2, "high_points": 1},
    ]
    first = patient_cluster_bootstrap(rows, samples=2000, random_state=42)
    second = patient_cluster_bootstrap(rows, samples=2000, random_state=42)
    assert first == second
    assert first["samples"] == 2000


def test_stable_choice_requires_four_exact_matches():
    assert stable_choice([{"name": "a"}] * 3 + [{"name": "b"}] * 2) is None
    assert stable_choice([{"name": "a"}] * 4 + [{"name": "b"}]) == {"name": "a"}
```

- [ ] **Step 7: Implement the exact formulas and deterministic bootstrap.**

`aggregate_patient_statistics` must sum counts/exposure/error sums, then derive metrics. Bootstrap must sample patient rows with replacement and aggregate each complete row; it must not resample seconds or notifications independently.

- [ ] **Step 8: Run Task 1 tests and existing OOF tests.**

Run:

```powershell
python -m pytest -q tests/test_tusz_nested_validation.py tests/test_tusz_oof_hard_negatives.py
```

Expected: all selected tests pass.

- [ ] **Step 9: Append Task 1 evidence to the SDD report and request independent task review.**

Record the RED command/output, GREEN command/output, file list, interfaces, and concerns. Do not commit.

---

### Task 2: Cross-fitted intercept-only continuous calibration

**Files:**
- Create: `Seizure_Detection/optimized_pipeline/continuous_calibration.py`
- Create: `tests/test_tusz_continuous_calibration_v16.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-2-report.md`

**Interfaces:**
- Consumes: finite base predictions, targets, patient IDs, fold IDs, and per-patient continuous statistics.
- Produces:
  - `_validated_vectors(target: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (private validation helper)
  - `fit_intercept_delta(target: np.ndarray, prediction: np.ndarray) -> float`
  - `apply_intercept_calibration(prediction: np.ndarray, delta: float) -> np.ndarray`
  - `cross_fitted_continuous_candidates(target, base_prediction, fold_ids) -> dict[str, np.ndarray]`
  - `continuous_candidate_metrics(patient_ids: np.ndarray, target: np.ndarray, candidate_predictions: dict[str, np.ndarray]) -> dict[str, dict]`
  - `select_continuous_candidate(candidate_metrics: dict) -> dict | None`

- [ ] **Step 1: Write RED tests for delta direction, clipping, and validation.**

```python
def test_intercept_delta_is_mean_target_minus_prediction():
    target = np.array([0.0, 0.2, 0.4])
    prediction = np.array([0.1, 0.1, 0.1])
    assert fit_intercept_delta(target, prediction) == pytest.approx(0.1)


def test_apply_intercept_clips_and_rejects_nonfinite_values():
    assert np.array_equal(
        apply_intercept_calibration(np.array([0.0, 0.5, 1.0]), -0.1),
        np.array([0.0, 0.4, 0.9], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="finite"):
        apply_intercept_calibration(np.array([np.nan]), 0.0)
```

- [ ] **Step 2: Run the RED calibration tests.**

Expected: import or missing-function failure.

- [ ] **Step 3: Implement delta/application with a strict `[0,1]` public contract.**

```python
def fit_intercept_delta(target, prediction):
    target, prediction = _validated_vectors(target, prediction)
    return float(np.mean(target - prediction))


def apply_intercept_calibration(prediction, delta):
    values = np.asarray(prediction, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not np.isfinite(delta):
        raise ValueError("continuous predictions and delta must be finite")
    return np.clip(values + float(delta), 0.0, 1.0).astype(np.float32)
```

- [ ] **Step 4: Write RED cross-fitting tests proving held-fold labels are excluded.**

```python
def test_cross_fitted_delta_uses_only_other_folds(monkeypatch):
    target = np.array([0.0, 0.2, 0.8, 1.0])
    base = np.array([0.1, 0.1, 0.9, 0.9])
    folds = np.array([0, 0, 1, 1])
    result = cross_fitted_continuous_candidates(target, base, folds)
    # Fold 0 uses fold 1 residual mean 0.0; fold 1 uses fold 0 residual mean 0.0.
    assert np.array_equal(result["intercept_only"], base.astype(np.float32))
    assert result["audit"][0]["fit_indices"] == [2, 3]
    assert result["audit"][1]["fit_indices"] == [0, 1]
```

- [ ] **Step 5: Implement fold-wise delta and provenance audit.**

Reject non-contiguous fold labels, empty training partitions, shape mismatch, and any row scored more or less than once.

- [ ] **Step 6: Write RED metrics/selection tests for the high-burden guardrail and simplicity tie-break.**

```python
def test_selection_rejects_bias_fix_that_harms_high_burden_mae():
    metrics = {
        "identity": {"name": "identity", "mae": .04, "bias": .012,
                     "high_burden_mae": .10, "finite": True, "in_range": True},
        "intercept_only": {"name": "intercept_only", "mae": .03, "bias": .001,
                           "high_burden_mae": .106, "finite": True, "in_range": True},
    }
    assert select_continuous_candidate(metrics) is None


def test_selection_prefers_identity_within_one_e_minus_six_mae():
    metrics = {
        "identity": {"name": "identity", "mae": .0300000, "bias": .005,
                     "high_burden_mae": .10, "finite": True, "in_range": True},
        "intercept_only": {"name": "intercept_only", "mae": .0299995, "bias": .004,
                           "high_burden_mae": .10, "finite": True, "in_range": True},
    }
    assert select_continuous_candidate(metrics)["name"] == "identity"
```

- [ ] **Step 7: Implement micro/per-patient metrics and exact selection gates.**

Selection requires MAE `<=.060`, absolute bias `<=.010`, and high-burden MAE degradation `<=.005`; use identity on MAE ties within `1e-6`.

- [ ] **Step 8: Run Task 2 and v12 regression tests.**

Run:

```powershell
python -m pytest -q tests/test_tusz_continuous_calibration_v16.py tests/test_tusz_direct_burden_regression.py tests/test_tusz_burden_head.py
```

Expected: all selected tests pass.

- [ ] **Step 9: Append Task 2 evidence and request independent task review.**

Do not proceed while spec compliance or Important findings remain open. Do not commit.

---

### Task 3: Tier30 episode sampling and causal K-of-W evidence

**Files:**
- Create: `Seizure_Detection/optimized_pipeline/tier_evidence.py`
- Create: `tests/test_tusz_tier_evidence_v16.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-3-report.md`

**Interfaces:**
- Consumes: aligned target/probability/timeline arrays, true 30% crossings, fold-safe baseline tier30 probabilities, durations, and notification reference functions.
- Produces:
  - `episode_hard_negative_indices(patient_ids: np.ndarray, record_ids: np.ndarray, starts_seconds: np.ndarray, target_burden: np.ndarray, baseline_probability: np.ndarray, crossing_times_by_record: dict[str, list[float]], baseline_provenance: dict, maximum_rows_per_patient: int, random_state: int) -> tuple[np.ndarray, dict]`
  - `contiguous_patient_record_second_groups(patient_ids: np.ndarray, record_ids: np.ndarray, starts_seconds: np.ndarray) -> list[np.ndarray]`
  - `build_kofw_notifications(patient_ids: np.ndarray, record_ids: np.ndarray, starts_seconds: np.ndarray, probability: np.ndarray, threshold: float, window_seconds: int, k_seconds: int, level: float, minimum_history_seconds: float = 60.0, cooldown_seconds: float = 300.0, reset_ratio: float = 0.8) -> list[Notification]`
  - `kofw_metric_table(patient_ids: np.ndarray, record_ids: np.ndarray, starts_seconds: np.ndarray, probability: np.ndarray, target_burden: np.ndarray, level: float, configurations: list[dict], recording_hours: float) -> list[dict]`
  - `select_tier30_inner_candidate(candidate_tables: dict, bootstrap_tables: dict) -> dict | None`
  - `tier30_grid() -> list[dict]`

- [ ] **Step 1: Write RED tests for the exact 27-item grid.**

```python
def test_tier30_grid_is_exact_and_preregistered():
    grid = tier30_grid()
    assert len(grid) == 27
    assert {row["threshold"] for row in grid} == {0.80, 0.82, 0.84}
    assert {row["window_seconds"] for row in grid} == {60, 75, 90}
    assert {row["ratio"] for row in grid} == {0.8, 0.9, 1.0}
    assert all(row["k_seconds"] == math.ceil(row["window_seconds"] * row["ratio"]) for row in grid)
```

- [ ] **Step 2: Run the RED grid test, then implement `tier30_grid`.**

Expected after implementation: the exact grid test passes with no additional candidate.

- [ ] **Step 3: Write RED sampler tests for priority, caps, determinism, and fold-safe hard negatives.**

```python
def test_episode_sampler_prioritizes_crossing_then_hard_negative_then_positive():
    target = np.zeros(2000, dtype=np.float32)
    target[1000:1300] = 0.30
    probability = np.zeros(2000, dtype=np.float32)
    probability[100:500] = np.linspace(0.80, 0.99, 400)
    selected, audit = episode_hard_negative_indices(
        patient_ids=np.array(["p"] * 2000), record_ids=np.array(["r"] * 2000),
        starts_seconds=np.arange(2000, dtype=float), target_burden=target,
        baseline_probability=probability, crossing_times_by_record={"r": [1000.0]},
        baseline_provenance={"cross_fitted": True, "training_patients": ["p"]},
        maximum_rows_per_patient=1500,
        random_state=42,
    )
    assert set(range(880, 1181)).issubset(set(selected))
    assert audit["patients"][0]["selected_rows"] <= 1500
    assert audit["patients"][0]["hard_negative_rows"] <= 300


def test_sampler_rejects_in_sample_hard_negative_provenance():
    rows = 20
    with pytest.raises(ValueError, match="cross-fitted baseline"):
        episode_hard_negative_indices(
            patient_ids=np.array(["p"] * rows), record_ids=np.array(["r"] * rows),
            starts_seconds=np.arange(rows, dtype=float), target_burden=np.zeros(rows),
            baseline_probability=np.zeros(rows), crossing_times_by_record={"r": []},
            baseline_provenance={"cross_fitted": False, "training_patients": ["p"]},
            maximum_rows_per_patient=1500, random_state=42,
        )
```

- [ ] **Step 4: Implement the four sampler priority groups exactly.**

Use stable time-order deduplication. For over-cap time series, choose deterministic evenly spaced integer positions with `np.linspace(0, size - 1, count).round().astype(int)` followed by stable uniqueness. Background RNG seed must include outer and inner fold values supplied by the caller.

- [ ] **Step 5: Write RED K-of-W causal state tests.**

```python
def test_kofw_fires_on_current_or_past_evidence_only():
    probability = np.r_[np.ones(7), np.zeros(3)]
    alarms = build_kofw_notifications(
        patient_ids=np.array(["p"] * 10), record_ids=np.array(["r"] * 10),
        starts_seconds=np.arange(10.0), probability=probability,
        threshold=.8, window_seconds=10, k_seconds=7, level=.3,
        minimum_history_seconds=1, cooldown_seconds=300, reset_ratio=.8,
    )
    assert [alarm.time_seconds for alarm in alarms] == [7.0]


def test_kofw_ratio_one_matches_strict_persistence():
    patients = np.array(["p"] * 10)
    records = np.array(["r"] * 10)
    starts = np.arange(10, dtype=float)
    probability = np.array([0, 0, .9, .9, .9, .9, .9, 0, 0, 0], dtype=float)
    expected = build_persistent_probability_notifications(
        patients, records, starts, probability, threshold=.82, level=.3,
        persistence_seconds=5, minimum_history_seconds=1,
    )
    actual = build_kofw_notifications(
        patients, records, starts, probability, threshold=.82,
        window_seconds=5, k_seconds=5, level=.3, minimum_history_seconds=1,
    )
    assert actual == expected


def test_gap_record_and_patient_changes_clear_window_and_cooldown():
    patients = np.array(["p"] * 6 + ["q"] * 3)
    records = np.array(["r1"] * 3 + ["r2"] * 3 + ["r3"] * 3)
    starts = np.array([0, 1, 2, 0, 1, 2, 10, 11, 12], dtype=float)
    alarms = build_kofw_notifications(
        patients, records, starts, np.ones(9), threshold=.8,
        window_seconds=3, k_seconds=3, level=.3,
        minimum_history_seconds=1, cooldown_seconds=300, reset_ratio=.8,
    )
    assert [(item.record_id, item.time_seconds) for item in alarms] == [
        ("r1", 3.0), ("r2", 3.0), ("r3", 13.0),
    ]
```

- [ ] **Step 6: Implement the causal rolling-count state machine.**

```python
for group_indices in contiguous_patient_record_second_groups(
    patient_ids, record_ids, starts_seconds
):
    above = probability[group_indices] >= threshold
    cumulative = np.r_[0, np.cumsum(above, dtype=np.int64)]
    for local_index in range(group_indices.size):
        lower = max(0, local_index - window_seconds + 1)
        evidence = cumulative[local_index + 1] - cumulative[lower]
        source_index = group_indices[local_index]
        current = float(probability[source_index])
        available_at = float(starts_seconds[source_index] + 1.0)
        history_seconds = float(
            starts_seconds[source_index] - starts_seconds[group_indices[0]] + 1.0
        )
        if current < threshold * reset_ratio:
            armed = True
        eligible = (
            history_seconds + 1e-9 >= minimum_history_seconds
            and available_at - last_notification + 1e-9 >= cooldown_seconds
        )
        if evidence >= k_seconds and current >= threshold * reset_ratio and armed and eligible:
            notifications.append(
                Notification(
                    str(record_ids[source_index]), available_at,
                    str(level), float(current),
                )
            )
            armed = False
            last_notification = available_at
```

The production implementation may vectorize candidate discovery, but emitted alarms must be identical to this reference state machine.

- [ ] **Step 7: Write RED metric/ranking tests.**

```python
def test_tier30_selection_uses_bootstrap_then_pooled_then_simplicity():
    candidates = {
        "baseline": {
            "model_candidate": "baseline_sampler", "threshold": .84,
            "window_seconds": 75, "k_seconds": 75, "ratio": 1.0,
            "pooled_sensitivity": .08, "pooled_false_per_hour": .60,
            "bootstrap_sensitivity_p10": .07, "bootstrap_false_p90": .62,
            "tier10_pass": True, "tier30_point_pass": True,
        },
        "episode": {
            "model_candidate": "episode_hard_negative_sampler", "threshold": .84,
            "window_seconds": 90, "k_seconds": 81, "ratio": .9,
            "pooled_sensitivity": .09, "pooled_false_per_hour": .61,
            "bootstrap_sensitivity_p10": .08, "bootstrap_false_p90": .63,
            "tier10_pass": True, "tier30_point_pass": True,
        },
    }
    assert (
        select_tier30_inner_candidate(candidates, candidates)["model_candidate"]
        == "episode_hard_negative_sampler"
    )


def test_tier30_selection_rejects_point_gate_failure_before_ranking():
    candidate = {
        "model_candidate": "baseline_sampler", "threshold": .84,
        "window_seconds": 75, "k_seconds": 75, "ratio": 1.0,
        "pooled_sensitivity": .08, "pooled_false_per_hour": .651,
        "bootstrap_sensitivity_p10": .07, "bootstrap_false_p90": .62,
        "tier10_pass": True, "tier30_point_pass": False,
    }
    assert select_tier30_inner_candidate({"x": candidate}, {"x": candidate}) is None
```

- [ ] **Step 8: Implement metric table and exact seven-level ranking.**

Use the existing notification matcher and compute on complete held-out timelines. Preserve threshold order with selected tier10/tier90 configurations.

- [ ] **Step 9: Run Task 3 and historical persistence/head tests.**

Run:

```powershell
python -m pytest -q tests/test_tusz_tier_evidence_v16.py tests/test_tusz_tiered_burden_persistence.py tests/test_tusz_tiered_burden_heads.py tests/test_tusz_tiered_burden_fine_search.py
```

Expected: all selected tests pass.

- [ ] **Step 10: Append Task 3 evidence and request independent task review.**

Do not commit.

---

### Task 4: Nested upstream feature generation

**Files:**
- Create: `Seizure_Detection/optimized_pipeline/nested_oof_v16.py`
- Create: `tests/test_tusz_nested_oof_v16.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-4-report.md`

**Interfaces:**
- Consumes: train `WindowBatch`, labels/events/durations, frozen fold manifest, and injectable v11 factory/scorer/calibrator.
- Produces:
  - `NestedV16Config` dataclass with fields `random_state=42`, `outer_folds=5`, `inner_folds=4`, `n_estimators=300`, `max_depth=3`, `inference_chunk_rows=25000`, `minimum_history_seconds=60.0`, `reset_ratio=0.8`, `cooldown_seconds=300.0`, and `match_tolerance_seconds=10.0`.
  - `ModelFactories` dataclass with callables:
    - `fit_v11_oof(batch, labels, fold_ids, config) -> tuple[np.ndarray, list[dict]]`
    - `fit_v11_final(batch, labels, config) -> object`
    - `score_v11(model, batch, config) -> np.ndarray`
    - `make_calibrator() -> object`
    - `fit_continuous(features, target, patient_ids, config) -> object`
    - `fit_tier(features, target, patient_ids, sampler_candidate, config) -> dict[str, object]`
  - `NestedUpstreamResult` dataclass with fields `outer_fold`, `outer_train_source_indices`, `outer_held_source_indices`, `inner_oof_raw_probability`, `inner_oof_calibrated_probability`, `outer_raw_probability`, `outer_calibrated_probability`, `outer_held_patients`, `outer_scored_patients`, `fit_audits`, and `score_count`.
  - `cross_fitted_platt(raw_probability, labels, fold_ids, calibrator_factory) -> tuple[np.ndarray, list[dict]]`
  - `build_outer_upstream(batch, labels, manifest, outer_fold, config, factories) -> NestedUpstreamResult`
  - `combine_outer_identity(source_indices_by_fold: list[np.ndarray], total_rows: int) -> dict[str, np.ndarray]`
  - `combine_outer_upstream_results(results: list[NestedUpstreamResult], total_rows: int) -> dict`

- [ ] **Step 1: Write RED tests for cross-fitted Platt provenance.**

```python
class RecordingCalibrator:
    def fit(self, probability, labels):
        self.value = float(np.mean(labels))
        return self

    def transform(self, probability):
        return np.full(np.asarray(probability).shape, self.value, dtype=np.float32)

    def to_dict(self):
        return {"constant": self.value}


def test_cross_fitted_platt_never_fits_on_scored_fold():
    calibrated, audit = cross_fitted_platt(
        raw_probability=np.array([.1, .2, .8, .9]), labels=np.array([0, 0, 1, 1]),
        fold_ids=np.array([0, 0, 1, 1]), calibrator_factory=RecordingCalibrator,
    )
    assert audit[0]["fit_indices"] == [2, 3]
    assert audit[0]["scored_indices"] == [0, 1]
    assert audit[1]["fit_indices"] == [0, 1]
    assert np.isfinite(calibrated).all()
```

- [ ] **Step 2: Implement cross-fitted calibration and exact audit fields.**

Audit each fold with fit/scored indices, patients, label counts, calibrator parameters, and overlap checks.

Define the configuration and injectable factories explicitly:

```python
@dataclass(frozen=True)
class NestedV16Config:
    random_state: int = 42
    outer_folds: int = 5
    inner_folds: int = 4
    n_estimators: int = 300
    max_depth: int = 3
    inference_chunk_rows: int = 25000
    minimum_history_seconds: float = 60.0
    reset_ratio: float = 0.8
    cooldown_seconds: float = 300.0
    match_tolerance_seconds: float = 10.0


@dataclass(frozen=True)
class ModelFactories:
    fit_v11_oof: Callable
    fit_v11_final: Callable
    score_v11: Callable
    make_calibrator: Callable
    fit_continuous: Callable
    fit_tier: Callable
```

- [ ] **Step 3: Write RED synthetic outer-upstream tests with recording factories.**

```python
def test_outer_upstream_excludes_held_patients_from_every_fit():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=2)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    result = build_outer_upstream(
        batch=batch, labels=batch.labels.astype(np.int8), manifest=manifest, outer_fold=0,
        config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories=recording_model_factories(),
    )
    held = set(result.outer_held_patients)
    for component in result.fit_audits:
        assert not held & set(component["training_patients"])
    assert set(result.outer_scored_patients) == held
    assert np.isfinite(result.inner_oof_raw_probability).all()
```

- [ ] **Step 4: Implement outer-train inner OOF and outer-held v11 scoring.**

Reuse `load_full_timeline`, `full_timeline_labels`, `fit_patient_oof_probabilities`, `_fit_full_model`, `score_timeline_indices`, and `PlattCalibrator` through explicit adapter functions. Do not copy the 460-D feature implementation. The outer full v11 model must train only on outer-train; the outer calibrator fits only outer-train raw OOF probabilities/labels.

- [ ] **Step 5: Add RED tests for row identity, exactly-once scoring, and fold-manifest mismatch.**

```python
def test_nested_upstream_preserves_row_identity_and_scores_once():
    combined = combine_outer_identity(
        [np.array([0, 3]), np.array([1, 4]), np.array([2, 5])], total_rows=6
    )
    assert np.array_equal(combined["source_indices"], np.arange(6))
    assert np.array_equal(combined["score_count"], np.ones(6, dtype=np.int8))


def test_outer_upstream_rejects_manifest_patient_mismatch():
    batch = synthetic_window_batch(patient_count=7, rows_per_patient=2)
    labels = batch.labels.astype(np.int8)
    manifest = build_nested_fold_manifest(
        synthetic_patient_statistics(patient_count=6), outer_folds=3, inner_folds=2
    )
    with pytest.raises(ValueError, match="fold manifest"):
        build_outer_upstream(
            batch=batch, labels=labels, manifest=manifest, outer_fold=0,
            config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
            factories=recording_model_factories(),
        )
```

At the top of `tests/test_tusz_nested_oof_v16.py`, define the concrete fixtures used in Task 4 and Task 5:

```python
def synthetic_window_batch(patient_count=6, rows_per_patient=2):
    patients = np.repeat([f"p{value}" for value in range(patient_count)], rows_per_patient)
    records = np.repeat([f"r{value}" for value in range(patient_count)], rows_per_patient)
    starts = np.tile(np.arange(rows_per_patient, dtype=float), patient_count)
    labels = (np.arange(patients.size) % 2).astype(np.int8)
    return WindowBatch(
        features=np.zeros((patients.size, 80), dtype=np.float32), labels=labels,
        patient_ids=patients, record_ids=records, starts_seconds=starts,
        window_seconds=1.0, feature_schema_id=SOURCE_FEATURE_SCHEMA_ID,
    )


def synthetic_patient_statistics(patient_count=6):
    return {
        f"p{value}": {
            "tier30": patient_count - value, "tier10": patient_count + value,
            "seconds": 100.0 + value, "records": 1,
        }
        for value in range(patient_count)
    }
```

`recording_model_factories()` must return deterministic one-feature test doubles that record every fit/scored patient set and emit finite probabilities based only on row indices; it must not call XGBoost.

Implement that test fixture with the exact factory surface:

```python
class ConstantProbabilityModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, features):
        return np.full(features.shape[0], self.value, dtype=np.float32)

    def predict_proba(self, features):
        positive = np.full(features.shape[0], self.value, dtype=np.float32)
        return np.column_stack((1.0 - positive, positive))


def recording_model_factories():
    def fit_v11_oof(batch, labels, fold_ids, config):
        probability = (np.arange(batch.size, dtype=np.float32) + 1.0) / (batch.size + 1.0)
        audit = [
            {
                "fold": int(fold),
                "training_patients": sorted(set(batch.patient_ids[fold_ids != fold])),
                "scored_patients": sorted(set(batch.patient_ids[fold_ids == fold])),
            }
            for fold in sorted(np.unique(fold_ids))
        ]
        return probability, audit

    return ModelFactories(
        fit_v11_oof=fit_v11_oof,
        fit_v11_final=lambda batch, labels, config: ConstantProbabilityModel(.5),
        score_v11=lambda model, batch, config: np.full(batch.size, .5, dtype=np.float32),
        make_calibrator=RecordingCalibrator,
        fit_continuous=lambda features, target, patient_ids, config: ConstantProbabilityModel(.1),
        fit_tier=lambda features, target, patient_ids, sampler_candidate, config: {
            name: ConstantProbabilityModel(value)
            for name, value in (("tier10", .7), ("tier30", .5), ("tier90", .2))
        },
    )
```

- [ ] **Step 6: Implement identity/provenance combination and finite/range checks.**

No cache or output may silently reorder rows. Every saved array must carry patient IDs, record IDs, starts, source indices, outer fold, and feature schema ID.

- [ ] **Step 7: Run Task 4 plus v11 OOF regression tests.**

Run:

```powershell
python -m pytest -q tests/test_tusz_nested_oof_v16.py tests/test_tusz_oof_hard_negatives.py tests/test_tusz_burden_head.py
```

Expected: all selected tests pass without loading TUSZ data.

- [ ] **Step 8: Append Task 4 evidence and request independent task review.**

Do not commit.

---

### Task 5: Complete outer-fold selection and scoring engine

**Files:**
- Modify: `Seizure_Detection/optimized_pipeline/nested_oof_v16.py`
- Modify: `tests/test_tusz_nested_oof_v16.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-5-report.md`

**Interfaces:**
- Consumes: `NestedUpstreamResult`, train targets/timeline, Tasks 1–3 primitives, and injectable continuous/tier factories.
- Produces:
  - `OuterFoldResult` dataclass with fields `outer_fold`, `outer_source_indices`, `outer_patient_ids`, `outer_record_ids`, `outer_starts_seconds`, `continuous_prediction`, `tier10_probability`, `tier30_probability`, `tier90_probability`, `continuous_selection`, `tier30_selection`, `selection_source`, `selection_patients`, `outer_held_patients`, `outer_score_count`, `per_patient_metrics`, and `fit_audits`; it contains no serializable model object.
  - `fit_candidate_tier_probabilities(features: np.ndarray, target_burden: np.ndarray, patient_ids: np.ndarray, fold_ids: np.ndarray, sampler_candidate: str, baseline_probability: np.ndarray, timeline: dict, config: NestedV16Config, factories: ModelFactories) -> tuple[np.ndarray, list[dict]]`
  - `run_outer_fold(batch: WindowBatch, events: list, durations: dict[str, float], manifest: dict, outer_fold: int, config: NestedV16Config, factories: ModelFactories) -> OuterFoldResult`
  - `combine_outer_fold_results(results: list[OuterFoldResult], manifest: dict) -> dict`
  - `nested_acceptance_checks(combined: dict) -> dict[str, bool]`

- [ ] **Step 1: Write RED end-to-end synthetic tests for inner selection and untouched outer scoring.**

```python
def test_run_outer_fold_selects_only_on_inner_and_scores_outer_once():
    batch = synthetic_window_batch(patient_count=6, rows_per_patient=400)
    events = [
        Interval(record_id=f"r{value}", start_seconds=10.0, end_seconds=200.0)
        for value in (0, 2, 4)
    ]
    durations = {f"r{value}": 400.0 for value in range(6)}
    stats = {
        f"p{value}": {
            "tier30": int(value in (0, 2, 4)), "tier10": int(value in (0, 2, 4)),
            "seconds": 400.0, "records": 1,
        }
        for value in range(6)
    }
    result = run_outer_fold(
        batch=batch, events=events, durations=durations,
        manifest=build_nested_fold_manifest(stats, outer_folds=3, inner_folds=2),
        outer_fold=0,
        config=NestedV16Config(outer_folds=3, inner_folds=2, n_estimators=1),
        factories=recording_model_factories(),
    )
    assert result.selection_source == "outer_train_inner_oof_only"
    assert not set(result.outer_held_patients) & set(result.selection_patients)
    assert np.all(result.outer_score_count == 1)
```

- [ ] **Step 2: Implement inner continuous base-head cross-fitting and candidate selection.**

For each inner fold, fit the v12-compatible regressor only on the other inner patients' calibrated probability-history features and score the held inner timeline. Use cross-fitted base predictions with Task 2 to select identity/intercept. Train the outer continuous model on all outer-train OOF features and apply the outer-train delta to outer-held predictions.

- [ ] **Step 3: Add RED tests proving continuous outer labels never affect delta/model selection.**

Mutate outer target values while holding outer features fixed; selected candidate, delta, and trained-model audit must remain unchanged, while outer metrics may change.

- [ ] **Step 4: Implement tier baseline inner OOF, fold-safe hard-negative mining, candidate fitting, PAVA, and K-of-W selection.**

```python
baseline_raw_oof, baseline_audit = fit_patient_oof_tier_probabilities(
    inner_features, inner_target_burden, inner_patient_ids, inner_fold_ids,
    maximum_rows_per_patient=1000, n_estimators=config.n_estimators,
    max_depth=config.max_depth, random_state=config.random_state,
)
hard_negative_indices, sampling_audit = episode_hard_negative_indices(
    patient_ids=inner_patient_ids, record_ids=inner_record_ids,
    starts_seconds=inner_starts_seconds, target_burden=inner_target_burden,
    baseline_probability=baseline_raw_oof[:, 1],
    crossing_times_by_record=inner_tier30_crossings,
    baseline_provenance={"cross_fitted": True, "training_patients": inner_train_patients},
    maximum_rows_per_patient=1500, random_state=config.random_state,
)
candidate_raw_oof, candidate_audit = fit_candidate_tier_probabilities(
    features=inner_features, target_burden=inner_target_burden,
    patient_ids=inner_patient_ids, fold_ids=inner_fold_ids,
    sampler_candidate="episode_hard_negative_sampler",
    baseline_probability=baseline_raw_oof[:, 1],
    timeline={
        "record_ids": inner_record_ids,
        "starts_seconds": inner_starts_seconds,
        "tier30_crossings": inner_tier30_crossings,
        "hard_negative_indices": hard_negative_indices,
    },
    config=config, factories=factories,
)
ordered_oof, ordinal_audit = enforce_ordinal_probabilities(candidate_raw_oof)
selection = select_tier30_inner_candidate(kofw_metric_tables, bootstrap_tables)
```

Tier10 uses the v15 fine grid and point gates; tier90 remains diagnostic. Enforce threshold ordering during joint selection.

- [ ] **Step 5: Add RED tests for exact four-of-five stability and outer aggregate gates.**

```python
def test_combined_result_rejects_unstable_inner_choices():
    combined = {
        "stable_selection": None,
        "continuous": {"mae": .03, "bias": .005,
                       "bootstrap_bias_low": -.01, "bootstrap_bias_high": .01},
        "tier10": {"sensitivity": .30, "false_per_hour": 1.0},
        "tier30": {"sensitivity": .08, "false_per_hour": .60,
                   "wilson_lower": .062, "poisson_upper": .64,
                   "bootstrap_sensitivity_p10": .07, "bootstrap_false_p90": .64},
        "folds": [{"tier30_reference": 2, "tier30_detected": 1}] * 5,
        "isolation_pass": True, "numeric_pass": True,
    }
    assert nested_acceptance_checks(combined)["stable_selection"] is False


def test_nested_gate_uses_confidence_bounds_not_only_point_estimates():
    combined = {
        "stable_selection": {
            "continuous": {"name": "intercept_only"},
            "tier30": {"model_candidate": "episode_hard_negative_sampler",
                       "threshold": .84, "window_seconds": 90, "k_seconds": 81},
        },
        "continuous": {"mae": .03, "bias": .005,
                       "bootstrap_bias_low": -.01, "bootstrap_bias_high": .01},
        "tier10": {"sensitivity": .30, "false_per_hour": 1.0},
        "tier30": {"sensitivity": .08, "false_per_hour": .60,
                   "wilson_lower": .059, "poisson_upper": .64,
                   "bootstrap_sensitivity_p10": .07, "bootstrap_false_p90": .64},
        "folds": [{"tier30_reference": 2, "tier30_detected": 1}] * 5,
        "isolation_pass": True, "numeric_pass": True,
    }
    assert nested_acceptance_checks(combined)["tier30_wilson_lower_at_least_0_061"] is False
```

- [ ] **Step 6: Implement combined OOF assembly, exact confidence gates, and per-fold/per-patient output rows.**

Require every train row exactly once, every fold at least one tier30 reference and one detection, continuous bootstrap bias interval inside `[-.015,.015]`, and all point/CI/stability gates.

- [ ] **Step 7: Run all v16 library tests and relevant historical regressions.**

Run:

```powershell
python -m pytest -q tests/test_tusz_nested_validation.py tests/test_tusz_continuous_calibration_v16.py tests/test_tusz_tier_evidence_v16.py tests/test_tusz_nested_oof_v16.py tests/test_tusz_oof_hard_negatives.py tests/test_tusz_direct_burden_regression.py tests/test_tusz_tiered_burden_heads.py tests/test_tusz_tiered_burden_persistence.py tests/test_tusz_tiered_burden_fine_search.py
```

Expected: all selected tests pass.

- [ ] **Step 8: Append Task 5 evidence and request independent task review.**

Do not commit.

---

### Task 6: Train-only CLI, rejection/freeze protocol, and resource benchmark

**Files:**
- Create: `Seizure_Detection/train_tusz_nested_oof_v16.py`
- Create: `Seizure_Detection/benchmark_tusz_nested_oof_v16.py`
- Create: `tests/test_train_tusz_nested_oof_v16.py`
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-6-report.md`

**Interfaces:**
- Formal CLI inputs: `--train-data`, `--train-durations`, `--train-events-csv`, `--output-dir`, `--random-state`, model/resource parameters.
- Benchmark CLI inputs: same train inputs plus `--outer-fold` and `--benchmark-output`; it must not accept a formal output directory.
- Produces formal artifacts and terminal status exactly as specification sections 4, 11, and 12 define.
- Production functions: `build_parser()`, `validate_output_directory(path)`, `validate_train_inputs(args)`, `run(args) -> int`, `fit_final_models(combined, inputs, config) -> dict[str, object]`, `stream_fingerprint(path, chunk_bytes=4194304) -> dict`, and `verify_frozen_protocol(protocol) -> bool`.

- [ ] **Step 1: Write RED CLI tests forbidding dev/eval and validating an empty output.**

```python
def test_formal_and_benchmark_help_expose_no_dev_or_eval(capsys):
    for module in (formal_cli, benchmark_cli):
        parser = module.build_parser()
        help_text = parser.format_help().lower()
        assert "dev" not in help_text
        assert "eval" not in help_text


def test_formal_cli_rejects_nonempty_output(tmp_path):
    output = tmp_path / "result"
    output.mkdir(); (output / "owned.txt").write_text("user")
    with pytest.raises(ValueError, match="not empty"):
        formal_cli.validate_output_directory(output)
    assert (output / "owned.txt").read_text() == "user"
```

- [ ] **Step 2: Implement parser, input validation, and fail-closed output handling.**

Do not inherit a v15 parser. `build_parser()` must enumerate only train inputs and resource/model settings. Validate event split equals `train` before model work.

- [ ] **Step 3: Write RED synthetic CLI tests for accepted and rejected runs.**

```python
def synthetic_combined(accepted):
    status = "accepted_on_nested_train_oof" if accepted else "rejected_on_nested_train_oof"
    return {
        "accepted": accepted, "status": status,
        "checks": {"nested_gate": accepted},
        "fold_manifest": {"outer_folds": []},
        "selection": {"continuous": {"name": "identity"}, "tier30": None},
        "metrics": {"status": status, "accepted": accepted},
        "oof": {
            "patient_ids": np.array(["p"]), "record_ids": np.array(["r"]),
            "starts_seconds": np.array([0.0]), "continuous": np.array([0.0]),
            "p10": np.array([0.0]), "p30": np.array([0.0]), "p90": np.array([0.0]),
        },
        "per_fold": [], "per_patient": [], "continuous_calibration": {"delta": 0.0},
    }


def synthetic_args(tmp_path):
    return argparse.Namespace(
        train_data="unused-train.npz", train_durations="unused-durations.json",
        train_events_csv="unused-events.csv", output_dir=str(tmp_path), random_state=42,
        n_estimators=1, max_depth=1, inference_chunk_rows=16,
    )


class FakeModel:
    def save_model(self, path):
        Path(path).write_bytes(b"fake-model")


def test_rejected_nested_run_saves_diagnostics_but_no_models(tmp_path, monkeypatch):
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda args: {"validated": True})
    monkeypatch.setattr(formal_cli, "run_nested_oof", lambda *args, **kwargs: synthetic_combined(False))
    code = formal_cli.run(synthetic_args(tmp_path))
    assert code == 1
    assert (tmp_path / "nested_oof_metrics.json").exists()
    assert not list(tmp_path.glob("*.ubj"))
    assert json.loads((tmp_path / "run_manifest.json").read_text())["status"] == "rejected_on_nested_train_oof"


def test_accepted_nested_run_trains_models_only_after_gate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(formal_cli, "validate_train_inputs", lambda args: {"validated": True})
    monkeypatch.setattr(formal_cli, "run_nested_oof", lambda *args, **kwargs: synthetic_combined(True))
    monkeypatch.setattr(
        formal_cli, "fit_final_models",
        lambda *args, **kwargs: calls.append("fit") or {
            "tier10_classifier.ubj": FakeModel(),
            "tier30_classifier.ubj": FakeModel(),
            "tier90_classifier.ubj": FakeModel(),
            "direct_burden_regressor.ubj": FakeModel(),
        },
    )
    assert formal_cli.run(synthetic_args(tmp_path)) == 0
    assert calls == ["fit"]
```

- [ ] **Step 4: Implement artifact writing and final retraining gate.**

Write fold manifest before training. Write OOF predictions, selection, metrics, CSVs, calibration, and rejection protocol before returning code 1 on rejection. Call `fit_final_models` only after `all(nested_acceptance_checks.values())`.

- [ ] **Step 5: Implement source/input/environment/model freeze with streaming hashes.**

```python
def stream_fingerprint(path, chunk_bytes=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).resolve().open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return {"path": str(Path(path).resolve()), "size_bytes": Path(path).stat().st_size, "sha256": digest.hexdigest()}
```

Bind all four new library/CLI files, their transitive historical dependencies, train inputs, fold manifest, OOF outputs, selection, metrics, final models, and Python/NumPy/SciPy/scikit-learn/XGBoost versions. Include access audit booleans set to false for dev/eval/historical metrics.

- [ ] **Step 6: Add RED tamper tests for source, input, fold manifest, environment, and model fingerprints.**

Each mutation must make `verify_frozen_protocol(protocol)` fail with the changed group/name. Add a test that patches `Path.read_bytes` to raise while hashing a file larger than 4 MiB.

- [ ] **Step 7: Implement the benchmark CLI and resource JSON.**

The benchmark runs exactly one named outer fold, skips final stability/gates/models, and writes:

```json
{
  "status": "resource_benchmark_only",
  "outer_fold": 0,
  "elapsed_seconds": 0.0,
  "peak_rss_bytes": 0,
  "temporary_bytes": 0,
  "rows_scored": 0,
  "models_fitted": 0,
  "dev_loaded": false,
  "eval_loaded": false
}
```

Use `psutil.Process().memory_info().rss` sampled at component boundaries; if `psutil` is unavailable, fail before training rather than emit an unknown peak.

- [ ] **Step 8: Run CLI/freeze tests and the full repository suite.**

Run:

```powershell
python -m pytest -q tests/test_train_tusz_nested_oof_v16.py
python -m pytest -q
```

Expected: both commands exit 0. Record the actual repository test count.

- [ ] **Step 9: Append Task 6 evidence and request independent whole-code review before any real-data benchmark.**

Review must explicitly approve nested isolation, no-dev/eval CLI, candidate budgets, rejection semantics, freeze completeness, and benchmark safety. Do not commit.

---

### Task 7: One-fold benchmark, formal nested run, and final verification

**Files:**
- No production-code changes unless an independently reviewed benchmark defect requires a scoped fix loop.
- Create during execution: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/task-7-report.md`
- Update: `.superpowers/sdd/2026-08-11-tusz-v16-nested-oof-plan/progress.md`

**Interfaces:**
- Consumes: reviewed v16 code and the three frozen train inputs.
- Produces: resource benchmark evidence, either a formal accepted result with final models or a formal train-only rejection without final models, complete verification report, and no dev/eval access.

- [ ] **Step 1: Verify the benchmark and formal target directories before running.**

Run:

```powershell
$benchmark = 'tmp\tusz_v16_outer0_benchmark_seed42'
$formal = 'results\optimized\tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42'
[pscustomobject]@{
  BenchmarkExists = Test-Path -LiteralPath $benchmark
  FormalExists = Test-Path -LiteralPath $formal
}
```

Expected: both are false. If either exists, inspect and stop; do not delete or overwrite it.

- [ ] **Step 2: Run the one-fold resource benchmark.**

Run:

```powershell
python Seizure_Detection\benchmark_tusz_nested_oof_v16.py `
  --train-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_windows.npz `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --train-events-csv results\optimized\tusz_v2_0_6_integration_audit\tusz_events_train.csv `
  --outer-fold 0 --benchmark-output tmp\tusz_v16_outer0_benchmark_seed42 `
  --random-state 42
```

Expected: exit 0, `status=resource_benchmark_only`, and no dev/eval access. Record elapsed time, peak RSS, temporary bytes, rows, and models.

- [ ] **Step 3: Apply the resource go/no-go gate.**

Compute projected time as `5 * outer_fold_elapsed + final_fit_estimate` and projected temporary storage as the benchmark fold size times five plus 20% margin. Stop and report before formal execution if projected peak RSS exceeds 80% of available RAM or projected temporary storage exceeds 80% of free workspace volume. This gate may change parallelism/chunk size only; it must not change folds, candidates, models, or metrics.

- [ ] **Step 4: Re-run focused tests after any resource-only setting choice.**

Only `inference_chunk_rows` and sequential/parallel outer-fold scheduling may change. Run all v16 tests and record results.

- [ ] **Step 5: Run the formal train-only nested OOF pipeline.**

Run:

```powershell
python Seizure_Detection\train_tusz_nested_oof_v16.py `
  --train-data results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_windows.npz `
  --train-durations results\optimized\tusz_v2_0_6_ceribell8_official\tusz_v2_0_6_train_ceribell8_durations.json `
  --train-events-csv results\optimized\tusz_v2_0_6_integration_audit\tusz_events_train.csv `
  --output-dir results\optimized\tusz_v2_0_6_nested_oof_calibrated_kofw_v16_seed42 `
  --random-state 42
```

Expected terminal outcomes:

- exit 0 and `accepted_on_nested_train_oof`, with four final model files; or
- exit 1 and `rejected_on_nested_train_oof`, with no final model file.

Either is a valid protocol result. Any other status or traceback is an execution failure.

- [ ] **Step 6: Run programmatic formal assertions.**

Assert:

```python
assert manifest["data_access_audit"] == {
    "dev_cli_supported": False,
    "dev_npz_loaded": False,
    "dev_events_loaded": False,
    "eval_cli_supported": False,
    "eval_npz_loaded": False,
    "eval_events_loaded": False,
    "historical_dev_metrics_read": False,
    "historical_eval_metrics_read": False,
}
assert outer_patient_overlap == 0
assert inner_patient_overlap == 0
assert every_train_row_scored_once
assert np.isfinite(all_predictions).all()
assert np.all((all_predictions >= 0) & (all_predictions <= 1))
assert np.all(p10 >= p30) and np.all(p30 >= p90)
assert verify_frozen_protocol(protocol)
assert all_manifest_artifact_hashes_match
assert final_models_exist == (metrics["status"] == "accepted_on_nested_train_oof")
```

Also recompute Wilson, Poisson, bootstrap, per-fold, per-patient, stable-choice, and point gates independently from saved OOF predictions.

- [ ] **Step 7: Run the full repository test suite fresh.**

Run:

```powershell
python -m pytest -q
```

Expected: exit 0. Report the actual count and runtime; do not reuse Task 6 output.

- [ ] **Step 8: Write the formal task report and request final independent review.**

The reviewer must verify source/spec compliance, nested provenance, formal metrics, artifact hashes, rejection/model semantics, no dev/eval access, report accuracy, and residual risks. No P0/P1/P2 issue may remain before closure.

- [ ] **Step 9: Update the ledger and hand off the evidence.**

Report outcome first, distinguish accepted internal evidence from external validation, link formal metrics/protocol/report, disclose runtime/resource results, and state that no commit was created.

---

## Plan Self-Review Checklist

- Every specification section is covered: scope/inputs in Tasks 4–7; folds/statistics in Task 1; continuous in Task 2/5; tier sampling/state in Task 3/5; nested stack in Task 4/5; CLI/freeze/failure in Task 6; resource/formal verification in Task 7.
- Function names used by later tasks exactly match the interfaces declared by earlier tasks.
- The only formal candidate counts are 2 continuous, 2 tier samplers, and 27 tier30 state configurations.
- No step permits dev/eval access, adaptive seed search, second-round grids, model replacement, or threshold relaxation.
- All implementation tasks contain explicit RED tests, expected failure, minimal production behavior, GREEN commands, SDD reporting, and independent review gates.
- No Git commit step remains because the user-authorized current workspace explicitly uses a no-commit workflow.
