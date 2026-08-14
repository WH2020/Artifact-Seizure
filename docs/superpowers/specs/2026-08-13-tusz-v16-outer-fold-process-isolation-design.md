# TUSZ v16 Outer-Fold Process Isolation Design

## Problem and evidence

The seed-42 train-only formal retry was stopped by the resource guard after 49.3 minutes. Available physical RAM fell from 7.77 GiB before training to 0.32 GiB, while the Python process private allocation reached 13.86 GiB. The first outer-fold phase peaked near 7–8 GiB; the following phase accumulated to 13.86 GiB. `stderr` remained empty and CPU time continued increasing, so the stop was a resource-protection action rather than an algorithm exception.

The current formal entry point executes all five outer folds in one Python process and retains every `OuterFoldResult` until the final combine step. Each result also retains row-level audit lists. XGBoost/native allocator retention and retained Python audit objects are both plausible contributors. The externally established fact is cross-fold accumulation; the exact allocator share is not yet proven and is not required for the isolation fix.

## Goal

Bound peak RAM to one outer fold by running folds sequentially in fresh child processes and transporting only validated compact results. Preserve the frozen seed-42 algorithm, patient folds, model parameters, candidate grid, acceptance gates, train-only data boundary, output registry, and terminal accepted/rejected semantics.

## Non-goals

- Do not change model features, labels, sampling rules, hyperparameters, thresholds, or notification state.
- Do not access TUSZ dev/eval or historical evaluation metrics.
- Do not weaken patient/record/source provenance checks.
- Do not use pickle or permit object-dtype NumPy arrays.
- Do not resume from or publish partial fold outputs as a formal result.

## Architecture

### Formal parent

The formal CLI remains the only public entry point. It validates source/input fingerprints without loading arrays, launches one private prepare worker to perform full input validation and atomically return a signed patient fold manifest, then starts exactly five workers sequentially for folds 0 through 4. The prepare worker exits before fold 0 starts, so the parent never shares a resident full feature matrix with a worker. The parent does not load the next worker until the previous worker has exited and its transaction has passed validation.

The parent records the command, input/source fingerprints, worker exit status, resource peaks, and transaction hashes. Any worker failure produces the existing fail-closed rejected terminal state and no model artifacts.

### Outer-fold worker

A private prepare mode receives canonical train input paths, the registered staging directory, seed 42, and frozen model parameters. It calls the existing full train-input validator, writes the signed manifest transaction, releases all input objects, and exits. A separate private fold-worker mode receives the same paths plus fold number and expected manifest/input tokens. It revalidates train-only inputs, asserts the locally rebuilt manifest and input fingerprints match the prepare transaction, runs one `run_outer_fold`, validates its full row-level provenance while those objects are still local, compacts the audits, writes a transaction, and exits.

Worker output consists of:

- `fold_<n>.npz`: fixed non-object arrays for source index, patient ID, record ID, start time, four probabilities, and score count.
- `fold_<n>.json`: selections, held/selection patients, per-patient metrics, exactly 29 compact audit rows, input/manifest fingerprints, fold number, and worker peak RSS.
- `fold_<n>.complete.json`: written last, containing SHA-256 and byte length for both payload files.

Temporary files use sibling `.tmp` names and are replaced only after flushing and closing. A transaction is accepted only after the worker exits with code 0 and the completion marker matches both payloads.

### Compact provenance

Before transport, each raw audit is checked against the fold's source-index-to-patient/record registry. Raw row lists are replaced by:

- unique training/scored patient lists;
- unique training/scored record lists;
- source index count and SHA-256 over sorted canonical decimal indices;
- component-specific frozen fields.

The parent merges all identity arrays first, proves each source row is scored exactly once and each patient belongs to one held fold, then recomputes the audit patient/record/digest relationships. Mixed raw/compact audit schemas, missing components, incorrect multiplicity, or any hash mismatch are rejected.

### Final combine and model fit

The parent combines the five compact transactions without reconstructing raw audit lists. The combined structure remains compatible with diagnostic writing and frozen-protocol verification. If all acceptance gates pass, the parent reloads train inputs once for final model fitting, publishes the four models transactionally, releases the data, and writes the terminal frozen protocol.

## Resource monitoring

Each worker measures its own RSS for the entire lifetime. The parent records its own RSS and takes the maximum of parent and sequential worker peaks as the formal run peak. Worker resource sampling failures are fatal. The two-fold resource benchmark must demonstrate:

- folds 0 and 1 both complete with identical protocol parameters;
- no dev/eval/history access;
- no parent residual growth greater than 512 MiB between completed folds;
- minimum available physical RAM remains at least 1.0 GiB;
- no worker exceeds 9.0 GiB RSS;
- all transaction hashes and compact audit checks pass.

Formal five-fold execution is forbidden until this gate passes.

## Failure handling

- A nonzero worker exit, timeout, malformed payload, duplicate fold, unexpected file, object array, oversized archive/member, fingerprint drift, or resource-monitor failure rejects the run.
- Primary, worker-shutdown, monitor-stop, and cleanup failures are preserved in primary-first order; a single failure is raised directly and multiple failures use an exception group.
- `.outer-fold-staging` is never treated as a formal artifact and is removed only after its exact resolved path is verified inside the registered formal output directory.
- Accepted runs contain four models; rejected runs contain none.

## Verification

1. TDD unit tests for transaction schema, safe loading, tamper rejection, exact audit multiplicity, child failure propagation, and cleanup.
2. Subprocess integration tests proving direct-script worker execution and that a completed worker process no longer contributes RSS.
3. Existing focused, nine-file, and full regression suites plus `py_compile`.
4. Actual train-only two-fold resource benchmark with the gates above.
5. Only after gate approval, the registered seed-42 five-fold formal run and independent programmatic terminal verification.

## Rollback

The original in-process `run_nested_oof` remains available to unit tests and benchmark comparisons but is not called by the formal seed-42 path. Reverting the formal orchestrator and private worker transport restores the previous execution behavior without changing model code or historical outputs.
