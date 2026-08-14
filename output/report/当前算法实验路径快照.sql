-- Portable report provenance snapshot.
-- The project evidence is file-based rather than warehouse-based. This query
-- records the quantitative facts embedded in the portable report; the exact
-- originating file paths and interpretation caveats are listed in
-- output/report/当前算法实验路径证据摘要.md.

WITH metric_facts(dataset, metric, value, unit, evidence_type) AS (
    SELECT * FROM (VALUES
        ('CHB-MIT', 'optimized_event_sensitivity', 0.928571, 'ratio', 'experiment'),
        ('CHB-MIT', 'optimized_false_per_hour', 10.9878, 'events/hour', 'experiment'),
        ('TUSZ baseline80', 'eval_event_sensitivity', 0.750000, 'ratio', 'experiment'),
        ('TUSZ baseline80', 'eval_false_per_hour', 16.8555, 'events/hour', 'experiment'),
        ('TUSZ v15', 'train_oof_tier30_sensitivity', 0.066852, 'ratio', 'experiment'),
        ('TUSZ v15', 'train_oof_tier30_false_per_hour', 0.637986, 'events/hour', 'experiment'),
        ('TUSZ v16', 'one_outer_fold_peak_rss', 4.55, 'GiB', 'measured'),
        ('TUSZ v16', 'fits_per_outer_fold', 42, 'count', 'protocol'),
        ('TUSZ v16', 'registered_train_npz_uncompressed', 1.74, 'GiB', 'file_metadata'),
        ('TUSZ v16', 'two_fold_start_gate', 7.00, 'GiB', 'preregistered_gate'),
        ('TUSZ v16', 'worker_peak_gate', 9.00, 'GiB', 'preregistered_gate'),
        ('TUSZ 460D', 'feature_matrix', 5.62, 'GiB', 'estimate'),
        ('TUSZ 460D', 'base_dataset', 6.38, 'GiB', 'estimate'),
        ('TUSZ 460D', 'worker_peak_low', 14.00, 'GiB', 'estimate'),
        ('TUSZ 460D', 'worker_peak_high', 20.00, 'GiB', 'estimate')
    ) AS v(dataset, metric, value, unit, evidence_type)
)
SELECT dataset, metric, value, unit, evidence_type
FROM metric_facts;
