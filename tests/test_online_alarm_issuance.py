import unittest

from Seizure_Detection.evaluate_online_alarm_issuance import (
    _validate_supported_config,
    correct_alarm_issuance_times,
)
from Seizure_Detection.optimized_pipeline.postprocessing import AlarmConfig, Interval


class OnlineAlarmIssuanceTests(unittest.TestCase):
    def test_shifts_to_feature_availability_and_crops_record_end(self):
        corrected = correct_alarm_issuance_times(
            [Interval("p::r", 2.0, 9.0), Interval("p::r", 9.0, 10.0)],
            {"p::r": 10.0},
            window_seconds=2.0,
        )
        self.assertEqual(corrected, [Interval("p::r", 4.0, 10.0)])

    def test_drops_alarm_with_no_time_remaining_after_issuance_shift(self):
        corrected = correct_alarm_issuance_times(
            [Interval("p::r", 9.0, 10.0)], {"p::r": 10.0}, window_seconds=1.0
        )
        self.assertEqual(corrected, [])

    def test_rejects_configuration_requiring_future_merging_or_confirmation(self):
        with self.assertRaisesRegex(ValueError, "strict issuance correction"):
            _validate_supported_config(
                AlarmConfig(min_alarm_seconds=2.0, merge_gap_seconds=0.0), 1.0
            )
        with self.assertRaisesRegex(ValueError, "strict issuance correction"):
            _validate_supported_config(
                AlarmConfig(min_alarm_seconds=1.0, merge_gap_seconds=1.0), 1.0
            )
        with self.assertRaisesRegex(ValueError, "strict issuance correction"):
            _validate_supported_config(
                AlarmConfig(min_alarm_seconds=1.0, merge_gap_seconds=0.0), 0.5
            )

    def test_accepts_the_current_one_second_configuration(self):
        _validate_supported_config(
            AlarmConfig(min_alarm_seconds=1.0, merge_gap_seconds=0.0), 1.0
        )


if __name__ == "__main__":
    unittest.main()
