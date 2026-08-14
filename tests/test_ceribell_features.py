import unittest

import numpy as np

from Seizure_Detection.optimized_pipeline import (
    CERIBELL_FEATURE_SCHEMA_ID,
    extract_ceribell_features,
)
from Seizure_Detection.optimized_pipeline.features import (
    CERIBELL_CHANNEL_COUNT,
    CERIBELL_FEATURE_COUNT,
    FEATURE_SCHEMA_ID,
    _channel_features,
    extract_robust_features,
)


class CeribellFeatureTests(unittest.TestCase):
    def test_ceribell_features_are_80_dimensional_and_finite(self):
        sampling_rate_hz = 256
        time = np.arange(sampling_rate_hz * 2) / sampling_rate_hz
        data = np.column_stack(
            [np.sin(2 * np.pi * frequency * time) for frequency in range(1, 9)]
        )

        features = extract_ceribell_features(data, sampling_rate_hz)

        self.assertEqual(CERIBELL_FEATURE_SCHEMA_ID, "ceribell8_robust80_v1")
        self.assertEqual(CERIBELL_CHANNEL_COUNT, 8)
        self.assertEqual(CERIBELL_FEATURE_COUNT, 80)
        self.assertEqual(features.shape, (2, 80))
        self.assertTrue(np.isfinite(features).all())

    def test_ceribell_features_preserve_input_channel_and_feature_order(self):
        sampling_rate_hz = 256
        time = np.arange(sampling_rate_hz) / sampling_rate_hz
        data = np.column_stack(
            [
                amplitude * np.sin(2 * np.pi * frequency * time)
                for amplitude, frequency in zip(range(1, 9), range(2, 10))
            ]
        )

        actual = extract_ceribell_features(data, sampling_rate_hz)
        expected = np.concatenate(
            [_channel_features(data[:, channel], sampling_rate_hz) for channel in range(8)]
        )

        np.testing.assert_allclose(actual[0], expected, rtol=1e-12, atol=1e-12)

    def test_four_channel_api_remains_40_dimensional(self):
        data = np.arange(256 * 4, dtype=float).reshape(256, 4)

        features = extract_robust_features(data, 256)

        self.assertEqual(FEATURE_SCHEMA_ID, "temporal4_robust40_v1")
        self.assertEqual(features.shape, (1, 40))

    def test_ceribell_features_reject_non_eight_channel_data(self):
        for channel_count in (4, 7, 9):
            with self.subTest(channel_count=channel_count):
                data = np.zeros((256, channel_count))
                with self.assertRaisesRegex(ValueError, "samples, 8"):
                    extract_ceribell_features(data, 256)


if __name__ == "__main__":
    unittest.main()
