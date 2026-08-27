from pathlib import Path
import tempfile
import unittest

import numpy as np

from Seizure_Detection.optimized_pipeline.convnext1d_end_to_end_signal_cache_v2 import (
    AuthenticatedEDFFallbackCache,
)


class EndToEndSignalCacheV2Tests(unittest.TestCase):
    def _record(self):
        return {
            "record_code": 7,
            "patient_id": "tusz::patient",
            "record_id": "session::record.edf",
            "windows": 4,
            "duration_seconds": 4.0,
        }

    def test_cache_is_atomic_reusable_and_binds_identity(self) -> None:
        calls = []

        def reader(record):
            calls.append(int(record["record_code"]))
            return np.arange(8 * 200, dtype=np.float32).reshape(8, 200), {
                "lead_mask": [1, 1, 1, 0, 1, 1, 1, 1],
                "edf_sha256": "a" * 64,
            }

        with tempfile.TemporaryDirectory() as temp:
            first = AuthenticatedEDFFallbackCache(Path(temp), reader)
            signal, metadata = first.read(self._record())
            self.assertEqual(calls, [7])
            self.assertEqual(signal.shape, (8, 200))
            self.assertEqual(metadata["lead_mask"], [1, 1, 1, 0, 1, 1, 1, 1])
            self.assertEqual(first.cache_misses, 1)
            self.assertEqual(first.cache_hits, 0)
            bundles = list((Path(temp) / "records").glob("*.npz"))
            self.assertEqual(len(bundles), 1)
            self.assertFalse(list((Path(temp) / "records").glob("*.tmp-*")))

            def forbidden(_record):
                raise AssertionError("authenticated EDF must not be reread")

            second = AuthenticatedEDFFallbackCache(Path(temp), forbidden)
            cached, cached_metadata = second.read(self._record())
            np.testing.assert_array_equal(cached, signal)
            self.assertEqual(cached_metadata["edf_sha256"], "a" * 64)
            self.assertEqual(second.cache_hits, 1)
            self.assertEqual(second.cache_misses, 0)

            wrong = dict(self._record(), record_id="other.edf")
            with self.assertRaisesRegex(ValueError, "identity"):
                second.read(wrong)

    def test_corrupt_cache_is_rejected_without_fallback_or_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            records = root / "records"
            records.mkdir(parents=True)
            path = records / "record-00007.npz"
            path.write_bytes(b"not a valid npz")
            before = path.read_bytes()
            calls = []

            def reader(_record):
                calls.append(1)
                raise AssertionError("corrupt cache must not be silently replaced")

            cache = AuthenticatedEDFFallbackCache(root, reader)
            with self.assertRaisesRegex(ValueError, "invalid or corrupt"):
                cache.read(self._record())
            self.assertEqual(calls, [])
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
