import unittest

import numpy as np

from flashvideosynchronization import LaserVideoSynchronization


class TestLaserLinearSync(unittest.TestCase):
    def test_drift_and_shift_from_timestamps(self):
        sync = LaserVideoSynchronization()

        # Base camera has slightly longer frame interval than cam 1.
        ts0 = np.arange(0, 300, dtype=float) * 33.333
        ts1 = np.arange(0, 300, dtype=float) * 33.383

        offsets = {0: 1000.0, 1: 900.0}
        sync.synchronize_by_frame_marker_linear([0, 1], offsets, {0: ts0, 1: ts1}, base_cam=0)

        expected_drift = float(np.median(np.diff(ts0)) / np.median(np.diff(ts1)))
        expected_shift = float(offsets[0] - offsets[1] * expected_drift)

        self.assertAlmostEqual(sync.model[1]["drift"], expected_drift, places=6)
        self.assertAlmostEqual(sync.model[1]["shift"], expected_shift, places=4)
        self.assertEqual(sync.model[1]["time_per_row"], 0.0)


if __name__ == "__main__":
    unittest.main()

