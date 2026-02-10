import unittest

import numpy as np

from flashvideosynchronization import (
    LaserVideoSynchronization,
    _pick_laser_marker_frames_consensus,
)


class TestLaserMarkerConsensus(unittest.TestCase):
    def test_consensus_picks_common_event_not_false_peak(self):
        # 三路相机看到了两次真实激光脉冲（A、B），同时也存在强误检峰。
        # 共识挑选器应当：
        #   - 估计出正确的 offsets
        #   - 选到真实脉冲（A）对应的标记帧，而不是误检峰
        candidates = {
            0: [
                {"frame": 1, "t_ms": 150.0, "diff": 100.0},  # 误检峰
                {"frame": 10, "t_ms": 1000.0, "diff": 10.0},  # A
                {"frame": 20, "t_ms": 2000.0, "diff": 9.0},  # B
            ],
            1: [
                {"frame": 15, "t_ms": 1500.0, "diff": 8.0},  # A（offset +500ms）
                {"frame": 25, "t_ms": 2500.0, "diff": 1.0},  # B
                {"frame": 99, "t_ms": 9990.0, "diff": 50.0},  # 误检峰
            ],
            2: [
                {"frame": 60, "t_ms": 6000.0, "diff": 80.0},  # 误检峰
                {"frame": 1, "t_ms": 0.0, "diff": 7.0},  # A（offset -1000ms）
                {"frame": 11, "t_ms": 1000.0, "diff": 6.0},  # B
            ],
        }

        frames, meta = _pick_laser_marker_frames_consensus(candidates, [0, 1, 2], base_cam=0)
        self.assertIsNotNone(frames)
        self.assertEqual(int(frames[0]), 10)
        self.assertEqual(int(frames[1]), 15)
        self.assertEqual(int(frames[2]), 1)

        self.assertEqual(str(meta.get("mode")), "consensus")
        self.assertGreaterEqual(int(meta.get("n_full_matches") or 0), 2)

        offsets = meta.get("offsets") or {}
        self.assertAlmostEqual(float(offsets.get(0, 0.0)), 0.0, places=6)
        self.assertAlmostEqual(float(offsets.get(1, 0.0)), 500.0, places=6)
        self.assertAlmostEqual(float(offsets.get(2, 0.0)), -1000.0, places=6)

    def test_multi_marker_linear_fit_estimates_shift_and_drift(self):
        # 基准时间满足：base_time ~= drift * cam_time + shift
        t_base = np.array([1000.0, 2000.0, 3000.0, 4000.0])
        drift = 1.01
        shift = 123.0
        t_cam = (t_base - shift) / drift

        sync = LaserVideoSynchronization()
        sync.synchronize_by_frame_marker_events_linear(
            [0, 1],
            {0: t_base, 1: t_cam},
            base_cam=0,
        )

        m = sync.model
        self.assertIn(0, m)
        self.assertIn(1, m)
        self.assertAlmostEqual(float(m[1]["drift"]), drift, places=6)
        self.assertAlmostEqual(float(m[1]["shift"]), shift, places=6)


if __name__ == "__main__":
    unittest.main()
