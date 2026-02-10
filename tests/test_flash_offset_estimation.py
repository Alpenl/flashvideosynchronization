import unittest

import numpy as np

from flashvideosynchronization import (
    FlashVideoSynchronization,
    _estimate_offsets_from_event_matches,
)


def _make_events(times_ms):
    times_ms = np.asarray(times_ms, dtype=float)
    n = int(len(times_ms))
    ev = np.zeros(
        n,
        dtype=[
            ("frame", int),
            ("position_px", float),
            ("frame_time", float),
            ("positive", bool),
        ],
    )
    ev["frame"] = np.arange(n, dtype=int)
    ev["position_px"] = 0.0
    ev["frame_time"] = times_ms
    ev["positive"] = True
    return ev


class TestFlashOffsetEstimation(unittest.TestCase):
    def test_estimate_offsets_handles_missing_early_events(self):
        # 基准相机看到了全部事件；cam2 漏掉了早期事件（真实拍摄里很常见）
        base = [1000, 2000, 3000, 4000, 5000]
        cam1 = [t + 500 for t in base]  # cam1 时钟相对基准为 +500ms
        cam2_full = [t - 1000 for t in base]  # cam2 时钟相对基准为 -1000ms
        cam2 = cam2_full[2:]  # 丢掉早期事件

        sync = FlashVideoSynchronization()
        sync.events = {0: _make_events(base), 1: _make_events(cam1), 2: _make_events(cam2)}

        offsets, score = _estimate_offsets_from_event_matches(
            sync,
            [0, 1, 2],
            base_cam=0,
            bin_ms=20.0,
            top_k=50,
            max_base_pos=100,
            max_cam_pos=100,
            beam_width=50,
            require_same_sign=True,
        )

        self.assertIsNotNone(offsets)
        self.assertEqual(float(offsets[0]), 0.0)
        self.assertAlmostEqual(float(offsets[1]), 500.0, places=3)
        self.assertAlmostEqual(float(offsets[2]), -1000.0, places=3)
        self.assertGreaterEqual(int(score), 3)


if __name__ == "__main__":
    unittest.main()
