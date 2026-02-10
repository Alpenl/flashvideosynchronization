import unittest

import numpy as np

from flashvideosynchronization import _screen_signal_to_events


class TestScreenMarkerDetection(unittest.TestCase):
    def test_detect_edges_on_clean_pattern(self):
        # 复用 data/vid/red_screen_multistep_sync_v1 的段长度（单位：帧）
        lengths = [150, 31, 17, 43, 23, 37, 19, 53, 29, 210]
        colors = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]  # 0=白，1=红

        score = np.concatenate(
            [
                np.full(int(n), 0.01 if c == 0 else 0.80, dtype=float)
                for n, c in zip(lengths, colors)
            ]
        )
        ts = np.arange(len(score), dtype=float) * (1000.0 / 30.0)

        config = {
            "smooth_window": 1,
            "min_state_run": 2,
            "init_frames": 30,
            "hyst_min": 0.02,
            "hyst_ratio": 0.1,
        }
        events, meta = _screen_signal_to_events(score, ts, config, return_meta=True)

        expected_frames = [150, 181, 198, 241, 264, 301, 320, 373, 402]
        self.assertEqual(events["frame"].tolist(), expected_frames)
        self.assertEqual(
            events["positive"].tolist(),
            [True, False, True, False, True, False, True, False, True],
        )
        self.assertGreater(float(meta.get("sep", 0.0)), 0.2)

    def test_spike_noise_does_not_create_false_edges(self):
        lengths = [150, 31, 17, 43, 23, 37, 19, 53, 29, 210]
        colors = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        score = np.concatenate(
            [
                np.full(int(n), 0.01 if c == 0 else 0.80, dtype=float)
                for n, c in zip(lengths, colors)
            ]
        )

        # 在白屏段里插入少量尖峰（不足 min_state_run 的连续长度），应被忽略
        white_spikes = [10, 30, 60, 100]  # 都落在第一个白段
        for i in white_spikes:
            score[i] = 0.95
            score[i + 1] = 0.95  # 仅 2 帧连续尖峰

        ts = np.arange(len(score), dtype=float) * (1000.0 / 30.0)
        config = {
            "smooth_window": 1,
            "min_state_run": 3,
            "init_frames": 30,
            "hyst_min": 0.02,
            "hyst_ratio": 0.1,
        }
        events = _screen_signal_to_events(score, ts, config)

        expected_frames = [150, 181, 198, 241, 264, 301, 320, 373, 402]
        self.assertEqual(events["frame"].tolist(), expected_frames)


if __name__ == "__main__":
    unittest.main()

