import unittest

import numpy as np

from flashvideosynchronization import (
    extract_laser_features_from_source,
    laser_mask_dominance_from_bgr,
    laser_mask_from_bgr,
)


class _DummySource:
    def __init__(self, frames):
        self._frames = list(frames)
        self._idx = 0
        self.frame_count = len(self._frames)
        self.color_conversion_from_bgr = None

    def seek(self, frame_start):
        self._idx = int(frame_start)

    def get_next_image(self):
        if self._idx >= len(self._frames):
            raise IOError("end of stream")
        img = self._frames[self._idx]
        self._idx += 1
        return img


class TestLaserMask(unittest.TestCase):
    def test_green_pixel_is_detected(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[5, 5] = (0, 255, 0)  # BGR 绿色
        mask = laser_mask_from_bgr(img, laser_color="green")
        self.assertEqual(int(mask.sum()), 1)

    def test_red_pixel_is_detected(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[1, 2] = (0, 0, 255)  # BGR 红色
        mask = laser_mask_from_bgr(img, laser_color="red")
        self.assertEqual(int(mask.sum()), 1)

    def test_auto_accepts_other_hues(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[3, 4] = (255, 0, 0)  # BGR 蓝色：auto 模式只要亮且饱和就会被接受
        mask = laser_mask_from_bgr(img, laser_color="auto", hsv_s_min=10, hsv_v_min=10)
        self.assertEqual(int(mask.sum()), 1)

    def test_invalid_color_raises(self):
        img = np.zeros((2, 2, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            _ = laser_mask_from_bgr(img, laser_color="purple")

    def test_dominance_auto_detects_red_or_green_not_all_pixels(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        img[1, 2] = (0, 0, 255)  # 红
        img[3, 4] = (0, 255, 0)  # 绿
        mask = laser_mask_dominance_from_bgr(img, laser_color="auto", channel_min=200, dominance_delta=60)
        self.assertEqual(int(mask.sum()), 2)

        # 回归保护：dominance 的 auto 模式不能退化成全 True 掩码
        img2 = np.zeros((10, 10, 3), dtype=np.uint8)
        mask2 = laser_mask_dominance_from_bgr(img2, laser_color="auto", channel_min=200, dominance_delta=60)
        self.assertEqual(int(mask2.sum()), 0)


class TestLaserFeatureExtraction(unittest.TestCase):
    def test_row_count_feature(self):
        h, w = 6, 8
        img_off = np.zeros((h, w, 3), dtype=np.uint8)

        img_on = img_off.copy()
        # 在第 2..4 行造一条全宽的亮绿色条纹
        img_on[2:5, :, :] = (0, 255, 0)

        src = _DummySource([img_off, img_on])
        feats = extract_laser_features_from_source(
            src,
            frame_start=0,
            frame_end=2,
            config={
                "laser_color": "green",
                "mask_method": "dominance",
                "dominance_min": 160,
                "dominance_delta": 60,
            },
        )

        self.assertEqual(feats.shape, (h, 2))
        self.assertTrue(np.all(feats[:, 0] == 0))
        self.assertTrue(np.all(feats[2:5, 1] == w))
        self.assertTrue(np.all(feats[:2, 1] == 0))
        self.assertTrue(np.all(feats[5:, 1] == 0))


if __name__ == "__main__":
    unittest.main()
