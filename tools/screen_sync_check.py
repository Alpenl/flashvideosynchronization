#!/usr/bin/env python3
"""
拼接（hstack）视频的快速“同步是否离谱”检查工具。

对拼接后的多面板视频抽样若干帧：
  - 将画面按等宽切成 N 个面板
  - 对每个面板用边缘/轮廓启发式检测一个“像手机屏幕”的矩形 ROI
  - 裁剪 ROI 并计算面板间的归一化相关性（normalized correlation）

这不是严谨的同步误差度量，但非常适合快速发现 >1s 这类明显不同步（比如屏幕内容不同）。
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class _Roi:
    x: int
    y: int
    w: int
    h: int


def _split_hstack(frame_bgr: np.ndarray, n_panels: int) -> List[np.ndarray]:
    h, w = frame_bgr.shape[:2]
    pw = w // max(1, int(n_panels))
    panels: List[np.ndarray] = []
    for i in range(int(n_panels)):
        x0 = i * pw
        x1 = (i + 1) * pw if i < int(n_panels) - 1 else w
        panels.append(frame_bgr[:, x0:x1].copy())
    return panels


def _clamp_roi(roi: _Roi, w: int, h: int) -> _Roi:
    x = max(0, min(int(roi.x), max(0, w - 1)))
    y = max(0, min(int(roi.y), max(0, h - 1)))
    ww = max(1, min(int(roi.w), w - x))
    hh = max(1, min(int(roi.h), h - y))
    return _Roi(x=x, y=y, w=ww, h=hh)


def _pad_roi(roi: _Roi, pad: int, w: int, h: int) -> _Roi:
    return _clamp_roi(
        _Roi(x=roi.x - pad, y=roi.y - pad, w=roi.w + 2 * pad, h=roi.h + 2 * pad),
        w=w,
        h=h,
    )


def _detect_screen_roi(panel_bgr: np.ndarray) -> Optional[_Roi]:
    """
    检测一个“可能是手机屏幕”的矩形 ROI（启发式）。

    思路：
      - Canny 边缘 -> 轮廓
      - 选择面积较大、矩形度较高、且更靠近中心的候选
    """
    h, w = panel_bgr.shape[:2]
    panel_area = float(h * w)
    if panel_area <= 0:
        return None

    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, None, iterations=1)

    contours, _hier = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None  # (score, roi)
    cx0, cy0 = w / 2.0, h / 2.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < panel_area * 0.02:
            continue
        if area > panel_area * 0.95:
            continue

        peri = float(cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        x, y, bw, bh = cv2.boundingRect(approx)
        if bw <= 0 or bh <= 0:
            continue

        bbox_area = float(bw * bh)
        extent = area / (bbox_area + 1e-9)
        aspect = float(bw) / float(bh)

        # 支持横屏/竖屏，但排除极端细长形状
        if not (0.25 <= aspect <= 4.0):
            continue
        if extent < 0.25:
            continue

        # 更偏好靠近中心的矩形
        cx, cy = x + bw / 2.0, y + bh / 2.0
        center_dist = ((cx - cx0) ** 2 + (cy - cy0) ** 2) ** 0.5
        center_penalty = center_dist / max(1.0, (w + h) / 2.0)

        score = area * extent * (1.0 - 0.6 * center_penalty)
        if best is None or score > best[0]:
            best = (score, _Roi(x=x, y=y, w=bw, h=bh))

    return best[1] if best else None


def _norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = a - float(a.mean())
    b = b - float(b.mean())
    sa = float(a.std()) + 1e-6
    sb = float(b.std()) + 1e-6
    a = a / sa
    b = b / sb
    return float(np.mean(a * b))


def _frame_indices(frame_count: int, n_samples: int, start_skip: int) -> List[int]:
    if frame_count <= 0:
        return []
    start = min(int(start_skip), frame_count - 1)
    end = frame_count - 1
    if n_samples <= 1 or end <= start:
        return [start]
    idxs = np.linspace(start, end, num=int(n_samples), dtype=int)
    return sorted(set(int(i) for i in idxs))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="通过比较拼接视频中检测到的手机屏幕裁剪区域，粗略估计同步质量。"
    )
    ap.add_argument("stitched_video", help="stitched mp4 (N-panel hstack)")
    ap.add_argument("--out-dir", default="tmp/screen_sync_check", help="directory for debug PNGs")
    ap.add_argument("--samples", type=int, default=8, help="number of frames to sample")
    ap.add_argument("--start-skip", type=int, default=30, help="skip this many initial frames")
    ap.add_argument("--panel-count", type=int, default=3, help="number of panels in stitched video (default: 3)")
    ap.add_argument("--pad", type=int, default=10, help="padding (px) around detected ROI before cropping")
    ap.add_argument("--crop-size", type=int, default=240, help="crop resize size (square) before correlation")
    ap.add_argument(
        "--fail-below",
        type=float,
        default=None,
        help="若平均相关性低于阈值则以退出码 2 退出（便于脚本化）",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.stitched_video)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {args.stitched_video}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = _frame_indices(frame_count, int(args.samples), int(args.start_skip))
    if not idxs:
        raise SystemExit("No frames to sample (frame_count=0?)")

    all_scores: List[float] = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            print(f"frame {fi}: 读取失败")
            continue

        panels = _split_hstack(frame, n_panels=int(args.panel_count))
        rois: List[Optional[_Roi]] = []
        crops: List[Optional[np.ndarray]] = []

        for p in panels:
            roi = _detect_screen_roi(p)
            if roi is None:
                rois.append(None)
                crops.append(None)
                continue
            roi = _pad_roi(roi, int(args.pad), w=p.shape[1], h=p.shape[0])
            rois.append(roi)
            crop = p[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w]
            crops.append(crop)

        dbg = frame.copy()
        pw = dbg.shape[1] // int(args.panel_count)
        for i, roi in enumerate(rois):
            if roi is None:
                continue
            x0 = i * pw + roi.x
            y0 = roi.y
            x1 = x0 + roi.w
            y1 = y0 + roi.h
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 255, 0), 2)

        out_frame = os.path.join(args.out_dir, f"frame_{fi:04d}.png")
        cv2.imwrite(out_frame, dbg)

        for i, crop in enumerate(crops):
            if crop is None:
                continue
            out_crop = os.path.join(args.out_dir, f"frame_{fi:04d}_p{i}_crop.png")
            cv2.imwrite(out_crop, crop)

        if any(c is None for c in crops):
            print(f"frame {fi}: ROI 检测失败（已保存 {out_frame}）")
            continue

        # 将裁剪区域缩放到同一尺寸后再算相关性
        gs: List[np.ndarray] = []
        for c in crops:
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(
                g,
                (int(args.crop_size), int(args.crop_size)),
                interpolation=cv2.INTER_AREA,
            )
            gs.append(g)

        pair_scores: List[float] = []
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                pair_scores.append(_norm_corr(gs[i], gs[j]))

        score = float(np.mean(pair_scores)) if pair_scores else float("nan")
        all_scores.append(score)
        print(f"frame {fi}: corr avg={score:.3f}  saved {out_frame}")

    cap.release()

    if all_scores:
        mean_corr = float(np.mean(all_scores))
        print(f"\nmean_corr={mean_corr:.3f}  n_scored={len(all_scores)}/{len(idxs)}")
        if args.fail_below is not None and mean_corr < float(args.fail_below):
            raise SystemExit(2)
    else:
        print("\n没有任何帧成功计算分数（所有抽样帧都 ROI 检测失败）。")


if __name__ == "__main__":
    main()
