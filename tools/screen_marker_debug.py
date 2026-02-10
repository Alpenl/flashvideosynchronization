#!/usr/bin/env python3
"""
screen marker（手机红/白跳变屏幕）可视化调试脚本。

目标：
  - 帮你确认：ROI 是否检测正确、红色信号是否“红白分离”、边沿是否检出/漏检
  - 当多路视频一起输入时：估计粗略 offsets，并把边沿对齐后画出来，快速判断同步是否靠谱

输出（默认 tmp/screen_marker_debug）：
  - <out_dir>/<video_basename>/
      - roi_overlay.png         在代表帧上画 ROI
      - signal.png              红色占比信号 + 阈值 + 边沿
      - frames/edge_*/f*.png    每个边沿前后若干帧（便于肉眼核对）
  - <out_dir>/aligned_edges.png 多路对齐后的边沿时间散点图（>=2 路时）
  - <out_dir>/report.json       结构化报告（ROI/阈值/边沿/offsets）
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

import imagesource
from flashvideosynchronization import (
    ScreenVideoSynchronization,
    _estimate_offsets_from_event_matches,
    _screen_signal_to_events,
    extract_screen_marker_score,
)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _parse_roi_xywh(s: str | None):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi 格式必须是 x,y,w,h（四个整数）")
    return tuple(int(p) for p in parts)


def _read_frame(cap: cv2.VideoCapture, fi: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _draw_roi(frame_bgr: np.ndarray, roi_xywh) -> np.ndarray:
    if frame_bgr is None or roi_xywh is None:
        return frame_bgr
    x, y, w, h = (int(roi_xywh[0]), int(roi_xywh[1]), int(roi_xywh[2]), int(roi_xywh[3]))
    out = frame_bgr.copy()
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return out


def _save_signal_plot(out_png: Path, ts_ms: np.ndarray, meta: dict, events) -> None:
    t = (ts_ms.astype(float) - float(ts_ms[0])) / 1000.0
    score_raw = np.asarray(meta.get("score_raw", []), dtype=float)
    score_s = np.asarray(meta.get("score_smooth", []), dtype=float)
    low = float(meta.get("low", 0.0))
    high = float(meta.get("high", 0.0))

    plt.figure(figsize=(12, 4))
    if len(score_raw) == len(t):
        plt.plot(t, score_raw, color="#999999", linewidth=1.0, label="raw")
    if len(score_s) == len(t):
        plt.plot(t, score_s, color="#1f77b4", linewidth=1.5, label="smooth")
    plt.axhline(low, color="#ff7f0e", linestyle="--", linewidth=1.0, label="low/high")
    plt.axhline(high, color="#ff7f0e", linestyle="--", linewidth=1.0)

    for e in events:
        fi = int(e["frame"])
        if fi < 0 or fi >= len(t):
            continue
        color = "red" if bool(e["positive"]) else "blue"
        plt.axvline(t[fi], color=color, alpha=0.7, linewidth=1.2)

    plt.ylim(-0.02, 1.02)
    # 说明：很多环境默认字体不包含中文；这里用 ASCII 文本，避免图片里变成方块/并减少告警。
    plt.xlabel("time (s)")
    plt.ylabel("red_ratio")
    plt.title("screen marker signal / thresholds / edges")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(str(out_png), dpi=160)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="screen marker 可视化调试（ROI/信号/边沿/对齐）")
    ap.add_argument("videos", nargs="+", help="输入视频（mp4）")
    ap.add_argument("--out-dir", default="tmp/screen_marker_debug", help="输出目录")
    ap.add_argument("--roi-mode", choices=["auto", "full"], default="auto", help="ROI 模式（默认 auto）")
    ap.add_argument("--roi", default=None, help="手动 ROI：x,y,w,h（可选）")
    ap.add_argument("--s-min", type=int, default=60, help="HSV 饱和度下限（默认 60）")
    ap.add_argument("--v-min", type=int, default=40, help="HSV 亮度下限（默认 40）")
    ap.add_argument("--smooth-window", type=int, default=5, help="信号平滑窗口（帧数，默认 5）")
    ap.add_argument("--min-state-run", type=int, default=3, help="状态切换最少连续帧数（默认 3）")
    ap.add_argument("--frames-around", type=int, default=2, help="每个边沿前后保存多少帧（默认 2）")
    ap.add_argument("--max-edges", type=int, default=0, help="最多保存多少个边沿的抽帧（0=不限制）")
    ap.add_argument("--match-closeness-ms", type=float, default=200.0, help="事件匹配窗口（ms）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    _ensure_dir(out_dir)

    cfg = {
        "roi_mode": args.roi_mode,
        "roi_xywh": _parse_roi_xywh(args.roi),
        "hsv_s_min": int(args.s_min),
        "hsv_v_min": int(args.v_min),
        "smooth_window": int(args.smooth_window),
        "min_state_run": int(args.min_state_run),
        "init_frames": 30,
        "hyst_min": 0.02,
        "hyst_ratio": 0.1,
        "roi_samples": 12,
        "roi_start_skip": 0,
        "roi_pad": 10,
        "downscale_max": 240,
    }

    report = {"videos": [], "offsets_ms": None, "offset_score": None}

    events_by_cam = {}
    ts_by_cam = {}
    roi_by_cam = {}

    for cam, video in enumerate(args.videos):
        video_p = Path(video)
        base = video_p.stem
        v_out = out_dir / base
        _ensure_dir(v_out)
        _ensure_dir(v_out / "frames")

        score, roi_xywh = extract_screen_marker_score(str(video_p), config=cfg)
        roi_by_cam[cam] = roi_xywh

        src = imagesource.TimedVideoSource(str(video_p))
        src.extract_timestamps()
        ts = np.asarray(src.timestamps_ms, dtype=float) if src.timestamps_ms is not None else np.arange(len(score), dtype=float)

        n = min(len(score), len(ts))
        score = np.asarray(score[:n], dtype=float)
        ts = np.asarray(ts[:n], dtype=float)

        events, meta = _screen_signal_to_events(score, ts, cfg, return_meta=True)
        events_by_cam[cam] = events
        ts_by_cam[cam] = ts

        # ROI 叠加图
        cap = cv2.VideoCapture(str(video_p))
        frame0 = _read_frame(cap, 0)
        if frame0 is not None:
            overlay = _draw_roi(frame0, roi_xywh)
            cv2.imwrite(str(v_out / "roi_overlay.png"), overlay)

        # 信号图
        _save_signal_plot(v_out / "signal.png", ts, meta, events)

        # 抽帧：每个边沿前后若干帧
        around = int(args.frames_around)
        max_edges = int(args.max_edges)
        edges = meta.get("edges") or []
        if max_edges > 0:
            edges = edges[:max_edges]

        for ei, e in enumerate(edges):
            fi = int(e.get("frame", -1))
            if fi < 0:
                continue
            e_dir = v_out / "frames" / f"edge_{ei:02d}_{'pos' if bool(e.get('positive')) else 'neg'}_f{fi:06d}"
            _ensure_dir(e_dir)
            for df in range(-around, around + 1):
                fidx = fi + df
                if fidx < 0 or fidx >= n:
                    continue
                fr = _read_frame(cap, fidx)
                if fr is None:
                    continue
                fr2 = _draw_roi(fr, roi_xywh)
                cv2.imwrite(str(e_dir / f"f{fidx:06d}.png"), fr2)

        cap.release()

        report["videos"].append(
            {
                "cam": cam,
                "path": str(video_p),
                "roi_xywh": [int(x) for x in roi_xywh] if roi_xywh is not None else None,
                "n_frames_score": int(len(score)),
                "n_frames_ts": int(len(ts)),
                "n_events": int(len(events)),
                "events": [
                    {
                        "frame": int(ev["frame"]),
                        "t_ms": float(ev["frame_time"]),
                        "positive": bool(ev["positive"]),
                    }
                    for ev in events
                ],
                "thr": float(meta.get("thr", 0.0)),
                "low": float(meta.get("low", 0.0)),
                "high": float(meta.get("high", 0.0)),
                "p10": float(meta.get("p10", 0.0)),
                "p90": float(meta.get("p90", 0.0)),
                "sep": float(meta.get("sep", 0.0)),
            }
        )

    # 多路视频时估计 offsets 并画对齐后的边沿
    if len(events_by_cam) >= 2:
        sync = ScreenVideoSynchronization(match_closeness_ms=float(args.match_closeness_ms))
        sync.events = events_by_cam

        cam_time_ranges = {
            cam: (float(ts_by_cam[cam][0]), float(ts_by_cam[cam][-1]))
            for cam in ts_by_cam
            if len(ts_by_cam[cam]) >= 2
        }

        offsets, score = _estimate_offsets_from_event_matches(
            sync,
            list(events_by_cam.keys()),
            base_cam=0,
            camera_time_ranges=cam_time_ranges,
            bin_ms=20.0,
            top_k=80,
            max_base_pos=200,
            max_cam_pos=80,
            beam_width=200,
            require_same_sign=True,
        )
        report["offsets_ms"] = {str(k): float(v) for k, v in (offsets or {}).items()} if offsets else None
        report["offset_score"] = int(score)

        if offsets:
            plt.figure(figsize=(10, 4))
            cams = sorted(events_by_cam.keys())
            for cam in cams:
                ev = events_by_cam[cam]
                t_rel = ev["frame_time"].astype(float) - float(offsets.get(cam, 0.0))
                y = np.full_like(t_rel, float(cam), dtype=float)
                c = ["red" if bool(p) else "blue" for p in ev["positive"]]
                plt.scatter(t_rel / 1000.0, y, c=c, s=25, alpha=0.9)
            plt.yticks(cams)
            plt.xlabel("aligned_time (s)")
            plt.ylabel("cam")
            plt.title("aligned edges (red=white->red, blue=red->white)")
            plt.tight_layout()
            plt.savefig(str(out_dir / "aligned_edges.png"), dpi=160)
            plt.close()

    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"完成。输出目录：{out_dir}")


if __name__ == "__main__":
    main()
