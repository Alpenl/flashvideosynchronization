#!/usr/bin/env python3
"""
用于调试“激光标记帧选择 + 跨相机共识匹配”的可视化工具。

输出：
  - per_camera_signal.png：每路相机的激光像素总量曲线 + diff 曲线，并标注候选与最终选择
  - aligned_candidates.png：用估计的 offsets 把候选 onset 对齐到基准时间轴后的散点图
  - report.json：结构化诊断信息（帧号/时间/diff/offsets/质量评估）
  - 可选：每路相机的标记帧 PNG（用于肉眼确认）

示例：
  uv run python tools/laser_marker_debug.py --input-dir data/pre_cfr_sync/2 --out-dir tmp/laser_marker_debug/g2
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# 确保在无界面环境下也能画图（即使某些模块提前 import 了 pyplot）
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import imagesource

from flashvideosynchronization import (
    _laser_mask_from_bgr_with_config,
    _laser_marker_candidates_from_total,
    _pick_laser_marker_frame_by_shape,
    _pick_laser_marker_frames_consensus,
    extract_laser_features,
)


@dataclass(frozen=True)
class _Cand:
    frame: int
    t_ms: float
    diff: float


def _jsonable(obj):
    """递归地把 numpy 类型转换成纯 Python 类型，便于 json.dump()."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _iter_video_files(input_dir: str) -> List[str]:
    exts = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
    files: List[str] = []
    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            continue
        if os.path.splitext(name)[1].lower() in exts:
            files.append(p)
    return files


def _load_timestamps(path: str) -> np.ndarray:
    src = imagesource.TimedVideoSource(path)
    src.extract_timestamps()
    ts = np.asarray(src.timestamps_ms, dtype=float)
    if ts is None or len(ts) < 2:
        raise RuntimeError(f"failed to extract timestamps for {path!r}")
    return ts


def _frame_bgr(path: str, frame_idx: int) -> Tuple[bool, Optional[np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return False, None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    return bool(ok), frame if ok else None


def _normal_strict_sums(
    path: str,
    frame_on: int,
    cfg_normal: dict,
    cfg_strict: dict,
) -> Tuple[int, int]:
    # 统计 frame_on 相对 frame_on-1 “新出现”的激光像素数量（用于可靠性诊断）
    ok1, f1 = _frame_bgr(path, frame_on)
    if not ok1 or f1 is None:
        return 0, 0

    ok0, f0 = _frame_bgr(path, frame_on - 1) if frame_on > 0 else (False, None)

    m1n = _laser_mask_from_bgr_with_config(f1, cfg_normal)
    m1s = _laser_mask_from_bgr_with_config(f1, cfg_strict)
    if ok0 and f0 is not None:
        m0n = _laser_mask_from_bgr_with_config(f0, cfg_normal)
        m0s = _laser_mask_from_bgr_with_config(f0, cfg_strict)
        return int((m1n & (~m0n)).sum()), int((m1s & (~m0s)).sum())
    return int(m1n.sum()), int(m1s.sum())


def _build_candidates_for_cam(
    path: str,
    ts: np.ndarray,
    laser_feature_cfg: dict,
    *,
    top_k: int,
    shape_top_k: int,
    shape_area_min_px: int,
    shape_aspect_max: float,
    shape_fill_min: float,
) -> Tuple[List[_Cand], Dict[str, object], int]:
    feats = extract_laser_features(path, config=laser_feature_cfg)
    total = feats.sum(axis=0).astype(float)
    cand, meta = _laser_marker_candidates_from_total(total, ts, top_k=int(top_k))
    diff_total_raw = meta.get("diff_total")
    diff_total = np.asarray(diff_total_raw if diff_total_raw is not None else [], dtype=float)
    diff_max = float(meta.get("diff_max") or 0.0)

    naive = int(np.argmax(diff_total)) + 1 if len(diff_total) else 0

    by_frame: Dict[int, _Cand] = {}
    for c in cand:
        f = int(c["frame"])
        if f <= 0:
            continue
        by_frame[f] = _Cand(frame=f, t_ms=float(c["t_ms"]), diff=float(c["diff"]))

    if naive > 0 and naive not in by_frame:
        t_ms = float(ts[min(naive, len(ts) - 1)]) if len(ts) else float(naive)
        dv = float(diff_total[naive - 1]) if 0 <= naive - 1 < len(diff_total) else 0.0
        by_frame[naive] = _Cand(frame=int(naive), t_ms=float(t_ms), diff=float(dv))

    # 对 strongest candidates 做一次形状筛选（更像点状激光 onset 的优先）
    sorted_by_diff = sorted(by_frame.values(), key=lambda x: float(x.diff), reverse=True)
    shape_frames = [int(c.frame) for c in sorted_by_diff[: int(shape_top_k)] if c.diff > 0]
    picked = _pick_laser_marker_frame_by_shape(
        path,
        shape_frames,
        laser_feature_cfg,
        area_min_px=int(shape_area_min_px),
        aspect_max=float(shape_aspect_max),
        fill_min=float(shape_fill_min),
    )

    fallback = int(picked) if picked is not None else int(naive)
    # 如果 shape 选中的帧不在 top_k(diff(total)) 列表里，也把它加入（便于可视化/诊断）
    if picked is not None and int(picked) not in by_frame:
        f = int(picked)
        t_ms = float(ts[min(f, len(ts) - 1)]) if len(ts) else float(f)
        dv = float(diff_total[f - 1]) if 0 <= f - 1 < len(diff_total) else 0.0
        by_frame[f] = _Cand(frame=int(f), t_ms=float(t_ms), diff=float(dv))

    cands = sorted(by_frame.values(), key=lambda x: (float(x.t_ms), int(x.frame)))
    meta_out = {
        "diff_max": float(diff_max),
        "naive_frame": int(naive),
        "shape_frame": int(picked) if picked is not None else None,
        "fallback_frame": int(fallback),
        "n_candidates": int(len(cands)),
        "total_len": int(len(total)),
    }
    return cands, meta_out, int(fallback)


def _filter_for_consensus(
    cands: Sequence[_Cand],
    *,
    diff_max: float,
    fallback_frame: int,
    abs_gate: float,
    rel_gate: float,
    dim_top_n: int,
) -> List[_Cand]:
    cands = list(cands)
    if not cands:
        return []

    sorted_c = sorted(cands, key=lambda x: float(x.diff), reverse=True)
    keep: List[_Cand]
    if diff_max >= abs_gate and diff_max > 0:
        gate = max(abs_gate, diff_max * rel_gate)
        keep = [c for c in cands if float(c.diff) >= float(gate)]
    else:
        keep = list(sorted_c[: int(dim_top_n)])

    if fallback_frame > 0 and not any(int(c.frame) == int(fallback_frame) for c in keep):
        for c in cands:
            if int(c.frame) == int(fallback_frame):
                keep.append(c)
                break

    # 按帧号去重（保留 diff 最大的候选）
    byf: Dict[int, _Cand] = {}
    for c in keep:
        f = int(c.frame)
        if f <= 0:
            continue
        if f not in byf or float(c.diff) > float(byf[f].diff):
            byf[f] = c

    out = list(byf.values())
    if not out:
        out = [sorted_c[0]]
    return out


def _plot_per_camera(
    out_path: str,
    paths: List[str],
    ts_by_cam: Dict[int, np.ndarray],
    total_by_cam: Dict[int, np.ndarray],
    diff_by_cam: Dict[int, np.ndarray],
    cands_by_cam: Dict[int, List[_Cand]],
    picked_frames: Dict[int, int],
    *,
    title: str,
) -> None:
    n = len(paths)
    fig, axes = plt.subplots(nrows=n, ncols=1, figsize=(14, 3.0 * max(1, n)), sharex=False)
    if n == 1:
        axes = [axes]

    for cam in range(n):
        ax = axes[cam]
        ts = ts_by_cam[cam]
        total = total_by_cam[cam]
        diff = diff_by_cam[cam]

        # 有些视频会出现：解码出来的帧数与 ffprobe 提取的 timestamps 差 1 帧。
        # 做可视化时这里取共同前缀长度，避免越界。
        n_total = int(min(len(ts), len(total)))
        ts_plot = ts[:n_total]
        total_plot = total[:n_total]
        diff_plot = diff[: max(0, n_total - 1)]

        # x 轴对齐：total 对应 ts_plot，diff(total) 对应 ts_plot[1:]
        x_total = ts_plot
        x_diff = ts_plot[1:]

        ax2 = ax.twinx()
        ax.plot(x_total, total_plot, color="tab:blue", linewidth=1.0, label="total_laser_pixels")
        ax2.plot(x_diff, diff_plot, color="tab:orange", linewidth=1.0, alpha=0.9, label="diff(total)")

        # 候选 onset（画灰色竖线）
        for c in cands_by_cam.get(cam, []):
            ax.axvline(float(c.t_ms), color="gray", alpha=0.12, linewidth=1.0)

        # 最终选中的标记帧（红线）
        f = int(picked_frames.get(cam, 0))
        if f > 0 and len(ts) > 0:
            idx = min(int(f), int(len(ts) - 1))
            ax.axvline(float(ts[idx]), color="red", alpha=0.9, linewidth=2.0)
            ax.text(
                float(ts[idx]),
                float(np.max(total_plot) if len(total_plot) else 0.0),
                f" f{f}",
                color="red",
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="left",
            )

        ax.set_ylabel(f"cam{cam}\n(total)")
        ax2.set_ylabel("(diff)")
        ax.grid(True, alpha=0.15)
        ax.set_title(os.path.basename(paths[cam]))

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_aligned_candidates(
    out_path: str,
    paths: List[str],
    offsets_cam_minus_base: Dict[int, float],
    cands_by_cam: Dict[int, List[_Cand]],
    picked_frames: Dict[int, int],
    ts_by_cam: Dict[int, np.ndarray],
    *,
    title: str,
) -> None:
    n = len(paths)
    fig, ax = plt.subplots(figsize=(14, 3.0 + 0.6 * max(1, n)))

    # 将各相机候选按 offsets 对齐到同一时间轴（基准相机时间）
    for cam in range(n):
        off = float(offsets_cam_minus_base.get(cam, 0.0))
        ys = []
        xs = []
        cs = []
        for c in cands_by_cam.get(cam, []):
            xs.append(float(c.t_ms) - off)
            ys.append(float(cam))
            cs.append(float(c.diff))

        if xs:
            # 每路相机内部做归一化上色，便于阅读（diff 越大颜色越亮）
            c_arr = np.asarray(cs, dtype=float)
            denom = float(np.max(c_arr)) if len(c_arr) else 1.0
            denom = denom if denom > 0 else 1.0
            c_norm = c_arr / denom
            ax.scatter(xs, ys, c=c_norm, cmap="viridis", vmin=0.0, vmax=1.0, s=25, alpha=0.95)

        # 标注最终选中的标记帧
        f = int(picked_frames.get(cam, 0))
        ts = ts_by_cam[cam]
        if f > 0 and len(ts) > 0:
            idx = min(int(f), int(len(ts) - 1))
            x = float(ts[idx]) - off
            ax.scatter([x], [float(cam)], color="red", s=60, marker="x", linewidths=2.0)
            ax.text(x, float(cam) + 0.05, f"f{f}", color="red", fontsize=10)

    ax.set_yticks(list(range(n)))
    ax.set_yticklabels([f"cam{cam}" for cam in range(n)])
    ax.set_xlabel("aligned_time_ms (cam_time - offset)")
    ax.set_title(title)
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_marker_frames(
    out_dir: str,
    paths: List[str],
    picked_frames: Dict[int, int],
    *,
    context: Sequence[int],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for cam, p in enumerate(paths):
        f0 = int(picked_frames.get(cam, 0))
        for d in context:
            f = max(0, f0 + int(d))
            ok, frame = _frame_bgr(p, f)
            if not ok or frame is None:
                continue
            out = os.path.join(out_dir, f"cam{cam}_{os.path.basename(p)}_f{f:05d}.png")
            cv2.imwrite(out, frame)


def main() -> int:
    ap = argparse.ArgumentParser(description="Visual debug for laser marker detection/consensus.")
    ap.add_argument("files", nargs="*", help="input video files (order matters)")
    ap.add_argument("--input-dir", default=None, help="directory containing videos (sorted by filename)")
    ap.add_argument("--out-dir", default="tmp/laser_marker_debug", help="output directory")

    # 激光检测配置（尽量与 synchronizevideo 的默认值保持一致）
    ap.add_argument("--laser-color", default="auto", choices=["green", "red", "auto"])
    ap.add_argument("--laser-mask-method", default="dominance", choices=["dominance", "hsv", "hsv+dominance"])
    ap.add_argument("--laser-dominance-min", type=int, default=160)
    ap.add_argument("--laser-dominance-delta", type=int, default=60)
    ap.add_argument("--laser-s-min", type=int, default=60)
    ap.add_argument("--laser-v-min", type=int, default=140)

    ap.add_argument("--top-k", type=int, default=60, help="top-K onset candidates per camera from diff(total)")
    ap.add_argument("--shape-top-k", type=int, default=20, help="top-K candidates to try in the shape guard")
    ap.add_argument("--shape-area-min", type=int, default=5, help="min newly-appeared pixels for shape guard")
    ap.add_argument("--shape-aspect-max", type=float, default=1.6)
    ap.add_argument("--shape-fill-min", type=float, default=0.2)

    # 共识候选过滤（应与主 CLI 的启发式策略一致）
    ap.add_argument("--abs-gate", type=float, default=20.0, help="abs diff gate for consensus candidates")
    ap.add_argument("--rel-gate", type=float, default=0.2, help="rel diff gate (fraction of diff_max)")
    ap.add_argument("--dim-top-n", type=int, default=10, help="when diff_max is small, keep this many top candidates")
    ap.add_argument("--match-closeness-ms", type=float, default=80.0, help="event matching window in ms")

    ap.add_argument("--write-frames", action="store_true", help="also write marker frame PNGs per camera")
    ap.add_argument(
        "--frame-context",
        default="-2,-1,0,1,2",
        help="comma-separated relative frames to write around the marker (default: -2,-1,0,1,2)",
    )
    args = ap.parse_args()

    paths: List[str]
    if args.input_dir:
        paths = _iter_video_files(os.path.abspath(args.input_dir))
    else:
        paths = [os.path.abspath(p) for p in args.files]

    if len(paths) < 2:
        raise SystemExit("provide at least two input videos (via positional args or --input-dir)")

    os.makedirs(args.out_dir, exist_ok=True)

    laser_feature_cfg = {
        "laser_color": args.laser_color,
        "mask_method": args.laser_mask_method,
        "dominance_min": int(args.laser_dominance_min),
        "dominance_delta": int(args.laser_dominance_delta),
        "hsv_s_min": int(args.laser_s_min),
        "hsv_v_min": int(args.laser_v_min),
    }

    # strict 配置（仅用于可靠性诊断/保护）
    strict_cfg = dict(laser_feature_cfg)
    strict_cfg["dominance_min"] = max(int(strict_cfg.get("dominance_min", 160)) + 20, 180)
    strict_cfg["dominance_delta"] = max(int(strict_cfg.get("dominance_delta", 60)), 60)

    ts_by_cam: Dict[int, np.ndarray] = {}
    total_by_cam: Dict[int, np.ndarray] = {}
    diff_by_cam: Dict[int, np.ndarray] = {}
    cands_by_cam: Dict[int, List[_Cand]] = {}
    cam_meta: Dict[int, Dict[str, object]] = {}
    fallback_frames: Dict[int, int] = {}

    for cam, p in enumerate(paths):
        ts = _load_timestamps(p)
        ts_by_cam[cam] = ts

        feats = extract_laser_features(p, config=laser_feature_cfg)
        total = feats.sum(axis=0).astype(float)
        total_by_cam[cam] = total
        diff = np.diff(total) if len(total) >= 2 else np.asarray([], dtype=float)
        diff_by_cam[cam] = diff

        cands, meta_out, fallback = _build_candidates_for_cam(
            p,
            ts,
            laser_feature_cfg,
            top_k=int(args.top_k),
            shape_top_k=int(args.shape_top_k),
            shape_area_min_px=int(args.shape_area_min),
            shape_aspect_max=float(args.shape_aspect_max),
            shape_fill_min=float(args.shape_fill_min),
        )
        cands_by_cam[cam] = list(cands)
        cam_meta[cam] = meta_out
        fallback_frames[cam] = int(fallback)

        normal_sum, strict_sum = _normal_strict_sums(p, int(fallback), laser_feature_cfg, strict_cfg)
        cam_meta[cam]["normal_sum_at_fallback"] = int(normal_sum)
        cam_meta[cam]["strict_sum_at_fallback"] = int(strict_sum)

    consensus_candidates: Dict[int, List[Dict[str, float]]] = {}
    for cam in range(len(paths)):
        cands = cands_by_cam.get(cam, [])
        diff_max = float(cam_meta[cam].get("diff_max") or 0.0)
        keep = _filter_for_consensus(
            cands,
            diff_max=diff_max,
            fallback_frame=int(fallback_frames[cam]),
            abs_gate=float(args.abs_gate),
            rel_gate=float(args.rel_gate),
            dim_top_n=int(args.dim_top_n),
        )
        consensus_candidates[cam] = [
            {"frame": int(c.frame), "t_ms": float(c.t_ms), "diff": float(c.diff)} for c in keep
        ]

    # 跨相机挑选共识标记
    frames_cons, meta_cons = _pick_laser_marker_frames_consensus(
        consensus_candidates,
        list(range(len(paths))),
        base_cam=0,
        camera_time_ranges={
            cam: (float(ts_by_cam[cam][0]), float(ts_by_cam[cam][-1])) for cam in ts_by_cam
        },
        match_closeness_ms=float(args.match_closeness_ms),
    )

    picked_frames: Dict[int, int] = {}
    consensus_ok = frames_cons is not None and meta_cons and str(meta_cons.get("mode")) == "consensus"
    if consensus_ok:
        picked_frames = {int(k): int(v) for k, v in (frames_cons or {}).items()}
    else:
        picked_frames = dict(fallback_frames)

    # 用于对齐可视化的 offsets：cam_time - base_time
    offsets = {}
    if consensus_ok and meta_cons and isinstance(meta_cons.get("offsets"), dict):
        offsets = {int(k): float(v) for k, v in meta_cons["offsets"].items()}
    else:
        # 兜底：用选中标记帧的时间计算 offsets
        base_t = float(ts_by_cam[0][min(int(picked_frames.get(0, 0)), len(ts_by_cam[0]) - 1)])
        offsets[0] = 0.0
        for cam in range(1, len(paths)):
            f = int(picked_frames.get(cam, 0))
            t = float(ts_by_cam[cam][min(f, len(ts_by_cam[cam]) - 1)])
            offsets[cam] = float(t - base_t)

    report = {
        "paths": paths,
        "laser_feature_cfg": laser_feature_cfg,
        "strict_cfg": strict_cfg,
        "cameras": {
            str(cam): {
                **cam_meta[cam],
                "fallback_frame": int(fallback_frames[cam]),
                "picked_frame": int(picked_frames.get(cam, fallback_frames[cam])),
                "picked_time_ms": float(
                    ts_by_cam[cam][
                        min(int(picked_frames.get(cam, fallback_frames[cam])), len(ts_by_cam[cam]) - 1)
                    ]
                ),
                "candidates": [
                    {
                        "frame": int(c.frame),
                        "t_ms": float(c.t_ms),
                        "diff": float(c.diff),
                        "ratio": float(c.diff) / float(cam_meta[cam].get("diff_max") or 1.0)
                        if float(cam_meta[cam].get("diff_max") or 0.0) > 0
                        else 0.0,
                    }
                    for c in cands_by_cam.get(cam, [])
                ],
                "consensus_candidates": consensus_candidates.get(cam, []),
            }
            for cam in range(len(paths))
        },
        "consensus": meta_cons,
        "offsets_cam_time_minus_base_time_ms": offsets,
        "picked_frames": picked_frames,
        "fallback_frames": fallback_frames,
        "consensus_ok": bool(consensus_ok),
    }

    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(_jsonable(report), f, indent=2, ensure_ascii=False)

    # 生成可视化输出
    _plot_per_camera(
        os.path.join(args.out_dir, "per_camera_signal.png"),
        paths,
        ts_by_cam,
        total_by_cam,
        diff_by_cam,
        cands_by_cam,
        picked_frames,
        title=("laser marker debug (CONSENSUS)" if consensus_ok else "laser marker debug (fallback)"),
    )
    _plot_aligned_candidates(
        os.path.join(args.out_dir, "aligned_candidates.png"),
        paths,
        offsets,
        cands_by_cam,
        picked_frames,
        ts_by_cam,
        title="candidate onsets aligned to base time (color=relative diff strength, red=chosen marker)",
    )

    if args.write_frames:
        ctx = [int(x.strip()) for x in str(args.frame_context).split(",") if x.strip()]
        _write_marker_frames(
            os.path.join(args.out_dir, "frames"),
            paths,
            picked_frames,
            context=ctx,
        )

    print(f"wrote debug outputs to: {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
