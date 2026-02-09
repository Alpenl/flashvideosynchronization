#!/usr/bin/env python3
"""
Stitch three videos from a directory into a single labeled montage video.

Default input directory is the project's synchronized output:
  /home/alpen/DEV/flashvideosynchronization/data/output/1

This tool is intentionally simple and uses OpenCV only (no audio).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_INPUT_DIR = "/home/alpen/DEV/flashvideosynchronization/data/output/1"


@dataclass(frozen=True)
class _VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int


def _iter_video_files(input_dir: str) -> List[str]:
    exts = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
    files = []
    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            continue
        if os.path.splitext(name)[1].lower() in exts:
            files.append(p)
    return files


def _read_video_info(path: str) -> _VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video size for {path}: {width}x{height}")
    if fps <= 0:
        # Some containers report 0; fall back to 30.
        fps = 30.0

    return _VideoInfo(
        path=path,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
    )


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    target_w = int(round(w * (target_h / float(h))))
    interp = cv2.INTER_AREA if target_h < h else cv2.INTER_LINEAR
    return cv2.resize(img, (target_w, target_h), interpolation=interp)


def _put_label(img: np.ndarray, label: str, pad: int = 10) -> np.ndarray:
    # Draw a readable white label with a black outline.
    out = img
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.6, min(1.2, h / 900.0))
    thickness = max(1, int(round(scale * 2)))
    x, y = pad, int(pad + 30 * scale)

    cv2.putText(out, label, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(out, label, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def _stack_frames(frames: List[np.ndarray], layout: str) -> np.ndarray:
    if layout == "hstack":
        return np.hstack(frames)
    if layout == "vstack":
        return np.vstack(frames)
    raise ValueError(f"Unsupported layout: {layout!r}")


def stitch_three_videos(
    video_paths: List[str],
    output_path: str,
    *,
    layout: str = "hstack",
    target_height: Optional[int] = None,
    pad_missing: bool = False,
) -> Tuple[str, int]:
    """
    Stitch videos frame-by-frame into a single montage video.

    Returns (output_path, n_frames_written).
    """
    if len(video_paths) != 3:
        raise ValueError(f"Expected exactly 3 videos, got {len(video_paths)}: {video_paths}")

    infos = [_read_video_info(p) for p in video_paths]
    fps = infos[0].fps
    for info in infos[1:]:
        # If fps differs a lot, frame-by-frame stitching will drift.
        if abs(info.fps - fps) > 0.5:
            raise RuntimeError(
                "Input FPS mismatch is too large for frame-by-frame stitching: "
                f"{infos[0].path} fps={fps} vs {info.path} fps={info.fps}"
            )

    if target_height is None:
        target_height = min(i.height for i in infos)
    if target_height <= 0:
        raise ValueError(f"Invalid target_height={target_height}")

    caps = [cv2.VideoCapture(i.path) for i in infos]
    try:
        for cap, info in zip(caps, infos):
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {info.path}")

        # Peek first frames to determine output size.
        first_frames = []
        for cap, info in zip(caps, infos):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to read first frame: {info.path}")
            first_frames.append(frame)

        # Reset to start.
        for cap in caps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        resized_first = [_resize_to_height(f, target_height) for f in first_frames]
        # Label on the resized copies so width/height reflect output.
        labeled_first = [
            _put_label(img.copy(), os.path.basename(p)) for img, p in zip(resized_first, video_paths)
        ]
        out_frame = _stack_frames(labeled_first, layout=layout)
        out_h, out_w = out_frame.shape[:2]

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

        n_written = 0
        while True:
            frames = []
            any_failed = False
            for cap, info in zip(caps, infos):
                ok, frame = cap.read()
                if not ok:
                    any_failed = True
                    if pad_missing:
                        frames.append(None)
                        continue
                    break
                frames.append(frame)

            if any_failed and not pad_missing:
                break

            if pad_missing:
                if all(f is None for f in frames):
                    break

            resized = []
            for f, info in zip(frames, infos):
                if f is None:
                    # Placeholder panel.
                    resized.append(np.zeros((target_height, 1, 3), dtype=np.uint8))
                else:
                    resized.append(_resize_to_height(f, target_height))

            labeled = [
                _put_label(img, os.path.basename(p)) for img, p in zip(resized, video_paths)
            ]
            merged = _stack_frames(labeled, layout=layout)

            # In case of odd rounding, pad/crop to writer size.
            mh, mw = merged.shape[:2]
            if (mw, mh) != (out_w, out_h):
                canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                canvas[: min(out_h, mh), : min(out_w, mw)] = merged[: min(out_h, mh), : min(out_w, mw)]
                merged = canvas

            writer.write(merged)
            n_written += 1

        writer.release()
        return output_path, n_written
    finally:
        for cap in caps:
            cap.release()


def _parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stitch three videos into a single labeled montage video.")
    p.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing 3 videos (default: {DEFAULT_INPUT_DIR})",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output mp4 path (default: <input-dir>/stitched.mp4)",
    )
    p.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional explicit video filenames (3). If relative, they are resolved under --input-dir.",
    )
    p.add_argument(
        "--layout",
        choices=["hstack", "vstack"],
        default="hstack",
        help="How to stitch the videos spatially (default: hstack)",
    )
    p.add_argument(
        "--target-height",
        type=int,
        default=None,
        help="Resize all panels to this height (default: min input height)",
    )
    p.add_argument(
        "--pad-missing",
        action="store_true",
        help="Pad with black frames if a video ends early (default: stop at shortest)",
    )
    return p.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = _parse_args(argv)
    input_dir = os.path.abspath(args.input_dir)
    if not os.path.isdir(input_dir):
        raise SystemExit(f"--input-dir is not a directory: {input_dir}")

    output_path = args.output or os.path.join(input_dir, "stitched.mp4")
    output_abs = os.path.abspath(output_path)

    if args.files:
        if len(args.files) != 3:
            raise SystemExit(f"--files expects exactly 3 items, got {len(args.files)}")
        video_paths = [
            f if os.path.isabs(f) else os.path.join(input_dir, f) for f in args.files
        ]
    else:
        video_paths = _iter_video_files(input_dir)
        # Avoid self-including the output file if it lives in the same directory.
        video_paths = [
            p for p in video_paths if os.path.abspath(p) != output_abs and os.path.basename(p) != "stitched.mp4"
        ]
        if len(video_paths) != 3:
            raise SystemExit(
                f"Expected exactly 3 video files in {input_dir}, found {len(video_paths)}:\n"
                + "\n".join(f"  - {os.path.basename(p)}" for p in video_paths)
                + "\nUse --files to specify an explicit set/order."
            )

    out, n = stitch_three_videos(
        video_paths,
        output_path,
        layout=args.layout,
        target_height=args.target_height,
        pad_missing=bool(args.pad_missing),
    )

    print("inputs:")
    for p in video_paths:
        print(" -", p)
    print("output:", out)
    print("frames_written:", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
