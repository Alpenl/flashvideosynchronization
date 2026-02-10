import os
import logging
import itertools
import math
import matplotlib.pylab as plt
import matplotlib
import numpy as np
from numpy.lib.recfunctions import rec_drop_fields
import scipy
import cv2
import joblib
import yaml
import json
from sklearn import linear_model
from functools import reduce
from tqdm import tqdm

try:
    import seaborn as sns

    has_seaborn = True
except ImportError:
    has_seaborn = False
import imagesource


logging.basicConfig(level=logging.INFO)
memory = joblib.Memory(location=".", verbose=2)


@memory.cache
def extract_features(filename, frame_start=0, frame_end=-1):
    image_source = imagesource.VideoSource(filename)
    return extract_features_from_source(image_source, frame_start, frame_end)


def extract_features_from_source(source, frame_start=0, frame_end=-1):
    source.color_conversion_from_bgr = cv2.COLOR_BGR2Lab
    features = []
    if frame_end == -1:
        if not math.isinf(source.frame_count):
            frame_end = int(source.frame_count)
            frame_range = range(frame_start, frame_end)
        else:
            frame_end = frame_start  # 仅用于日志打印
            frame_range = itertools.count(start=frame_start)
    else:
        frame_range = range(frame_start, frame_end)
    source.seek(frame_start)
    for i, frame in enumerate(tqdm(frame_range)):
        try:
            img = source.get_next_image()
        except IOError:
            break
        features.append(np.median(img[:, :, 0], axis=1))
    return np.array(features, dtype=np.uint8).T


def _hsv_hue_mask(h, hue_ranges):
    """
    构建 Hue（色相）区间选择掩码。

    说明：
    - OpenCV 的 HSV Hue 取值范围是 [0, 179]
    - hue_ranges 支持多个闭区间 [(h_min, h_max), ...]
    """
    if not hue_ranges:
        return np.ones_like(h, dtype=bool)
    mask = np.zeros_like(h, dtype=bool)
    for h_min, h_max in hue_ranges:
        mask |= (h >= h_min) & (h <= h_max)
    return mask


def laser_mask_from_hsv(
    hsv,
    laser_color="green",
    hsv_s_min=60,
    hsv_v_min=140,
):
    """与 laser_mask_from_bgr() 等价，但输入直接是 HSV 图像。"""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    laser_color = (laser_color or "green").lower()
    if laser_color == "green":
        hue_ranges = [(40, 90)]
    elif laser_color == "red":
        # 手机相机经常把红色激光点拍成偏橙的红，因此低 Hue 段适当放宽，
        # 同时保留 Hue 回绕段（高 Hue 的红色）。
        hue_ranges = [(0, 30), (160, 179)]
    elif laser_color == "auto":
        hue_ranges = None
    else:
        raise ValueError(f"Unsupported laser_color={laser_color!r}. Use green/red/auto.")

    hue_mask = _hsv_hue_mask(h, hue_ranges)
    return hue_mask & (s >= hsv_s_min) & (v >= hsv_v_min)


def laser_mask_from_bgr(
    img_bgr,
    laser_color="green",
    hsv_s_min=60,
    hsv_v_min=140,
):
    """
    使用 HSV 阈值检测“可能是激光”的像素。

    这里故意偏保守：宁可漏掉弱激光像素，也尽量避免把非激光高光误检进来。
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return laser_mask_from_hsv(
        hsv,
        laser_color=laser_color,
        hsv_s_min=hsv_s_min,
        hsv_v_min=hsv_v_min,
    )


def laser_mask_dominance_from_bgr(
    img_bgr,
    laser_color="green",
    channel_min=160,
    dominance_delta=60,
):
    """
    在 BGR 空间用“单通道强支配”检测激光像素。

    在手机视频里，红色激光经常偏橙导致 Hue 不稳定；此时 dominance 方法往往比 HSV 更鲁棒。
    """
    b = img_bgr[:, :, 0].astype(np.int16)
    g = img_bgr[:, :, 1].astype(np.int16)
    r = img_bgr[:, :, 2].astype(np.int16)

    laser_color = (laser_color or "green").lower()
    if laser_color == "red":
        return (r >= channel_min) & (r >= g + dominance_delta) & (r >= b + dominance_delta)
    if laser_color == "green":
        return (g >= channel_min) & (g >= r + dominance_delta) & (g >= b + dominance_delta)
    if laser_color == "auto":
        # auto：同时接受“红支配”或“绿支配”，保留 dominance 语义，
        # 同时不要求用户提前知道激光颜色。
        mask_r = (r >= channel_min) & (r >= g + dominance_delta) & (r >= b + dominance_delta)
        mask_g = (g >= channel_min) & (g >= r + dominance_delta) & (g >= b + dominance_delta)
        return mask_r | mask_g
    raise ValueError(f"Unsupported laser_color={laser_color!r}. Use green/red/auto.")


def _laser_mask_from_bgr_with_config(img_bgr, config):
    """
    使用与 extract_laser_features_from_source() 相同的配置格式，为单帧 BGR 图像生成激光像素掩码。

    该函数主要用于 CLI 的“标记帧挑选”阶段：对峰值候选做一个形状层面的合理性检查，
    避免把大块细长的彩色区域（常见误检）当成激光点。
    """
    if not config:
        config = {}

    laser_color = config.get("laser_color", "green")
    mask_method = (config.get("mask_method", "dominance") or "dominance").lower()

    if mask_method == "dominance":
        return laser_mask_dominance_from_bgr(
            img_bgr,
            laser_color=laser_color,
            channel_min=int(config.get("dominance_min", 160)),
            dominance_delta=int(config.get("dominance_delta", 60)),
        )
    if mask_method == "hsv":
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        return laser_mask_from_hsv(
            hsv,
            laser_color=laser_color,
            hsv_s_min=int(config.get("hsv_s_min", 60)),
            hsv_v_min=int(config.get("hsv_v_min", 140)),
        )
    if mask_method in {"hsv+dominance", "dominance+hsv"}:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask_hsv = laser_mask_from_hsv(
            hsv,
            laser_color=laser_color,
            hsv_s_min=int(config.get("hsv_s_min", 60)),
            hsv_v_min=int(config.get("hsv_v_min", 140)),
        )
        mask_dom = laser_mask_dominance_from_bgr(
            img_bgr,
            laser_color=laser_color,
            channel_min=int(config.get("dominance_min", 160)),
            dominance_delta=int(config.get("dominance_delta", 60)),
        )
        return mask_hsv & mask_dom

    raise ValueError(
        f"Unsupported mask_method={mask_method!r}. Use dominance/hsv/hsv+dominance."
    )


def _pick_laser_marker_frame_by_shape(
    filename,
    candidate_frames,
    laser_feature_cfg,
    *,
    area_min_px=10,
    aspect_max=1.6,
    fill_min=0.2,
):
    """
    在候选“激光出现帧”中挑选更可信的一帧（基于形状启发式）。

    朴素做法通常是取 argmax(diff(total_laser_pixels))。但在真实画面里（例如场景中存在红色物体/反光），
    最大峰值可能对应的是一大片细长的颜色区域，而不是真正的激光点。

    这里对 top-K 候选做二次筛选：检查 frame-1 -> frame 之间“新出现的激光像素”的连通域形状。
    我们更偏好紧凑的 blob（较小的长宽比、合理的填充率），更像激光点而不是条纹。

    返回：
      - 选中的帧号（int）
      - 若没有任何候选通过过滤则返回 None
    """
    if not candidate_frames:
        return None

    cap = cv2.VideoCapture(filename)
    try:
        for frame_on in candidate_frames:
            if frame_on <= 0:
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_on) - 1)
            ok0, frame0 = cap.read()
            ok1, frame1 = cap.read()
            if not ok0 or not ok1:
                continue

            mask0 = _laser_mask_from_bgr_with_config(frame0, laser_feature_cfg)
            mask1 = _laser_mask_from_bgr_with_config(frame1, laser_feature_cfg)
            new_mask = mask1 & (~mask0)
            if int(new_mask.sum()) < int(area_min_px):
                continue

            # connectedComponentsWithStats 需要单通道 8-bit 图像
            new_u8 = (new_mask.astype(np.uint8) * 255)
            n_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                new_u8, connectivity=8
            )
            if n_labels <= 1:
                continue

            comp_stats = stats[1:]  # 丢弃背景 label
            j = int(np.argmax(comp_stats[:, cv2.CC_STAT_AREA]))
            area = int(comp_stats[j, cv2.CC_STAT_AREA])
            w = int(comp_stats[j, cv2.CC_STAT_WIDTH])
            h = int(comp_stats[j, cv2.CC_STAT_HEIGHT])
            if w <= 0 or h <= 0:
                continue

            fill = float(area) / float(w * h)
            aspect = float(max(w, h)) / float(min(w, h))

            if aspect <= float(aspect_max) and fill >= float(fill_min):
                return int(frame_on)
    finally:
        cap.release()

    return None


def _laser_marker_candidates_from_total(
    total_laser_pixels,
    timestamps_ms,
    *,
    top_k=60,
):
    """
    从每帧“激光像素总数”一维信号中构建“激光出现”的候选帧列表。

    返回：
      (candidates, meta)

    其中 candidates 是字典列表：
      {"frame": frame_on, "t_ms": timestamp_ms, "diff": diff_total}

    meta 包含：
      {"diff_total": np.array, "diff_max": float}
    """
    total = np.asarray(total_laser_pixels, dtype=float)
    if len(total) < 2:
        return [], {"diff_total": np.asarray([], dtype=float), "diff_max": 0.0}

    diff_total = np.diff(total)
    diff_max = float(np.max(diff_total)) if len(diff_total) else 0.0

    ts = np.asarray(timestamps_ms, dtype=float) if timestamps_ms is not None else None
    n_ts = int(len(ts)) if ts is not None else 0

    idx = np.argsort(diff_total)[::-1]
    candidates = []
    seen_frames = set()
    for i in idx:
        dv = float(diff_total[int(i)])
        if dv <= 0:
            break
        frame_on = int(i) + 1
        if frame_on in seen_frames:
            continue
        seen_frames.add(frame_on)
        if n_ts > 0:
            t_ms = float(ts[min(frame_on, n_ts - 1)])
        else:
            # 兜底：如果取不到 timestamps，就用帧号当作“时间”
            t_ms = float(frame_on)
        candidates.append({"frame": frame_on, "t_ms": t_ms, "diff": dv})
        if len(candidates) >= int(top_k):
            break

    return candidates, {"diff_total": diff_total, "diff_max": diff_max}


def _pick_laser_marker_frames_consensus(
    candidates_by_cam,
    cameras,
    *,
    base_cam=0,
    camera_time_ranges=None,
    match_closeness_ms=120,
    bin_ms=20.0,
    top_k=80,
    max_base_pos=200,
    max_cam_pos=80,
    beam_width=200,
):
    """
    基于“多候选 + 跨相机匹配”，选出一组 *共同的* 激光标记事件（多路相机一致的那一次激光脉冲）。

    为什么需要它：
      如果每路相机各自取 argmax(diff(total_laser_pixels))，当存在多次激光脉冲或强误检时，
      不同相机可能会选到不同的物理脉冲，最终造成秒级不同步。本函数会跨相机匹配候选并选出最佳“全匹配”。

    输入：
      candidates_by_cam: {cam: [{"frame": int, "t_ms": float, "diff": float}, ...], ...}
      cameras: 相机 id 列表（必须包含 base_cam）

    返回：
      (marker_frames, meta)
        - marker_frames: {cam: frame_on, ...}，失败则返回 None
        - meta: 包含 offsets（cam_time - base_time）、匹配统计以及匹配到的事件时间等诊断信息
    """
    cams = list(cameras)
    if base_cam not in cams:
        raise ValueError("base_cam must be included in cameras")

    sync = FlashVideoSynchronization()
    sync.MATCH_EVENTS_CLOSENESS_MS = float(match_closeness_ms)

    events = {}
    diffs = {}
    diff_den = {}
    for cam in cams:
        cand = list(candidates_by_cam.get(cam) or [])
        if not cand:
            return None, {"reason": "no_candidates", "cam": cam}
        cand.sort(key=lambda x: (float(x.get("t_ms", 0.0)), int(x.get("frame", 0))))

        n = int(len(cand))
        ev = np.zeros(
            n,
            dtype=[
                ("frame", int),
                ("position_px", float),
                ("frame_time", float),
                ("positive", bool),
            ],
        )
        ev["frame"] = np.asarray([int(c["frame"]) for c in cand], dtype=int)
        ev["position_px"] = 0.0
        ev["frame_time"] = np.asarray([float(c["t_ms"]) for c in cand], dtype=float)
        ev["positive"] = True

        d = np.asarray([float(c["diff"]) for c in cand], dtype=float)
        events[cam] = ev
        diffs[cam] = d
        diff_den[cam] = float(np.max(d)) if len(d) else 1.0
        if diff_den[cam] <= 0:
            diff_den[cam] = 1.0

    sync.events = events

    offsets, score = _estimate_offsets_from_event_matches(
        sync,
        cams,
        base_cam=base_cam,
        camera_time_ranges=camera_time_ranges,
        bin_ms=float(bin_ms),
        top_k=int(top_k),
        max_base_pos=int(max_base_pos),
        max_cam_pos=int(max_cam_pos),
        beam_width=int(beam_width),
        require_same_sign=True,
    )
    if offsets is None:
        return None, {"reason": "offset_estimation_failed", "score": int(score)}

    m = sync.__match_events__(cams, offsets, base_cam=base_cam)
    full_mask = ~np.isnan(m).any(axis=1)
    if not np.any(full_mask):
        return None, {"reason": "no_full_matches", "offsets": offsets, "score": int(score)}

    full = m[full_mask].astype(int)
    best_row = None
    best_min = -1.0
    best_sum = -1.0
    full_min = []
    full_sum = []
    for row in full:
        ratios = []
        for i, cam in enumerate(cams):
            ratios.append(float(diffs[cam][row[i]]) / float(diff_den[cam]))
        min_r = float(min(ratios)) if ratios else 0.0
        sum_r = float(sum(ratios))
        full_min.append(min_r)
        full_sum.append(sum_r)
        if (min_r, sum_r) > (best_min, best_sum):
            best_min = min_r
            best_sum = sum_r
            best_row = row

    if best_row is None:
        return None, {"reason": "selection_failed", "offsets": offsets, "score": int(score)}

    marker_frames = {cam: int(events[cam][best_row[i]]["frame"]) for i, cam in enumerate(cams)}

    # 收集全匹配事件的时间（可用于后续多标记 drift/shift 拟合）
    matched_times = {}
    for i, cam in enumerate(cams):
        matched_times[cam] = events[cam][full[:, i]]["frame_time"].astype(float)

    meta = {
        "mode": "consensus",
        "offsets": offsets,
        "offset_score": int(score),
        "n_full_matches": int(full.shape[0]),
        "best_match_score": float(best_sum),
        "best_match_min_ratio": float(best_min),
        "full_match_min_ratio": [float(x) for x in full_min],
        "full_match_sum_ratio": [float(x) for x in full_sum],
        "matched_times_ms": matched_times,
    }
    return marker_frames, meta


@memory.cache
def extract_laser_features(filename, frame_start=0, frame_end=-1, config=None):
    image_source = imagesource.VideoSource(filename)
    return extract_laser_features_from_source(image_source, frame_start, frame_end, config)


def extract_laser_features_from_source(source, frame_start=0, frame_end=-1, config=None):
    """
    从激光脉冲中构建“对滚动快门友好”的按行特征图（2D features）。

    与闪光同步（按行亮度中位数）不同，激光点往往很稀疏。为了更稳健地检测事件，
    我们对每帧、每一行计算一个“这一行里激光有多少”的特征。

    默认特征（mask_method=dominance）：
      - 每行统计“激光颜色通道强支配”的像素数量

    返回数组形状为 [height_px, n_frames]，dtype 为 float32。
    """
    if not config:
        config = {
            "laser_color": "green",  # 激光颜色：绿/红/自动
            "mask_method": "dominance",  # 掩码方法：dominance / hsv / hsv+dominance
            "dominance_min": 160,
            "dominance_delta": 60,
            "hsv_s_min": 60,
            "hsv_v_min": 140,
        }

    # HSV 阈值需要原始 BGR 帧，因此这里关闭颜色转换
    source.color_conversion_from_bgr = None
    features = []

    if frame_end == -1:
        if not math.isinf(source.frame_count):
            frame_end = int(source.frame_count)
            frame_range = range(frame_start, frame_end)
        else:
            frame_end = frame_start  # 仅用于日志打印
            frame_range = itertools.count(start=frame_start)
    else:
        frame_range = range(frame_start, frame_end)

    source.seek(frame_start)
    for _, _frame in enumerate(tqdm(frame_range)):
        try:
            img = source.get_next_image()
        except IOError:
            break

        laser_color = config.get("laser_color", "green")
        mask_method = (config.get("mask_method", "dominance") or "dominance").lower()

        if mask_method == "dominance":
            mask = laser_mask_dominance_from_bgr(
                img,
                laser_color=laser_color,
                channel_min=int(config.get("dominance_min", 160)),
                dominance_delta=int(config.get("dominance_delta", 60)),
            )
        elif mask_method == "hsv":
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = laser_mask_from_hsv(
                hsv,
                laser_color=laser_color,
                hsv_s_min=int(config.get("hsv_s_min", 60)),
                hsv_v_min=int(config.get("hsv_v_min", 140)),
            )
        elif mask_method in {"hsv+dominance", "dominance+hsv"}:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask_hsv = laser_mask_from_hsv(
                hsv,
                laser_color=laser_color,
                hsv_s_min=int(config.get("hsv_s_min", 60)),
                hsv_v_min=int(config.get("hsv_v_min", 140)),
            )
            mask_dom = laser_mask_dominance_from_bgr(
                img,
                laser_color=laser_color,
                channel_min=int(config.get("dominance_min", 160)),
                dominance_delta=int(config.get("dominance_delta", 60)),
            )
            mask = mask_hsv & mask_dom
        else:
            raise ValueError(
                f"Unsupported mask_method={mask_method!r}. Use dominance/hsv/hsv+dominance."
            )

        row_counts = mask.sum(axis=1).astype(np.float32)
        features.append(row_counts)

    return np.array(features, dtype=np.float32).T


@memory.cache
def detect_laser_events_in_video(filename, config=None):
    """
    检测短激光脉冲造成的滚动快门事件。

    输出事件的数据结构与 detect_events_in_video() 保持一致，从而可以复用同一套匹配/同步模型。
    """
    if not config:
        config = {
            "hidden_scanlines": 0,
            "diff_max_peak_thresh": 20,
            "ramp_detection_thresh": 10,
            "detect_negative": True,
            "laser_feature": {
                "laser_color": "green",
                "mask_method": "dominance",
                "dominance_min": 160,
                "dominance_delta": 60,
                "hsv_s_min": 60,
                "hsv_v_min": 140,
            },
        }

    features = extract_laser_features(filename, config=config.get("laser_feature"))
    source = imagesource.TimedVideoSource(filename)
    source.extract_timestamps()
    events = detect_events(
        features,
        source.timestamps_ms,
        config.get("hidden_scanlines", 0),
        config.get("diff_max_peak_thresh", 20),
        config.get("ramp_detection_thresh", 10),
        ramp_fn=_ramp_detection_contiguous,
        detect_negative=bool(config.get("detect_negative", False)),
    )
    return events


def _clamp_roi_xywh(roi_xywh, w, h):
    """将 (x, y, w, h) 裁剪到图像边界内，避免越界。"""
    if roi_xywh is None:
        return None
    x, y, rw, rh = (int(roi_xywh[0]), int(roi_xywh[1]), int(roi_xywh[2]), int(roi_xywh[3]))
    if w <= 0 or h <= 0:
        return None
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    rw = max(1, min(rw, w - x))
    rh = max(1, min(rh, h - y))
    return (x, y, rw, rh)


def _detect_phone_screen_roi_single_frame(panel_bgr):
    """
    在单帧图像中检测一个“像手机屏幕”的矩形 ROI（启发式）。

    逻辑（经验规则）：
    - Canny 边缘 -> 外轮廓
    - 对每个轮廓做矩形近似，取一个“面积大、矩形度高、中心更近”的候选

    返回：
      (roi_xywh, score) 或 (None, 0.0)
    """
    h, w = panel_bgr.shape[:2]
    panel_area = float(h * w)
    if panel_area <= 0:
        return None, 0.0

    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, None, iterations=1)

    contours, _hier = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cx0, cy0 = w / 2.0, h / 2.0

    best = None  # (得分, roi_xywh)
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
        extent = area / (bbox_area + 1e-9)  # 轮廓面积 / 外接矩形面积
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
            best = (float(score), (int(x), int(y), int(bw), int(bh)))

    return (best[1], best[0]) if best else (None, 0.0)


def _frame_indices(frame_count, n_samples, start_skip):
    """从 [start_skip, frame_count) 里等间隔取样帧号（用于 ROI 自动检测）。"""
    if frame_count is None:
        return []
    fc = int(frame_count)
    if fc <= 0:
        return []
    start = min(int(start_skip), fc - 1)
    end = fc - 1
    n_samples = int(n_samples)
    if n_samples <= 1 or end <= start:
        return [start]
    idxs = np.linspace(start, end, num=n_samples, dtype=int)
    return sorted(set(int(i) for i in idxs))


def _screen_red_ratio_hsv(img_bgr, hsv_s_min=60, hsv_v_min=40):
    """
    计算“红色像素占比”（0~1）。

    说明：
    - 只统计饱和度/亮度足够的红色像素，白色区域（低饱和）会自然被排除；
    - Hue 使用两段区间覆盖红色的 0 度附近以及 180 度回绕段。
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = ((h <= 15) | (h >= 160)) & (s >= int(hsv_s_min)) & (v >= int(hsv_v_min))
    return float(mask.mean()) if mask.size else 0.0


@memory.cache
def extract_screen_marker_score(filename, config=None):
    """
    提取手机“红/白跳变屏幕”同步标记的一维信号。

    返回：
      (score, roi_xywh)

    其中 score 是每帧的红色占比（0~1），roi_xywh 是用于计算的 ROI（x,y,w,h）。
    """
    if not config:
        config = {
            "roi_mode": "auto",  # ROI 模式：auto(自动)/full(全图)
            "roi_xywh": None,  # 手动 ROI：(x, y, w, h)
            "roi_samples": 12,
            "roi_start_skip": 0,
            "roi_pad": 10,
            "downscale_max": 240,  # ROI 计算时最大边缩放到该值以提速
            "hsv_s_min": 60,
            "hsv_v_min": 40,
        }

    cap = cv2.VideoCapture(filename)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {filename!r}")

    ok, frame0 = cap.read()
    if not ok or frame0 is None:
        cap.release()
        raise RuntimeError(f"Failed to read first frame: {filename!r}")

    h, w = frame0.shape[:2]

    roi_mode = (config.get("roi_mode") or "auto").lower()
    roi_xywh = config.get("roi_xywh")
    if roi_xywh is not None:
        roi_xywh = _clamp_roi_xywh(roi_xywh, w=w, h=h)
    elif roi_mode == "full":
        roi_xywh = (0, 0, int(w), int(h))
    else:
        # 自动 ROI：在多帧上检测矩形并选择得分最高的一个
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idxs = _frame_indices(frame_count, int(config.get("roi_samples", 12)), int(config.get("roi_start_skip", 0)))
        best_roi = None
        best_score = 0.0
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok_i, frame_i = cap.read()
            if not ok_i or frame_i is None:
                continue
            roi_i, score_i = _detect_phone_screen_roi_single_frame(frame_i)
            if roi_i is None:
                continue
            if float(score_i) > float(best_score):
                best_roi = roi_i
                best_score = float(score_i)

        if best_roi is None:
            # ROI 检测失败时退化为全图（可能会降低鲁棒性，但至少不会直接崩溃）
            roi_xywh = (0, 0, int(w), int(h))
        else:
            pad = int(config.get("roi_pad", 0) or 0)
            roi_xywh = _clamp_roi_xywh(
                (best_roi[0] - pad, best_roi[1] - pad, best_roi[2] + 2 * pad, best_roi[3] + 2 * pad),
                w=w,
                h=h,
            )

    # 逐帧计算红色占比信号
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    scores = []
    downscale_max = int(config.get("downscale_max", 240) or 0)
    hsv_s_min = int(config.get("hsv_s_min", 60) or 0)
    hsv_v_min = int(config.get("hsv_v_min", 40) or 0)

    x, y, rw, rh = roi_xywh
    while True:
        ok_f, frame = cap.read()
        if not ok_f or frame is None:
            break
        roi = frame[y : y + rh, x : x + rw]
        if downscale_max and roi.size:
            hh, ww = roi.shape[:2]
            m = max(hh, ww)
            if m > downscale_max:
                scale = float(downscale_max) / float(m)
                roi = cv2.resize(roi, (max(1, int(ww * scale)), max(1, int(hh * scale))), interpolation=cv2.INTER_AREA)
        scores.append(_screen_red_ratio_hsv(roi, hsv_s_min=hsv_s_min, hsv_v_min=hsv_v_min))

    cap.release()
    return np.asarray(scores, dtype=np.float32), tuple(int(v) for v in roi_xywh)


def _screen_signal_to_events(score, timestamps_ms, config=None, *, return_meta=False):
    """
    将红色占比一维信号转换成事件序列（白->红 为 positive=True，红->白 为 positive=False）。

    当 return_meta=True 时，同时返回调试信息（阈值/状态/边沿等），便于可视化排查。
    """
    if not config:
        config = {}
    score = np.asarray(score, dtype=float)
    n = int(len(score))
    if n == 0:
        return np.zeros(
            0,
            dtype=[
                ("frame", int),
                ("position_px", float),
                ("frame_time", float),
                ("positive", bool),
            ],
        )

    # 平滑（针对手机录制的压缩噪声/自动曝光抖动）
    smooth = int(config.get("smooth_window", 5) or 0)
    if smooth and smooth > 1:
        k = int(smooth)
        kernel = np.ones(k, dtype=float) / float(k)
        score_s = np.convolve(score, kernel, mode="same")
    else:
        score_s = score

    finite = score_s[np.isfinite(score_s)]
    if len(finite) < 10:
        finite = score_s
    p10, p90 = np.percentile(finite, [10, 90])
    sep = float(p90 - p10)
    thr = float((p10 + p90) / 2.0)
    hyst = max(float(config.get("hyst_min", 0.02) or 0.02), float(config.get("hyst_ratio", 0.1) or 0.1) * sep)
    low = thr - hyst
    high = thr + hyst

    # 初始状态：用前 1 秒的中位数估计（若视频从中途开始，也能相对稳定）
    init_n = min(n, int(config.get("init_frames", 30) or 30))
    init_med = float(np.nanmedian(score_s[:init_n])) if init_n > 0 else float(score_s[0])
    cur = 1 if init_med >= thr else 0  # 0=白/非红，1=红

    min_run = int(config.get("min_state_run", 3) or 1)
    state = np.empty(n, dtype=np.int8)
    edges = []  # [(帧号, 是否白->红), ...]

    i = 0
    while i < n:
        v = float(score_s[i])
        state[i] = cur

        if cur == 0 and v >= high:
            # 连续 >=high 才认定进入红色状态
            j = i
            while j < n and float(score_s[j]) >= high:
                j += 1
            run = j - i
            if run >= min_run:
                state[i:j] = 1
                edges.append((int(i), True))
                cur = 1
            else:
                state[i:j] = cur
            i = j
            continue

        if cur == 1 and v <= low:
            # 连续 <=low 才认定回到白色状态
            j = i
            while j < n and float(score_s[j]) <= low:
                j += 1
            run = j - i
            if run >= min_run:
                state[i:j] = 0
                edges.append((int(i), False))
                cur = 0
            else:
                state[i:j] = cur
            i = j
            continue

        i += 1

    # 构建事件数组
    ts = np.asarray(timestamps_ms, dtype=float) if timestamps_ms is not None else None
    if ts is None or len(ts) == 0:
        ts = np.arange(n, dtype=float)
    m = min(len(ts), n)
    out = []
    for fi, pos in edges:
        if fi < 0 or fi >= m:
            continue
        out.append((int(fi), 0.0, float(ts[fi]), bool(pos)))

    events = np.asarray(
        out,
        dtype=[
            ("frame", int),
            ("position_px", float),
            ("frame_time", float),
            ("positive", bool),
        ],
    )
    if not return_meta:
        return events

    meta = {
        "score_raw": score.astype(float),
        "score_smooth": score_s.astype(float),
        "thr": float(thr),
        "low": float(low),
        "high": float(high),
        "hyst": float(hyst),
        "p10": float(p10),
        "p90": float(p90),
        "sep": float(sep),
        "state": state.astype(int),
        "edges": [{"frame": int(fi), "positive": bool(pos)} for fi, pos in edges],
    }
    return events, meta


@memory.cache
def detect_screen_events_in_video(filename, config=None):
    """
    检测“手机红/白多次跳变屏幕”产生的事件（边沿）。

    事件结构与 detect_events_in_video() 保持一致，以便复用现有的匹配/同步流程。
    """
    if not config:
        config = {
            "roi_mode": "auto",
            "roi_xywh": None,
            "roi_samples": 12,
            "roi_start_skip": 0,
            "roi_pad": 10,
            "downscale_max": 240,
            "hsv_s_min": 60,
            "hsv_v_min": 40,
            "smooth_window": 5,
            "min_state_run": 3,
            "init_frames": 30,
            "hyst_min": 0.02,
            "hyst_ratio": 0.1,
        }

    score, _roi = extract_screen_marker_score(filename, config=config)
    source = imagesource.TimedVideoSource(filename)
    source.extract_timestamps()
    ts = source.timestamps_ms
    if ts is None:
        ts = np.arange(len(score), dtype=float)

    # 最保险：若帧数不一致，取最短对齐
    n = min(len(score), len(ts))
    mismatch = abs(int(len(score)) - int(len(ts)))
    # 某些容器/解码路径会出现 1 帧左右的差异；只在差异较大时报警，避免刷屏。
    if mismatch > 1:
        logging.warning(
            "screen marker: score/timestamps length mismatch for %s: score=%d ts=%d; truncating to %d",
            filename,
            len(score),
            len(ts),
            n,
        )
    return _screen_signal_to_events(score[:n], ts[:n], config=config)


def ramp_detection(profile, ramp_detection_thresh=4):
    max_pos = np.argmax(profile)
    try:
        start = np.flatnonzero(profile[:max_pos] > ramp_detection_thresh)[0]
    except IndexError:
        start = np.nan
    try:
        end = max_pos + np.flatnonzero(profile[max_pos:] > ramp_detection_thresh)[-1]
    except IndexError:
        end = np.nan
    return start, end


def _ramp_detection_contiguous(profile, ramp_detection_thresh=4):
    """
    返回最大值附近“连续超过阈值”的区间。

    该方法对“台阶状”的 profile 更宽容：当信号稀疏（例如激光像素而不是满屏闪光）时更常见。
    """
    max_pos = int(np.argmax(profile))
    if profile[max_pos] <= ramp_detection_thresh:
        return np.nan, np.nan

    start = max_pos
    while start > 0 and profile[start - 1] > ramp_detection_thresh:
        start -= 1

    end = max_pos
    while end + 1 < len(profile) and profile[end + 1] > ramp_detection_thresh:
        end += 1

    # 与 ramp_detection() 保持返回类型一致（float + nan）
    return float(start), float(end)


def detect_events(
    features2d,
    timestamps,
    hidden_scanlines=0,
    diff_max_peak_thresh=20,
    ramp_detection_thresh=4,
    ramp_fn=None,
    detect_negative=False,
):
    if ramp_fn is None:
        ramp_fn = ramp_detection
    diff = np.diff(features2d.astype(float), axis=1)
    height_px = features2d.shape[0]
    diff_max = np.max(diff, axis=0)
    idx_pos = np.nonzero(diff_max > diff_max_peak_thresh)[0] + 1

    candidates = [(int(frame), 1) for frame in idx_pos]
    if detect_negative:
        diff_min = np.min(diff, axis=0)
        idx_neg = np.nonzero(diff_min < -diff_max_peak_thresh)[0] + 1
        candidates.extend((int(frame), -1) for frame in idx_neg)

    candidates.sort(key=lambda x: x[0])
    events = []
    for frame, temporal_sign in candidates:
        profile = diff[:, frame - 1] if temporal_sign > 0 else -diff[:, frame - 1]
        start, end = ramp_fn(profile, ramp_detection_thresh)
        if not np.isnan(start):
            events.append((frame, start, timestamps[frame], True))
        else:
            logging.warning("unable to detect event start in frame %d" % frame)
        if not np.isnan(end):
            events.append((frame, end, timestamps[frame], False))
        else:
            logging.warning("unable to detect event end in frame %d" % frame)

    events = np.array(
        events,
        dtype=[
            ("frame", int),
            ("position_px", float),
            ("frame_time", float),
            ("positive", bool),
        ],
    )

    # 合并跨两帧拆分的事件
    idx_bottom = np.nonzero(
        (events["position_px"] == (height_px - 1)) & (events["positive"] is False)
    )[0]
    idx_top = np.nonzero((events["position_px"] == 0) & (events["positive"] is True))[0]
    to_delete = []
    for idx in idx_bottom:
        if (
            idx + 1 < len(events)
            and events[idx]["frame"] + 1 == events[idx + 1]["frame"]
            and idx + 1 in idx_top
        ):
            to_delete.extend([idx, idx + 1])
    return np.delete(events, to_delete)


@memory.cache
def detect_events_in_video(filename, config=None):
    if not config:
        config = {
            "hidden_scanlines": 0,
            "diff_max_peak_thresh": 20,
            "ramp_detection_thresh": 4,
        }
    features = extract_features(filename)
    source = imagesource.TimedVideoSource(filename)
    source.extract_timestamps()
    events = detect_events(
        features,
        source.timestamps_ms,
        config["hidden_scanlines"],
        config["diff_max_peak_thresh"],
        config["ramp_detection_thresh"],
    )

    return events


class FlashVideoSynchronization(object):
    def __init__(self):
        self.events = (
            {}
        )  # 每路相机的事件数组：{cam: recarray}，dtype=[('frame', int), ('position_px', float), ('frame_time', float), ('positive', bool)]
        self.model = (
            {}
        )  # 同步模型参数：{cam: {'shift': ms, 'time_per_row': ms, 'drift': ratio}, ...}
        self.base_cam = None
        self.DIFFMAX_PEAK_THRESH = 20
        self.RAMP_DETECTION_DIFF = 4
        self.MATCH_EVENTS_CLOSENESS_MS = 80  # 35

    def __str__(self):
        s = ""
        model_description = self.model_description()
        for cam in self.model:
            s += "camera {}: {}\n".format(cam, model_description[cam])
        return s

    def model_description(self):
        model_description = {}
        for cam, model_params in self.model.items():
            s = ""
            if "shift" in model_params:
                s += "time offset {:.2f} s, sensor clock drift {:.4f}, ".format(
                    model_params["shift"] / 1000, model_params["drift"]
                )
            s += "time per sensor row {time_per_row:.3f} ms".format(**model_params)
            model_description[cam] = s
        return model_description

    def detect_flash_events(self, filenames):
        """
        在输入视频中检测闪光事件，并写入 self.events。

        :param filenames: {cam: filename, ...}
        """
        # 使用 joblib.Memory 做缓存（同文件名会复用结果；必要时用 --clear-cache 强制刷新）
        config = {
            "hidden_scanlines": 0,
            "diff_max_peak_thresh": self.DIFFMAX_PEAK_THRESH,
            "ramp_detection_thresh": self.RAMP_DETECTION_DIFF,
        }
        self.events = {
            cam: detect_events_in_video(filename, config)
            for cam, filename in filenames.items()
        }

    def show_events(
        self, offsets=None, positive=True, negative=False, xticks_seconds=True, title=None
    ):
        """
        可视化事件时间轴（调试用）。

        TODO：用“亚帧时间估计”替代 frame_time（可利用帧周期与图像高度进一步细化）。
        """
        assert len(self.events)
        cameras = list(self.events.keys())
        if offsets is None:
            offsets = {cam: 0 for cam in cameras}
        fig = plt.figure()
        if title is not None:
            plt.title(title)
        if has_seaborn:
            colors = sns.color_palette(n_colors=len(cameras))
        else:
            colors = None

        if positive:
            event_frame_times = {
                cam: [
                    e["frame_time"] - offsets[cam]
                    for e in self.events[cam]
                    if e["positive"]
                ]
                for cam in cameras
            }
            plt.eventplot(
                list(event_frame_times.values()), colors=colors, linelengths=0.95
            )
        if negative:
            event_frame_times = {
                cam: [
                    e["frame_time"] - offsets[cam]
                    for e in self.events[cam]
                    if not e["positive"]
                ]
                for cam in cameras
            }
            plt.eventplot(
                event_frame_times.values(),
                colors=colors,
                linelengths=0.95,
                linestyles="dotted",
            )
        plt.yticks(np.arange(len(cameras)), cameras)
        plt.ylabel("cameras")
        max_time = max([max(t) for t in event_frame_times.values()])
        if xticks_seconds:
            plt.xticks(
                np.arange(0, max_time, step=50000),
                (np.arange(0, max_time, step=50000) / 1000).astype(int),
            )
            plt.xlabel("time in seconds")
        else:
            plt.xlabel("time in milliseconds")
        plt.tight_layout(pad=0)
        if has_seaborn:
            sns.despine(fig)

    def filter_events(
        self,
        img_heights_px,
        drop_events_on_top=False,
        drop_events_on_bottom=False,
        drop_longer_and_shorter=False,
        drop_positive=False,
        drop_negative=False,
        force_keep={},
        force_drop={},
        force_position={},
        obsolete_regions={},
    ):
        """
        过滤错误检测的事件（用于手工/规则修正）。

        可过滤的典型错误：
        - 事件长度明显偏离中位数（过短/过长）
        - 事件从图像顶端开始（只拍到部分事件）
        - 事件在图像底端结束（只拍到部分事件）
        - 位于 force_drop 指定列表中的事件

        同时支持：
        - 强制保留（force_keep）
        - 覆盖 position_px（force_position）
        - 忽略顶部/底部的 obsolete 区域（obsolete_regions）

        :param img_heights_px: 各相机图像高度，{cam: height_px, ...}
        :param drop_events_on_top: 丢弃从顶部开始的事件（第一行或 obsolete 区域后的第一行）
        :param drop_events_on_bottom: 丢弃在底部结束的事件（最后一行或 obsolete 区域前的最后一行）
        :param drop_longer_and_shorter: 丢弃长度异常的事件（仅对未 split 的事件生效）
        :param force_keep: 强制不被过滤的事件列表，{cam: [(frame, positive), ...], ...}
        :param force_drop: 强制过滤的事件列表，{cam: [(frame, position_px), ...], ...}
        :param force_position: 覆盖事件位置，{cam: [(frame, position_px), ...], ...}
        :param obsolete_regions: 顶部/底部需要忽略的条带区域，{cam: {'top': top_px, 'bottom': bot_px}, ...}
        """

        # 计算事件长度的中位数（按相机图像高度分组）
        heights_px = set(img_heights_px.values())
        median_event_length_px = {}
        mask_events_not_split = {}
        events = {}
        for cam in self.events.keys():
            cam_events = self.events[cam]
            override_bad_mask = self.__queries2mask__(
                cam_events, force_drop[cam] if cam in force_drop else None
            )
            override_good_mask = self.__queries2mask__(
                cam_events, force_keep[cam] if cam in force_keep else None
            )

            # 过滤事件
            mask_bad = np.zeros(len(cam_events), dtype=bool)
            if drop_events_on_top:
                mask_bad |= (
                    cam_events["position_px"] <= obsolete_regions[cam]["top"]
                ) & cam_events["positive"]
            if drop_events_on_bottom:
                mask_bad |= (
                    cam_events["position_px"] >= img_heights_px[cam] - 1
                ) & ~cam_events["positive"]
            if drop_positive:
                mask_bad |= cam_events["positive"]
            if drop_negative:
                mask_bad |= ~cam_events["positive"]

            mask_bad |= override_bad_mask

            # 强制保留事件
            events[cam] = cam_events[~mask_bad | override_good_mask]
            # 覆盖事件位置
            if force_position and cam in force_position:
                for row in force_position[cam]:
                    query = rec_drop_fields(force_position[cam], ["position_px"])
                    idxs = np.nonzero(self.__queries2mask__(events[cam], query))[0]
                    if len(idxs) == 0:
                        logging.warning(
                            "force_position can"
                            "t find a matching event: %s" % str(query)
                        )
                    elif len(idxs) > 1:
                        logging.warning(
                            "force_position ambiguous match for query: %s" % str(query)
                        )
                    else:
                        events[cam][idxs[0]]["position_px"] = row["position_px"]

        self.events = events

    def __queries2mask__(self, table, queries):
        """
        将查询条件转换成 record array 的布尔掩码。

        :param table: 事件 record array
        :param queries: 查询 record array（或 None）
        :return: 与 table 等长的布尔掩码
        """
        if queries is not None and len(queries) > 0:
            # 逐条 query 生成 mask，再做 OR 合并
            masks = []
            for row in queries:
                masks.append(
                    np.all([table[col] == row[col] for col in row.dtype.names], axis=0)
                )
            return reduce(np.logical_or, masks)
        else:
            # 无查询条件时返回全 False
            return np.zeros(len(table), dtype=bool)

    def save_event_images(
        self, sources, features, output_dir, cameras=None, frame_range=None
    ):
        if cameras is None:
            cameras = sources.keys()
        if frame_range is None:
            frame_range = (0, np.inf)
        fig_width_in = 4
        fig_height_in = fig_width_in * 0.7
        params = {
            "figure.figsize": [fig_width_in, fig_height_in],
            "figure.dpi": 80,
            "savefig.dpi": 150,
            "font.size": 5,
        }
        plt.rcParams.update(params)
        for cam in cameras:
            for e in self.events[cam]:
                if not (frame_range[0] <= e["frame"] <= frame_range[1]):
                    continue
                fig = plt.figure()
                fig.set_size_inches(
                    fig_width_in * 2, fig_height_in * 2 * 0.6, forward=True
                )
                self.plot_frame_with_profile(
                    sources[cam].get_image(e["frame"]),
                    e["frame"],
                    features[cam],
                    e["position_px"],
                    e["positive"],
                )
                plt.savefig(
                    os.path.join(
                        output_dir,
                        "c%s_f%d_%dpx.jpg" % (str(cam), e["frame"], e["position_px"]),
                    )
                )
                plt.close(fig)

    def plot_frame_with_profile(
        self, img, frame_nr, features, position_px=None, positive=None
    ):
        def plot_position_line(position_px, positive):
            if position_px is not None:
                plt.hlines(
                    position_px,
                    plt.xlim()[0],
                    plt.xlim()[1],
                    "r",
                    linestyles="dotted" if positive else "dashed",
                )

        def set_axes_and_legend(ax):
            ax.spines["left"].set_position("zero")
            plt.locator_params(axis="x", nbins=4)
            ax.axes.yaxis.set_ticks([])
            if has_seaborn:
                sns.despine(ax=ax)
            plt.legend(loc="upper right", fontsize="x-small")

        plt.axis("tight")
        gs = matplotlib.gridspec.GridSpec(1, 3, width_ratios=[6, 1, 1.5])

        ax1 = plt.subplot(gs[0])
        height = img.shape[0]
        ax1.imshow(img)
        plt.title("frame $I_n$")
        plt.grid(False)
        plt.axis("off")
        plot_position_line(position_px, positive)

        ax = plt.subplot(gs[1], sharey=ax1)
        plt.title("median line\nintensity")
        plt.plot(features[:, frame_nr], range(height), label=r"$\mathrm{I}_n$")
        plt.plot(features[:, frame_nr - 1], range(height), label=r"$\mathrm{I}_{n-1}$")
        plot_position_line(position_px, positive)
        set_axes_and_legend(ax)

        ax = plt.subplot(gs[2], sharey=ax1)
        plt.title("median line\nintensity\ndifference")
        plt.plot(
            features[:, frame_nr].astype(float)
            - features[:, frame_nr - 1].astype(float),
            range(height),
            label=r"$\mathrm{I}_n - \mathrm{I}_{n-1}$",
        )
        plt.plot(
            features[:, frame_nr - 1].astype(float)
            - features[:, frame_nr - 2].astype(float),
            range(height),
            label=r"$\mathrm{I}_{n-1} - \mathrm{I}_{n-2}$",
        )
        plot_position_line(position_px, positive)
        set_axes_and_legend(ax)

        plt.tight_layout()

    def get_matched_events(self, cameras, offsets, base_cam=None):
        """
        为参考相机（base_cam）的事件寻找其它相机中对应的事件（按时间邻近匹配）。

        匹配判定：对齐后的事件时间差小于 self.MATCH_EVENTS_CLOSENESS_MS。

        TODO：匹配时使用“亚帧时间估计”而不是 frame_time

        :param cameras: 相机 id 列表
        :param offsets: 相机间粗略 offset（用于把事件先大致对齐）
        :param base_cam: 参考相机
        :return: 每路相机的“全匹配事件”字典，例如：
                {0: array([(1200,  632.,  719.,   5003.33),
                           (2442,  186.,  719.,  10181.67)],
                          dtype=[('frame', '<i8'), ('position_px', '<f8'), ('frame_time', '<f8'), ('positive', '?')]),
                1: array([( 639,  533.,  719.,   5325.83),
                          (1260,  667.,  719.,  10501.67)],
                          dtype=[('frame', '<i8'), ('position_px', '<f8'), ('frame_time', '<f8'), ('positive', '?')])}
        """
        assert self.events
        if base_cam is None:
            base_cam = min(cameras)
        matched = self.__match_events__(cameras, offsets, base_cam)
        mask_full_match = ~np.isnan(matched.sum(axis=1))
        matched_events = {}
        for idx, cam in enumerate(cameras):
            matched_events[cam] = self.events[cam][
                matched[mask_full_match].astype(int)[:, idx]
            ]
        return matched_events

    def __match_events__(self, cameras, offsets, base_cam):
        """
        为参考相机事件寻找对应事件的索引（允许缺失，缺失用 NaN）。

        匹配判定：对齐后的事件时间差小于 self.MATCH_EVENTS_CLOSENESS_MS。

        TODO：用“亚帧时间估计”替代 self.events[cam]['frame_time']，也能解决“一帧最多一个事件”的限制。

        :param cameras: 相机 id 列表
        :param offsets: 相机间粗略 offset（用于把事件先大致对齐）
        :param base_cam: 参考相机
        :return: 匹配到的事件索引矩阵（或 NaN），例如 [[0, 0], [1, 1], [2, 2], [3, nan], ...]
        """
        assert self.events
        nan_val = np.nan

        time_rel = {
            cam: [e["frame_time"] - offsets[cam] for e in self.events[cam]]
            for cam in cameras
        }
        n_events = {cam: len(time_rel[cam]) for cam in cameras}
        cam2idx = {cam: i for i, cam in enumerate(cameras)}
        for cam in cameras:
            assert np.all(np.diff(time_rel[cam]) >= 0)
        position = {cam: 0 for cam in cameras}
        all_matched = []
        while position[base_cam] < n_events[base_cam]:
            matched = [nan_val] * len(cameras)
            matched[cam2idx[base_cam]] = position[base_cam]
            position[base_cam] += 1
            for cam in set(cameras) - {base_cam}:
                while position[cam] < n_events[cam] and (
                    time_rel[cam][position[cam]]
                    < time_rel[base_cam][matched[cam2idx[base_cam]]]
                    - self.MATCH_EVENTS_CLOSENESS_MS
                ):
                    single_event = [nan_val] * len(cameras)
                    single_event[cam2idx[cam]] = position[cam]
                    all_matched.append(single_event)
                    position[cam] += 1
                if position[cam] != n_events[cam] and (
                    time_rel[cam][position[cam]]
                    < time_rel[base_cam][matched[cam2idx[base_cam]]]
                    + self.MATCH_EVENTS_CLOSENESS_MS
                ):
                    matched[cam2idx[cam]] = position[cam]
                    position[cam] += 1
            all_matched.append(matched)

        for cam in set(cameras) - {base_cam}:
            while position[cam] < n_events[cam]:
                single_event = [nan_val] * len(cameras)
                single_event[cam2idx[cam]] = position[cam]
                all_matched.append(single_event)
                position[cam] += 1

        return np.array(all_matched)

    def synchronize_with_parameters(self, cam1, cam2, offsets, parameters):
        # offsets 示例：{1: 82302.0, 3: 103713.0}
        # parameters 示例：{1: {'sensor_rows': 2625, 'mode_duration': 40}, ... }
        events_ij = self.get_matched_events([cam1, cam2], offsets, base_cam=cam1)
        # 模型：drift * t_f + shift + r / (R * fps)
        assert cam1 in parameters and cam2 in parameters
        p = parameters
        X = np.vstack((events_ij[cam2]["frame_time"],)).T
        y = (
            events_ij[cam1]["frame_time"]
            + events_ij[cam1]["position_px"]
            / p[cam1]["sensor_rows"]
            * p[cam1]["mode_duration_ms"]
            - events_ij[cam2]["position_px"]
            / p[cam2]["sensor_rows"]
            * p[cam2]["mode_duration_ms"]
        )

        self.model[cam1] = {
            "time_per_row": float(p[cam1]["mode_duration_ms"]) / p[cam1]["sensor_rows"]
        }

        model = linear_model.LinearRegression()
        model.fit(X, y)
        shift = model.intercept_
        coef = model.coef_
        self.model[cam2] = {
            "drift": coef[0],
            "shift": shift,
            "time_per_row": float(p[cam2]["mode_duration_ms"]) / p[cam2]["sensor_rows"],
        }

    def synchronize(self, cameras, offsets, base_cam=None):
        """
        拟合同步模型参数。

        :param cameras: 需要同步的相机集合
        :param offsets: 粗略 offset，例如 {1: 82302.0, 3: 103713.0}
        :param base_cam: 参考相机；若为 None 则使用最小编号的相机
        """
        if base_cam is None:
            base_cam = min(cameras)
        n = len(cameras) - 1
        y = []
        X = []
        for i, cam in enumerate(set(cameras) - {base_cam}):
            e = self.get_matched_events([base_cam, cam], offsets, base_cam)
            n_matched_events = len(e[cam])
            y_ = e[base_cam]["frame_time"].reshape(-1, 1)
            X_ = np.zeros((n_matched_events, 3 * n + 1))
            X_[:, 0] = -e[base_cam]["position_px"]
            X_[:, 1 + i * 3 + 0] = e[cam]["frame_time"]
            X_[:, 1 + i * 3 + 1] = np.ones(len(e[cam]))
            X_[:, 1 + i * 3 + 2] = e[cam]["position_px"]
            y.append(y_)
            X.append(X_)
        y = np.vstack(y)
        X = np.vstack(X)
        model = linear_model.LinearRegression(fit_intercept=False)
        model.fit(X, y)
        c = model.coef_[0]

        self.base_cam = base_cam
        self.model = {base_cam: {"time_per_row": float(c[0])}}
        for i, cam in enumerate(set(cameras) - {base_cam}):
            self.model[cam] = {
                "drift": float(c[1 + i * 3 + 0]),
                "shift": float(c[1 + i * 3 + 1]),
                "time_per_row": float(c[1 + i * 3 + 2]),
            }
        return X, y

    def get_time(self, cam, frame_time, row=None):
        """
        将某路相机的 (frame_time, row) 映射到全局时间。

        :param cam: 相机 id
        :param frame_time: 该相机的帧时间（ms）
        :param row: 行号（像素），可为 None
        :return: 全局时间（ms）
        """
        assert cam in self.model
        if row is None:
            row = np.zeros_like(frame_time)
        drift = self.model[cam].get("drift", 1)
        shift = self.model[cam].get("shift", 0)
        time_per_row = self.model[cam]["time_per_row"]

        return frame_time * drift + shift + row * time_per_row

    def get_frame_position(self, cam, timestamps_ms, synchronized_time):
        """
        给定一个全局时间，反查该相机对应的帧号/帧时间/行号。

        :param cam: 相机 id
        :param timestamps_ms: 该相机的帧时间戳数组（ms）
        :param synchronized_time: 需要查询的全局时间（ms）
        :return: (frame_idx, frame_time_ms, row_px)，均在该相机坐标系内
        """
        assert cam in self.model

        drift = self.model[cam].get("drift", 1)
        shift = self.model[cam].get("shift", 0)
        time_per_row = self.model[cam]["time_per_row"]
        idx = np.searchsorted(timestamps_ms, (synchronized_time - shift) / drift)
        frame_time = timestamps_ms[idx - 1]
        row = ((synchronized_time - shift) / drift - frame_time) / (
            time_per_row / drift
        )
        return idx - 1, frame_time, row

    def __get_synchronized_frames_single_cam__(
        self, timestamps, master_timestamps, max_sync_error=None
    ):
        """
        对单路相机计算与 master_timestamps 对齐后的帧索引与时间戳。

        若某个时间点的最小对齐误差仍大于 max_sync_error（通常意味着掉帧/重复帧/时间戳异常），
        则对应位置用 -1 填充（时间戳与帧索引均为 -1）。

        :param timestamps: 该相机帧时间戳（ms）
        :param master_timestamps: 参考时间轴（ms）
        :param max_sync_error: 允许的最大同步误差（ms）
        :return: (synchronized_timestamps, synchronized_idx)
        """
        if not max_sync_error:
            max_sync_error = (
                scipy.stats.mode(np.diff(master_timestamps))[0] / 2
            )  # 默认取参考相机标准帧间隔的一半

        synchronized_timestamps = []
        synchronized_idx = []
        indices_after = np.searchsorted(timestamps, master_timestamps)
        for idx_after, t_master in zip(indices_after, master_timestamps):
            t_slave_before = timestamps[idx_after - 1]
            t_slave_after = (
                timestamps[idx_after] if idx_after < len(timestamps) else np.inf
            )
            if (
                min(abs(t_slave_before - t_master), abs(t_slave_after - t_master))
                > max_sync_error
            ):
                synchronized_timestamps.append(-1)
                synchronized_idx.append(-1)
            elif abs(t_slave_before - t_master) < abs(t_slave_after - t_master):
                synchronized_timestamps.append(t_slave_before)
                synchronized_idx.append(idx_after - 1)
            else:
                synchronized_timestamps.append(t_slave_after)
                synchronized_idx.append(idx_after)

        return np.array(synchronized_timestamps), np.array(synchronized_idx)

    def get_synchronized_frames(
        self,
        timestamps,
        master=None,
        perfect_master=True,
        dropped=True,
        max_sync_error=None,
    ):
        """
        生成“多路对齐后的帧表”：
          - 每一行代表一个全局时间点
          - 每一列对应一路相机
          - 表中存储对齐后的时间戳与帧索引（掉帧则为 -1）

        :param timestamps: 所有相机的帧时间戳，{cam: np.array([...]), ...}
        :param master: 参考相机
        :param perfect_master: 是否把 master 时间轴规整成稳定等间隔（不含掉帧）
        :param dropped: 是否允许掉帧（输出中出现 -1）
        :param max_sync_error: 最大允许对齐误差（默认取 master 帧间隔的一半）
        :return: (sync_timing_array, sync_frames_array, ref_timing)
        """
        assert self.model
        assert isinstance(timestamps, dict)

        if not master:
            master = min(timestamps.keys())
        cameras = timestamps.keys()
        master_timing = self.get_time(master, timestamps[master])
        if perfect_master:
            # 将 master 时间轴规整成稳定等间隔（不含掉帧）
            cam_mode_ms, _ = scipy.stats.mode(np.diff(master_timing))
            ref_timing = np.arange(master_timing[0], master_timing[-1], cam_mode_ms)
        else:
            ref_timing = master_timing

        sync_timing = {}
        sync_frames = {}
        for cam in cameras:
            times, frames = self.__get_synchronized_frames_single_cam__(
                self.get_time(cam, timestamps[cam]), ref_timing, max_sync_error
            )
            sync_timing[cam] = times
            sync_frames[cam] = frames

        sync_timing_array = np.vstack(tuple(sync_timing.values())).T
        sync_frames_array = np.vstack(tuple(sync_frames.values())).T.astype(int)

        if not dropped:
            no_dropped = np.all(sync_timing_array != -1, axis=1)
            sync_timing_array = sync_timing_array[no_dropped]
            sync_frames_array = sync_frames_array[no_dropped]
            ref_timing = ref_timing[no_dropped]

        return sync_timing_array, sync_frames_array, ref_timing

    def get_synchronized_image_sources(
        self,
        sources,
        master=None,
        perfect_master=False,
        dropped=True,
        max_sync_error=None,
    ):
        """
        返回同步后的图像源（imagesource.SynchronizedSource）。

        :param sources: 原始视频源（见 imagesource 模块）
        :param master: 参考相机
        :param perfect_master: 是否把 master 时间轴规整成稳定等间隔（不含掉帧）
        :param dropped: 是否允许掉帧（输出中出现 -1）
        :param max_sync_error: 最大允许对齐误差（默认取 master 帧间隔的一半）
        :return: {camera: imagesource.SynchronizedSource, ...}
        """
        assert self.model
        cameras = list(sources.keys())
        timestamps = {cam: sources[cam].timestamps_ms for cam in cameras}
        timing, frames, ref_timing = self.get_synchronized_frames(
            timestamps, master, perfect_master, dropped, max_sync_error
        )
        synchronized_sources = {
            cam: imagesource.SynchronizedSource(
                sources[cam],
                frames[:, cameras.index(cam)],
                timing[:, cameras.index(cam)] - ref_timing,
            )
            for cam in cameras
        }

        return synchronized_sources

    def to_json(self):
        return json.dumps({"model": self.model, "base_cam": self.base_cam})

    def to_yaml(self):
        return yaml.dump({"model": self.model, "base_cam": self.base_cam})

    def from_yaml(self, s):
        data = yaml.load(s)
        self.model = data["model"]
        self.base_cam = data["base_cam"]

    def from_json(self, s):
        data = json.loads(s)
        self.base_cam = data["base_cam"]


class LaserVideoSynchronization(FlashVideoSynchronization):
    """
    实验性功能：使用短激光脉冲（而不是闪光）进行同步。

    说明：
    - 当激光脉冲在画面中产生明显的眩光/光晕（影响多个列），使得“每一行”都有一定激光像素时效果最好；
    - 如果只是一个很小的激光点打在纹理复杂的表面上，信号可能过于稀疏，无法形成稳定的滚动快门斜坡，
      此时事件检测会不可靠。
    """

    def __init__(
        self,
        laser_color="green",
        mask_method="dominance",
        dominance_min=160,
        dominance_delta=60,
        hsv_s_min=60,
        hsv_v_min=140,
        diff_max_peak_thresh=20,
        ramp_detection_thresh=10,
        detect_negative=True,
    ):
        super().__init__()
        self.laser_color = laser_color
        self.mask_method = mask_method
        self.dominance_min = dominance_min
        self.dominance_delta = dominance_delta
        self.hsv_s_min = hsv_s_min
        self.hsv_v_min = hsv_v_min
        self.DIFFMAX_PEAK_THRESH = diff_max_peak_thresh
        self.RAMP_DETECTION_DIFF = ramp_detection_thresh
        self.detect_negative = detect_negative

    def detect_laser_events(self, filenames):
        config = {
            "hidden_scanlines": 0,
            "diff_max_peak_thresh": self.DIFFMAX_PEAK_THRESH,
            "ramp_detection_thresh": self.RAMP_DETECTION_DIFF,
            "detect_negative": bool(self.detect_negative),
            "laser_feature": {
                "laser_color": self.laser_color,
                "mask_method": self.mask_method,
                "dominance_min": self.dominance_min,
                "dominance_delta": self.dominance_delta,
                "hsv_s_min": self.hsv_s_min,
                "hsv_v_min": self.hsv_v_min,
            },
        }
        self.events = {
            cam: detect_laser_events_in_video(filename, config)
            for cam, filename in filenames.items()
        }

    def synchronize_by_frame_marker(self, cameras, offsets, base_cam=None):
        """
        基于“每路相机一个标记帧”的帧级同步。

        该方法刻意忽略滚动快门的按行时间：当激光点很小、并未照亮每行的大部分像素时更合适
        （此时事件的 row 位置更多反映“点的位置”，而不是“扫描时间”）。
        """
        if base_cam is None:
            base_cam = min(cameras)

        t_base = float(offsets[base_cam])
        self.base_cam = base_cam
        self.model = {base_cam: {"time_per_row": 0.0}}
        for cam in set(cameras) - {base_cam}:
            self.model[cam] = {
                "drift": 1.0,
                "shift": t_base - float(offsets[cam]),
                "time_per_row": 0.0,
            }

    @staticmethod
    def _estimate_frame_interval_ms(timestamps_ms):
        """
        从时间戳数组估计单帧间隔（ms）。

        使用“正差分的中位数”，以便对偶发的掉帧/重复帧更鲁棒。
        """
        if timestamps_ms is None:
            return float("nan")
        d = np.diff(np.asarray(timestamps_ms, dtype=float))
        d = d[np.isfinite(d) & (d > 0)]
        if len(d) == 0:
            return float("nan")
        return float(np.median(d))

    def synchronize_by_frame_marker_linear(
        self, cameras, offsets, timestamps_ms, base_cam=None
    ):
        """
        基于“单标记帧 + 漂移(drift)估计”的帧级同步。

        为什么需要 drift：
        - 只有一个标记（激光点首次出现）时，如果不同视频时间基准略有差异（FPS/时钟不同），仅靠 shift 会随时间漂移；
        - 这里用每路视频的帧时间戳估计一个简单的线性 drift。

        模型：
          global_time = frame_time_ms * drift + shift
        并固定所有相机的 time_per_row=0。

        :param cameras: 相机 id 列表/可迭代
        :param offsets: {cam: marker_frame_time_ms_in_cam_timebase}
        :param timestamps_ms: {cam: np.array([...])}（与 offsets 同一时间基准）
        :param base_cam: 参考相机 id
        """
        if base_cam is None:
            base_cam = min(cameras)

        t_base = float(offsets[base_cam])
        dt_base = self._estimate_frame_interval_ms(timestamps_ms.get(base_cam))

        self.base_cam = base_cam
        self.model = {base_cam: {"time_per_row": 0.0}}

        for cam in set(cameras) - {base_cam}:
            dt_cam = self._estimate_frame_interval_ms(timestamps_ms.get(cam))
            drift = 1.0
            if np.isfinite(dt_base) and np.isfinite(dt_cam) and dt_base > 0 and dt_cam > 0:
                drift = float(dt_base / dt_cam)

            # 对齐标记时间：offsets[cam] * drift + shift == offsets[base_cam]
            shift = t_base - float(offsets[cam]) * drift
            self.model[cam] = {"drift": drift, "shift": shift, "time_per_row": 0.0}

    def synchronize_by_frame_marker_events_linear(
        self,
        cameras,
        matched_times_ms,
        base_cam=None,
    ):
        """
        基于“多标记事件”的帧级同步。

        通过拟合 base_time ~= drift * cam_time + shift 来估计 (drift, shift)。
        当存在多次激光脉冲时，这种方式通常比“用帧间隔比值估 drift”更稳健。

        :param cameras: 相机 id 列表/可迭代
        :param matched_times_ms: {cam: np.array([...])}，各数组长度相同，且表示同一批“已匹配”的标记事件时间
        :param base_cam: 参考相机 id
        """
        cams = list(cameras)
        if base_cam is None:
            base_cam = min(cams)
        if base_cam not in cams:
            raise ValueError("base_cam must be included in cameras")
        if not matched_times_ms or base_cam not in matched_times_ms:
            raise ValueError("matched_times_ms must include base_cam")

        t_base = np.asarray(matched_times_ms[base_cam], dtype=float)
        self.base_cam = base_cam
        self.model = {base_cam: {"time_per_row": 0.0}}

        for cam in set(cams) - {base_cam}:
            t_cam = np.asarray(matched_times_ms.get(cam, []), dtype=float)
            mask = np.isfinite(t_base) & np.isfinite(t_cam)
            if int(mask.sum()) < 2:
                # 匹配点不足：退化为仅 shift（如果只有 1 个点则用它，否则置 0）
                if int(mask.sum()) == 1:
                    drift = 1.0
                    shift = float(t_base[mask][0] - t_cam[mask][0])
                else:
                    drift = 1.0
                    shift = 0.0
                self.model[cam] = {"drift": drift, "shift": shift, "time_per_row": 0.0}
                continue

            X = t_cam[mask].reshape(-1, 1)
            y = t_base[mask]
            lr = linear_model.LinearRegression()
            lr.fit(X, y)
            drift = float(lr.coef_[0])
            shift = float(lr.intercept_)
            self.model[cam] = {"drift": drift, "shift": shift, "time_per_row": 0.0}


class ScreenVideoSynchronization(FlashVideoSynchronization):
    """
    使用“手机屏幕红/白多次跳变”作为同步标记的同步器。

    这个标记的目标是替代激光笔：屏幕占据画面较大区域时，红/白变化更容易、也更稳定地被检测出来。

    实现思路：
    - 每个视频先自动检测手机屏幕 ROI（可通过 --screen-roi 手动覆盖）
    - 在 ROI 内计算每帧红色像素占比，形成 1D 信号
    - 用滞回阈值 + 连续帧确认找出“白->红 / 红->白”的边沿，作为事件
    - 复用现有事件匹配与线性模型拟合（drift/shift），time_per_row 固定为 0
    """

    def __init__(
        self,
        *,
        roi_mode="auto",
        roi_xywh=None,
        roi_samples=12,
        roi_start_skip=0,
        roi_pad=10,
        downscale_max=240,
        hsv_s_min=60,
        hsv_v_min=40,
        smooth_window=5,
        min_state_run=3,
        init_frames=30,
        hyst_min=0.02,
        hyst_ratio=0.1,
        match_closeness_ms=200,
    ):
        super().__init__()

        self.roi_mode = roi_mode
        self.roi_xywh = roi_xywh
        self.roi_samples = int(roi_samples)
        self.roi_start_skip = int(roi_start_skip)
        self.roi_pad = int(roi_pad)
        self.downscale_max = int(downscale_max)
        self.hsv_s_min = int(hsv_s_min)
        self.hsv_v_min = int(hsv_v_min)
        self.smooth_window = int(smooth_window)
        self.min_state_run = int(min_state_run)
        self.init_frames = int(init_frames)
        self.hyst_min = float(hyst_min)
        self.hyst_ratio = float(hyst_ratio)

        # 屏幕跳变的边沿间隔通常较大，适当放宽匹配窗口能提高鲁棒性
        self.MATCH_EVENTS_CLOSENESS_MS = float(match_closeness_ms)

    def detect_screen_events(self, filenames):
        """检测屏幕红/白跳变事件，结果写入 self.events。"""
        config = {
            "roi_mode": self.roi_mode,
            "roi_xywh": self.roi_xywh,
            "roi_samples": self.roi_samples,
            "roi_start_skip": self.roi_start_skip,
            "roi_pad": self.roi_pad,
            "downscale_max": self.downscale_max,
            "hsv_s_min": self.hsv_s_min,
            "hsv_v_min": self.hsv_v_min,
            "smooth_window": self.smooth_window,
            "min_state_run": self.min_state_run,
            "init_frames": self.init_frames,
            "hyst_min": self.hyst_min,
            "hyst_ratio": self.hyst_ratio,
        }
        self.events = {
            cam: detect_screen_events_in_video(filename, config)
            for cam, filename in filenames.items()
        }


def _estimate_offsets_from_event_matches(
    sync,
    cameras,
    *,
    base_cam=0,
    camera_time_ranges=None,
    bin_ms=20.0,
    top_k=80,
    max_base_pos=200,
    max_cam_pos=80,
    beam_width=200,
    require_same_sign=True,
):
    """
    从已检测的事件中估计粗略 offsets（cam_time - base_time）。

    为什么需要它：
      旧版 CLI 会直接取“每路相机的第一个 positive 事件”作为粗略 offset。
      如果某路相机漏掉了早期事件（或早期存在误检），就可能把不同的物理事件对齐到一起，
      导致秒级的同步错误。

    策略：
      - 以 base 相机为参考，枚举其它相机的候选 offsets（来自 positive 事件时间差的直方图/分箱）
      - 对候选做 beam search，最大化“全相机都能匹配上的事件数量”
      - 可选：要求全匹配事件在各相机的符号一致（positive/negative）

    返回：
      (offsets, score)
        - offsets: {cam: offset_ms, ...}，且 offsets[base_cam] == 0.0
        - 失败时返回 (None, 0)
    """

    cameras = list(cameras)
    if base_cam not in cameras:
        raise ValueError("base_cam must be included in cameras")
    if not sync.events:
        return None, 0

    def _pos_times(cam):
        ev = sync.events.get(cam)
        if ev is None or len(ev) == 0:
            return np.array([], dtype=float)
        return ev[ev["positive"]]["frame_time"].astype(float)

    def _score_offsets(cams_subset, offsets):
        # 统计“所有相机都有匹配”的行数；可选强制符号一致
        m = sync.__match_events__(cams_subset, offsets, base_cam=base_cam)
        full = ~np.isnan(m).any(axis=1)
        if not np.any(full):
            return 0
        idxs = m[full].astype(int)
        if not require_same_sign:
            return int(len(idxs))

        good = 0
        for row in idxs:
            signs = [
                bool(sync.events[cam][row[i]]["positive"])
                for i, cam in enumerate(cams_subset)
            ]
            if all(s == signs[0] for s in signs):
                good += 1
        return int(good)

    def _aligned_range_stats(cams_subset, offsets):
        # 对齐后的时间：aligned_time = cam_time - offsets[cam]
        if not camera_time_ranges:
            return 0.0, 0.0, 0.0
        starts = []
        ends = []
        for cam in cams_subset:
            t0, t1 = camera_time_ranges.get(cam, (None, None))
            if t0 is None or t1 is None:
                continue
            starts.append(float(t0) - float(offsets.get(cam, 0.0)))
            ends.append(float(t1) - float(offsets.get(cam, 0.0)))
        if not starts or not ends:
            return 0.0, 0.0, 0.0

        overlap = max(0.0, float(min(ends) - max(starts)))
        start_spread = float(max(starts) - min(starts))
        end_spread = float(max(ends) - min(ends))
        return overlap, start_spread, end_spread

    base_pos = _pos_times(base_cam)[: int(max_base_pos)]
    if len(base_pos) == 0:
        return None, 0

    if camera_time_ranges is None:
        # 尽力而为的兜底：假设所有视频从 t=0 开始，用“最后一个事件时间”近似结束时间
        camera_time_ranges = {}
        for cam in cameras:
            ev = sync.events.get(cam)
            if ev is None or len(ev) == 0:
                continue
            camera_time_ranges[cam] = (0.0, float(np.max(ev["frame_time"].astype(float))))

    cand = {}
    for cam in cameras:
        if cam == base_cam:
            continue
        t = _pos_times(cam)[: int(max_cam_pos)]
        if len(t) == 0:
            return None, 0
        diffs = (t.reshape(-1, 1) - base_pos.reshape(1, -1)).ravel()
        if len(diffs) == 0:
            cand_list = [0.0]
        else:
            b = np.round(diffs / float(bin_ms)) * float(bin_ms)
            vals, cnt = np.unique(b, return_counts=True)
            order = np.argsort(cnt)[::-1]
            cand_list = [float(v) for v in vals[order][: int(top_k)]]
            if 0.0 not in cand_list:
                cand_list.append(0.0)
        cand[cam] = cand_list

    cams_order = [c for c in sorted(cameras) if c != base_cam]
    partials = [({base_cam: 0.0}, 0)]
    for cam in cams_order:
        expanded = []
        for off, _prev_score in partials:
            for d in cand.get(cam, [0.0]):
                off2 = dict(off)
                off2[cam] = float(d)
                cams_subset = [base_cam] + [c for c in cams_order if c in off2]
                s = _score_offsets(cams_subset, off2)
                overlap, start_spread, end_spread = _aligned_range_stats(cams_subset, off2)
                abs_sum = float(sum(abs(float(v)) for v in off2.values()))
                expanded.append((int(s), float(overlap), -float(end_spread), -float(start_spread), -abs_sum, off2))

        expanded.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]), reverse=True)
        new_partials = []
        seen = set()
        for s, _overlap, _neg_end_spread, _neg_start_spread, _neg_abs_sum, off2 in expanded:
            key = tuple(sorted((int(k), float(v)) for k, v in off2.items()))
            if key in seen:
                continue
            seen.add(key)
            new_partials.append((off2, int(s)))
            if len(new_partials) >= int(beam_width):
                break
        partials = new_partials
        if not partials:
            return None, 0

    best_off = None
    best_score = -1
    best_overlap = -1.0
    best_neg_end_spread = float("-inf")
    best_neg_start_spread = float("-inf")
    best_neg_abs_sum = float("-inf")
    for off, _s in partials:
        cams_subset = [base_cam] + [c for c in cams_order if c in off]
        s = _score_offsets(cams_subset, off)
        overlap, start_spread, end_spread = _aligned_range_stats(cams_subset, off)
        neg_end_spread = -float(end_spread)
        neg_start_spread = -float(start_spread)
        neg_abs_sum = -float(sum(abs(float(v)) for v in off.values()))
        if (s, overlap, neg_end_spread, neg_start_spread, neg_abs_sum) > (
            best_score,
            best_overlap,
            best_neg_end_spread,
            best_neg_start_spread,
            best_neg_abs_sum,
        ):
            best_score = int(s)
            best_overlap = float(overlap)
            best_neg_end_spread = float(neg_end_spread)
            best_neg_start_spread = float(neg_start_spread)
            best_neg_abs_sum = float(neg_abs_sum)
            best_off = off

    if best_off is None or best_score <= 0:
        return None, 0

    # 确保 offsets 中包含所有相机（缺失的补 0）
    for cam in cameras:
        if cam not in best_off:
            best_off[cam] = 0.0
    best_off[base_cam] = 0.0
    return best_off, int(best_score)


def main():
    """视频同步命令行入口。"""
    import os
    import argparse
    import cv2
    import shutil
    from tqdm import tqdm
    import matplotlib.pylab as plt
    import imagesource
    from montage import Montage

    parser = argparse.ArgumentParser(
        description="基于事件标记（闪光/激光/手机红白屏幕跳变）同步多路视频。"
    )
    parser.add_argument("files", nargs="+", type=str, help="input video files")
    parser.add_argument(
        "--marker",
        choices=["flash", "laser", "screen"],
        default="flash",
        help="同步标记类型：flash/laser/screen（默认：flash）",
    )
    parser.add_argument(
        "--laser-color",
        choices=["green", "red", "auto"],
        default="green",
        help="laser color to detect when --marker laser is used (default: green)",
    )
    parser.add_argument(
        "--laser-mask-method",
        choices=["dominance", "hsv", "hsv+dominance"],
        default="dominance",
        help="laser pixel mask method (default: dominance)",
    )
    parser.add_argument(
        "--laser-dominance-min",
        type=int,
        default=160,
        help="minimum value of dominant color channel for dominance mask (0-255)",
    )
    parser.add_argument(
        "--laser-dominance-delta",
        type=int,
        default=60,
        help="dominance margin over other channels for dominance mask (0-255)",
    )
    parser.add_argument(
        "--laser-sync-model",
        choices=["frame", "linear", "rolling"],
        default="linear",
        help="laser synchronization model: frame aligns by marker frame only; "
        "linear also estimates drift from timestamps; rolling fits row timing too",
    )
    parser.add_argument(
        "--laser-s-min",
        type=int,
        default=60,
        help="minimum HSV saturation for laser detection (0-255)",
    )
    parser.add_argument(
        "--laser-v-min",
        type=int,
        default=140,
        help="minimum HSV value for laser detection (0-255)",
    )
    parser.add_argument(
        "--laser-diff-peak-thresh",
        type=int,
        default=20,
        help="event detection threshold on max(frame_diff) when --marker laser is used",
    )
    parser.add_argument(
        "--laser-ramp-thresh",
        type=int,
        default=10,
        help="event detection threshold inside the per-row diff profile when --marker laser is used",
    )
    parser.add_argument(
        "--laser-fallback",
        choices=["none", "flash"],
        default="flash",
        help="when --marker laser is used but the laser marker looks unreliable, "
        "fallback to flash synchronization instead (default: flash)",
    )

    # 屏幕（手机播放红/白跳变视频）标记参数
    parser.add_argument(
        "--screen-roi-mode",
        choices=["auto", "full"],
        default="auto",
        help="screen marker ROI 模式：auto 自动检测矩形屏幕；full 使用全图（默认：auto）",
    )
    parser.add_argument(
        "--screen-roi",
        type=str,
        default=None,
        help="手动指定 screen marker ROI，格式：x,y,w,h（例如 100,200,800,1200）。优先级高于 --screen-roi-mode",
    )
    parser.add_argument(
        "--screen-s-min",
        type=int,
        default=60,
        help="screen marker 红色检测 HSV 饱和度下限（0-255，默认：60）",
    )
    parser.add_argument(
        "--screen-v-min",
        type=int,
        default=40,
        help="screen marker 红色检测 HSV 亮度下限（0-255，默认：40）",
    )
    parser.add_argument(
        "--screen-smooth-window",
        type=int,
        default=5,
        help="screen marker 1D 信号平滑窗口（帧数，默认：5）",
    )
    parser.add_argument(
        "--screen-min-state-run",
        type=int,
        default=3,
        help="screen marker 状态切换最少连续帧数（默认：3）",
    )
    parser.add_argument(
        "--screen-match-closeness-ms",
        type=float,
        default=200.0,
        help="screen marker 事件匹配时间窗口（ms，默认：200）",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="delete ./joblib cache before processing (useful if inputs changed but filenames stayed the same)",
    )
    parser.add_argument(
        "--write-preview", type=str, help="write synchronized preview montage"
    )
    parser.add_argument(
        "--out-synchronized-dir",
        type=str,
        help="write input files synchronized to a directory",
    )
    parser.add_argument(
        "--show-events", action="store_true", help="show a chart with detected events"
    )
    # 向后兼容的别名
    parser.add_argument(
        "--show-flashes",
        dest="show_events",
        action="store_true",
        help="alias for --show-events",
    )
    parser.add_argument(
        "--model-json", action="store_true", help="print synchronization model in json"
    )
    parser.add_argument(
        "--model-yaml", action="store_true", help="print synchronization model in yaml"
    )
    args = parser.parse_args()
    n_inputs = len(args.files)
    if n_inputs < 2:
        parser.error("provide at least two input video files")

    filenames = {i: filename for i, filename in enumerate(args.files)}

    if args.clear_cache:
        cache_dir = os.path.join(os.getcwd(), "joblib")
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir)

    def _parse_roi_xywh_arg(s):
        if s is None:
            return None
        s = str(s).strip()
        if not s:
            return None
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 4:
            raise ValueError("--screen-roi 格式必须是 x,y,w,h（四个整数）")
        return tuple(int(p) for p in parts)

    # 构造同步器（激光的 frame/linear 模式可能会跳过事件检测）
    if args.marker == "flash":
        sync = FlashVideoSynchronization()
    elif args.marker == "laser":
        sync = LaserVideoSynchronization(
            laser_color=args.laser_color,
            mask_method=args.laser_mask_method,
            dominance_min=args.laser_dominance_min,
            dominance_delta=args.laser_dominance_delta,
            hsv_s_min=args.laser_s_min,
            hsv_v_min=args.laser_v_min,
            diff_max_peak_thresh=args.laser_diff_peak_thresh,
            ramp_detection_thresh=args.laser_ramp_thresh,
        )
    elif args.marker == "screen":
        sync = ScreenVideoSynchronization(
            roi_mode=args.screen_roi_mode,
            roi_xywh=_parse_roi_xywh_arg(args.screen_roi),
            hsv_s_min=args.screen_s_min,
            hsv_v_min=args.screen_v_min,
            smooth_window=args.screen_smooth_window,
            min_state_run=args.screen_min_state_run,
            match_closeness_ms=args.screen_match_closeness_ms,
        )
    else:
        raise ValueError(f"Unsupported marker {args.marker!r}")

    need_events = (args.marker in {"flash", "screen"}) or (
        args.marker == "laser"
        and (args.laser_sync_model == "rolling" or args.show_events)
    )
    if need_events:
        if args.marker == "flash":
            sync.detect_flash_events(filenames)
        elif args.marker == "laser":
            sync.detect_laser_events(filenames)
        else:
            sync.detect_screen_events(filenames)

    def _validate_timestamps(source, filename):
        ts = source.timestamps_ms
        if ts is None or len(ts) < 2:
            raise RuntimeError(f"Failed to extract timestamps for {filename!r} (ffprobe output missing frames).")
        # ffprobe 的帧数通常应接近 cv2 的 frame_count；差距很大往往意味着 joblib 缓存陈旧
        if source.frame_count is not None and not math.isinf(source.frame_count):
            fc = int(round(float(source.frame_count)))
            if fc > 0:
                ratio = float(len(ts)) / float(fc)
                if ratio < 0.5:
                    raise RuntimeError(
                        f"Timestamps look truncated for {filename!r}: len(timestamps)={len(ts)} vs frame_count={fc}. "
                        "This is usually caused by stale ./joblib cache. Remove ./joblib or pass --clear-cache."
                    )
                if ratio < 0.9:
                    logging.warning(
                        "timestamps count mismatch for %s: len(timestamps)=%d vs frame_count=%d (ratio=%.3f)",
                        filename,
                        len(ts),
                        fc,
                        ratio,
                    )

    # 加载视频并提取每帧时间戳（同步与输出都需要）
    sources = {}
    for cam, filename in filenames.items():
        sources[cam] = imagesource.TimedVideoSource(filename)
        sources[cam].extract_timestamps()
        _validate_timestamps(sources[cam], filename)

    # 先计算每路相机的激光标记帧（供所有激光同步模型复用）
    laser_marker_frames = None
    laser_marker_quality = None
    laser_marker_meta = None
    laser_marker_candidates = None
    if args.marker == "laser":
        laser_feature_cfg = {
            "laser_color": args.laser_color,
            "mask_method": args.laser_mask_method,
            "dominance_min": args.laser_dominance_min,
            "dominance_delta": args.laser_dominance_delta,
            "hsv_s_min": args.laser_s_min,
            "hsv_v_min": args.laser_v_min,
        }
        laser_marker_frames = {}
        laser_marker_quality = {}
        laser_marker_candidates = {}
        for cam in range(n_inputs):
            feats = extract_laser_features(filenames[cam], config=laser_feature_cfg)
            total = feats.sum(axis=0)
            ts = sources[cam].timestamps_ms

            # 从“每帧激光像素总数”的 1D 序列中提取候选出现点
            cand, meta = _laser_marker_candidates_from_total(total, ts, top_k=60)
            diff_total = meta.get("diff_total")
            diff_max = float(meta.get("diff_max", 0.0))

            naive_frame_on = 0
            if diff_total is not None and len(diff_total) > 0:
                naive_frame_on = int(np.argmax(diff_total)) + 1

            # 为每路相机保留一个稳定的 fallback 标记，同时保留更丰富的候选集合，
            # 供跨相机的共识匹配使用。
            cand_by_frame = {int(c["frame"]): dict(c) for c in cand}
            if naive_frame_on and naive_frame_on not in cand_by_frame:
                dv = float(diff_total[naive_frame_on - 1]) if naive_frame_on - 1 < len(diff_total) else 0.0
                t_ms = float(ts[min(naive_frame_on, len(ts) - 1)]) if ts is not None and len(ts) else float(naive_frame_on)
                cand_by_frame[naive_frame_on] = {"frame": int(naive_frame_on), "t_ms": float(t_ms), "diff": float(dv)}

            # 对强峰做形状筛选（偏向“点状 onset”，用于抑制条纹/大色块误检）
            cand_sorted = sorted(cand_by_frame.values(), key=lambda x: float(x.get("diff", 0.0)), reverse=True)
            candidate_frames_shape = [int(c["frame"]) for c in cand_sorted[:20] if float(c.get("diff", 0.0)) > 0]
            picked = _pick_laser_marker_frame_by_shape(
                filenames[cam],
                candidate_frames_shape,
                laser_feature_cfg,
                area_min_px=5,  # 允许较暗的点
                aspect_max=1.6,
                fill_min=0.2,
            )

            # 每路相机的 fallback 选择（shape 优先，其次 naive）
            fallback_frame_on = int(picked) if picked is not None else int(naive_frame_on)
            if fallback_frame_on <= 0:
                fallback_frame_on = 0

            # 确保 fallback 帧也出现在候选列表中（便于后续可视化/共识匹配）
            if picked is not None and int(picked) not in cand_by_frame and diff_total is not None:
                f = int(picked)
                if 1 <= f <= len(diff_total):
                    dv = float(diff_total[f - 1])
                else:
                    dv = 0.0
                t_ms = float(ts[min(f, len(ts) - 1)]) if ts is not None and len(ts) else float(f)
                cand_by_frame[f] = {"frame": int(f), "t_ms": float(t_ms), "diff": float(dv)}

            laser_marker_frames[cam] = int(fallback_frame_on)
            laser_marker_candidates[cam] = list(cand_by_frame.values())
            laser_marker_quality[cam] = {
                "diff_max": float(diff_max),
                "naive_frame": int(naive_frame_on),
                "shape_frame": int(picked) if picked is not None else None,
                "n_candidates": int(len(cand_by_frame)),
            }

        # 多相机共识：跨视频选出“同一次物理激光脉冲”对应的标记
        laser_marker_meta = {"mode": "single"}
        if args.laser_sync_model in {"frame", "linear"} and laser_marker_candidates:
            # 过滤候选：强调强 onset，减少跨相机在“低 diff 噪声峰”上的偶然匹配
            consensus_candidates = {}
            abs_gate = float(args.laser_diff_peak_thresh)
            rel_gate = 0.2
            for cam in range(n_inputs):
                all_c = list(laser_marker_candidates.get(cam) or [])
                if not all_c:
                    consensus_candidates[cam] = []
                    continue

                diff_max = float(laser_marker_quality.get(cam, {}).get("diff_max", 0.0))
                sorted_c = sorted(all_c, key=lambda x: float(x.get("diff", 0.0)), reverse=True)

                if diff_max >= abs_gate and diff_max > 0:
                    gate = max(abs_gate, diff_max * rel_gate)
                    keep = [c for c in all_c if float(c.get("diff", 0.0)) >= gate]
                else:
                    # 如果该相机激光很暗，则保留一个较小的 top 集合
                    keep = list(sorted_c[:10])

                # 始终把每路相机的 fallback（shape/naive）也加入候选，避免被过滤掉
                fb = int(laser_marker_frames.get(cam, 0))
                if fb > 0:
                    for c in all_c:
                        if int(c.get("frame", -1)) == fb:
                            keep.append(c)
                            break

                # 按帧号去重（保留 diff 更大的那个）
                byf = {}
                for c in keep:
                    f = int(c.get("frame", 0))
                    if f <= 0:
                        continue
                    if (f not in byf) or (float(c.get("diff", 0.0)) > float(byf[f].get("diff", 0.0))):
                        byf[f] = c

                consensus_candidates[cam] = list(byf.values())
                if not consensus_candidates[cam] and sorted_c:
                    consensus_candidates[cam] = [sorted_c[0]]

            consensus_frames, consensus_meta = _pick_laser_marker_frames_consensus(
                consensus_candidates,
                range(n_inputs),
                base_cam=0,
                camera_time_ranges={
                    cam: (
                        float(sources[cam].timestamps_ms[0]),
                        float(sources[cam].timestamps_ms[-1]),
                    )
                    for cam in range(n_inputs)
                },
                match_closeness_ms=80,
                bin_ms=20.0,
                top_k=80,
                max_base_pos=200,
                max_cam_pos=80,
                beam_width=200,
            )
            if consensus_frames is not None:
                laser_marker_frames = consensus_frames
                laser_marker_meta = consensus_meta
                logging.info(
                    "laser marker consensus selected (n_full_matches=%s, score=%s)",
                    consensus_meta.get("n_full_matches"),
                    consensus_meta.get("offset_score"),
                )
            else:
                laser_marker_meta = {"mode": "single", **(consensus_meta or {})}
                logging.warning(
                    "laser marker consensus failed (%s); falling back to per-camera marker picks",
                    laser_marker_meta.get("reason"),
                )

    # 决定最终实际使用的 marker（激光可能因可靠性不足而回退到 flash）
    marker_used = args.marker
    if (
        args.marker == "laser"
        and args.laser_sync_model in {"frame", "linear"}
        and laser_marker_frames is not None
        and laser_marker_quality is not None
    ):
        consensus_ok = bool(laser_marker_meta and laser_marker_meta.get("mode") == "consensus")

        weak = []
        for cam in range(n_inputs):
            # “弱峰”评估基于“最终选中的标记帧”（而不是全局最大峰，全局峰可能是误检）
            selected_frame = int(laser_marker_frames[cam])
            selected_diff = 0.0
            for c in (laser_marker_candidates.get(cam) or []):
                if int(c.get("frame", -1)) == selected_frame:
                    selected_diff = float(c.get("diff", 0.0))
                    break
            laser_marker_quality[cam]["diff_selected"] = float(selected_diff)
            if float(selected_diff) < float(args.laser_diff_peak_thresh):
                weak.append(cam)

        missing = []
        strict_missing = []
        if (args.laser_mask_method or "dominance").lower() in {"dominance", "hsv+dominance", "dominance+hsv"}:
            strict_cfg = dict(laser_feature_cfg)
            # strict 检查仅作为“可靠性保护”：避免明显误检。
            # 但它不能太严苛，否则真实但较暗/偏橙的激光像素也会被滤掉。
            base_min = int(strict_cfg.get("dominance_min", 160))
            base_delta = int(strict_cfg.get("dominance_delta", 60))
            strict_cfg["dominance_min"] = max(base_min + 20, 180)
            strict_cfg["dominance_delta"] = max(base_delta, 60)

            for cam in range(n_inputs):
                frame_on = int(laser_marker_frames[cam])
                cap = cv2.VideoCapture(filenames[cam])
                ok0 = False
                frame0 = None
                if frame_on > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_on) - 1)
                    ok0, frame0 = cap.read()
                else:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_on))

                ok1, frame1 = cap.read()
                cap.release()

                strict_sum = 0
                normal_sum = 0
                if ok1:
                    mask1n = _laser_mask_from_bgr_with_config(frame1, laser_feature_cfg)
                    if ok0 and frame0 is not None:
                        mask0n = _laser_mask_from_bgr_with_config(frame0, laser_feature_cfg)
                        normal_sum = int((mask1n & (~mask0n)).sum())
                    else:
                        normal_sum = int(mask1n.sum())

                    mask1 = _laser_mask_from_bgr_with_config(frame1, strict_cfg)
                    if ok0 and frame0 is not None:
                        mask0 = _laser_mask_from_bgr_with_config(frame0, strict_cfg)
                        strict_sum = int((mask1 & (~mask0)).sum())
                    else:
                        strict_sum = int(mask1.sum())
                laser_marker_quality[cam]["normal_sum"] = int(normal_sum)
                laser_marker_quality[cam]["strict_sum"] = int(strict_sum)
                if int(normal_sum) == 0:
                    missing.append(cam)
                if int(strict_sum) == 0:
                    strict_missing.append(cam)

        # 可靠性策略：
        # - normal 检测在选中标记帧上完全看不到激光像素：判定不可用
        # - strict 检测看不到：只有在“没有找到多相机共识”时才判定不可用（strict 可能会滤掉真实但较暗/偏橙的激光）
        # - 峰值较弱：同样只有在没有共识时才判定不可用
        fatal = []
        fatal_reason = None
        if missing:
            fatal = missing
            fatal_reason = "missing_laser_pixels"
        elif strict_missing and not consensus_ok:
            fatal = strict_missing
            fatal_reason = "strict_missing_no_consensus"
        elif weak and not consensus_ok:
            fatal = weak
            fatal_reason = "weak_peak_no_consensus"

        if fatal:
            if args.laser_fallback == "flash":
                print(
                    "WARNING: laser marker looks unreliable "
                    f"(reason={fatal_reason}, weak_peak_cams={weak}, missing_cams={missing}, strict_missing_cams={strict_missing}); "
                    "falling back to flash synchronization."
                )
                marker_used = "flash"
                # 重新创建 flash 同步器，避免继承激光相关阈值
                sync = FlashVideoSynchronization()
                sync.detect_flash_events(filenames)
            else:
                raise RuntimeError(
                    "Laser marker looks unreliable "
                    f"(reason={fatal_reason}, weak_peak_cams={weak}, missing_cams={missing}, strict_missing_cams={strict_missing}). "
                    "Try --marker flash, adjust laser thresholds, or pass --laser-fallback flash."
                )
        elif weak or strict_missing:
            print(
                "WARNING: laser marker is weak in some cameras "
                f"(weak_peak_cams={weak}, strict_missing_cams={strict_missing}); continuing with laser sync."
            )

    # 用每路相机检测到的标记时间作为粗略 offset
    offsets = {}
    if marker_used == "laser" and args.laser_sync_model in {"frame", "linear"}:
        # 帧标记：直接使用“标记帧”的时间戳
        for cam in range(n_inputs):
            frame_on = int(laser_marker_frames[cam])
            ts = sources[cam].timestamps_ms
            if frame_on >= len(ts):
                frame_on = max(0, len(ts) - 1)
            offsets[cam] = float(ts[frame_on])
    else:
        # 事件标记（flash/screen），或滚动快门激光模型
        if marker_used in {"flash", "screen"}:
            est_offsets, est_score = _estimate_offsets_from_event_matches(
                sync,
                range(n_inputs),
                base_cam=0,
                camera_time_ranges={
                    cam: (
                        float(sources[cam].timestamps_ms[0]),
                        float(sources[cam].timestamps_ms[-1]),
                    )
                    for cam in range(n_inputs)
                },
                bin_ms=20.0,
                top_k=80,
                max_base_pos=200,
                max_cam_pos=80,
                beam_width=200,
                require_same_sign=True,
            )
            if est_offsets is not None:
                offsets = est_offsets
                print(
                    f"Auto-estimated {marker_used} offsets (cam_time - base_time) [ms], "
                    f"score={est_score}: {offsets}"
                )
            else:
                logging.warning(
                    f"Failed to auto-estimate {marker_used} offsets; falling back to first positive event per camera."
                )

        if not offsets:
            # 旧逻辑兜底：每路相机取第一个 positive 事件（激光滚动模型则尽量取落在标记帧的事件）
            matching_events = {}
            for cam in range(n_inputs):
                ev = sync.events[cam]
                if len(ev) == 0:
                    raise RuntimeError(
                        f"No events detected for input {cam}: {filenames[cam]}. "
                        "Try adjusting thresholds or verify the marker is visible."
                    )

                if marker_used == "laser":
                    frame_on = int(laser_marker_frames[cam])
                    idxs = np.nonzero((ev["frame"] == frame_on) & (ev["positive"]))[0]
                    if len(idxs) == 0:
                        idxs = np.nonzero(ev["positive"])[0]
                else:
                    idxs = np.nonzero(ev["positive"])[0]

                matching_events[cam] = int(idxs[0]) if len(idxs) else 0

            offsets = {
                cam: sync.events[cam][matching_events[cam]]["frame_time"]
                for cam in range(n_inputs)
            }

    if args.show_events:
        # 仅展示 positive 边沿
        sync.show_events(title=f"before alignment ({marker_used})")
        sync.show_events(offsets, title=f"after alignment ({marker_used})")
        plt.show()

    if marker_used == "laser":
        if args.laser_sync_model == "frame":
            sync.synchronize_by_frame_marker(offsets.keys(), offsets, base_cam=0)
        elif args.laser_sync_model == "linear":
            # 如果成功匹配到多次激光脉冲，优先用多标记拟合 drift/shift
            use_multi = False
            if laser_marker_meta and laser_marker_meta.get("mode") == "consensus":
                n_full = int(laser_marker_meta.get("n_full_matches") or 0)
                matched_times = laser_marker_meta.get("matched_times_ms")
                min_ratios = laser_marker_meta.get("full_match_min_ratio")
                if matched_times and n_full >= 2 and min_ratios and len(min_ratios) == n_full:
                    # 只使用较强的“全匹配”点来拟合 drift：弱/噪声匹配可能导致 drift 异常，
                    # 进而把可同步的重叠区间截得很短。
                    min_ratio_thresh = 0.2
                    keep = [i for i, r in enumerate(min_ratios) if float(r) >= float(min_ratio_thresh)]
                    if len(keep) >= 2:
                        matched_times_f = {
                            cam: np.asarray(times, dtype=float)[keep]
                            for cam, times in matched_times.items()
                        }
                        sync.synchronize_by_frame_marker_events_linear(
                            offsets.keys(),
                            matched_times_f,
                            base_cam=0,
                        )

                        # 用时间戳估计的 drift 对拟合结果做合理性检查
                        dt_base = sync._estimate_frame_interval_ms(sources[0].timestamps_ms)
                        bad = []
                        for cam in set(offsets.keys()) - {0}:
                            dt_cam = sync._estimate_frame_interval_ms(sources[cam].timestamps_ms)
                            drift_ts = 1.0
                            if np.isfinite(dt_base) and np.isfinite(dt_cam) and dt_base > 0 and dt_cam > 0:
                                drift_ts = float(dt_base / dt_cam)
                            drift_fit = float(sync.model.get(cam, {}).get("drift", 1.0))
                            if (not np.isfinite(drift_fit)) or drift_fit <= 0:
                                bad.append(cam)
                                continue
                            if abs(drift_fit - drift_ts) > 0.01:
                                bad.append(cam)
                        if bad:
                            logging.warning(
                                "multi-marker drift fit looks implausible for cams=%s; falling back to timestamp drift",
                                bad,
                            )
                        else:
                            use_multi = True

            if not use_multi:
                sync.synchronize_by_frame_marker_linear(
                    offsets.keys(),
                    offsets,
                    {cam: sources[cam].timestamps_ms for cam in sources},
                    base_cam=0,
                )
        else:
            sync.synchronize(offsets.keys(), offsets, base_cam=0)
    else:
        sync.synchronize(offsets.keys(), offsets, base_cam=0)
    model_description = sync.model_description()
    for cam in range(n_inputs):
        print("{}: {}".format(filenames[cam], model_description[cam]))

    if args.model_json:
        print(sync.to_json())

    if args.model_yaml:
        print(sync.to_yaml())

    # 获取按帧对齐后的同步视频源
    sources_sync = sync.get_synchronized_image_sources(
        sources, master=0, dropped=False
    )

    if args.write_preview:
        for source in sources_sync.values():
            source.rewind()
            source.source.color_conversion_from_bgr = None

        frame_size = (1920, 1080)
        montage = Montage(frame_size, (2, 2))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            args.write_preview, cv2.CAP_FFMPEG, fourcc, sources[0].fps(), frame_size
        )
        for _ in tqdm(range(len(sources_sync[0].frame_lookup_table))):
            imgs = [source.get_next_image() for source in sources_sync.values()]
            out_img = montage.montage(imgs)
            video_writer.write(out_img)
        video_writer.release()

    if args.out_synchronized_dir:
        os.makedirs(args.out_synchronized_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for source in sources_sync.values():
            source.rewind()
            source.source.color_conversion_from_bgr = None
        for cam in tqdm(sources_sync):
            img_width_height = sources[cam].get_next_image().shape[:2][::-1]

            video_writer = cv2.VideoWriter(
                os.path.join(args.out_synchronized_dir, os.path.basename(filenames[cam])),
                cv2.CAP_FFMPEG,
                fourcc,
                sources[0].fps(),
                img_width_height,
            )
            for _ in tqdm(range(len(sources_sync[cam].frame_lookup_table))):
                video_writer.write(sources_sync[cam].get_next_image())
            video_writer.release()


if __name__ == "__main__":
    main()
