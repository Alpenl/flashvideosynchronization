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
            frame_end = frame_start  # for logging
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
    Build a mask selecting hue values in one or more inclusive ranges.

    OpenCV HSV hue is in [0, 179].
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
    """Same as laser_mask_from_bgr(), but accepts an HSV image directly."""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    laser_color = (laser_color or "green").lower()
    if laser_color == "green":
        hue_ranges = [(40, 90)]
    elif laser_color == "red":
        # Phone cameras often render a red laser spot as orange-ish red, so keep a wider
        # low-hue band in addition to the wrap-around high-hue band.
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
    Detect likely laser pixels using an HSV threshold.

    This is intentionally conservative: it prefers missing weak laser pixels over
    picking up non-laser highlights.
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
    Detect laser pixels by strong single-channel dominance in BGR space.

    This is often more robust than HSV hue for phone videos where a red laser
    may shift towards orange and the hue becomes unstable.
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
        # No single-channel constraint.
        return np.ones(img_bgr.shape[:2], dtype=bool)
    raise ValueError(f"Unsupported laser_color={laser_color!r}. Use green/red/auto.")


@memory.cache
def extract_laser_features(filename, frame_start=0, frame_end=-1, config=None):
    image_source = imagesource.VideoSource(filename)
    return extract_laser_features_from_source(image_source, frame_start, frame_end, config)


def extract_laser_features_from_source(source, frame_start=0, frame_end=-1, config=None):
    """
    Build a rolling-shutter-friendly per-row feature image from a laser pulse.

    Unlike the flash implementation (median luminance), a laser dot can be
    sparse. For robust event detection we compute, for each frame and sensor
    row, a simple "how much laser is present" feature.

    Default feature (mask_method=dominance):
      - per-row count of pixels where the laser color channel strongly dominates

    The resulting array has shape [height_px, n_frames] and dtype float32.
    """
    if not config:
        config = {
            "laser_color": "green",  # green/red/auto
            "mask_method": "dominance",  # dominance/hsv/hsv+dominance
            "dominance_min": 160,
            "dominance_delta": 60,
            "hsv_s_min": 60,
            "hsv_v_min": 140,
        }

    # We want raw BGR frames for HSV thresholding.
    source.color_conversion_from_bgr = None
    features = []

    if frame_end == -1:
        if not math.isinf(source.frame_count):
            frame_end = int(source.frame_count)
            frame_range = range(frame_start, frame_end)
        else:
            frame_end = frame_start  # for logging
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
    Detect rolling-shutter events caused by short laser pulses.

    The output event schema matches detect_events_in_video() so the same
    synchronization model can be reused.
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
    Return the contiguous above-threshold run around the maximum.

    This is more tolerant to step-like profiles, which are more common when the
    signal is sparse (e.g. laser pixels instead of a full-frame flash).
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

    # Keep dtype consistent with ramp_detection() (float + nan).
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

    # merge events split between two frames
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
        )  # dict of record arrays, dtype=[('frame', int), ('position_px', float),
        #                               ('frame_time', float), ('positive', np.bool)]
        self.model = (
            {}
        )  # {cam: {'shift': x in ms, 'time_per_row':  y in ms, 'drift': z}, ...}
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
        Detect flash events in input video files.

        Store results in self.events.

        :param filenames: {cam: filename, ...}
        """
        # cashed using joblib.Memory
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
        TODO: plot estimated sub-frame time instead of frame time (use frame duration and image height)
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
        Filter out wrongly detected events:

        - events shorted than 0.9 or longer than 1.1 of the median event length
        - events starting on the image top (partial events)
        - events ending on the image bottom (partial events)
        - events in override_bad

        Fix events starts according to override_start.

        :param img_heights_px: image height for all cameras, {cam: height_px, ... }
        :param drop_events_on_top: drop events starting on the top (first row or first row after obsolete region)
        :param drop_events_on_bottom: drop events ending at the bottom (last row or last row before obsolete region)
        :param drop_longer_and_shorter: drop events of nonstandard length, apply only to events that are not split
        :param force_keep: force events to NOT BE filtered, specify events by a record array with frame, position
                        and positivity combination, e.g. {cam: [(frame, positive), (frame, positive)...], cam: ... }
        :param force_drop: force events to BE filtered, {cam: [(frame, position_px), (frame, position_px), ...], cam: ... }
        :param force_position: override event position, {cam: [(frame, horizontal position in px), ...], cam: ... }
        :param obsolete_regions: ignored stripes on the top and/or image bottom,
                                 {cam: {'top': top_px, 'bottom': bot_px}, ...}
        """

        # compute median event length in px for the cameras with the same img height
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

            # filter out events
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

            # if drop_longer_and_shorter:
            #     # apply filter only to the events that are not split (naturally shortened)
            #     event_length_px = median_event_length_px[img_heights_px[cam]]
            #     mask_bad |= mask_events_not_split[cam] & \
            #                 (((cam_events['end'] - cam_events['position_px']) < event_length_px * 0.9) |
            #                 ((cam_events['end'] - cam_events['position_px']) > event_length_px * 1.1))

            mask_bad |= override_bad_mask

            # force events to stay
            events[cam] = cam_events[~mask_bad | override_good_mask]
            # override event position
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
        Convert queries to table mask.

        :param table: record array
        :param queries: record array or None
        :return: boolean mask for table
        """
        if queries is not None and len(queries) > 0:
            # masked items in the list
            masks = []
            for row in queries:
                masks.append(
                    np.all([table[col] == row[col] for col in row.dtype.names], axis=0)
                )
            return reduce(np.logical_or, masks)
        else:
            # when queries not present, return empty (false) mask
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

        # plt.autoscale(tight=True)
        plt.tight_layout()

    def get_matched_events(self, cameras, offsets, base_cam=None):
        """
        Find corresponding events to the reference camera events.

        Events are matched when closer than self.MATCH_EVENTS_CLOSENESS_MS.

        TODO: use estimated sub-frame time for matching

        :param cameras: list of all cameras to use
        :param offsets: rough offsets between the cameras (e.g. based on frame times)
        :param base_cam: reference camera
        :return: dictionary of matched events for all cameras, e.g.:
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
        Find corresponding event indices to the reference camera events.

        Events are matched when closer than self.MATCH_EVENTS_CLOSENESS_MS.

        TODO: instead self.events[cam]['frame_time'] use sub frame estimate, this also solves the restriction
              of one event per frame (see the assert)

        :param cameras: list of all cameras to use
        :param offsets: rough offsets between the cameras (e.g. based on frame times)
        :param base_cam: reference camera
        :return: list of matched event indices or nans, e.g. [[0, 0], [1, 1], [2, 2], [3, nan], [4, nan]]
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
        # offsets e.g. {1: 82302.0, 3: 103713.0}
        # parameters e.g. {1: {'sensor_rows': 2625, 'mode_duration': 40}, ... }
        events_ij = self.get_matched_events([cam1, cam2], offsets, base_cam=cam1)
        # drift * t_f + shift + r / (R * fps)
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

        # model_ransac = linear_model.RANSACRegressor(linear_model.LinearRegression())
        # model_ransac.fit(X, y)
        # shift = model_ransac.estimator_.intercept_[0]
        # coef = model_ransac.estimator_.coef_[0]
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
        Fit synchronization model.

        :param cameras: set of cameras to synchronize
        :param offsets: e.g. {1: 82302.0, 3: 103713.0}
        :param base_cam: reference camera, if None then the camera with the smallest index is used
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
        # model_ransac = linear_model.RANSACRegressor(linear_model.LinearRegression(fit_intercept=False))
        # model_ransac.fit(X, y)
        # c = model_ransac.estimator_.coef_[0]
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
        Return global time for a frame time and row of a particular camera.

        :param cam:
        :param frame_time:
        :param row:
        :return:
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
        Return frame / row position for a synchronized time.

        :param cam: camera
        :param timestamps_ms: camera timestamps
        :param synchronized_time: queried synchronized time
        :return: frame, frame time [ms], row [px]; all in camera cam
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
        Return synchronized timestamps and frames for a single camera.

        When the synchronization error is bigger than max_sync_error (dropped frame), there will be -1 in place of
        corresponding timestamp and frame index.

        :param timestamps:
        :param master_timestamps:
        :param max_sync_error: maximum synchronization error in ms
        :return: synchronized_timestamps, synchronized_idx
        """
        if not max_sync_error:
            max_sync_error = (
                scipy.stats.mode(np.diff(master_timestamps))[0] / 2
            )  # half of the standard frame duration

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
        Return table of synchronized frame timings and frame indices.

        :param timestamps: frame timestamps for all cameras, {cam1: np.array([t1, t2, t3, ...]), cam2: ..., ...}
        :param master: reference camera
        :param perfect_master: fix timing of the master camera to be perfectly stable, without dropped frames
        :param dropped: allowed dropped frames (-1 in output arrays)
        :param max_sync_error: maximum synchronization error between master camera timing and other camera timings,
                               by default half of the master camera frame duration
        :return: sync_timing_array - synchronized timing for all cameras,
                 sync_frames_array - synchronized frame indices for all cameras
                 ref_timing - reference timing of the master camera
        """
        assert self.model
        assert isinstance(timestamps, dict)

        if not master:
            master = min(timestamps.keys())
        cameras = timestamps.keys()
        master_timing = self.get_time(master, timestamps[master])
        if perfect_master:
            # perfect master timing (no dropped frames)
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
        Return synchronized image sources.

        :param sources: image source, see imagesource module
        :param master: reference camera
        :param perfect_master: fix timing of the master camera to be perfectly stable, without dropped frames
        :param dropped: allowed dropped frames (-1 in output arrays)
        :param max_sync_error: maximum synchronization error between master camera timing and other camera timings,
                               by default half of the master camera frame duration
        :return: dict of synchronzed image sources, {camera: imagesource.SynchronizedSource, ...}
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
    Experimental: synchronize videos using short laser pulses instead of flashes.

    Notes:
    - This works best when the laser pulse creates a noticeable flare / bloom that
      affects many columns (so each row contains some laser pixels).
    - A tiny laser dot on a textured surface may be too sparse to form a stable
      rolling-shutter ramp; in that case event detection will be unreliable.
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
        Frame-level synchronization using a single marker frame per camera.

        This deliberately ignores rolling-shutter row timing. It is appropriate
        for a small laser dot that does NOT illuminate most pixels in each row
        (in that case, row positions mainly encode dot location, not scan time).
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
        Estimate per-frame interval from a timestamp array.

        Uses the median of positive diffs to be robust to occasional dropped/duplicated frames.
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
        Frame-level synchronization using a single marker frame per camera, plus a drift estimate.

        Why:
        - With only one marker (laser dot appearance), shift-only alignment can drift over time if
          the videos' timebases differ slightly (different FPS / clock rates).
        - We estimate a simple linear drift factor from each video's frame timestamps.

        Model:
          global_time = frame_time_ms * drift + shift
        with time_per_row fixed to 0 for all cameras.

        :param cameras: iterable of camera ids
        :param offsets: dict {cam: marker_frame_time_ms_in_cam_timebase}
        :param timestamps_ms: dict {cam: np.array([...])} (same timebase as offsets)
        :param base_cam: reference cam id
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

            # Align marker times: offsets[cam] * drift + shift == offsets[base_cam]
            shift = t_base - float(offsets[cam]) * drift
            self.model[cam] = {"drift": drift, "shift": shift, "time_per_row": 0.0}


def main():
    """Command line interface for video synchronization."""
    import os
    import argparse
    import cv2
    import shutil
    from tqdm import tqdm
    import matplotlib.pylab as plt
    import imagesource
    from montage import Montage

    parser = argparse.ArgumentParser(
        description="Synchronize multiple video files using rolling-shutter events (flash or laser)."
    )
    parser.add_argument("files", nargs="+", type=str, help="input video files")
    parser.add_argument(
        "--marker",
        choices=["flash", "laser"],
        default="flash",
        help="event marker to use for synchronization (default: flash)",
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
    # Backwards-compatible alias.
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

    # Construct synchronizer (event detection may be skipped for laser frame/linear).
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
    else:
        raise ValueError(f"Unsupported marker {args.marker!r}")

    need_events = (args.marker == "flash") or (
        args.marker == "laser"
        and (args.laser_sync_model == "rolling" or args.show_events)
    )
    if need_events:
        if args.marker == "flash":
            sync.detect_flash_events(filenames)
        else:
            sync.detect_laser_events(filenames)

    def _validate_timestamps(source, filename):
        ts = source.timestamps_ms
        if ts is None or len(ts) < 2:
            raise RuntimeError(f"Failed to extract timestamps for {filename!r} (ffprobe output missing frames).")
        # ffprobe output count should be close to cv2 frame_count; a huge mismatch is usually stale joblib cache.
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

    # Load video files and extract frame timestamps (needed for synchronization & output).
    sources = {}
    for cam, filename in filenames.items():
        sources[cam] = imagesource.TimedVideoSource(filename)
        sources[cam].extract_timestamps()
        _validate_timestamps(sources[cam], filename)

    # Compute laser marker frame indices once (for all laser sync models).
    laser_marker_frames = None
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
        for cam in range(n_inputs):
            feats = extract_laser_features(filenames[cam], config=laser_feature_cfg)
            total = feats.sum(axis=0)
            if len(total) < 2:
                frame_on = 0
            else:
                frame_on = int(np.argmax(np.diff(total))) + 1
            laser_marker_frames[cam] = frame_on

    # Use a detected marker appearance from each camera as a rough offset.
    offsets = {}
    if args.marker == "laser" and args.laser_sync_model in {"frame", "linear"}:
        # Frame marker: use the timestamp of the detected marker frame.
        for cam in range(n_inputs):
            frame_on = int(laser_marker_frames[cam])
            ts = sources[cam].timestamps_ms
            if frame_on >= len(ts):
                frame_on = max(0, len(ts) - 1)
            offsets[cam] = float(ts[frame_on])
    else:
        # Event marker (flash), or rolling-shutter laser model.
        matching_events = {}
        for cam in range(n_inputs):
            ev = sync.events[cam]
            if len(ev) == 0:
                raise RuntimeError(
                    f"No events detected for input {cam}: {filenames[cam]}. "
                    "Try adjusting thresholds or verify the marker is visible."
                )

            if args.marker == "laser":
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
        # shows only positive edges
        sync.show_events(title=f"before alignment ({args.marker})")
        sync.show_events(offsets, title=f"after alignment ({args.marker})")
        plt.show()

    if args.marker == "laser":
        if args.laser_sync_model == "frame":
            sync.synchronize_by_frame_marker(offsets.keys(), offsets, base_cam=0)
        elif args.laser_sync_model == "linear":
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

    # get frame synchronized image sources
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
