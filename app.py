from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse
import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

BASE = Path(__file__).resolve().parent
RTSP_URL = os.getenv("CAMERA_RTSP_URL", "").strip()
RTSP_SUB_URL = os.getenv("CAMERA_RTSP_SUB_URL", "").strip() or RTSP_URL
FRAME_SIZE = (1280, 720)
COLORS = {"shrimp": (0, 0, 255), "fish": (255, 160, 0)}

DEFAULT_WATERLINE_Y = int(os.getenv("WATERLINE_Y", "460"))
TRACKING_ENABLED = os.getenv("TRACKING_ENABLED", "1") != "0"
ROTATE_180 = os.getenv("ROTATE_180", "1") != "0"
WARMUP_FRAMES = 10
BG_ALPHA = 0.005
BG_DIFF_THRESH = 22
KEYFRAME_DIFF_THRESH = 10
KEYFRAME_FRAC = 0.04
KEYFRAME_PROTECT_DIFF = 34
FLICKER_ALPHA = 0.02
FLICKER_MAX = 0.25
HIGH_ISO_NOISE = 2.2
HIGH_ISO_CHROMA_STD = 3.2

SHRIMP_MIN_AREA = 12
SHRIMP_MAX_AREA = 3500
SHRIMP_MERGE_GAP = 18.0
SHRIMP_MERGE_MAX_DIM = 75.0
PLECO_MIN_AREA = int(os.getenv("PLECO_MIN_AREA", "700"))
PLECO_MAX_AREA = 15000
MOTION_MIN_AREA = 24
MOTION_MAX_AREA = 30000
GREEN_MAX_FRAC = 0.45

CHROMA_MIN_HITS = 3
CHROMA_MIN_HITS_NOISY = 5
CHROMA_MAX_MISSES = 18
MOTION_MIN_HITS = 4
MOTION_MIN_DISP = 20.0
MOTION_MIN_STRAIGHTNESS = 0.30
MOTION_MAX_MISSES = 15
MAX_MATCH_DIST_CHROMA = 42.0
MAX_MATCH_DIST_MOTION = 42.0
RED_LABEL_FRAC = 0.15
BLUE_LABEL_FRAC = 0.15
YELLOW_LABEL_FRAC = 0.20
FISH_MIN_AREA = float(os.getenv("FISH_MIN_AREA", "850"))
TRAIL_LENGTH = 30

K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K_SHRIMP_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_PLECO_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K_MOT_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


@asynccontextmanager
async def lifespan(_app):
    start_workers()
    yield


app = FastAPI(title="HomiQ Aquarium Tracker", lifespan=lifespan)
state_lock = threading.Lock()
frame_cond = threading.Condition(state_lock)
state = {
    "frame": None,
    "frame_seq": 0,
    "detections": [],
    "enabled": TRACKING_ENABLED,
    "waterline_y": DEFAULT_WATERLINE_Y,
    "warmup": True,
    "error": None,
    "inference_ms": None,
    "fps": 0.0,
    "reset_requested": False,
}


class SegmentationUpdate(BaseModel):
    enabled: bool


class ConfigUpdate(BaseModel):
    waterline_y: int = Field(ge=0, le=FRAME_SIZE[1] - 20)


@dataclass
class Track:
    source: str
    box: np.ndarray
    cx: float
    cy: float
    anchor_x: float
    anchor_y: float
    id: int = 0
    vx: float = 0.0
    vy: float = 0.0
    max_disp: float = 0.0
    path_len: float = 0.0
    hits: int = 1
    misses: int = 0
    score: float = 0.5
    green: float = 0.0
    area_ema: float = 0.0
    red_ema: float = 0.0
    blue_ema: float = 0.0
    yellow_ema: float = 0.0
    confirmed: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=TRAIL_LENGTH))

    @property
    def label(self) -> str:
        if self.source == "fish_chroma":
            return "fish"
        if (
            self.source == "shrimp_chroma"
            or self.red_ema >= RED_LABEL_FRAC
            or self.blue_ema >= BLUE_LABEL_FRAC
        ):
            return "shrimp"
        if self.yellow_ema >= YELLOW_LABEL_FRAC or self.area_ema >= FISH_MIN_AREA:
            return "fish"
        return "shrimp"


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1.0)


def box_gap(a, b):
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return float(np.hypot(dx, dy))


def max_channel_diff(a, b):
    diff = cv2.absdiff(a, b)
    c0, c1, c2 = cv2.split(diff)
    return cv2.max(cv2.max(c0, c1), c2)


def merge_nearby_shrimp(dets):
    if len(dets) <= 1:
        return dets
    used = [False] * len(dets)
    merged = []
    for i in range(len(dets)):
        if used[i]:
            continue
        used[i] = True
        group = [dets[i]]
        changed = True
        while changed:
            changed = False
            gx0 = min(d["box"][0] for d in group)
            gy0 = min(d["box"][1] for d in group)
            gx1 = max(d["box"][2] for d in group)
            gy1 = max(d["box"][3] for d in group)
            gbox = (gx0, gy0, gx1, gy1)
            for j in range(len(dets)):
                if used[j] or box_gap(gbox, dets[j]["box"]) > SHRIMP_MERGE_GAP:
                    continue
                db = dets[j]["box"]
                cw = max(gx1, db[2]) - min(gx0, db[0])
                ch = max(gy1, db[3]) - min(gy0, db[1])
                if max(cw, ch) <= SHRIMP_MERGE_MAX_DIM:
                    used[j] = True
                    group.append(dets[j])
                    changed = True
        if len(group) == 1:
            merged.append(group[0])
            continue
        box = np.array(
            [
                min(d["box"][0] for d in group),
                min(d["box"][1] for d in group),
                max(d["box"][2] for d in group),
                max(d["box"][3] for d in group),
            ],
            dtype=np.float32,
        )
        merged.append(
            {
                **group[0],
                "box": box,
                "cx": float((box[0] + box[2]) * 0.5),
                "cy": float((box[1] + box[3]) * 0.5),
                "area": sum(d["area"] for d in group),
                "score": max(d["score"] for d in group),
            }
        )
    return merged


def suppress_mirror_fish(dets):
    if len(dets) <= 1:
        return dets
    # Keep the brighter/warmer fish when its dimmer green-tinted glass reflection sits beside it.
    ordered = sorted(
        dets, key=lambda d: (d["med_a"] + 0.3 * d["med_v"], d["area"]), reverse=True
    )
    kept = []
    for det in ordered:
        bx0, by0, bx1, by1 = det["box"]
        bh = max(1.0, by1 - by0)
        is_mirror = False
        for other in kept:
            ox0, oy0, ox1, oy1 = other["box"]
            oh = max(1.0, oy1 - oy0)
            v_overlap = max(0.0, min(by1, oy1) - max(by0, oy0)) / min(bh, oh)
            h_gap = max(0.0, max(bx0 - ox1, ox0 - bx1))
            if v_overlap >= 0.6 and h_gap <= 30.0:
                is_mirror = True
                break
        if not is_mirror:
            kept.append(det)
    return kept


class AquariumTracker:
    def __init__(self, waterline_y=DEFAULT_WATERLINE_Y):
        self.waterline_y = waterline_y
        self.reset()

    def reset(self):
        self.bg_bgr = None
        self.prev_blur = None
        self.activity = None
        self.bg_a = None
        self.bg_b = None
        self.bg_v = None
        self.noise_ema = None
        self.frame_count = 0
        self.next_id = 1
        self.tracks = []

    @property
    def warming_up(self):
        return self.frame_count < WARMUP_FRAMES

    def _detect_warm(self, hsv, lab, y0, temporal_noisy):
        # Two-scale Lab a* contrast: tight scale pops tiny shrimp, wide scale captures the pleco
        # without flagging broad smooth warm sunset backlight.
        a_u8 = lab[:, :, 1]
        b_u8 = lab[:, :, 2]
        h, w = a_u8.shape
        a_bg_tight = cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(
                    a_u8, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA
                ),
                (0, 0),
                6,
            ),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        a_bg_wide = cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(
                    a_u8, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA
                ),
                (0, 0),
                12,
            ),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        ad_tight = cv2.subtract(a_u8, a_bg_tight)
        ad_wide = cv2.subtract(a_u8, a_bg_wide)
        mt, st = cv2.meanStdDev(ad_tight)
        mw, sw = cv2.meanStdDev(ad_wide)
        noisy = temporal_noisy or float(st[0, 0]) >= HIGH_ISO_CHROMA_STD
        thr_t = max(
            11,
            int(round(float(mt[0, 0]) + (6.2 if noisy else 4.5) * float(st[0, 0]))),
        )
        thr_w = max(
            8,
            int(round(float(mw[0, 0]) + (4.5 if noisy else 3.0) * float(sw[0, 0]))),
        )

        hue, sat, val = cv2.split(hsv)

        pleco_raw = (
            (hue >= 10)
            & (hue <= 23)
            & (sat >= 135)
            & (val >= 35)
            & (val <= 165)
            & (a_u8 >= 130)
            & (b_u8 >= 145)
            & (ad_wide >= thr_w)
        ).astype(np.uint8)
        pm = cv2.morphologyEx(pleco_raw, cv2.MORPH_OPEN, K_OPEN)
        pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, K_PLECO_CLOSE)

        fish_dets = []
        small_amber = []
        warm_fish_mask = np.zeros_like(pm)
        nf, lf, sf, cf = cv2.connectedComponentsWithStats(pm)
        for i in range(1, nf):
            x, y, bw, bh, area = sf[i]
            if area > PLECO_MAX_AREA:
                continue
            if area < PLECO_MIN_AREA:
                if area >= 80:
                    small_amber.append((x, y, bw, bh))
                continue
            sub = lf[y : y + bh, x : x + bw] == i
            med_a = float(np.median(a_u8[y : y + bh, x : x + bw][sub]))
            med_b = float(np.median(b_u8[y : y + bh, x : x + bw][sub]))
            med_v = float(np.median(val[y : y + bh, x : x + bw][sub]))
            med_h = float(np.median(hue[y : y + bh, x : x + bw][sub]))
            # Keep crimson close-up cherry shrimp out of fish_chroma; pleco is golden-amber.
            if med_h < 12.0 or (med_b - med_a) < 10.0:
                continue
            warm_fish_mask[max(0, y - 6) : y + bh + 6, max(0, x - 6) : x + bw + 6] = 1
            mean_dw = float(ad_wide[y : y + bh, x : x + bw][sub].mean())
            fish_dets.append(
                {
                    "source": "fish_chroma",
                    "box": np.array([x, y + y0, x + bw, y + bh + y0], dtype=np.float32),
                    "cx": float(cf[i][0]),
                    "cy": float(cf[i][1] + y0),
                    "area": float(area),
                    "score": float(np.clip(mean_dw / 25.0, 0.4, 1.0)),
                    "green": 0.0,
                    "red_frac": 0.0,
                    "blue_frac": 0.0,
                    "yellow_frac": 1.0,
                    "med_a": med_a,
                    "med_v": med_v,
                }
            )
        # Mask dimmer fragmented amber glass reflections next to a detected pleco so they cannot spawn shrimp boxes.
        for sx, sy, sbw, sbh in small_amber:
            sy_abs = sy + y0
            for fd in fish_dets:
                fx0, fy0, fx1, fy1 = fd["box"]
                if sy_abs + sbh >= fy0 - 8 and sy_abs <= fy1 + 8:
                    h_gap = max(0.0, max(sx - fx1, fx0 - (sx + sbw)))
                    if h_gap <= 45.0:
                        warm_fish_mask[
                            max(0, sy - 6) : sy + sbh + 6,
                            max(0, sx - 6) : sx + sbw + 6,
                        ] = 1
                        break
        fish_dets = suppress_mirror_fish(fish_dets)

        # Cap V <= 158 on orange hues (12..22) to exclude bright backlit sunset glass along black seams.
        warm_shrimp_hue = (hue <= 11) | (hue >= 165) | ((hue <= 22) & (val <= 158))
        shrimp_raw = (
            warm_shrimp_hue
            & (sat >= (145 if noisy else 110))
            & (val >= 25)
            & (a_u8 >= (135 if noisy else 130))
            & (ad_tight >= thr_t)
            & (warm_fish_mask == 0)
        ).astype(np.uint8)
        sm = cv2.morphologyEx(shrimp_raw, cv2.MORPH_OPEN, K_OPEN)
        closed = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, K_SHRIMP_CLOSE)

        min_area = 28 if noisy else SHRIMP_MIN_AREA
        shrimp_dets = []
        ns, _, ss, cs = cv2.connectedComponentsWithStats(closed)
        for i in range(1, ns):
            x, y, bw, bh, area = ss[i]
            if area < min_area or area > SHRIMP_MAX_AREA:
                continue
            sub_raw = sm[y : y + bh, x : x + bw] > 0
            if int(sub_raw.sum()) < min_area:
                continue
            mean_dt = float(ad_tight[y : y + bh, x : x + bw][sub_raw].mean())
            shrimp_dets.append(
                {
                    "source": "shrimp_chroma",
                    "box": np.array([x, y + y0, x + bw, y + bh + y0], dtype=np.float32),
                    "cx": float(cs[i][0]),
                    "cy": float(cs[i][1] + y0),
                    "area": float(area),
                    "score": float(np.clip((mean_dt - 6.0) / 32.0, 0.25, 1.0)),
                    "green": 0.0,
                    "red_frac": 1.0,
                    "blue_frac": 0.0,
                    "yellow_frac": 0.0,
                }
            )
        shrimp_dets = merge_nearby_shrimp(shrimp_dets)
        return fish_dets, shrimp_dets, (sm > 0) | (warm_fish_mask > 0), noisy

    def _detect_motion(self, blur, hsv, lab, warm_mask, chroma_dets, y0):
        a_u8 = lab[:, :, 1]
        b_u8 = lab[:, :, 2]
        hue, sat, val = cv2.split(hsv)

        if self.bg_bgr is None or self.bg_bgr.shape != blur.shape:
            self.bg_bgr = blur.astype(np.float32)
            self.prev_blur = blur
            self.activity = np.zeros(blur.shape[:2], dtype=np.float32)
            self.bg_a = a_u8.astype(np.float32)
            self.bg_b = b_u8.astype(np.float32)
            self.bg_v = val.astype(np.float32)
            return []

        step_diff = max_channel_diff(blur, self.prev_blur)
        self.prev_blur = blur
        step_mean = float(cv2.mean(step_diff)[0])
        if self.noise_ema is None:
            self.noise_ema = step_mean
        key_thresh = max(KEYFRAME_DIFF_THRESH, int(round(3.0 * self.noise_ema)))
        is_keyframe = step_mean > max(4.0, 2.5 * self.noise_ema) and cv2.countNonZero(
            (step_diff > key_thresh).astype(np.uint8)
        ) > (step_diff.size * KEYFRAME_FRAC)

        bg_u8 = cv2.convertScaleAbs(self.bg_bgr)
        diff = max_channel_diff(blur, bg_u8)

        if is_keyframe:
            # Absorb only small HEVC IDR quantization shifts so unconfirmed slow grazers stay visible.
            snap = diff <= max(KEYFRAME_PROTECT_DIFF, int(round(6.0 * self.noise_ema)))
            for track in self.tracks:
                if track.confirmed:
                    tx0, ty0, tx1, ty1 = track.box.astype(int)
                    snap[
                        max(0, ty0 - y0 - 8) : max(0, ty1 - y0 + 8),
                        max(0, tx0 - 8) : tx1 + 8,
                    ] = False
            self.bg_bgr[snap] = blur[snap].astype(np.float32)
            self.bg_a[snap] = a_u8[snap].astype(np.float32)
            self.bg_b[snap] = b_u8[snap].astype(np.float32)
            self.bg_v[snap] = val[snap].astype(np.float32)
            return []

        self.noise_ema = 0.9 * self.noise_ema + 0.1 * step_mean

        if self.frame_count <= WARMUP_FRAMES:
            cv2.accumulateWeighted(blur, self.bg_bgr, 0.2)
            cv2.accumulateWeighted(a_u8, self.bg_a, 0.2)
            cv2.accumulateWeighted(b_u8, self.bg_b, 0.2)
            cv2.accumulateWeighted(val, self.bg_v, 0.2)
            return []

        bg_a_u8 = cv2.convertScaleAbs(self.bg_a)
        bg_b_u8 = cv2.convertScaleAbs(self.bg_b)
        bg_v_u8 = cv2.convertScaleAbs(self.bg_v)
        bg_thresh = max(BG_DIFF_THRESH, int(round(6.5 * self.noise_ema)))
        fg_raw = diff > bg_thresh

        upd_mask = np.full(blur.shape[:2], 255, dtype=np.uint8)
        for track in self.tracks:
            if track.confirmed and track.misses == 0:
                tx0, ty0, tx1, ty1 = track.box.astype(int)
                upd_mask[
                    max(0, ty0 - y0 - 4) : max(0, ty1 - y0 + 4),
                    max(0, tx0 - 4) : tx1 + 4,
                ] = 0
        cv2.accumulateWeighted(blur, self.bg_bgr, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(a_u8, self.bg_a, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(b_u8, self.bg_b, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(val, self.bg_v, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(fg_raw.astype(np.uint8), self.activity, FLICKER_ALPHA)

        # Exclude green plant pixels and bright desaturated glass exposed when a green leaf sways away.
        green_curr = (hue >= 25) & (hue <= 90) & (sat >= 35) & (val >= 25) & (a_u8 <= 125)
        uncovered_glass = (bg_a_u8 <= 124) & (sat < 42) & (cv2.subtract(val, bg_v_u8) >= 12)
        fg = np.where(
            fg_raw & (~green_curr) & (~uncovered_glass) & (self.activity < FLICKER_MAX),
            np.uint8(255),
            np.uint8(0),
        )
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, K_OPEN)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, K_MOT_CLOSE)

        n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg)
        if n <= 1:
            return []

        # Measure blue shift relative to background so static blue LED glare on the filter stays excluded.
        b_drop = cv2.subtract(bg_b_u8, b_u8)
        yellow = (hue >= 12) & (hue <= 24) & (sat >= 120) & (val >= 40) & (b_u8 >= 145)
        blue = (
            (hue >= 92)
            & (hue <= 132)
            & (sat >= 85)
            & (val >= 15)
            & (b_u8 <= 122)
            & (b_drop >= 5)
        )

        dets = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MOTION_MIN_AREA or area > MOTION_MAX_AREA:
                continue
            if y <= 2 and bh <= 10 and bw > bh * 2.5:
                continue
            sub = labels[y : y + bh, x : x + bw] == i
            box = np.array([x, y + y0, x + bw, y + bh + y0], dtype=np.float32)
            w_frac = float(warm_mask[y : y + bh, x : x + bw][sub].mean())
            if w_frac >= 0.20 or any(box_iou(box, cd["box"]) > 0.2 for cd in chroma_dets):
                continue
            g_frac = float(green_curr[y : y + bh, x : x + bw][sub].mean())
            if g_frac > GREEN_MAX_FRAC:
                continue
            b_frac = float(blue[y : y + bh, x : x + bw][sub].mean())
            y_frac = float(yellow[y : y + bh, x : x + bw][sub].mean())
            dets.append(
                {
                    "source": "motion",
                    "box": box,
                    "cx": float(centroids[i][0]),
                    "cy": float(centroids[i][1] + y0),
                    "area": float(area),
                    "score": float(np.clip(area / 350.0, 0.25, 0.99)),
                    "green": g_frac,
                    "red_frac": 0.0,
                    "blue_frac": b_frac,
                    "yellow_frac": y_frac,
                }
            )
        return dets

    def update(self, frame, waterline_y=None):
        if waterline_y is not None and waterline_y != self.waterline_y:
            self.waterline_y = waterline_y
            self.reset()

        self.frame_count += 1
        y0 = int(np.clip(self.waterline_y, 0, frame.shape[0] - 20))
        roi = frame[y0:, :]
        temporal_noisy = self.noise_ema is not None and self.noise_ema > HIGH_ISO_NOISE
        ksize = (5, 5) if temporal_noisy else (3, 3)
        blur = cv2.GaussianBlur(roi, ksize, 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

        fish_dets, shrimp_dets, warm_mask, noisy = self._detect_warm(
            hsv, lab, y0, temporal_noisy
        )
        chroma_dets = fish_dets + shrimp_dets
        mot_dets = self._detect_motion(blur, hsv, lab, warm_mask, chroma_dets, y0)
        dets = chroma_dets + mot_dets

        min_chroma_hits = CHROMA_MIN_HITS_NOISY if noisy else CHROMA_MIN_HITS
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            big = 1e6
            cost = np.full((len(self.tracks), len(dets)), big, dtype=np.float32)
            for ti, track in enumerate(self.tracks):
                px = track.cx + track.vx
                py = track.cy + track.vy
                mot_gate = MAX_MATCH_DIST_MOTION * (1.3 if track.confirmed else 1.0)
                for di, det in enumerate(dets):
                    dist = float(np.hypot(px - det["cx"], py - det["cy"]))
                    if track.source != det["source"]:
                        if "fish_chroma" in (track.source, det["source"]):
                            continue
                        if dist > 26.0:
                            continue
                        dist += 12.0
                    gate = MAX_MATCH_DIST_CHROMA if track.source != "motion" else mot_gate
                    if dist <= gate:
                        cost[ti, di] = dist
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] >= big:
                    continue
                matched_t.add(r)
                matched_d.add(c)
                track = self.tracks[r]
                det = dets[c]
                dx = det["cx"] - track.cx
                dy = det["cy"] - track.cy
                track.path_len += float(np.hypot(dx, dy))
                track.vx = 0.5 * track.vx + 0.5 * dx
                track.vy = 0.5 * track.vy + 0.5 * dy
                track.cx, track.cy = det["cx"], det["cy"]
                track.box = det["box"]
                track.hits += 1
                track.misses = 0
                track.score = det["score"]
                track.green = det["green"]
                track.area_ema = 0.7 * track.area_ema + 0.3 * det["area"]
                if det["source"] != "motion":
                    track.source = det["source"]
                track.red_ema = 0.7 * track.red_ema + 0.3 * det["red_frac"]
                track.blue_ema = 0.7 * track.blue_ema + 0.3 * det["blue_frac"]
                track.yellow_ema = 0.7 * track.yellow_ema + 0.3 * det["yellow_frac"]
                disp = float(np.hypot(track.cx - track.anchor_x, track.cy - track.anchor_y))
                if disp > track.max_disp:
                    track.max_disp = disp
                track.trail.append((int(round(track.cx)), int(round(track.cy))))
                if not track.confirmed:
                    if track.source != "motion" and track.hits >= min_chroma_hits:
                        track.confirmed = True
                        track.id = self.next_id
                        self.next_id += 1
                    elif (
                        track.hits >= MOTION_MIN_HITS
                        and track.max_disp >= MOTION_MIN_DISP
                        and (track.max_disp / max(track.path_len, 1.0))
                        >= MOTION_MIN_STRAIGHTNESS
                    ):
                        track.confirmed = True
                        track.id = self.next_id
                        self.next_id += 1

        survivors = []
        for ti, track in enumerate(self.tracks):
            if ti not in matched_t:
                track.misses += 1
                track.vx *= 0.7
                track.vy *= 0.7
                track.cx += track.vx
                track.cy += track.vy
                track.box = track.box + np.array(
                    [track.vx, track.vy, track.vx, track.vy], dtype=np.float32
                )
            max_misses = CHROMA_MAX_MISSES if track.source != "motion" else MOTION_MAX_MISSES
            if track.misses <= max_misses:
                survivors.append(track)
        self.tracks = survivors

        for di, det in enumerate(dets):
            if di in matched_d:
                continue
            track = Track(
                source=det["source"],
                box=det["box"],
                cx=det["cx"],
                cy=det["cy"],
                anchor_x=det["cx"],
                anchor_y=det["cy"],
                area_ema=det["area"],
                score=det["score"],
                green=det["green"],
                red_ema=det["red_frac"],
                blue_ema=det["blue_frac"],
                yellow_ema=det["yellow_frac"],
            )
            track.trail.append((int(round(track.cx)), int(round(track.cy))))
            self.tracks.append(track)

        return [
            {
                "id": track.id,
                "label": track.label,
                "color": COLORS[track.label],
                "box": track.box.copy(),
                "score": float(track.score),
                "green": float(track.green),
                "speed": round(float(np.hypot(track.vx, track.vy)), 2),
                "trail": list(track.trail),
            }
            for track in self.tracks
            if track.confirmed and track.misses <= 4
        ]


def open_capture(url):
    params = []
    if hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):
        params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def capture_loop():
    capture = None
    current_url = None
    while True:
        with state_lock:
            enabled = state["enabled"]
            url = RTSP_URL if enabled else RTSP_SUB_URL
        if url != current_url:
            if capture is not None:
                capture.release()
            capture = open_capture(url)
            current_url = url
        if not capture.isOpened():
            with state_lock:
                state["error"] = "Could not open camera RTSP stream"
            time.sleep(2)
            current_url = None
            continue
        ok, frame = capture.read()
        if not ok:
            capture.release()
            current_url = None
            time.sleep(1)
            continue
        if enabled and (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
            frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
        elif not enabled and frame.shape[1] > FRAME_SIZE[0]:
            frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
        if ROTATE_180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        with frame_cond:
            state["frame"] = frame
            state["frame_seq"] += 1
            state["error"] = None
            frame_cond.notify_all()


def tracker_worker():
    tracker = AquariumTracker(DEFAULT_WATERLINE_Y)
    last_seq = -1
    ms_ema = None
    while True:
        with frame_cond:
            frame_cond.wait_for(
                lambda: (state["enabled"] and state["frame_seq"] != last_seq)
                or state["reset_requested"],
                timeout=0.5,
            )
            reset = state["reset_requested"]
            state["reset_requested"] = False
            enabled = state["enabled"]
            waterline_y = state["waterline_y"]
            seq = state["frame_seq"]
            frame = state["frame"] if enabled else None
        if reset:
            tracker.reset()
        if seq == last_seq:
            continue
        last_seq = seq
        if not enabled or frame is None or (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
            continue

        started = time.perf_counter()
        try:
            detections = tracker.update(frame, waterline_y=waterline_y)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            ms_ema = elapsed_ms if ms_ema is None else (0.85 * ms_ema + 0.15 * elapsed_ms)
            with state_lock:
                if state["enabled"]:
                    state["detections"] = detections
                    state["warmup"] = tracker.warming_up
                    state["inference_ms"] = round(ms_ema, 1)
                    state["fps"] = round(1000.0 / ms_ema, 1) if ms_ema > 0 else 0.0
                    state["error"] = None
        except Exception as exc:
            with state_lock:
                state["error"] = f"Tracking failed: {exc}"
            time.sleep(0.5)


def render_frame():
    with state_lock:
        enabled = state["enabled"]
        raw = state["frame"]
        if raw is None:
            return None
        frame = raw.copy() if enabled else raw
        waterline_y = state["waterline_y"]
        detections = list(state["detections"]) if enabled else ()

    if enabled:
        if 0 < waterline_y < frame.shape[0]:
            cv2.line(frame, (0, waterline_y), (frame.shape[1], waterline_y), (140, 140, 140), 1)
        for detection in detections:
            color = detection["color"]
            trail = detection["trail"]
            if len(trail) > 1:
                pts = np.asarray(trail, dtype=np.int32)
                cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
            x0, y0, x1, y1 = detection["box"].astype(int)
            cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), color, 2)
            label = f"{detection['label']} #{detection['id']}"
            ty = max(16, y0 - 6)
            cv2.putText(
                frame,
                label,
                (x0 + 1, ty + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (x0, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return frame


def mjpeg_stream():
    last_seq = -1
    while True:
        with frame_cond:
            frame_cond.wait_for(lambda: state["frame_seq"] != last_seq, timeout=0.5)
            seq = state["frame_seq"]
        if seq == last_seq:
            continue
        last_seq = seq
        frame = render_frame()
        if frame is None:
            continue
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"


@app.get("/stream.mjpg")
def stream():
    return StreamingResponse(
        mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def status():
    with state_lock:
        counts = {}
        for detection in state["detections"]:
            counts[detection["label"]] = counts.get(detection["label"], 0) + 1
        return {
            "model_ready": True,
            "model_loading": False,
            "enabled": state["enabled"],
            "warmup": state["warmup"],
            "waterline_y": state["waterline_y"],
            "error": state["error"],
            "inference_ms": state["inference_ms"],
            "inference_fps": state["fps"],
            "counts": counts,
        }


@app.post("/api/segmentation")
def segmentation(update: SegmentationUpdate):
    with frame_cond:
        state["enabled"] = update.enabled
        state["reset_requested"] = True
        state["warmup"] = True
        if not update.enabled:
            state["detections"] = []
        frame_cond.notify_all()
    return {"enabled": update.enabled}


@app.post("/api/config")
def config(update: ConfigUpdate):
    with frame_cond:
        state["waterline_y"] = update.waterline_y
        state["reset_requested"] = True
        state["warmup"] = True
        state["detections"] = []
        frame_cond.notify_all()
    return {"waterline_y": update.waterline_y}


@app.get("/api/detections")
def detections():
    with state_lock:
        return [
            {
                "id": detection["id"],
                "label": detection["label"],
                "score": round(detection["score"], 3),
                "box": [round(float(v), 1) for v in detection["box"].tolist()],
                "green": round(detection["green"], 3),
                "speed": detection["speed"],
            }
            for detection in state["detections"]
        ]


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "index.html").read_text()


@app.get("/snapshot.jpg")
def snapshot():
    frame = render_frame()
    if frame is None:
        return Response(status_code=503)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpeg.tobytes(), media_type="image/jpeg")


def start_workers():
    if not RTSP_URL:
        raise RuntimeError("CAMERA_RTSP_URL environment variable is required")
    threading.Thread(target=capture_loop, daemon=True).start()
    threading.Thread(target=tracker_worker, daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8091")),
    )
