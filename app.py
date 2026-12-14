from collections import deque
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import sqlite3
import threading
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse
import numpy as np
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment

BASE = Path(__file__).resolve().parent
RTSP_URL = os.getenv("CAMERA_RTSP_URL", "").strip()
RTSP_SUB_URL = os.getenv("CAMERA_RTSP_SUB_URL", "").strip() or RTSP_URL
FRAME_SIZE = (1280, 720)
COLORS = {"shrimp": (0, 0, 255), "fish": (255, 160, 0)}

TRACKING_ENABLED = os.getenv("TRACKING_ENABLED", "1") != "0"
POSE_LOGGING_ENABLED = os.getenv("POSE_LOGGING_ENABLED", "1") != "0"
ROTATE_180 = os.getenv("ROTATE_180", "1") != "0"
POSE_LOG_PATH = os.getenv("POSE_LOG_PATH", "").strip()
ANALYTICS_LOG_INTERVAL_S = float(os.getenv("ANALYTICS_LOG_INTERVAL_S", "5"))
DB_FLUSH_INTERVAL_S = float(os.getenv("DB_FLUSH_INTERVAL_S", "1.0"))
YOLO_MODEL = os.getenv("YOLO_MODEL", "").strip()
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.30"))
YOLO_INIT_CONF = float(os.getenv("YOLO_INIT_CONF", "0.48"))
YOLO_KEEP_CONF = float(os.getenv("YOLO_KEEP_CONF", "0.16"))
YOLO_IOU = float(os.getenv("YOLO_IOU", "0.45"))
DEFAULT_YOLO_MODEL = BASE / "models" / "aquarium-yolo11n.onnx"
CAMERA_FOCAL_PX = float(os.getenv("CAMERA_FOCAL_PX", "900"))
SHRIMP_LENGTH_MM = float(os.getenv("SHRIMP_LENGTH_MM", "20"))
FISH_LENGTH_MM = float(os.getenv("FISH_LENGTH_MM", "50"))
SHRIMP_ASPECT_RATIO = float(os.getenv("SHRIMP_ASPECT_RATIO", "3.2"))
RECORDINGS_DIR = BASE / "recordings"
DEFAULT_POSE_DB = RECORDINGS_DIR / "aquarium.db"

WARMUP_FRAMES = 20
BG_ALPHA = 0.005
BG_DIFF_THRESH = 22
KEYFRAME_DIFF_THRESH = 10
KEYFRAME_FRAC = 0.04
KEYFRAME_PROTECT_DIFF = 34
FLICKER_ALPHA = 0.025
FLICKER_MAX = 0.20
FLICKER_BLOB_MAX = 0.14
HIGH_ISO_NOISE = 2.2
HIGH_ISO_CHROMA_P90 = 7.0

SHRIMP_MIN_AREA = 60
SHRIMP_MAX_AREA = 3500
SHRIMP_MERGE_GAP = 18.0
SHRIMP_MERGE_MAX_DIM = 75.0
PLECO_MIN_AREA = int(os.getenv("PLECO_MIN_AREA", "700"))
PLECO_MAX_AREA = 15000
MOTION_MIN_AREA = int(os.getenv("MOTION_MIN_AREA", "120"))
MOTION_MIN_LENGTH = 16.0
MOTION_MAX_AREA = 30000
GREEN_MAX_FRAC = 0.45

YOLO_MIN_HITS = int(os.getenv("YOLO_MIN_HITS", "5"))
YOLO_INIT_HIGH_HITS = int(os.getenv("YOLO_INIT_HIGH_HITS", "3"))
YOLO_MAX_MISSES = int(os.getenv("YOLO_MAX_MISSES", "30"))
YOLO_DISPLAY_MAX_MISSES = int(os.getenv("YOLO_DISPLAY_MAX_MISSES", "12"))
YOLO_UNCONFIRMED_MAX_MISSES = 2
CHROMA_MIN_HITS = 3
CHROMA_MIN_HITS_NOISY = 5
CHROMA_MAX_MISSES = 18
MOTION_MIN_HITS = 4
MOTION_MIN_DISP = 22.0
MOTION_MIN_STRAIGHTNESS = 0.35
MOTION_MAX_MISSES = 15
MAX_MATCH_DIST_CHROMA = 42.0
MAX_MATCH_DIST_MOTION = 42.0
RED_LABEL_FRAC = 0.15
BLUE_LABEL_FRAC = 0.15
YELLOW_LABEL_FRAC = 0.20
FISH_MIN_AREA = float(os.getenv("FISH_MIN_AREA", "850"))
TRAIL_LENGTH = 30
ANALYTICS_WINDOW_S = float(os.getenv("ANALYTICS_WINDOW_S", "60"))
CARDINAL_BINS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")

POSE_CSV_FIELDS = (
    "ts",
    "frame_seq",
    "id",
    "label",
    "score",
    "x0",
    "y0",
    "x1",
    "y1",
    "cx",
    "cy",
    "x_mm",
    "y_mm",
    "z_mm",
    "vx_mm_s",
    "vy_mm_s",
    "vz_mm_s",
    "speed_px",
    "speed_px_s",
    "speed_mm_s",
    "yaw_deg",
    "pitch_deg",
    "yaw_rate_dps",
    "slip_deg",
    "dir_x",
    "dir_y",
    "dir_z",
    "length_px",
    "width_px",
    "bend",
    "mode",
    "travel_deg",
    "travel_cardinal",
    "heading_cardinal",
    "net_disp_px",
    "path_len_px",
    "straightness",
    "green",
)

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_ts REAL NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_ts REAL NOT NULL,
    detector TEXT NOT NULL,
    model_path TEXT,
    frame_w INTEGER NOT NULL,
    frame_h INTEGER NOT NULL,
    rotate_180 INTEGER NOT NULL,
    camera_focal_px REAL NOT NULL,
    shrimp_length_mm REAL NOT NULL,
    fish_length_mm REAL NOT NULL,
    shrimp_aspect_ratio REAL NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS track_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    ts REAL NOT NULL,
    frame_seq INTEGER NOT NULL,
    track_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    score REAL NOT NULL,
    x0 REAL NOT NULL,
    y0 REAL NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    cx REAL NOT NULL,
    cy REAL NOT NULL,
    x_mm REAL NOT NULL,
    y_mm REAL NOT NULL,
    z_mm REAL NOT NULL,
    vx_mm_s REAL NOT NULL,
    vy_mm_s REAL NOT NULL,
    vz_mm_s REAL NOT NULL,
    speed_px REAL NOT NULL,
    speed_px_s REAL NOT NULL,
    speed_mm_s REAL NOT NULL,
    yaw_deg REAL NOT NULL,
    pitch_deg REAL NOT NULL,
    yaw_rate_dps REAL NOT NULL,
    slip_deg REAL NOT NULL,
    dir_x REAL NOT NULL,
    dir_y REAL NOT NULL,
    dir_z REAL NOT NULL,
    length_px REAL NOT NULL,
    width_px REAL NOT NULL,
    bend REAL NOT NULL,
    mode TEXT NOT NULL,
    travel_deg REAL NOT NULL,
    travel_cardinal TEXT NOT NULL,
    heading_cardinal TEXT NOT NULL,
    net_disp_px REAL NOT NULL,
    path_len_px REAL NOT NULL,
    straightness REAL NOT NULL,
    green REAL NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS analytics_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    ts REAL NOT NULL,
    detector TEXT NOT NULL,
    inference_ms REAL,
    inference_fps REAL,
    window_s REAL NOT NULL,
    active_total INTEGER NOT NULL,
    active_moving INTEGER NOT NULL,
    active_stationary INTEGER NOT NULL,
    active_crawling INTEGER NOT NULL,
    active_swimming INTEGER NOT NULL,
    active_tail_flip INTEGER NOT NULL,
    active_mean_speed_mm_s REAL NOT NULL,
    active_max_speed_mm_s REAL NOT NULL,
    win_samples INTEGER NOT NULL,
    win_moving_samples INTEGER NOT NULL,
    win_stationary INTEGER NOT NULL,
    win_crawling INTEGER NOT NULL,
    win_swimming INTEGER NOT NULL,
    win_tail_flip INTEGER NOT NULL,
    win_mean_speed_px_s REAL NOT NULL,
    win_max_speed_px_s REAL NOT NULL,
    win_mean_speed_mm_s REAL NOT NULL,
    win_max_speed_mm_s REAL NOT NULL,
    win_mean_vz_mm_s REAL NOT NULL,
    dom_heading_deg REAL,
    dom_heading_cardinal TEXT,
    heading_coherence REAL NOT NULL,
    dom_travel_deg REAL,
    dom_travel_cardinal TEXT,
    travel_coherence REAL NOT NULL,
    mean_straightness REAL NOT NULL,
    mean_abs_yaw_rate_dps REAL NOT NULL,
    tail_flips INTEGER NOT NULL,
    heading_rose_json TEXT NOT NULL,
    travel_rose_json TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_track_samples_ts ON track_samples(ts);
CREATE INDEX IF NOT EXISTS idx_track_samples_session_track_ts ON track_samples(session_id, track_id, ts);
CREATE INDEX IF NOT EXISTS idx_track_samples_mode_ts ON track_samples(mode, ts);
CREATE INDEX IF NOT EXISTS idx_analytics_ts ON analytics_snapshots(ts);
"""

INSERT_TRACK_SQL = """
INSERT INTO track_samples (
    session_id, ts, frame_seq, track_id, label, score,
    x0, y0, x1, y1, cx, cy,
    x_mm, y_mm, z_mm, vx_mm_s, vy_mm_s, vz_mm_s,
    speed_px, speed_px_s, speed_mm_s,
    yaw_deg, pitch_deg, yaw_rate_dps, slip_deg,
    dir_x, dir_y, dir_z, length_px, width_px, bend,
    mode, travel_deg, travel_cardinal, heading_cardinal,
    net_disp_px, path_len_px, straightness, green
) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""

INSERT_ANALYTICS_SQL = """
INSERT INTO analytics_snapshots (
    session_id, ts, detector, inference_ms, inference_fps, window_s,
    active_total, active_moving, active_stationary,
    active_crawling, active_swimming, active_tail_flip,
    active_mean_speed_mm_s, active_max_speed_mm_s,
    win_samples, win_moving_samples,
    win_stationary, win_crawling, win_swimming, win_tail_flip,
    win_mean_speed_px_s, win_max_speed_px_s,
    win_mean_speed_mm_s, win_max_speed_mm_s, win_mean_vz_mm_s,
    dom_heading_deg, dom_heading_cardinal, heading_coherence,
    dom_travel_deg, dom_travel_cardinal, travel_coherence,
    mean_straightness, mean_abs_yaw_rate_dps, tail_flips,
    heading_rose_json, travel_rose_json
) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""


def _open_sqlite(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-32000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(SQLITE_SCHEMA)
    return conn


def _settings_db_path():
    if POSE_LOG_PATH:
        p = Path(POSE_LOG_PATH).expanduser()
        if not p.is_absolute():
            p = BASE / p
        if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
            return p
    return DEFAULT_POSE_DB


def load_server_settings():
    db_path = _settings_db_path()
    try:
        conn = _open_sqlite(db_path)
        try:
            rows = dict(conn.execute("SELECT key, value FROM settings").fetchall())
        finally:
            conn.close()
    except Exception:
        return {}
    return rows


def save_server_setting(key, value):
    db_path = _settings_db_path()
    try:
        conn = _open_sqlite(db_path)
        try:
            conn.execute(
                "INSERT INTO settings (key, value, updated_ts) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ts=excluded.updated_ts",
                (key, str(value), time.time()),
            )
        finally:
            conn.close()
    except Exception:
        pass

K_OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K_SHRIMP_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_PLECO_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K_MOT_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K_DUCK_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K_FLICKER_DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


class TrajectoryLogger:
    def __init__(self):
        self._fh = None
        self._writer = None
        self._mode = None
        self._queue = None
        self._thread = None
        self._stop_event = None
        self._session_id = None
        self.path = None
        self.rows = 0
        self.analytics_rows = 0
        self.dropped = 0

    def _resolve_target(self, path_str=None, allow_outside=False):
        if path_str:
            if allow_outside:
                target = Path(path_str).expanduser()
                if not target.is_absolute():
                    target = BASE / target
                return target
            # Restrict HTTP-provided log paths to RECORDINGS_DIR since the service may run on LAN.
            rel = Path(path_str)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Recording path must be a relative path inside recordings/")
            target = (RECORDINGS_DIR / rel).resolve()
            if RECORDINGS_DIR.resolve() not in target.parents:
                raise ValueError("Recording path must stay inside recordings/")
            return target
        if POSE_LOG_PATH:
            p = Path(POSE_LOG_PATH).expanduser()
            return p if p.is_absolute() else (BASE / p)
        return DEFAULT_POSE_DB

    def start(self, path_str=None, allow_outside=False, detector="opencv", model_path=None):
        target = self._resolve_target(path_str, allow_outside=allow_outside)
        if self.path == str(target) and self._mode is not None:
            return self.path
        self.stop()
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        self.rows = 0
        self.analytics_rows = 0
        self.dropped = 0

        if suffix in (".csv", ".jsonl"):
            new_file = not target.exists() or target.stat().st_size == 0
            self._fh = target.open("a", newline="")
            self._mode = "csv" if suffix == ".csv" else "jsonl"
            if self._mode == "csv":
                self._writer = csv.DictWriter(self._fh, fieldnames=POSE_CSV_FIELDS)
                if new_file:
                    self._writer.writeheader()
            else:
                self._writer = None
            self.path = str(target)
            return self.path

        conn = _open_sqlite(target)
        cur = conn.execute(
            "INSERT INTO sessions (started_ts, detector, model_path, frame_w, frame_h, "
            "rotate_180, camera_focal_px, shrimp_length_mm, fish_length_mm, shrimp_aspect_ratio) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                time.time(),
                detector,
                str(model_path) if model_path else None,
                FRAME_SIZE[0],
                FRAME_SIZE[1],
                1 if ROTATE_180 else 0,
                CAMERA_FOCAL_PX,
                SHRIMP_LENGTH_MM,
                FISH_LENGTH_MM,
                SHRIMP_ASPECT_RATIO,
            ),
        )
        session_id = cur.lastrowid
        conn.close()

        self._mode = "sqlite"
        self._session_id = session_id
        self._queue = queue.Queue(maxsize=20000)
        self._stop_event = threading.Event()
        self.path = str(target)
        self._thread = threading.Thread(
            target=self._sqlite_writer_loop,
            args=(target, self._queue, self._stop_event),
            daemon=True,
        )
        self._thread.start()
        return self.path

    def update_session_meta(self, detector, model_path=None):
        if self._mode != "sqlite" or self._queue is None or self._session_id is None:
            return
        try:
            self._queue.put_nowait(("session_meta", (detector, str(model_path) if model_path else None, self._session_id)))
        except queue.Full:
            pass

    def _sqlite_writer_loop(self, db_path, q, stop_event):
        conn = _open_sqlite(db_path)
        track_batch = []
        analytics_batch = []
        meta_updates = []
        last_flush = time.perf_counter()

        def flush():
            nonlocal last_flush
            if not track_batch and not analytics_batch and not meta_updates:
                last_flush = time.perf_counter()
                return
            conn.execute("BEGIN")
            if meta_updates:
                conn.executemany(
                    "UPDATE sessions SET detector=?, model_path=? WHERE id=?",
                    meta_updates,
                )
                meta_updates.clear()
            if track_batch:
                conn.executemany(INSERT_TRACK_SQL, track_batch)
                track_batch.clear()
            if analytics_batch:
                conn.executemany(INSERT_ANALYTICS_SQL, analytics_batch)
                analytics_batch.clear()
            conn.execute("COMMIT")
            last_flush = time.perf_counter()

        try:
            while True:
                try:
                    item = q.get(timeout=0.25)
                except queue.Empty:
                    if track_batch or analytics_batch or meta_updates:
                        if (time.perf_counter() - last_flush) >= DB_FLUSH_INTERVAL_S:
                            flush()
                    if stop_event.is_set() and q.empty():
                        break
                    continue
                if item is None:
                    break
                kind, payload = item
                if kind == "tracks":
                    track_batch.extend(payload)
                elif kind == "analytics":
                    analytics_batch.append(payload)
                elif kind == "session_meta":
                    meta_updates.append(payload)
                if len(track_batch) >= 500 or (time.perf_counter() - last_flush) >= DB_FLUSH_INTERVAL_S:
                    flush()
            flush()
            conn.execute("PRAGMA optimize")
            conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            conn.close()

    def write(self, ts, frame_seq, detections):
        if self._mode is None or not detections:
            return
        ts_r = round(ts, 4)
        if self._mode == "sqlite":
            sid = self._session_id
            batch = []
            for det in detections:
                pose = det["pose"]
                motion = det.get("motion") or {}
                box = det["box"]
                x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                d3 = pose["dir_3d"]
                batch.append(
                    (
                        sid,
                        ts_r,
                        int(frame_seq),
                        int(det["id"]),
                        det["label"],
                        round(float(det["score"]), 3),
                        round(x0, 2),
                        round(y0, 2),
                        round(x1, 2),
                        round(y1, 2),
                        round((x0 + x1) * 0.5, 2),
                        round((y0 + y1) * 0.5, 2),
                        pose["x_mm"],
                        pose["y_mm"],
                        pose["z_mm"],
                        pose["vx_mm_s"],
                        pose["vy_mm_s"],
                        pose["vz_mm_s"],
                        det["speed"],
                        motion.get("speed_px_s", 0.0),
                        motion.get("speed_mm_s", 0.0),
                        pose["yaw_deg"],
                        pose["pitch_deg"],
                        pose["yaw_rate_dps"],
                        pose["slip_deg"],
                        d3[0],
                        d3[1],
                        d3[2],
                        pose["length_px"],
                        pose["width_px"],
                        pose["bend"],
                        motion.get("mode", "stationary"),
                        motion.get("travel_deg", pose["yaw_deg"]),
                        motion.get("travel_cardinal", "E"),
                        motion.get("heading_cardinal", "E"),
                        motion.get("net_disp_px", 0.0),
                        motion.get("path_len_px", 0.0),
                        motion.get("straightness", 0.0),
                        round(float(det.get("green", 0.0)), 3),
                    )
                )
            try:
                self._queue.put_nowait(("tracks", batch))
                self.rows += len(batch)
            except queue.Full:
                self.dropped += len(batch)
            return

        for det in detections:
            pose = det["pose"]
            motion = det.get("motion") or {}
            box = det["box"]
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            d3 = pose["dir_3d"]
            row = {
                "ts": ts_r,
                "frame_seq": frame_seq,
                "id": det["id"],
                "label": det["label"],
                "score": round(float(det["score"]), 3),
                "x0": round(x0, 2),
                "y0": round(y0, 2),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "cx": round((x0 + x1) * 0.5, 2),
                "cy": round((y0 + y1) * 0.5, 2),
                "x_mm": pose["x_mm"],
                "y_mm": pose["y_mm"],
                "z_mm": pose["z_mm"],
                "vx_mm_s": pose["vx_mm_s"],
                "vy_mm_s": pose["vy_mm_s"],
                "vz_mm_s": pose["vz_mm_s"],
                "speed_px": det["speed"],
                "speed_px_s": motion.get("speed_px_s", 0.0),
                "speed_mm_s": motion.get("speed_mm_s", 0.0),
                "yaw_deg": pose["yaw_deg"],
                "pitch_deg": pose["pitch_deg"],
                "yaw_rate_dps": pose["yaw_rate_dps"],
                "slip_deg": pose["slip_deg"],
                "dir_x": d3[0],
                "dir_y": d3[1],
                "dir_z": d3[2],
                "length_px": pose["length_px"],
                "width_px": pose["width_px"],
                "bend": pose["bend"],
                "mode": motion.get("mode", "stationary"),
                "travel_deg": motion.get("travel_deg", pose["yaw_deg"]),
                "travel_cardinal": motion.get("travel_cardinal", "E"),
                "heading_cardinal": motion.get("heading_cardinal", "E"),
                "net_disp_px": motion.get("net_disp_px", 0.0),
                "path_len_px": motion.get("path_len_px", 0.0),
                "straightness": motion.get("straightness", 0.0),
                "green": round(float(det.get("green", 0.0)), 3),
            }
            if self._mode == "csv":
                self._writer.writerow(row)
            else:
                self._fh.write(json.dumps(row) + "\n")
            self.rows += 1
        if self.rows % 20 == 0:
            self._fh.flush()

    def write_analytics(self, ts, detector, inference_ms, inference_fps, summary):
        if self._mode != "sqlite" or self._queue is None or not summary:
            return
        a = summary["active"]
        am = a["modes"]
        w = summary["window"]
        wm = w["modes"]
        row = (
            self._session_id,
            round(ts, 3),
            detector,
            inference_ms,
            inference_fps,
            summary["window_s"],
            a["total"],
            a["moving"],
            a["stationary"],
            am["crawling"],
            am["swimming"],
            am["tail_flip"],
            a["mean_speed_mm_s"],
            a["max_speed_mm_s"],
            w["samples"],
            w["moving_samples"],
            wm["stationary"],
            wm["crawling"],
            wm["swimming"],
            wm["tail_flip"],
            w["mean_speed_px_s"],
            w["max_speed_px_s"],
            w["mean_speed_mm_s"],
            w["max_speed_mm_s"],
            w["mean_vz_mm_s"],
            w["dominant_heading_deg"],
            w["dominant_heading_cardinal"],
            w["heading_coherence"],
            w["dominant_travel_deg"],
            w["dominant_travel_cardinal"],
            w["travel_coherence"],
            w["mean_straightness"],
            w["mean_abs_yaw_rate_dps"],
            w["tail_flips"],
            json.dumps(w["heading_rose"], separators=(",", ":")),
            json.dumps(w["travel_rose"], separators=(",", ":")),
        )
        try:
            self._queue.put_nowait(("analytics", row))
            self.analytics_rows += 1
        except queue.Full:
            self.dropped += 1

    def stop(self):
        if self._mode == "sqlite":
            if self._stop_event is not None:
                self._stop_event.set()
            if self._queue is not None:
                try:
                    self._queue.put(None, timeout=1.0)
                except queue.Full:
                    pass
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=5.0)
            self._queue = None
            self._thread = None
            self._stop_event = None
            self._session_id = None
        elif self._fh is not None:
            self._fh.flush()
            self._fh.close()
        self._fh = None
        self._writer = None
        self._mode = None
        self.path = None


pose_logger = TrajectoryLogger()
log_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_app):
    saved = load_server_settings()
    tracking_on = (
        saved["tracking_enabled"] != "0"
        if "tracking_enabled" in saved
        else TRACKING_ENABLED
    )
    logging_on = (
        saved["logging_enabled"] != "0"
        if "logging_enabled" in saved
        else POSE_LOGGING_ENABLED
    )
    with state_lock:
        state["enabled"] = tracking_on
    if logging_on:
        with log_lock:
            pose_logger.start(POSE_LOG_PATH or None, allow_outside=True)
    start_workers()
    try:
        yield
    finally:
        with log_lock:
            pose_logger.stop()


app = FastAPI(title="HomiQ Aquarium Tracker", lifespan=lifespan)
state_lock = threading.Lock()
frame_cond = threading.Condition(state_lock)
state = {
    "frame": None,
    "frame_seq": 0,
    "detections": [],
    "enabled": TRACKING_ENABLED,
    "detector": "opencv",
    "warmup": True,
    "error": None,
    "inference_ms": None,
    "fps": 0.0,
    "reset_requested": False,
}


class SegmentationUpdate(BaseModel):
    enabled: bool


class RecordingUpdate(BaseModel):
    enabled: bool
    path: str | None = None


@dataclass
class Track:
    source: str
    box: np.ndarray
    cx: float
    cy: float
    anchor_x: float
    anchor_y: float
    yolo_label: str = ""
    id: int = 0
    vx: float = 0.0
    vy: float = 0.0
    max_disp: float = 0.0
    path_len: float = 0.0
    hits: int = 1
    high_hits: int = 1
    misses: int = 0
    score: float = 0.5
    green: float = 0.0
    area_ema: float = 0.0
    red_ema: float = 0.0
    blue_ema: float = 0.0
    yellow_ema: float = 0.0
    confirmed: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=TRAIL_LENGTH))
    length_ema: float = 0.0
    width_ema: float = 0.0
    r_ref: float = SHRIMP_ASPECT_RATIO
    bend_ema: float = 0.0
    ux: float = 1.0
    uy: float = 0.0
    has_heading: bool = False
    yaw_rad: float = 0.0
    yaw_rate_dps: float = 0.0
    pitch_rad: float = 0.0
    pitch_sign: float = 1.0
    slip_deg: float = 0.0
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    vx_mm_s: float = 0.0
    vy_mm_s: float = 0.0
    vz_mm_s: float = 0.0
    has_3d: bool = False
    flip_votes: int = 0
    pitch_votes: int = 0
    mode: str = "stationary"
    travel_deg: float = 0.0
    speed_px_s: float = 0.0

    @property
    def label(self) -> str:
        if self.source == "yolo" and self.yolo_label:
            return self.yolo_label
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


def local_blur(channel, scale, sigma):
    h, w = channel.shape
    small = cv2.resize(
        channel,
        (max(1, w // scale), max(1, h // scale)),
        interpolation=cv2.INTER_AREA,
    )
    blurred = cv2.GaussianBlur(small, (0, 0), sigma)
    return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)


def wrap_angle(rad):
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def silhouette_pca(mask_bool, fallback_w, fallback_h):
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 6:
        length_px = float(max(fallback_w, fallback_h, 4.0))
        width_px = float(max(min(fallback_w, fallback_h), 2.0))
        ux, uy = (1.0, 0.0) if fallback_w >= fallback_h else (0.0, 1.0)
        return length_px, width_px, ux, uy, 0.0, 0.0

    pts = np.column_stack((xs, ys)).astype(np.float32)
    centered = pts - pts.mean(axis=0)
    cov = (centered.T @ centered) / len(pts)
    eigvals, eigvecs = np.linalg.eigh(cov)
    l_major = float(max(eigvals[1], 0.25))
    l_minor = float(max(eigvals[0], 0.25))
    # Uniform ellipse axes relate to covariance eigenvalues via L = 4 * sqrt(lambda).
    length_px = 4.0 * math.sqrt(l_major)
    width_px = 4.0 * math.sqrt(l_minor)
    u_major = eigvecs[:, 1]
    u_minor = eigvecs[:, 0]
    proj_maj = centered @ u_major
    proj_min = centered @ u_minor
    skew = float(np.mean((proj_maj / math.sqrt(l_major)) ** 3))
    max_maj = float(np.max(np.abs(proj_maj)))
    bend = 0.0
    if max_maj > 1.0:
        end_mask = np.abs(proj_maj) > 0.6 * max_maj
        mid_mask = np.abs(proj_maj) < 0.35 * max_maj
        if end_mask.any() and mid_mask.any():
            bend = float(
                (proj_min[mid_mask].mean() - proj_min[end_mask].mean())
                / max(length_px, 1.0)
            )
    return length_px, width_px, float(u_major[0]), float(u_major[1]), skew, bend


def angle_to_cardinal(deg):
    idx = int(round((deg % 360.0) / 45.0)) % 8
    return CARDINAL_BINS[idx]


def update_track_pose(track, det, dt, frame_w, frame_h):
    length_px, width_px, ux, uy, skew, bend = det["shape"]
    if track.length_ema <= 0.0:
        track.length_ema = length_px
        track.width_ema = width_px
        track.bend_ema = bend
    else:
        track.length_ema = 0.75 * track.length_ema + 0.25 * length_px
        track.width_ema = 0.75 * track.width_ema + 0.25 * width_px
        track.bend_ema = 0.75 * track.bend_ema + 0.25 * bend

    # Resolve PCA 180-degree ambiguity with temporal continuity and sliding-window trail hysteresis
    # so slow crawling corrects reversed headings while box jitter and brief backward tail-flips do not.
    speed_px = math.hypot(track.vx, track.vy)
    track.speed_px_s = speed_px / max(dt, 1e-3)
    flipped_polarity = False
    trail_hx, trail_hy, trail_net, trail_straight, trail_max_step = 0.0, 0.0, 0.0, 0.0, 0.0
    if len(track.trail) >= 5:
        win = max(6, min(len(track.trail), int(round(0.6 / max(dt, 1e-3)))))
        pts = list(track.trail)[-win:]
        pts.append((track.cx, track.cy))
        dx_w = pts[-1][0] - pts[0][0]
        dy_w = pts[-1][1] - pts[0][1]
        trail_net = math.hypot(dx_w, dy_w)
        if trail_net >= 10.0:
            path_w = 0.0
            for i in range(1, len(pts)):
                step = math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                path_w += step
                if step > trail_max_step:
                    trail_max_step = step
            trail_straight = trail_net / max(path_w, 1.0)
            trail_hx = dx_w / trail_net
            trail_hy = dy_w / trail_net

    if not track.has_heading:
        if speed_px >= 2.2:
            v_hx, v_hy = track.vx / speed_px, track.vy / speed_px
            if ux * v_hx + uy * v_hy < 0.0:
                ux, uy = -ux, -uy
        elif skew > 0.0:
            ux, uy = -ux, -uy
    else:
        if ux * track.ux + uy * track.uy < 0.0:
            ux, uy = -ux, -uy
        recent_disp = (
            (pts[-1][0] - pts[-3][0]) * trail_hx + (pts[-1][1] - pts[-3][1]) * trail_hy
            if trail_net >= 10.0 and len(pts) >= 3
            else 0.0
        )
        moving_with_trail = (
            trail_net >= 10.0
            and trail_straight >= 0.65
            and speed_px >= 0.35
            and recent_disp >= 0.5
            and (track.vx * trail_hx + track.vy * trail_hy) > 0.0
        )
        if moving_with_trail:
            v_dot = track.ux * trail_hx + track.uy * trail_hy
            if v_dot < -0.55:
                track.flip_votes += 1
                is_burst = speed_px >= 9.0 or trail_max_step >= 9.0
                needed = max(9, int(round(0.32 / max(dt, 1e-3)))) if is_burst else 3
                if track.flip_votes >= needed:
                    track.ux, track.uy = -track.ux, -track.uy
                    ux, uy = -ux, -uy
                    track.flip_votes = 0
                    flipped_polarity = True
            else:
                track.flip_votes = max(0, track.flip_votes - 1)
        else:
            track.flip_votes = max(0, track.flip_votes - 1)

    prev_yaw = track.yaw_rad
    if not track.has_heading:
        track.ux, track.uy = ux, uy
        track.has_heading = True
    else:
        # Damp PCA yaw updates when a shrimp is foreshortened/curled so minor axis noise cannot spin yaw.
        aspect = length_px / max(width_px, 1.0)
        aniso = min(1.0, max(0.0, (aspect - 1.2) / 0.8))
        alpha = 0.06 + 0.24 * aniso
        tx, ty = ux, uy
        if speed_px >= 3.0:
            v_hx, v_hy = track.vx / speed_px, track.vy / speed_px
            if track.ux * v_hx + track.uy * v_hy >= 0.6:
                tx = 0.65 * tx + 0.35 * v_hx
                ty = 0.65 * ty + 0.35 * v_hy
                tn = math.hypot(tx, ty)
                if tn > 1e-4:
                    tx, ty = tx / tn, ty / tn
        sx = (1.0 - alpha) * track.ux + alpha * tx
        sy = (1.0 - alpha) * track.uy + alpha * ty
        norm = math.hypot(sx, sy)
        if norm > 1e-4:
            track.ux, track.uy = sx / norm, sy / norm
        else:
            track.ux, track.uy = tx, ty
    track.yaw_rad = math.atan2(track.uy, track.ux)
    if track.hits > 1 and dt > 1e-3 and not flipped_polarity:
        dyaw_dps = math.degrees(wrap_angle(track.yaw_rad - prev_yaw)) / dt
        track.yaw_rate_dps = 0.70 * track.yaw_rate_dps + 0.30 * dyaw_dps

    # Foreshortening of a prolate body (aspect ratio r_ref) yields out-of-plane |pitch|.
    ratio = track.length_ema / max(track.width_ema, 1.0)
    if ratio > track.r_ref:
        track.r_ref = min(6.0, 0.85 * track.r_ref + 0.15 * ratio)
    denom = max(track.r_ref * track.r_ref - 1.0, 0.5)
    cos2_pitch = min(1.0, max(0.0, (ratio * ratio - 1.0) / denom))
    abs_pitch = math.acos(math.sqrt(cos2_pitch))

    # Apparent unforeshortened length estimates relative pinhole depth z_mm.
    body_mm = FISH_LENGTH_MM if track.label == "fish" else SHRIMP_LENGTH_MM
    deproj_len = max(
        track.length_ema / max(math.cos(abs_pitch), 0.35),
        track.width_ema * track.r_ref * 0.75,
        4.0,
    )
    z_mm = (CAMERA_FOCAL_PX * body_mm) / deproj_len
    x_mm = ((track.cx - frame_w * 0.5) * z_mm) / CAMERA_FOCAL_PX
    y_mm = ((track.cy - frame_h * 0.5) * z_mm) / CAMERA_FOCAL_PX

    if not track.has_3d:
        track.x_mm, track.y_mm, track.z_mm = x_mm, y_mm, z_mm
        track.has_3d = True
    else:
        px, py, pz = track.x_mm, track.y_mm, track.z_mm
        track.x_mm = 0.65 * px + 0.35 * x_mm
        track.y_mm = 0.65 * py + 0.35 * y_mm
        track.z_mm = 0.85 * pz + 0.15 * z_mm
        if dt > 1e-3:
            track.vx_mm_s = 0.70 * track.vx_mm_s + 0.30 * ((track.x_mm - px) / dt)
            track.vy_mm_s = 0.70 * track.vy_mm_s + 0.30 * ((track.y_mm - py) / dt)
            track.vz_mm_s = 0.85 * track.vz_mm_s + 0.15 * ((track.z_mm - pz) / dt)

    # Pitch sign (+ toward camera, - away from camera) requires sustained depth motion while moving.
    if speed_px >= 1.2 and track.vz_mm_s <= -35.0:
        track.pitch_votes = min(4, track.pitch_votes + 1)
    elif speed_px >= 1.2 and track.vz_mm_s >= 35.0:
        track.pitch_votes = max(-4, track.pitch_votes - 1)
    elif track.pitch_votes > 0:
        track.pitch_votes -= 1
    elif track.pitch_votes < 0:
        track.pitch_votes += 1
    if track.pitch_votes >= 4:
        track.pitch_sign = 1.0
    elif track.pitch_votes <= -4:
        track.pitch_sign = -1.0
    target_pitch = track.pitch_sign * abs_pitch
    track.pitch_rad = 0.80 * track.pitch_rad + 0.20 * target_pitch

    if speed_px >= 1.2:
        vel_ang = math.atan2(track.vy, track.vx)
        track.travel_deg = math.degrees(vel_ang)
        track.slip_deg = math.degrees(wrap_angle(vel_ang - track.yaw_rad))
    else:
        track.travel_deg = math.degrees(track.yaw_rad)
        track.slip_deg *= 0.6

    if speed_px >= 8.0 and abs(track.slip_deg) >= 110.0:
        track.mode = "tail_flip"
    elif speed_px >= 4.0:
        track.mode = "swimming"
    elif speed_px >= 1.0:
        track.mode = "crawling"
    else:
        track.mode = "stationary"


def track_motion_dict(track):
    speed_mm_s = math.hypot(track.vx_mm_s, track.vy_mm_s, track.vz_mm_s)
    net_disp = math.hypot(track.cx - track.anchor_x, track.cy - track.anchor_y)
    straightness = net_disp / max(track.path_len, 1.0) if track.path_len >= 4.0 else 0.0
    yaw_deg = math.degrees(track.yaw_rad)
    return {
        "mode": track.mode,
        "speed_px_s": round(track.speed_px_s, 1),
        "speed_mm_s": round(speed_mm_s, 1),
        "travel_deg": round(track.travel_deg, 1),
        "travel_cardinal": angle_to_cardinal(track.travel_deg),
        "heading_cardinal": angle_to_cardinal(yaw_deg),
        "net_disp_px": round(net_disp, 1),
        "path_len_px": round(track.path_len, 1),
        "straightness": round(min(1.0, straightness), 3),
    }


class MovementAnalyzer:
    def __init__(self, window_s=ANALYTICS_WINDOW_S):
        self.window_s = window_s
        self.samples = deque()

    def reset(self):
        self.samples.clear()

    def update(self, ts, detections):
        cutoff = ts - self.window_s
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        for det in detections:
            if det["label"] != "shrimp":
                continue
            p = det["pose"]
            m = det["motion"]
            self.samples.append(
                (
                    ts,
                    m["mode"],
                    m["speed_px_s"],
                    m["speed_mm_s"],
                    p["vz_mm_s"],
                    p["yaw_deg"],
                    m["travel_deg"],
                    m["straightness"],
                    abs(p["yaw_rate_dps"]),
                )
            )

    def _rose_stats(self, angles_deg):
        rose = {k: 0 for k in CARDINAL_BINS}
        if not angles_deg:
            return rose, None, 0.0
        sx = sy = 0.0
        for deg in angles_deg:
            rose[angle_to_cardinal(deg)] += 1
            rad = math.radians(deg)
            sx += math.cos(rad)
            sy += math.sin(rad)
        n = float(len(angles_deg))
        coherence = math.hypot(sx, sy) / n
        dom = math.degrees(math.atan2(sy, sx)) if coherence > 1e-3 else None
        return rose, (round(dom, 1) if dom is not None else None), round(coherence, 3)

    def summary(self, active_detections):
        active_shrimp = [d for d in active_detections if d["label"] == "shrimp"]
        active_modes = {"stationary": 0, "crawling": 0, "swimming": 0, "tail_flip": 0}
        active_speeds = []
        for d in active_shrimp:
            mode = d["motion"]["mode"]
            active_modes[mode] = active_modes.get(mode, 0) + 1
            active_speeds.append(d["motion"]["speed_mm_s"])
        active_moving = len(active_shrimp) - active_modes["stationary"]

        win_modes = {"stationary": 0, "crawling": 0, "swimming": 0, "tail_flip": 0}
        spd_px, spd_mm, vzs, head_angs, trav_angs, straights, yaw_rates = [], [], [], [], [], [], []
        for _, mode, spx, smm, vz, yaw_d, trav_d, straight, abs_yr in self.samples:
            win_modes[mode] = win_modes.get(mode, 0) + 1
            spd_px.append(spx)
            spd_mm.append(smm)
            vzs.append(vz)
            head_angs.append(yaw_d)
            yaw_rates.append(abs_yr)
            if mode != "stationary":
                trav_angs.append(trav_d)
                if straight > 0.0:
                    straights.append(straight)

        h_rose, dom_h, h_coh = self._rose_stats(head_angs)
        t_rose, dom_t, t_coh = self._rose_stats(trav_angs)
        return {
            "window_s": self.window_s,
            "active": {
                "total": len(active_shrimp),
                "moving": active_moving,
                "stationary": active_modes["stationary"],
                "modes": active_modes,
                "mean_speed_mm_s": round(sum(active_speeds) / len(active_speeds), 1) if active_speeds else 0.0,
                "max_speed_mm_s": round(max(active_speeds), 1) if active_speeds else 0.0,
            },
            "window": {
                "samples": len(self.samples),
                "moving_samples": len(trav_angs),
                "modes": win_modes,
                "mean_speed_px_s": round(sum(spd_px) / len(spd_px), 1) if spd_px else 0.0,
                "max_speed_px_s": round(max(spd_px), 1) if spd_px else 0.0,
                "mean_speed_mm_s": round(sum(spd_mm) / len(spd_mm), 1) if spd_mm else 0.0,
                "max_speed_mm_s": round(max(spd_mm), 1) if spd_mm else 0.0,
                "mean_vz_mm_s": round(sum(vzs) / len(vzs), 1) if vzs else 0.0,
                "heading_rose": h_rose,
                "dominant_heading_deg": dom_h,
                "dominant_heading_cardinal": angle_to_cardinal(dom_h) if dom_h is not None else None,
                "heading_coherence": h_coh,
                "travel_rose": t_rose,
                "dominant_travel_deg": dom_t,
                "dominant_travel_cardinal": angle_to_cardinal(dom_t) if dom_t is not None else None,
                "travel_coherence": t_coh,
                "mean_straightness": round(sum(straights) / len(straights), 3) if straights else 0.0,
                "mean_abs_yaw_rate_dps": round(sum(yaw_rates) / len(yaw_rates), 1) if yaw_rates else 0.0,
                "tail_flips": win_modes["tail_flip"],
            },
        }


def track_pose_dict(track):
    cy = math.cos(track.yaw_rad)
    sy = math.sin(track.yaw_rad)
    cp = math.cos(track.pitch_rad)
    sp = math.sin(track.pitch_rad)
    return {
        "x_mm": round(track.x_mm, 1),
        "y_mm": round(track.y_mm, 1),
        "z_mm": round(track.z_mm, 1),
        "vx_mm_s": round(track.vx_mm_s, 1),
        "vy_mm_s": round(track.vy_mm_s, 1),
        "vz_mm_s": round(track.vz_mm_s, 1),
        "yaw_deg": round(math.degrees(track.yaw_rad), 1),
        "pitch_deg": round(math.degrees(track.pitch_rad), 1),
        "yaw_rate_dps": round(track.yaw_rate_dps, 1),
        "slip_deg": round(track.slip_deg, 1),
        "dir_3d": [round(cp * cy, 3), round(cp * sy, 3), round(-sp, 3)],
        "length_px": round(track.length_ema, 1),
        "width_px": round(track.width_ema, 1),
        "bend": round(track.bend_ema, 3),
    }


def merge_nearby_shrimp(dets, raw_mask):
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
        x0 = int(min(d["box"][0] for d in group))
        y0 = int(min(d["box"][1] for d in group))
        x1 = int(max(d["box"][2] for d in group))
        y1 = int(max(d["box"][3] for d in group))
        box = np.array([x0, y0, x1, y1], dtype=np.float32)
        sub_mask = raw_mask[y0:y1, x0:x1] > 0
        merged.append(
            {
                **group[0],
                "box": box,
                "cx": float((x0 + x1) * 0.5),
                "cy": float((y0 + y1) * 0.5),
                "area": sum(d["area"] for d in group),
                "score": max(d["score"] for d in group),
                "shape": silhouette_pca(sub_mask, x1 - x0, y1 - y0),
            }
        )
    return merged


def extract_box_silhouette(frame, bg_u8, x0, y0, x1, y1):
    fh, fw = frame.shape[:2]
    ix0, iy0 = max(0, int(x0)), max(0, int(y0))
    ix1, iy1 = min(fw, int(x1)), min(fh, int(y1))
    bw, bh = ix1 - ix0, iy1 - iy0
    if bw < 4 or bh < 4:
        return np.ones((max(bh, 1), max(bw, 1)), dtype=bool)
    crop = frame[iy0:iy1, ix0:ix1]
    if bg_u8 is not None and bg_u8.shape == frame.shape:
        diff = max_channel_diff(crop, bg_u8[iy0:iy1, ix0:ix1])
        fg = diff > 18
        if int(fg.sum()) >= max(8, int(bw * bh * 0.12)):
            return fg
    # Stationary fallback: contrast Lab pixels inside the YOLO box against a 2px outer border ring.
    px0, py0 = max(0, ix0 - 2), max(0, iy0 - 2)
    px1, py1 = min(fw, ix1 + 2), min(fh, iy1 + 2)
    pad_lab = cv2.cvtColor(frame[py0:py1, px0:px1], cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.ones(pad_lab.shape[:2], dtype=bool)
    border[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0] = False
    if border.any():
        bg_med = np.median(pad_lab[border], axis=0)
    else:
        bg_med = np.median(pad_lab.reshape(-1, 3), axis=0)
    inner = pad_lab[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0]
    dist = np.linalg.norm(inner - bg_med, axis=2)
    thr = max(12.0, float(np.percentile(dist, 55)))
    fg = dist >= thr
    if int(fg.sum()) < 6:
        return np.ones((bh, bw), dtype=bool)
    return fg


class YoloOnnxDetector:
    def __init__(self, model_path, conf=None, iou=None):
        self.model_path = Path(model_path)
        self.names = ["shrimp", "fish"]
        self.img_h, self.img_w = 544, 960
        self.conf = YOLO_CONF if conf is None else float(conf)
        self.iou = YOLO_IOU if iou is None else float(iou)
        meta_path = self.model_path.with_suffix(".json")
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if "imgsz" in meta and len(meta["imgsz"]) == 2:
                self.img_h, self.img_w = int(meta["imgsz"][0]), int(meta["imgsz"][1])
            if "names" in meta:
                self.names = list(meta["names"])
            if conf is None and "YOLO_CONF" not in os.environ and "conf" in meta:
                self.conf = float(meta["conf"])
            if iou is None and "YOLO_IOU" not in os.environ and "iou" in meta:
                self.iou = float(meta["iou"])
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def detect(self, frame, bg_u8, conf=None):
        conf_thr = self.conf if conf is None else float(conf)
        fh, fw = frame.shape[:2]
        scale = min(self.img_w / float(fw), self.img_h / float(fh))
        nw, nh = int(round(fw * scale)), int(round(fh * scale))
        pad_x = (self.img_w - nw) // 2
        pad_y = (self.img_h - nh) // 2
        if (nw, nh) != (fw, fh):
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame
        if nw != self.img_w or nh != self.img_h:
            inp = cv2.copyMakeBorder(
                resized,
                pad_y,
                self.img_h - nh - pad_y,
                pad_x,
                self.img_w - nw - pad_x,
                cv2.BORDER_CONSTANT,
                value=(114, 114, 114),
            )
        else:
            inp = resized
        blob = cv2.dnn.blobFromImage(inp, 1.0 / 255.0, (self.img_w, self.img_h), swapRB=True, crop=False)
        self.net.setInput(blob)
        raw = self.net.forward()
        preds = raw[0].T if raw.ndim == 3 else raw.T
        if preds.shape[1] < 5:
            return []
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        keep = confs >= conf_thr
        if not np.any(keep):
            return []

        preds = preds[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]
        inv = 1.0 / scale
        cx = (preds[:, 0] - pad_x) * inv
        cy = (preds[:, 1] - pad_y) * inv
        bw = preds[:, 2] * inv
        bh = preds[:, 3] * inv
        boxes_xywh = np.column_stack((cx - bw * 0.5, cy - bh * 0.5, bw, bh)).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), conf_thr, self.iou)
        if len(indices) == 0:
            return []

        dets = []
        for idx in np.asarray(indices).reshape(-1):
            bx, by, w, h = boxes_xywh[idx]
            x0 = max(0.0, min(float(fw - 1), bx))
            y0 = max(0.0, min(float(fh - 1), by))
            x1 = max(x0 + 2.0, min(float(fw), bx + w))
            y1 = max(y0 + 2.0, min(float(fh), by + h))
            cid = int(cls_ids[idx])
            label = self.names[cid] if cid < len(self.names) else "shrimp"
            if label not in COLORS:
                continue
            sil = extract_box_silhouette(frame, bg_u8, x0, y0, x1, y1)
            dets.append(
                {
                    "source": "yolo",
                    "yolo_label": label,
                    "box": np.array([x0, y0, x1, y1], dtype=np.float32),
                    "cx": float((x0 + x1) * 0.5),
                    "cy": float((y0 + y1) * 0.5),
                    "area": float((x1 - x0) * (y1 - y0)),
                    "score": float(confs[idx]),
                    "green": 0.0,
                    "red_frac": 0.0,
                    "blue_frac": 0.0,
                    "yellow_frac": 0.0,
                    "shape": silhouette_pca(sil, x1 - x0, y1 - y0),
                }
            )
        return dets


def resolve_yolo_model():
    if YOLO_MODEL:
        path = Path(YOLO_MODEL).expanduser()
        if not path.is_absolute():
            path = BASE / path
        if not path.is_file():
            raise FileNotFoundError(f"YOLO_MODEL not found: {path}")
        return path
    return DEFAULT_YOLO_MODEL if DEFAULT_YOLO_MODEL.is_file() else None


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
    def __init__(self, yolo_detector=None):
        self.yolo = yolo_detector
        self.reset()

    @property
    def detector_name(self):
        return "yolo" if self.yolo is not None else "opencv"

    def reset(self):
        self.bg_bgr = None
        self.prev_blur = None
        self.activity = None
        self._last_act_field = None
        self.bg_a = None
        self.bg_b = None
        self.bg_s = None
        self.bg_v = None
        self.noise_ema = None
        self.frame_count = 0
        self.next_id = 1
        self.tracks = []

    @property
    def warming_up(self):
        if self.yolo is not None:
            return False
        return self.frame_count < WARMUP_FRAMES

    def _detect_warm(self, hsv, lab, temporal_noisy, act_field, duck_halo):
        # Two-scale Lab a* contrast: tight scale pops tiny shrimp, wide scale captures the pleco
        # without flagging broad smooth warm backlight.
        a_u8 = lab[:, :, 1]
        b_u8 = lab[:, :, 2]
        ad_tight = cv2.subtract(a_u8, local_blur(a_u8, 4, 6))
        ad_wide = cv2.subtract(a_u8, local_blur(a_u8, 8, 12))
        # Use 90th percentile instead of std so large warm background objects cannot blind shrimp detection.
        p90_t = float(np.percentile(ad_tight[::4, ::4], 90))
        p90_w = float(np.percentile(ad_wide[::4, ::4], 90))
        noisy = temporal_noisy or p90_t >= HIGH_ISO_CHROMA_P90
        thr_t = max(14, int(round((3.4 if noisy else 2.8) * p90_t)))
        thr_w = max(8, int(round((2.6 if noisy else 1.7) * p90_w)))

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
                    "box": np.array([x, y, x + bw, y + bh], dtype=np.float32),
                    "cx": float(cf[i][0]),
                    "cy": float(cf[i][1]),
                    "area": float(area),
                    "score": float(np.clip(mean_dw / 25.0, 0.4, 1.0)),
                    "green": 0.0,
                    "red_frac": 0.0,
                    "blue_frac": 0.0,
                    "yellow_frac": 1.0,
                    "med_a": med_a,
                    "med_v": med_v,
                    "shape": silhouette_pca(sub, bw, bh),
                }
            )
        # Mask dimmer fragmented amber glass reflections next to a detected pleco so they cannot spawn shrimp boxes.
        for sx, sy, sbw, sbh in small_amber:
            for fd in fish_dets:
                fx0, fy0, fx1, fy1 = fd["box"]
                if sy + sbh >= fy0 - 8 and sy <= fy1 + 8:
                    h_gap = max(0.0, max(sx - fx1, fx0 - (sx + sbw)))
                    if h_gap <= 45.0:
                        warm_fish_mask[
                            max(0, sy - 6) : sy + sbh + 6,
                            max(0, sx - 6) : sx + sbw + 6,
                        ] = 1
                        break
        fish_dets = suppress_mirror_fish(fish_dets)

        # Cap V <= 155 on orange hues (12..18) to exclude bright glass and warm objects behind the tank.
        warm_shrimp_hue = (hue <= 11) | (hue >= 165) | ((hue <= 18) & (val <= 155))
        shrimp_raw = (
            warm_shrimp_hue
            & (sat >= (145 if noisy else 115))
            & (val >= 25)
            & (a_u8 >= (138 if noisy else 133))
            & (ad_tight >= thr_t)
            & (warm_fish_mask == 0)
        ).astype(np.uint8)
        sm = cv2.morphologyEx(shrimp_raw, cv2.MORPH_OPEN, K_OPEN)
        closed = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, K_SHRIMP_CLOSE)

        min_area = max(SHRIMP_MIN_AREA, 80) if noisy else SHRIMP_MIN_AREA
        shrimp_dets = []
        ns, _, ss, cs = cv2.connectedComponentsWithStats(closed)
        for i in range(1, ns):
            x, y, bw, bh, area = ss[i]
            if area < min_area or area > SHRIMP_MAX_AREA:
                continue
            sub_raw = sm[y : y + bh, x : x + bw] > 0
            if int(sub_raw.sum()) < min_area:
                continue
            if act_field is not None and float(act_field[y : y + bh, x : x + bw].mean()) >= 0.25:
                continue
            box_h = float(np.median(hue[y : y + bh, x : x + bw][sub_raw]))
            if 11 < box_h < 165 and float(np.median(val[y : y + bh, x : x + bw])) > 165:
                continue
            mean_dt = float(ad_tight[y : y + bh, x : x + bw][sub_raw].mean())
            shrimp_dets.append(
                {
                    "source": "shrimp_chroma",
                    "box": np.array([x, y, x + bw, y + bh], dtype=np.float32),
                    "cx": float(cs[i][0]),
                    "cy": float(cs[i][1]),
                    "area": float(area),
                    "score": float(np.clip((mean_dt - 6.0) / 32.0, 0.25, 1.0)),
                    "green": 0.0,
                    "red_frac": 1.0,
                    "blue_frac": 0.0,
                    "yellow_frac": 0.0,
                    "shape": silhouette_pca(sub_raw, bw, bh),
                }
            )
        shrimp_dets = merge_nearby_shrimp(shrimp_dets, sm)
        return fish_dets, shrimp_dets, (sm > 0) | (warm_fish_mask > 0), noisy

    def _detect_motion(self, blur, hsv, lab, warm_mask, chroma_dets, duck_white):
        a_u8 = lab[:, :, 1]
        b_u8 = lab[:, :, 2]
        hue, sat, val = cv2.split(hsv)

        if self.bg_bgr is None or self.bg_bgr.shape != blur.shape:
            self.bg_bgr = blur.astype(np.float32)
            self.prev_blur = blur
            self.activity = np.zeros(blur.shape[:2], dtype=np.float32)
            self.bg_a = a_u8.astype(np.float32)
            self.bg_b = b_u8.astype(np.float32)
            self.bg_s = sat.astype(np.float32)
            self.bg_v = val.astype(np.float32)
            return [], None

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
                    snap[max(0, ty0 - 8) : ty1 + 8, max(0, tx0 - 8) : tx1 + 8] = False
            self.bg_bgr[snap] = blur[snap].astype(np.float32)
            self.bg_a[snap] = a_u8[snap].astype(np.float32)
            self.bg_b[snap] = b_u8[snap].astype(np.float32)
            self.bg_s[snap] = sat[snap].astype(np.float32)
            self.bg_v[snap] = val[snap].astype(np.float32)
            return [], None

        self.noise_ema = 0.9 * self.noise_ema + 0.1 * step_mean
        bg_thresh = max(BG_DIFF_THRESH, int(round(6.5 * self.noise_ema)))
        fg_raw = diff > bg_thresh
        # Dilate raw motion into the flicker map even during warmup so swaying surface roots
        # and plant tips are already mapped before any motion track can confirm.
        fg_dilated = cv2.dilate(fg_raw.astype(np.uint8), K_FLICKER_DILATE)

        if self.frame_count <= WARMUP_FRAMES:
            cv2.accumulateWeighted(blur, self.bg_bgr, 0.15)
            cv2.accumulateWeighted(a_u8, self.bg_a, 0.15)
            cv2.accumulateWeighted(b_u8, self.bg_b, 0.15)
            cv2.accumulateWeighted(sat, self.bg_s, 0.15)
            cv2.accumulateWeighted(val, self.bg_v, 0.15)
            if self.frame_count >= 3:
                cv2.accumulateWeighted(fg_dilated, self.activity, 0.12)
            return [], None

        bg_a_u8 = cv2.convertScaleAbs(self.bg_a)
        bg_b_u8 = cv2.convertScaleAbs(self.bg_b)
        bg_s_u8 = cv2.convertScaleAbs(self.bg_s)
        bg_v_u8 = cv2.convertScaleAbs(self.bg_v)

        upd_mask = np.full(blur.shape[:2], 255, dtype=np.uint8)
        for track in self.tracks:
            if track.confirmed and track.misses == 0:
                tx0, ty0, tx1, ty1 = track.box.astype(int)
                upd_mask[max(0, ty0 - 4) : ty1 + 4, max(0, tx0 - 4) : tx1 + 4] = 0
        cv2.accumulateWeighted(blur, self.bg_bgr, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(a_u8, self.bg_a, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(b_u8, self.bg_b, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(sat, self.bg_s, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(val, self.bg_v, BG_ALPHA, upd_mask)
        cv2.accumulateWeighted(fg_dilated, self.activity, FLICKER_ALPHA)

        act_field = local_blur(self.activity, 4, 5)
        self._last_act_field = act_field

        # Exclude green foliage, uncovered bright glass, localized bright-white duckweed fronds
        # (with chromatic halo and vacated ghosts), and LED-lit bright blue duckweed roots.
        green_curr = (hue >= 25) & (hue <= 90) & (sat >= 35) & (val >= 25) & (a_u8 <= 125)
        uncovered_glass = (bg_a_u8 <= 124) & (sat < 42) & (cv2.subtract(val, bg_v_u8) >= 12)
        v_diff_bg = cv2.subtract(bg_v_u8, local_blur(bg_v_u8, 4, 6))
        duck_bg = ((bg_v_u8 >= 185) & (bg_s_u8 <= 120) & (v_diff_bg >= 30)) | (
            (bg_v_u8 >= 225) & (bg_a_u8 <= 130) & (v_diff_bg >= 20)
        )
        duck_halo = cv2.dilate((duck_white | duck_bg).astype(np.uint8), K_DUCK_DILATE) > 0
        blue_root_glare = (
            (hue >= 85) & (hue <= 130) & (val >= 135) & (cv2.subtract(val, bg_v_u8) >= 8)
        )

        fg_clean = (
            fg_raw
            & (~green_curr)
            & (~uncovered_glass)
            & (~duck_halo)
            & (~blue_root_glare)
            & (self.activity < FLICKER_MAX)
            & (act_field < FLICKER_MAX)
        )
        fg_open = cv2.morphologyEx(fg_clean.astype(np.uint8) * 255, cv2.MORPH_OPEN, K_OPEN)
        fg = cv2.morphologyEx(fg_open, cv2.MORPH_CLOSE, K_MOT_CLOSE)

        n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg)
        if n <= 1:
            return [], act_field

        # Measure blue shift relative to background; real blue dream shrimp stay dark (V < 135).
        b_drop = cv2.subtract(bg_b_u8, b_u8)
        yellow = (hue >= 12) & (hue <= 24) & (sat >= 120) & (val >= 40) & (b_u8 >= 145)
        blue = (
            (hue >= 92)
            & (hue <= 132)
            & (sat >= 85)
            & (val >= 15)
            & (val < 135)
            & (b_u8 <= 122)
            & (b_drop >= 5)
        )

        dets = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < MOTION_MIN_AREA or area > MOTION_MAX_AREA:
                continue
            sub = labels[y : y + bh, x : x + bw] == i
            if float(act_field[y : y + bh, x : x + bw][sub].mean()) >= FLICKER_BLOB_MAX:
                continue
            box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            w_frac = float(warm_mask[y : y + bh, x : x + bw][sub].mean())
            if w_frac >= 0.20 or any(box_iou(box, cd["box"]) > 0.2 for cd in chroma_dets):
                continue
            g_frac = float(green_curr[y : y + bh, x : x + bw][sub].mean())
            if g_frac > GREEN_MAX_FRAC:
                continue
            if float(np.percentile(val[y : y + bh, x : x + bw][sub], 90)) >= 200:
                continue
            b_frac = float(blue[y : y + bh, x : x + bw][sub].mean())
            y_frac = float(yellow[y : y + bh, x : x + bw][sub].mean())
            # Fit PCA to unclosed fg_open pixels when available so 7x7 close does not fatten shrimp width.
            sub_tight = sub & (fg_open[y : y + bh, x : x + bw] > 0)
            shape_mask = sub_tight if int(sub_tight.sum()) >= 6 else sub
            shape = silhouette_pca(shape_mask, bw, bh)
            if shape[0] < MOTION_MIN_LENGTH:
                continue
            dets.append(
                {
                    "source": "motion",
                    "box": box,
                    "cx": float(centroids[i][0]),
                    "cy": float(centroids[i][1]),
                    "area": float(area),
                    "score": float(np.clip(area / 350.0, 0.25, 0.99)),
                    "green": g_frac,
                    "red_frac": 0.0,
                    "blue_frac": b_frac,
                    "yellow_frac": y_frac,
                    "shape": shape,
                }
            )
        return dets, act_field

    def update(self, frame, dt=0.05):
        self.frame_count += 1
        frame_h, frame_w = frame.shape[:2]
        if self.yolo is not None:
            if self.bg_bgr is None or self.bg_bgr.shape != frame.shape:
                self.bg_bgr = frame.astype(np.float32)
            else:
                cv2.accumulateWeighted(frame, self.bg_bgr, 0.01)
            bg_u8 = cv2.convertScaleAbs(self.bg_bgr)
            init_conf = max(self.yolo.conf, YOLO_INIT_CONF)
            keep_conf = min(self.yolo.conf, YOLO_KEEP_CONF)
            dets = self.yolo.detect(frame, bg_u8, conf=keep_conf)
            noisy = False
        else:
            init_conf = YOLO_INIT_CONF
            temporal_noisy = self.noise_ema is not None and self.noise_ema > HIGH_ISO_NOISE
            ksize = (5, 5) if temporal_noisy else (3, 3)
            blur = cv2.GaussianBlur(frame, ksize, 0)
            hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)

            hue, sat, val = cv2.split(hsv)
            v_diff_curr = cv2.subtract(val, local_blur(val, 4, 6))
            duck_raw = (
                ((val >= 185) & (sat <= 120) & (v_diff_curr >= 30))
                | ((val >= 225) & (hue >= 25) & (v_diff_curr >= 20))
            ).astype(np.uint8)
            # Filter tiny <=2px white threads on the sponge filter so duck_white targets floating fronds.
            duck_white = cv2.morphologyEx(duck_raw, cv2.MORPH_OPEN, K_OPEN) > 0
            duck_halo = cv2.dilate(duck_white.astype(np.uint8), K_DUCK_DILATE) > 0

            act_field = self._last_act_field if self.frame_count > WARMUP_FRAMES else None
            fish_dets, shrimp_dets, warm_mask, noisy = self._detect_warm(
                hsv, lab, temporal_noisy, act_field, duck_halo
            )
            chroma_dets = fish_dets + shrimp_dets
            mot_dets, _ = self._detect_motion(
                blur, hsv, lab, warm_mask, chroma_dets, duck_white
            )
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
                    if (
                        track.source == "yolo"
                        and det["source"] == "yolo"
                        and track.yolo_label
                        and det.get("yolo_label")
                        and track.yolo_label != det["yolo_label"]
                    ):
                        continue
                    if (
                        track.source == "yolo"
                        and not track.confirmed
                        and self.yolo is not None
                        and det["score"] < self.yolo.conf
                    ):
                        continue
                    dist = float(np.hypot(px - det["cx"], py - det["cy"]))
                    if track.source != det["source"]:
                        if "fish_chroma" in (track.source, det["source"]):
                            continue
                        if dist > 26.0:
                            continue
                        dist += 12.0
                    gate = mot_gate if track.source in ("motion", "yolo") else MAX_MATCH_DIST_CHROMA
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
                if det["score"] >= init_conf:
                    track.high_hits += 1
                track.misses = 0
                track.score = det["score"]
                track.green = det["green"]
                track.area_ema = 0.7 * track.area_ema + 0.3 * det["area"]
                if det["source"] != "motion":
                    track.source = det["source"]
                if det.get("yolo_label"):
                    track.yolo_label = det["yolo_label"]
                track.red_ema = 0.7 * track.red_ema + 0.3 * det["red_frac"]
                track.blue_ema = 0.7 * track.blue_ema + 0.3 * det["blue_frac"]
                track.yellow_ema = 0.7 * track.yellow_ema + 0.3 * det["yellow_frac"]
                disp = float(np.hypot(track.cx - track.anchor_x, track.cy - track.anchor_y))
                if disp > track.max_disp:
                    track.max_disp = disp
                update_track_pose(track, det, dt, frame_w, frame_h)
                track.trail.append((int(round(track.cx)), int(round(track.cy))))
                if not track.confirmed:
                    if (
                        track.source == "yolo"
                        and track.hits >= YOLO_MIN_HITS
                        and track.high_hits >= YOLO_INIT_HIGH_HITS
                    ):
                        track.confirmed = True
                        track.id = self.next_id
                        self.next_id += 1
                    elif track.source not in ("motion", "yolo") and track.hits >= min_chroma_hits:
                        track.confirmed = True
                        track.id = self.next_id
                        self.next_id += 1
                    elif (
                        track.source == "motion"
                        and track.hits >= MOTION_MIN_HITS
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
            if track.source == "yolo":
                max_misses = YOLO_MAX_MISSES if track.confirmed else YOLO_UNCONFIRMED_MAX_MISSES
            elif track.source == "motion":
                max_misses = MOTION_MAX_MISSES
            else:
                max_misses = CHROMA_MAX_MISSES
            if track.misses <= max_misses:
                survivors.append(track)
        self.tracks = survivors

        for di, det in enumerate(dets):
            if di in matched_d:
                continue
            if det["source"] == "yolo" and det["score"] < init_conf:
                continue
            track = Track(
                source=det["source"],
                yolo_label=det.get("yolo_label", ""),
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
            update_track_pose(track, det, dt, frame_w, frame_h)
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
                "pose": track_pose_dict(track),
                "motion": track_motion_dict(track),
            }
            for track in self.tracks
            if track.confirmed
            and track.misses <= (YOLO_DISPLAY_MAX_MISSES if track.source == "yolo" else 4)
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
    yolo_detector = None
    model_path = None
    try:
        model_path = resolve_yolo_model()
        if model_path is not None:
            yolo_detector = YoloOnnxDetector(model_path)
    except Exception as exc:
        with state_lock:
            state["error"] = f"YOLO load failed: {exc}"
    tracker = AquariumTracker(yolo_detector=yolo_detector)
    analyzer = MovementAnalyzer()
    with log_lock:
        pose_logger.update_session_meta(tracker.detector_name, model_path)
    with state_lock:
        state["detector"] = tracker.detector_name
        state["model_path"] = str(model_path) if model_path else None
        state["warmup"] = tracker.warming_up
        state["analytics"] = analyzer.summary([])
    last_seq = -1
    last_ts = None
    last_analytics_log = 0.0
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
            seq = state["frame_seq"]
            frame = state["frame"] if enabled else None
        if reset:
            tracker.reset()
            analyzer.reset()
            last_ts = None
        if seq == last_seq:
            continue
        last_seq = seq
        if not enabled or frame is None or (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
            continue

        started = time.perf_counter()
        wall_ts = time.time()
        dt = 0.05 if last_ts is None else min(0.5, max(0.01, started - last_ts))
        last_ts = started
        try:
            detections = tracker.update(frame, dt=dt)
            analyzer.update(wall_ts, detections)
            analytics = analyzer.summary(detections)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            ms_ema = elapsed_ms if ms_ema is None else (0.85 * ms_ema + 0.15 * elapsed_ms)
            inf_ms = round(ms_ema, 1)
            inf_fps = round(1000.0 / ms_ema, 1) if ms_ema > 0 else 0.0
            with log_lock:
                pose_logger.write(wall_ts, seq, detections)
                if (wall_ts - last_analytics_log) >= ANALYTICS_LOG_INTERVAL_S:
                    pose_logger.write_analytics(
                        wall_ts, tracker.detector_name, inf_ms, inf_fps, analytics
                    )
                    last_analytics_log = wall_ts
            with state_lock:
                if state["enabled"]:
                    state["detections"] = detections
                    state["analytics"] = analytics
                    state["warmup"] = tracker.warming_up
                    state["inference_ms"] = inf_ms
                    state["fps"] = inf_fps
                    state["error"] = None
        except Exception as exc:
            with state_lock:
                state["error"] = f"Tracking failed: {exc}"
            time.sleep(0.5)


def draw_pose_overlay(frame, detection):
    pose = detection.get("pose")
    if not pose:
        return
    box = detection["box"]
    cx = float((box[0] + box[2]) * 0.5)
    cy = float((box[1] + box[3]) * 0.5)
    dx, dy, _ = pose["dir_3d"]
    axis_len = max(14.0, min(42.0, pose["length_px"] * 0.65))
    pitch = pose["pitch_deg"]
    # Keep a minimum 2D arrow projection so steep pitch changes color without collapsing the arrow.
    proj_norm = math.hypot(dx, dy)
    if proj_norm > 1e-4:
        ux, uy = dx / proj_norm, dy / proj_norm
        draw_len = axis_len * max(0.55, proj_norm)
    else:
        yaw_r = math.radians(pose["yaw_deg"])
        ux, uy = math.cos(yaw_r), math.sin(yaw_r)
        draw_len = axis_len * 0.55
    # Color heading arrow by out-of-plane pitch: green = toward camera, magenta = away, yellow = level.
    if pitch > 15.0:
        arrow_color = (80, 230, 80)
    elif pitch < -15.0:
        arrow_color = (220, 90, 240)
    else:
        arrow_color = (0, 230, 255)
    ex = int(round(cx + ux * draw_len))
    ey = int(round(cy + uy * draw_len))
    cv2.arrowedLine(
        frame,
        (int(round(cx)), int(round(cy))),
        (ex, ey),
        arrow_color,
        2,
        cv2.LINE_AA,
        tipLength=0.35,
    )
    # Short transverse width tick shows apparent body cross-section perpendicular to yaw.
    yaw_rad = math.radians(pose["yaw_deg"])
    px, py = -math.sin(yaw_rad), math.cos(yaw_rad)
    half_w = max(3.0, min(16.0, pose["width_px"] * 0.5))
    cv2.line(
        frame,
        (int(round(cx - px * half_w)), int(round(cy - py * half_w))),
        (int(round(cx + px * half_w)), int(round(cy + py * half_w))),
        arrow_color,
        1,
        cv2.LINE_AA,
    )
    pose_text = f"z{int(round(pose['z_mm'] / 10.0))}cm p{int(round(pitch)):+d}"
    tx = int(box[0])
    ty = min(frame.shape[0] - 6, int(box[3]) + 13)
    cv2.putText(
        frame,
        pose_text,
        (tx + 1, ty + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        pose_text,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        arrow_color,
        1,
        cv2.LINE_AA,
    )


def render_frame():
    with state_lock:
        enabled = state["enabled"]
        raw = state["frame"]
        if raw is None:
            return None
        frame = raw.copy() if enabled else raw
        detections = list(state["detections"]) if enabled else ()

    if enabled:
        for detection in detections:
            color = detection["color"]
            trail = detection["trail"]
            if len(trail) > 1:
                pts = np.asarray(trail, dtype=np.int32)
                cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
            x0, y0, x1, y1 = detection["box"].astype(int)
            cv2.rectangle(frame, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), color, 2)
            draw_pose_overlay(frame, detection)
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
    with log_lock:
        rec_path = pose_logger.path
        rec_rows = pose_logger.rows
        rec_analytics_rows = pose_logger.analytics_rows
        rec_dropped = pose_logger.dropped
        rec_format = pose_logger._mode
    with state_lock:
        counts = {}
        for detection in state["detections"]:
            counts[detection["label"]] = counts.get(detection["label"], 0) + 1
        return {
            "model_ready": True,
            "model_loading": False,
            "enabled": state["enabled"],
            "detector": state["detector"],
            "warmup": state["warmup"],
            "recording": rec_path is not None,
            "recording_path": rec_path,
            "recording_format": rec_format,
            "recording_rows": rec_rows,
            "recording_analytics_rows": rec_analytics_rows,
            "recording_dropped": rec_dropped,
            "error": state["error"],
            "inference_ms": state["inference_ms"],
            "inference_fps": state["fps"],
            "counts": counts,
        }


@app.post("/api/segmentation")
def segmentation(update: SegmentationUpdate):
    with frame_cond:
        if state["enabled"] != update.enabled:
            state["enabled"] = update.enabled
            state["reset_requested"] = True
            state["warmup"] = True
            if not update.enabled:
                state["detections"] = []
            frame_cond.notify_all()
    save_server_setting("tracking_enabled", "1" if update.enabled else "0")
    return {"enabled": update.enabled}


@app.post("/api/recording")
def recording(update: RecordingUpdate):
    with state_lock:
        det_name = state["detector"]
        mpath = state.get("model_path")
    with log_lock:
        if update.enabled:
            try:
                path = pose_logger.start(
                    update.path,
                    allow_outside=False,
                    detector=det_name,
                    model_path=mpath,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            save_server_setting("logging_enabled", "1")
            return {"recording": True, "path": path}
        pose_logger.stop()
        save_server_setting("logging_enabled", "0")
        return {"recording": False, "path": None}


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
                "pose": detection["pose"],
                "motion": detection.get("motion"),
            }
            for detection in state["detections"]
        ]


@app.get("/api/analytics")
def analytics():
    with state_lock:
        return state.get("analytics") or MovementAnalyzer().summary([])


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
