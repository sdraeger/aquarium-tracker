# aquarium-tracker

Shrimp and fish tracker with lightweight monocular 3D pose estimation for a fixed RTSP camera outside an aquarium. It runs a fine-tuned YOLO11n ONNX detector via `cv2.dnn` when `models/aquarium-yolo11n.onnx` is present, or falls back to OpenCV color and motion detection, paired with Hungarian matching and async SQLite (WAL) trajectory and analytics logging.

## Install

Tested on Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn opencv-python numpy scipy pydantic
```

## Usage

Export `CAMERA_RTSP_URL` and start the server:

```sh
export CAMERA_RTSP_URL="rtsp://user:pass@camera-ip:554/stream0"
export CAMERA_RTSP_SUB_URL="rtsp://user:pass@camera-ip:554/stream1" # optional
python app.py
```

Open http://127.0.0.1:8091 (pass `HOST=0.0.0.0` for LAN access).

Query tracks, toggle tracking, or log 3D trajectories over HTTP:

```sh
curl http://127.0.0.1:8091/api/status
curl http://127.0.0.1:8091/api/detections
curl -X POST http://127.0.0.1:8091/api/segmentation -H 'Content-Type: application/json' -d '{"enabled": false}'
curl -X POST http://127.0.0.1:8091/api/recording -H 'Content-Type: application/json' -d '{"enabled": true, "path": "swim.jsonl"}'
```

## Training a custom YOLO11n detector

Install training dependencies (only needed on the training machine; inference in `app.py` uses `cv2.dnn` directly):

```sh
pip install ultralytics onnx onnxslim
```

Capture frames from your camera, label shrimp and fish in the local browser tool, and train + export ONNX:

```sh
python yolo_pipeline.py capture --count 80 --interval 2.5
python yolo_pipeline.py label --port 8095
python yolo_pipeline.py train --epochs 120 --imgsz 960 544
```

To bootstrap additional labeled frames with an existing model and verify candidate crops before adding them to `dataset/`:

```sh
python yolo_pipeline.py autolabel --count 40 --interval 3.0 --motion-proposals
python yolo_pipeline.py autolabel --apply decisions.json
```

Training writes `models/aquarium-yolo11n.onnx` and `models/aquarium-yolo11n.json`. Restart `app.py` (or copy `models/aquarium-yolo11n.*` to your deployment host) and it switches to `YOLO11n` automatically.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CAMERA_RTSP_URL` | required | Main RTSP stream (resized to 1280x720) |
| `CAMERA_RTSP_SUB_URL` | `CAMERA_RTSP_URL` | Optional substream read while tracking is off |
| `TRACKING_ENABLED` | `1` | Initial default when no saved setting exists in SQLite (`0` to start disabled) |
| `POSE_LOGGING_ENABLED` | `1` | Initial default when no saved setting exists in SQLite (`0` to start with logging off) |
| `ROTATE_180` | `1` | Set to `0` to disable 180-degree image rotation |
| `YOLO_MODEL` | `models/aquarium-yolo11n.onnx` if present | Path to an exported YOLO11n ONNX model (uses OpenCV fallback when absent) |
| `YOLO_CONF` | `0.30` | Confidence threshold for YOLO detections |
| `YOLO_IOU` | `0.45` | NMS IoU threshold for YOLO detections |
| `MOTION_MIN_AREA` | `120` | Minimum moving blob area in pixels (OpenCV fallback) |
| `ANALYTICS_WINDOW_S` | `60` | Rolling window in seconds for online movement and direction analytics |
| `ANALYTICS_LOG_INTERVAL_S` | `5` | Seconds between persisted `analytics_snapshots` rows in SQLite |
| `POSE_LOG_PATH` | `recordings/aquarium.db` | Target SQLite `.db` path (or `.csv` / `.jsonl`) for pose and analytics logging |
| `CAMERA_FOCAL_PX` | `900` | Approximate pinhole focal length in pixels at 1280x720 |
| `SHRIMP_LENGTH_MM` | `20` | Nominal shrimp body length in mm for relative depth scaling |
| `FISH_LENGTH_MM` | `50` | Nominal fish body length in mm for relative depth scaling |
| `SHRIMP_ASPECT_RATIO` | `3.2` | Initial broadside length-to-width ratio for pitch foreshortening |
| `PLECO_MIN_AREA` | `700` | Minimum pixel area for golden-amber `fish` blobs |
| `FISH_MIN_AREA` | `850` | Minimum pixel area for moving non-red, non-blue `fish` blobs |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `8091` | HTTP port |

## Endpoints

- `GET /` serves the viewer in [index.html](index.html).
- `GET /stream.mjpg` streams annotated MJPEG frames.
- `GET /snapshot.jpg` returns one annotated JPEG frame (`503` until a frame arrives).
- `GET /api/status` returns tracking state, recording status, smoothed timing (`inference_ms`, `inference_fps`), and counts by label.
- `GET /api/detections` returns active tracks as `{id, label, score, box, green, speed, pose, motion}`, where `pose` has `{x_mm, y_mm, z_mm, vx_mm_s, vy_mm_s, vz_mm_s, yaw_deg, pitch_deg, yaw_rate_dps, slip_deg, dir_3d, length_px, width_px, bend}` and `motion` has `{mode, speed_px_s, speed_mm_s, travel_deg, travel_cardinal, heading_cardinal, net_disp_px, path_len_px, straightness}`.
- `GET /api/analytics` returns online shrimp movement and direction statistics (active modes, rolling speed, 8-bin travel and heading roses, dominant direction, coherence `R`, straightness, turn rate, and `vz_mm_s`).
- `POST /api/segmentation` toggles tracking with `{"enabled": bool}` and persists the setting in SQLite.
- `POST /api/recording` starts or stops logging with `{"enabled": bool, "path": "optional.db|csv|jsonl"}` (defaults to `recordings/aquarium.db` with `sessions`, `track_samples`, `analytics_snapshots`, and `settings` tables) and persists the setting in SQLite.

## Limits

- In OpenCV fallback mode, threshold constants at the top of [app.py](app.py) are tuned for a planted tank with red or orange shrimp, blue or translucent shrimp, and a larger golden-amber fish; stationary translucent or dark shrimp appear only after they move.
- In OpenCV fallback mode, green foliage, bright glass uncovered by swaying leaves, bright white duckweed fronds, LED-lit blue surface roots, and persistently flickering sway zones are excluded from motion. Small HEVC keyframe quantization jumps update only non-tracked background pixels with low difference from the current model.
- Monocular 3D pose comes from silhouette PCA, aspect-ratio foreshortening (pitch magnitude), and apparent body scale (relative depth and pitch sign). It does not estimate roll around the long axis, and metric depth scales with `SHRIMP_LENGTH_MM` and `CAMERA_FOCAL_PX`.

## Files

- [app.py](app.py): FastAPI server, `YoloOnnxDetector` (`cv2.dnn`), OpenCV fallback tracker, monocular 3D pose estimator, and trajectory logger.
- [yolo_pipeline.py](yolo_pipeline.py): CLI for RTSP/video frame capture, local browser box labeling, autolabeling bootstrap, and YOLO11n training + ONNX export.
- [index.html](index.html): Browser viewer with tracking, pose-logging toggles, and live shrimp movement/direction roses.
- [app_sam3.py](app_sam3.py): SAM 3.1 server using MLX on Apple Silicon (requires `pillow` and `mlx-vlm`; optional env vars `SAM_MODEL`, `SHRIMP_THRESHOLD`, `FISH_THRESHOLD`).
- [benchmark.py](benchmark.py): Resolution and feature-cache benchmark for `mlx-community/sam3.1-bf16` (reads `CAMERA_RTSP_URL`).
