# aquarium-tracker

Shrimp and fish tracker for a fixed RTSP camera outside an aquarium. It uses OpenCV color contrast, EMA background subtraction, and Hungarian matching on CPU to keep up with the live stream.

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

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CAMERA_RTSP_URL` | required | Main RTSP stream (resized to 1280x720) |
| `CAMERA_RTSP_SUB_URL` | `CAMERA_RTSP_URL` | Optional substream read while tracking is off |
| `TRACKING_ENABLED` | `1` | Set to `0` to start with tracking disabled |
| `ROTATE_180` | `1` | Set to `0` to disable 180-degree image rotation |
| `POSE_LOG_PATH` | unset | Optional `.csv` or `.jsonl` file path to log trajectories on startup |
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
- `GET /api/detections` returns active tracks as `{id, label, score, box, green, speed, pose}`, where `pose` has `{x_mm, y_mm, z_mm, vx_mm_s, vy_mm_s, vz_mm_s, yaw_deg, pitch_deg, yaw_rate_dps, slip_deg, dir_3d, length_px, width_px, bend}`.
- `POST /api/segmentation` toggles tracking with `{"enabled": bool}`.
- `POST /api/recording` starts or stops trajectory logging with `{"enabled": bool, "path": "optional.csv|jsonl"}` (defaults to `recordings/tracks-YYYYMMDD-HHMMSS.csv`).

## Limits

- Threshold constants at the top of [app.py](app.py) are tuned for a planted tank with red or orange shrimp, blue or translucent shrimp, and a larger golden-amber fish.
- Stationary warm shrimp and golden-amber fish are found with two-scale Lab `a*` contrast. Stationary translucent or dark shrimp appear only after they move; once confirmed, background updates pause inside their matched bounding boxes.
- Green foliage, bright glass uncovered by swaying leaves, bright white duckweed fronds, LED-lit blue surface roots, and persistently flickering sway zones are excluded from motion. Small HEVC keyframe quantization jumps update only non-tracked background pixels with low difference from the current model.
- Monocular 3D pose comes from silhouette PCA, aspect-ratio foreshortening (pitch magnitude), and apparent body scale (relative depth and pitch sign). It does not estimate roll around the long axis, and metric depth scales with `SHRIMP_LENGTH_MM` and `CAMERA_FOCAL_PX`.

## Files

- [app.py](app.py): FastAPI server, `AquariumTracker`, monocular 3D pose estimator, and trajectory logger.
- [index.html](index.html): Browser viewer with tracking and pose-logging toggles.
- [app_sam3.py](app_sam3.py): SAM 3.1 server using MLX on Apple Silicon (requires `pillow` and `mlx-vlm`; optional env vars `SAM_MODEL`, `SHRIMP_THRESHOLD`, `FISH_THRESHOLD`).
- [benchmark.py](benchmark.py): Resolution and feature-cache benchmark for `mlx-community/sam3.1-bf16` (reads `CAMERA_RTSP_URL`).
