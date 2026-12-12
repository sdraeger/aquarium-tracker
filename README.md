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

Open http://127.0.0.1:8091 (pass `HOST=0.0.0.0` for LAN access). Move the Waterline slider below the water surface to ignore floating plants and surface reflections.

Query tracks or update settings over HTTP:

```sh
curl http://127.0.0.1:8091/api/status
curl http://127.0.0.1:8091/api/detections
curl -X POST http://127.0.0.1:8091/api/config -H 'Content-Type: application/json' -d '{"waterline_y": 460}'
curl -X POST http://127.0.0.1:8091/api/segmentation -H 'Content-Type: application/json' -d '{"enabled": false}'
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CAMERA_RTSP_URL` | required | Main RTSP stream (resized to 1280x720) |
| `CAMERA_RTSP_SUB_URL` | `CAMERA_RTSP_URL` | Optional substream read while tracking is off |
| `WATERLINE_Y` | `460` | Row cutoff in pixels; rows above it are skipped |
| `TRACKING_ENABLED` | `1` | Set to `0` to start with tracking disabled |
| `ROTATE_180` | `1` | Set to `0` to disable 180-degree image rotation |
| `PLECO_MIN_AREA` | `700` | Minimum pixel area for golden-amber `fish` blobs |
| `FISH_MIN_AREA` | `850` | Minimum pixel area for moving non-red, non-blue `fish` blobs |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `8091` | HTTP port |

## Endpoints

- `GET /` serves the viewer in [index.html](index.html).
- `GET /stream.mjpg` streams annotated MJPEG frames.
- `GET /snapshot.jpg` returns one annotated JPEG frame (`503` until a frame arrives).
- `GET /api/status` returns tracking state, `waterline_y`, smoothed timing (`inference_ms`, `inference_fps`), and counts by label.
- `GET /api/detections` returns active tracks as `{id, label, score, box, green, speed}`.
- `POST /api/segmentation` toggles tracking with `{"enabled": bool}`.
- `POST /api/config` updates `waterline_y` (`0` to `700`) and resets the background model.

## Limits

- Threshold constants at the top of [app.py](app.py) are tuned for a planted tank with red or orange shrimp, blue or translucent shrimp, and a larger golden-amber fish.
- Stationary warm shrimp and golden-amber fish are found with two-scale Lab `a*` contrast. Stationary translucent or dark shrimp appear only after they move; once confirmed, background updates pause inside their matched bounding boxes.
- Green foliage and bright glass uncovered by swaying leaves are excluded from motion. Small HEVC keyframe quantization jumps update only non-tracked background pixels with low difference from the current model.

## Files

- [app.py](app.py): FastAPI server and `AquariumTracker` (OpenCV).
- [index.html](index.html): Browser viewer with tracking toggle and waterline slider.
- [app_sam3.py](app_sam3.py): SAM 3.1 server using MLX on Apple Silicon (requires `pillow` and `mlx-vlm`; optional env vars `SAM_MODEL`, `SHRIMP_THRESHOLD`, `FISH_THRESHOLD`).
- [benchmark.py](benchmark.py): Resolution and feature-cache benchmark for `mlx-community/sam3.1-bf16` (reads `CAMERA_RTSP_URL`).
