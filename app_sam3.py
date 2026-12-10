import os
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel

BASE = Path(__file__).resolve().parent
RTSP_URL = os.getenv("CAMERA_RTSP_URL", "").strip()
RTSP_SUB_URL = os.getenv("CAMERA_RTSP_SUB_URL", "").strip() or RTSP_URL
FRAME_SIZE = (1280, 720)
PROMPTS = ("shrimp", "fish", "plant")
COLORS = {"shrimp": (0, 0, 255), "fish": (255, 128, 0)}
SHRIMP_THRESHOLD = float(os.getenv("SHRIMP_THRESHOLD", "0.20"))
SHRIMP_ASSOC_THRESHOLD = 0.15
FISH_THRESHOLD = float(os.getenv("FISH_THRESHOLD", "0.45"))
PLANT_THRESHOLD = 0.30
PLANT_OVERLAP = 0.60
SHRIMP_OVERLAP = 0.50
CANDIDATE_THRESHOLD = 0.15
BACKBONE_EVERY = 10
MODEL_NAME = os.getenv("SAM_MODEL", "mlx-community/sam3.1-bf16")

app = FastAPI(title="HomiQ SAM 3.1")
state_lock = threading.Lock()
state = {
    "frame": None,
    "detections": [],
    "enabled": False,
    "model_ready": False,
    "model_loading": False,
    "error": None,
    "inference_ms": None,
    "fps": 0.0,
}
predictor = None


class SegmentationUpdate(BaseModel):
    enabled: bool


def capture_loop():
    capture = None
    current_url = None
    while True:
        with state_lock:
            url = RTSP_URL if state["enabled"] else RTSP_SUB_URL
        if url != current_url:
            if capture is not None:
                capture.release()
            capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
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
        frame = cv2.resize(frame, FRAME_SIZE)
        with state_lock:
            state["frame"] = frame
            state["error"] = None


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1)


def filter_detections(result, frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    green_pixels = (hue >= 35) & (hue <= 85) & (saturation > 50) & (value > 40)

    candidates = []
    counts = {"shrimp": 0, "fish": 0}
    for label, score, box, mask in zip(
        result.labels, result.scores, result.boxes, result.masks
    ):
        if label not in counts:
            continue
        if label == "shrimp" and score < SHRIMP_THRESHOLD:
            continue
        if label == "fish" and score < FISH_THRESHOLD:
            continue
        candidates.append((label, score, box, np.asarray(mask, dtype=bool)))

    candidates.sort(key=lambda item: item[1], reverse=True)
    limited = []
    for candidate in candidates:
        label = candidate[0]
        limit = 50 if label == "shrimp" else 20
        if counts[label] >= limit:
            continue
        counts[label] += 1
        limited.append(candidate)
    candidates = limited

    plant_masks = [
        np.asarray(mask, dtype=bool)
        for label, score, mask in zip(result.labels, result.scores, result.masks)
        if label in ("leaf", "plant") and score >= PLANT_THRESHOLD
    ][:30]
    plant_union = np.logical_or.reduce(plant_masks) if plant_masks else None

    shrimp_masks = [
        np.asarray(mask, dtype=bool)
        for label, score, mask in zip(result.labels, result.scores, result.masks)
        if label == "shrimp" and score >= SHRIMP_ASSOC_THRESHOLD
    ][:30]
    shrimp_union = np.logical_or.reduce(shrimp_masks) if shrimp_masks else None

    detections = []
    for label, score, box, mask in candidates:
        if plant_union is not None:
            plant_overlap = np.logical_and(mask, plant_union).sum() / max(mask.sum(), 1)
            if plant_overlap > PLANT_OVERLAP:
                continue
        if label == "fish" and shrimp_union is not None:
            shrimp_overlap = np.logical_and(mask, shrimp_union).sum() / max(mask.sum(), 1)
            if shrimp_overlap > SHRIMP_OVERLAP:
                label = "shrimp"
        detections.append(
            {
                "label": label,
                "color": COLORS[label],
                "box": np.asarray(box),
                "mask": mask,
                "score": float(score),
                "green": float(np.mean(green_pixels[mask])) if mask.any() else 0.0,
            }
        )

    detections.sort(key=lambda item: item["score"], reverse=True)
    unique = []
    for detection in detections:
        if any(box_iou(detection["box"], other["box"]) > 0.5 for other in unique):
            continue
        unique.append(detection)
    return unique


def model_worker():
    global predictor
    while True:
        with state_lock:
            enabled = state["enabled"]
        if enabled:
            break
        time.sleep(0.2)

    with state_lock:
        state["model_loading"] = True
    try:
        from mlx_vlm.models.sam3.generate import Sam3Predictor
        from mlx_vlm.models.sam3_1.generate import predict_multi
        from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
        from mlx_vlm.utils import get_model_path, load_model

        model_path = get_model_path(MODEL_NAME)
        model = load_model(model_path)
        processor = Sam31Processor.from_pretrained(str(model_path))
        predictor = Sam3Predictor(model, processor, score_threshold=CANDIDATE_THRESHOLD)
        with state_lock:
            state["model_ready"] = True
            state["model_loading"] = False
    except Exception as exc:
        with state_lock:
            state["error"] = f"Model load failed: {exc}"
            state["model_loading"] = False
            state["enabled"] = False
        return

    while True:
        with state_lock:
            enabled = state["enabled"]
            frame = None if state["frame"] is None else state["frame"].copy()
        if not enabled or frame is None:
            time.sleep(0.1)
            continue

        started = time.perf_counter()
        try:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = predict_multi(
                predictor,
                image,
                list(PROMPTS),
                score_threshold=CANDIDATE_THRESHOLD,
            )
            detections = filter_detections(result, frame)
            elapsed = time.perf_counter() - started
            with state_lock:
                state["detections"] = detections
                state["inference_ms"] = round(elapsed * 1000)
                state["fps"] = round(1 / elapsed, 2) if elapsed else 0
                state["error"] = None
        except Exception as exc:
            with state_lock:
                state["error"] = f"Segmentation failed: {exc}"
            time.sleep(1)


def render_frame():
    with state_lock:
        frame = None if state["frame"] is None else state["frame"].copy()
        enabled = state["enabled"]
        detections = list(state["detections"])
    if frame is None:
        return None

    if enabled:
        for detection in detections:
            mask = detection["mask"]
            if mask.shape != frame.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            color = np.array(detection["color"], dtype=np.uint8)
            frame[mask] = (frame[mask] * 0.45 + color * 0.55).astype(np.uint8)
            x0, y0, x1, y1 = detection["box"].astype(int)
            cv2.rectangle(frame, (x0, y0), (x1, y1), detection["color"], 1)
            label = f"{detection['label']} {detection['score']:.2f}"
            cv2.putText(
                frame,
                label,
                (x0, max(14, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                detection["color"],
                1,
                cv2.LINE_AA,
            )
    return frame


def mjpeg_stream():
    while True:
        frame = render_frame()
        if frame is None:
            time.sleep(0.1)
            continue
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        time.sleep(0.08)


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
            "model_ready": state["model_ready"],
            "model_loading": state["model_loading"],
            "enabled": state["enabled"],
            "error": state["error"],
            "inference_ms": state["inference_ms"],
            "inference_fps": state["fps"],
            "counts": counts,
        }


@app.post("/api/segmentation")
def segmentation(update: SegmentationUpdate):
    with state_lock:
        state["enabled"] = update.enabled
        if not update.enabled:
            state["detections"] = []
    return {"enabled": update.enabled}


@app.get("/api/detections")
def detections():
    with state_lock:
        return [
            {
                "label": detection["label"],
                "score": detection["score"],
                "box": detection["box"].tolist(),
                "green": round(detection["green"], 3),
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
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(jpeg.tobytes(), media_type="image/jpeg")


if not RTSP_URL:
    raise RuntimeError("CAMERA_RTSP_URL environment variable is required")
threading.Thread(target=capture_loop, daemon=True).start()
threading.Thread(target=model_worker, daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8091")),
    )