import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import time

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
DATASET_DIR = BASE / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
MODELS_DIR = BASE / "models"
FRAME_SIZE = (1280, 720)
CLASSES = ("shrimp", "fish")

LABEL_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Aquarium YOLO Labeler</title>
<style>
  body { margin: 0; background: #111; color: #eee; font: 14px system-ui; user-select: none; }
  header { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; padding: 10px 14px; background: #1a1a1a; border-bottom: 1px solid #333; }
  button { background: #2a2a2a; color: #eee; border: 1px solid #444; padding: 5px 10px; border-radius: 4px; cursor: pointer; }
  button.active { background: #2563eb; border-color: #3b82f6; }
  button:hover { background: #383838; }
  main { display: flex; justify-content: center; padding: 10px; }
  canvas { max-width: 100%; height: auto; cursor: crosshair; background: #000; }
  .hint { color: #aaa; font-size: 12px; }
</style>
<body>
<header>
  <button id="prev">Prev (A)</button>
  <button id="next">Next (D)</button>
  <span id="counter">0 / 0</span>
  <button id="cls0" class="active">1: shrimp</button>
  <button id="cls1">2: fish</button>
  <button id="empty">Mark empty (Space)</button>
  <button id="clear">Clear frame (C)</button>
  <label><input id="unlabeled" type="checkbox"> Unlabeled only</label>
  <span id="status" class="hint">Drag to box · Right-click box to delete · Z toggles loupe · Backspace undoes</span>
</header>
<main><canvas id="cv"></canvas></main>
<script>
const COLORS = ['#ef4444', '#f59e0b'];
const NAMES = ['shrimp', 'fish'];
const canvas = document.getElementById('cv');
const ctx = canvas.getContext('2d');
const counter = document.getElementById('counter');
const statusEl = document.getElementById('status');
const unlabeledCb = document.getElementById('unlabeled');

let allImages = [];
let images = [];
let idx = 0;
let curClass = 0;
let boxes = [];
let img = new Image();
let dragging = false;
let startPt = null;
let curPt = null;
let loupe = true;

function setClass(c) {
  curClass = c;
  document.getElementById('cls0').classList.toggle('active', c === 0);
  document.getElementById('cls1').classList.toggle('active', c === 1);
}

function applyFilter(keepName) {
  images = unlabeledCb.checked ? allImages.filter(it => !it.labeled) : [...allImages];
  if (keepName) {
    const found = images.findIndex(it => it.name === keepName);
    idx = found >= 0 ? found : Math.min(idx, Math.max(0, images.length - 1));
  } else {
    idx = Math.min(idx, Math.max(0, images.length - 1));
  }
  loadCurrent();
}

async function fetchList(keepName) {
  const res = await fetch('/api/images');
  allImages = await res.json();
  applyFilter(keepName);
}

async function loadCurrent() {
  const labeledCount = allImages.filter(it => it.labeled).length;
  if (!images.length) {
    counter.textContent = `0 / 0 (${labeledCount}/${allImages.length} labeled)`;
    canvas.width = 640; canvas.height = 360;
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 640, 360);
    ctx.fillStyle = '#eee'; ctx.font = '18px system-ui';
    ctx.fillText('No frames match filter.', 20, 40);
    return;
  }
  const item = images[idx];
  counter.textContent = `${idx + 1} / ${images.length} · ${item.name} (${labeledCount}/${allImages.length} labeled)`;
  const labRes = await fetch(`/api/labels/${encodeURIComponent(item.name)}`);
  boxes = await labRes.json();
  img = new Image();
  img.onload = () => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    draw();
  };
  img.src = `/images/${encodeURIComponent(item.name)}`;
}

async function saveBoxes() {
  if (!images.length) return;
  const item = images[idx];
  await fetch(`/api/labels/${encodeURIComponent(item.name)}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({boxes}),
  });
  item.labeled = true;
  const orig = allImages.find(it => it.name === item.name);
  if (orig) orig.labeled = true;
  const labeledCount = allImages.filter(it => it.labeled).length;
  counter.textContent = `${idx + 1} / ${images.length} · ${item.name} (${labeledCount}/${allImages.length} labeled)`;
  statusEl.textContent = `Saved ${boxes.length} box(es)`;
}

function toCanvasPt(e) {
  const r = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width, (e.clientX - r.left) * (canvas.width / r.width))),
    y: Math.max(0, Math.min(canvas.height, (e.clientY - r.top) * (canvas.height / r.height))),
  };
}

function draw() {
  if (!img.naturalWidth) return;
  ctx.drawImage(img, 0, 0);
  for (const b of boxes) {
    const x0 = (b.cx - b.w / 2) * canvas.width;
    const y0 = (b.cy - b.h / 2) * canvas.height;
    const bw = b.w * canvas.width;
    const bh = b.h * canvas.height;
    ctx.strokeStyle = COLORS[b.cls] || '#fff';
    ctx.lineWidth = 2;
    ctx.strokeRect(x0, y0, bw, bh);
    ctx.fillStyle = COLORS[b.cls] || '#fff';
    ctx.font = 'bold 14px system-ui';
    ctx.fillText(NAMES[b.cls] || String(b.cls), x0 + 2, Math.max(14, y0 - 4));
  }
  if (dragging && startPt && curPt) {
    const x0 = Math.min(startPt.x, curPt.x), y0 = Math.min(startPt.y, curPt.y);
    ctx.strokeStyle = COLORS[curClass];
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x0, y0, Math.abs(curPt.x - startPt.x), Math.abs(curPt.y - startPt.y));
    ctx.setLineDash([]);
  }
  if (loupe && curPt) {
    const rad = 75, zoom = 2.5, srcW = (rad * 2) / zoom;
    const lx = curPt.x + 120 < canvas.width ? curPt.x + 25 : curPt.x - rad * 2 - 25;
    const ly = curPt.y + 120 < canvas.height ? curPt.y + 25 : curPt.y - rad * 2 - 25;
    ctx.save();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.rect(lx, ly, rad * 2, rad * 2); ctx.clip();
    ctx.drawImage(img, curPt.x - srcW / 2, curPt.y - srcW / 2, srcW, srcW, lx, ly, rad * 2, rad * 2);
    ctx.strokeStyle = 'rgba(255,255,255,0.6)';
    ctx.beginPath();
    ctx.moveTo(lx + rad, ly); ctx.lineTo(lx + rad, ly + rad * 2);
    ctx.moveTo(lx, ly + rad); ctx.lineTo(lx + rad * 2, ly + rad);
    ctx.stroke();
    ctx.restore();
    ctx.strokeStyle = '#eee'; ctx.lineWidth = 1.5;
    ctx.strokeRect(lx, ly, rad * 2, rad * 2);
  }
}

canvas.addEventListener('mousedown', e => {
  if (e.button === 2) return;
  dragging = true;
  startPt = toCanvasPt(e);
  curPt = startPt;
});
canvas.addEventListener('mousemove', e => {
  curPt = toCanvasPt(e);
  draw();
});
canvas.addEventListener('mouseleave', () => { curPt = null; draw(); });
canvas.addEventListener('mouseup', async e => {
  if (!dragging) return;
  dragging = false;
  const endPt = toCanvasPt(e);
  const bw = Math.abs(endPt.x - startPt.x);
  const bh = Math.abs(endPt.y - startPt.y);
  if (bw >= 6 && bh >= 6) {
    const cx = (startPt.x + endPt.x) / 2 / canvas.width;
    const cy = (startPt.y + endPt.y) / 2 / canvas.height;
    boxes.push({cls: curClass, cx, cy, w: bw / canvas.width, h: bh / canvas.height});
    await saveBoxes();
  }
  draw();
});
canvas.addEventListener('contextmenu', async e => {
  e.preventDefault();
  const pt = toCanvasPt(e);
  const nx = pt.x / canvas.width, ny = pt.y / canvas.height;
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (Math.abs(nx - b.cx) <= b.w / 2 && Math.abs(ny - b.cy) <= b.h / 2) {
      boxes.splice(i, 1);
      await saveBoxes();
      draw();
      return;
    }
  }
});

function step(delta) {
  if (!images.length) return;
  idx = (idx + delta + images.length) % images.length;
  loadCurrent();
}

document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
document.getElementById('cls0').onclick = () => setClass(0);
document.getElementById('cls1').onclick = () => setClass(1);
document.getElementById('empty').onclick = async () => { boxes = []; await saveBoxes(); step(1); };
document.getElementById('clear').onclick = async () => { boxes = []; await saveBoxes(); draw(); };
unlabeledCb.onchange = () => applyFilter();

window.addEventListener('keydown', async e => {
  if (e.key === '1') setClass(0);
  else if (e.key === '2') setClass(1);
  else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') step(1);
  else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') step(-1);
  else if (e.key === ' ') { e.preventDefault(); boxes = []; await saveBoxes(); step(1); }
  else if (e.key === 'Backspace' || e.key === 'Delete') {
    if (boxes.length) { boxes.pop(); await saveBoxes(); draw(); }
  } else if (e.key === 'c' || e.key === 'C') { boxes = []; await saveBoxes(); draw(); }
  else if (e.key === 'z' || e.key === 'Z') { loupe = !loupe; draw(); }
});

fetchList();
</script>
</body>
</html>
"""


def cmd_capture(args):
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    rotate_180 = not args.no_rotate

    if args.from_video:
        cap = cv2.VideoCapture(args.from_video)
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {args.from_video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or args.count
        stride = max(1, total // max(args.count, 1))
        saved = 0
        fi = 0
        stem = Path(args.from_video).stem
        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % stride == 0:
                if (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
                    frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
                if args.rotate_video:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                out = IMAGES_DIR / f"{stem}_f{fi:05d}.jpg"
                cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1
            fi += 1
        cap.release()
        print(f"Saved {saved} frames from {args.from_video} into {IMAGES_DIR}")
        return

    url = (args.rtsp_url or os.getenv("CAMERA_RTSP_URL", "")).strip()
    if not url:
        raise SystemExit("Pass --rtsp-url or set CAMERA_RTSP_URL")

    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Could not open RTSP stream: {url}")

    saved = 0
    last_saved_ts = 0.0
    try:
        while saved < args.count:
            if not cap.grab():
                time.sleep(0.5)
                continue
            now = time.perf_counter()
            if last_saved_ts != 0.0 and (now - last_saved_ts) < args.interval:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
                frame = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
            if rotate_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            out = IMAGES_DIR / f"frame_{stamp}.jpg"
            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
            last_saved_ts = now
            print(f"[{saved}/{args.count}] {out.name}", flush=True)
    finally:
        cap.release()
    print(f"Done. Label frames with: python yolo_pipeline.py label", flush=True)


def cmd_label(args):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse
    from pydantic import BaseModel
    import uvicorn

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Aquarium YOLO Labeler")

    class BoxItem(BaseModel):
        cls: int
        cx: float
        cy: float
        w: float
        h: float

    class LabelPayload(BaseModel):
        boxes: list[BoxItem]

    def safe_image(name):
        if "/" in name or "\\" in name or ".." in name:
            raise HTTPException(400, "Invalid image name")
        path = IMAGES_DIR / name
        if not path.is_file():
            raise HTTPException(404, "Image not found")
        return path

    @app.get("/", response_class=HTMLResponse)
    def root():
        return LABEL_HTML

    @app.get("/api/images")
    def list_images():
        files = sorted(
            p.name
            for p in IMAGES_DIR.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        return [
            {"name": name, "labeled": (LABELS_DIR / f"{Path(name).stem}.txt").exists()}
            for name in files
        ]

    @app.get("/images/{name}")
    def get_image(name: str):
        return FileResponse(safe_image(name))

    @app.get("/api/labels/{name}")
    def get_labels(name: str):
        img_path = safe_image(name)
        lab_path = LABELS_DIR / f"{img_path.stem}.txt"
        if not lab_path.exists():
            return []
        result = []
        for line in lab_path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                result.append(
                    {
                        "cls": int(parts[0]),
                        "cx": float(parts[1]),
                        "cy": float(parts[2]),
                        "w": float(parts[3]),
                        "h": float(parts[4]),
                    }
                )
        return result

    @app.post("/api/labels/{name}")
    def save_labels(name: str, payload: LabelPayload):
        img_path = safe_image(name)
        lab_path = LABELS_DIR / f"{img_path.stem}.txt"
        lines = [
            f"{b.cls} {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}"
            for b in payload.boxes
        ]
        lab_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        return {"saved": len(lines)}

    print(f"Labeler running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_train(args):
    import torch
    from ultralytics import YOLO

    pairs = []
    for img_path in sorted(IMAGES_DIR.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lab_path = LABELS_DIR / f"{img_path.stem}.txt"
        if lab_path.exists():
            pairs.append((img_path, lab_path))
    if len(pairs) < 8:
        raise SystemExit(
            f"Found only {len(pairs)} labeled frames in {LABELS_DIR}. Label at least 8 (recommended 40-100) first."
        )

    rng = random.Random(args.seed)
    positives = [p for p in pairs if p[1].read_text().strip()]
    negatives = [p for p in pairs if not p[1].read_text().strip()]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    def split_group(items):
        if len(items) <= 1:
            return items, []
        n_val = max(1, int(round(len(items) * args.val_ratio)))
        return items[n_val:], items[:n_val]

    train_pos, val_pos = split_group(positives)
    train_neg, val_neg = split_group(negatives)
    train_pairs = train_pos + train_neg
    val_pairs = val_pos + val_neg
    if not val_pairs:
        val_pairs = [train_pairs.pop()]

    split_root = DATASET_DIR / "split"
    if split_root.exists():
        shutil.rmtree(split_root)
    for subset, subset_pairs in (("train", train_pairs), ("val", val_pairs)):
        (split_root / subset / "images").mkdir(parents=True, exist_ok=True)
        (split_root / subset / "labels").mkdir(parents=True, exist_ok=True)
        for img_path, lab_path in subset_pairs:
            shutil.copy2(img_path, split_root / subset / "images" / img_path.name)
            shutil.copy2(lab_path, split_root / subset / "labels" / lab_path.name)

    data_yaml = DATASET_DIR / "data.yaml"
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    data_yaml.write_text(
        f"path: {split_root.resolve()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"names:\n{names_block}\n"
    )

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    img_w, img_h = args.imgsz
    print(
        f"Training {args.base_model} on {device}: {len(train_pairs)} train, {len(val_pairs)} val "
        f"({len(positives)} positive, {len(negatives)} empty negatives), imgsz={img_w}x{img_h}"
    )

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=max(img_w, img_h),
        batch=args.batch,
        device=device,
        seed=args.seed,
        patience=25,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=10.0,
        scale=0.35,
        fliplr=0.5,
        flipud=0.15,
        mosaic=0.5,
        project=str(BASE / "runs"),
        name=args.name,
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    metrics = best.val(
        data=str(data_yaml),
        imgsz=max(img_w, img_h),
        device=device,
        project=str(BASE / "runs"),
        name=f"{args.name}-val",
        exist_ok=True,
    )
    exported = best.export(
        format="onnx",
        imgsz=(img_h, img_w),
        opset=17,
        simplify=True,
        dynamic=False,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_onnx = MODELS_DIR / "aquarium-yolo11n.onnx"
    shutil.copy2(exported, out_onnx)
    meta = {
        "imgsz": [img_h, img_w],
        "names": list(CLASSES),
        "conf": args.conf,
        "iou": 0.45,
        "train_images": len(train_pairs),
        "val_images": len(val_pairs),
        "val_map50": round(float(metrics.box.map50), 4),
        "val_map50_95": round(float(metrics.box.map), 4),
    }
    out_meta = out_onnx.with_suffix(".json")
    out_meta.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Exported {out_onnx} (mAP50={meta['val_map50']}, mAP50-95={meta['val_map50_95']})")


def main():
    parser = argparse.ArgumentParser(description="Capture, label, and train YOLO11n for aquarium-tracker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture frames from RTSP stream or video")
    p_cap.add_argument("--count", type=int, default=60)
    p_cap.add_argument("--interval", type=float, default=2.5)
    p_cap.add_argument("--rtsp-url", default="")
    p_cap.add_argument("--no-rotate", action="store_true")
    p_cap.add_argument("--from-video", default="")
    p_cap.add_argument("--rotate-video", action="store_true")
    p_cap.set_defaults(func=cmd_capture)

    p_lab = sub.add_parser("label", help="Run local browser bounding-box labeler")
    p_lab.add_argument("--host", default="127.0.0.1")
    p_lab.add_argument("--port", type=int, default=8095)
    p_lab.set_defaults(func=cmd_label)

    p_tr = sub.add_parser("train", help="Fine-tune YOLO11n and export ONNX for app.py")
    p_tr.add_argument("--base-model", default="yolo11n.pt")
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--imgsz", type=int, nargs=2, default=[960, 544], metavar=("W", "H"))
    p_tr.add_argument("--val-ratio", type=float, default=0.15)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--device", default="")
    p_tr.add_argument("--conf", type=float, default=0.30)
    p_tr.add_argument("--name", default="aquarium-yolo11n")
    p_tr.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
