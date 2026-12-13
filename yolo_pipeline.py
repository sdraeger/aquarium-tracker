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
STAGING_DIR = DATASET_DIR / "staging"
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


def _frame_group_key(stem):
    if stem.startswith("clip_debug_topdown"):
        return "burst_clip_debug"
    if stem.startswith("clip_topdown_720p"):
        return "burst_clip_top"
    parts = stem.split("_")
    # Group timestamped frames (frame_YYYYMMDD_HHMMSS_... or auto_YYYYMMDD_HHMMSS_...) into 3-minute buckets.
    if len(parts) >= 3 and len(parts[1]) == 8 and len(parts[2]) >= 6 and parts[2][:6].isdigit():
        hh = int(parts[2][0:2])
        mm = int(parts[2][2:4])
        bucket = (hh * 60 + mm) // 3
        return f"{parts[1]}_b{bucket:03d}"
    return stem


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

    if args.max_burst_frames > 0:
        grouped = {}
        for pair in pairs:
            g = _frame_group_key(pair[0].stem)
            grouped.setdefault(g, []).append(pair)
        capped = []
        for g, items in sorted(grouped.items()):
            is_short_burst = g.startswith("burst_") or g in ("20261212_b298", "20261212_b299")
            if is_short_burst and len(items) > args.max_burst_frames:
                idxs = np.linspace(0, len(items) - 1, args.max_burst_frames).round().astype(int)
                items = [items[i] for i in sorted(set(idxs.tolist()))]
            capped.extend(items)
        pairs = capped

    rng = random.Random(args.seed)
    positives = [p for p in pairs if p[1].read_text().strip()]
    negatives = [p for p in pairs if not p[1].read_text().strip()]

    if args.group_val:
        groups = {}
        for pair in pairs:
            groups.setdefault(_frame_group_key(pair[0].stem), []).append(pair)
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        target_val = max(1, int(round(len(pairs) * args.val_ratio)))
        train_pairs, val_pairs = [], []
        for gk in group_keys:
            if len(val_pairs) < target_val and len(train_pairs) + len(pairs) - len(val_pairs) > len(groups[gk]):
                val_pairs.extend(groups[gk])
            else:
                train_pairs.extend(groups[gk])
        if not val_pairs:
            val_pairs = [train_pairs.pop()]
    else:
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
        f"({len(positives)} positive, {len(negatives)} empty negatives, group_val={args.group_val}), imgsz={img_w}x{img_h}"
    )

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=max(img_w, img_h),
        batch=args.batch,
        device=device,
        seed=args.seed,
        patience=args.patience,
        cos_lr=True,
        close_mosaic=15,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=0.45,
        bgr=args.bgr,
        degrees=0.0,
        erasing=0.0,
        scale=0.5,
        fliplr=0.5,
        flipud=0.2,
        mosaic=0.7,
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
    out_onnx = Path(args.out_onnx) if args.out_onnx else (MODELS_DIR / "aquarium-yolo11n.onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, out_onnx)
    meta = {
        "imgsz": [img_h, img_w],
        "names": list(CLASSES),
        "conf": args.conf,
        "iou": 0.45,
        "train_images": len(train_pairs),
        "val_images": len(val_pairs),
        "group_val": bool(args.group_val),
        "val_precision": round(float(metrics.box.mp), 4),
        "val_recall": round(float(metrics.box.mr), 4),
        "val_map50": round(float(metrics.box.map50), 4),
        "val_map50_95": round(float(metrics.box.map), 4),
    }
    out_meta = out_onnx.with_suffix(".json")
    out_meta.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"Exported {out_onnx} (P={meta['val_precision']}, R={meta['val_recall']}, "
        f"mAP50={meta['val_map50']}, mAP50-95={meta['val_map50_95']})"
    )


def _render_staging_sheets(staging_dir, frames_by_name, proposals, bg_med):
    tiles = []
    for p in proposals:
        img = frames_by_name[p["frame"]]
        fw, fh = img.shape[1], img.shape[0]
        x0 = int(round((p["cx"] - p["w"] / 2) * fw))
        y0 = int(round((p["cy"] - p["h"] / 2) * fh))
        x1 = int(round((p["cx"] + p["w"] / 2) * fw))
        y1 = int(round((p["cy"] + p["h"] / 2) * fh))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        pad = max(48, int(max(x1 - x0, y1 - y0) * 1.1))
        rx0 = max(0, min(fw - pad * 2, cx - pad))
        ry0 = max(0, min(fh - pad * 2, cy - pad))
        rx1, ry1 = min(fw, rx0 + pad * 2), min(fh, ry0 + pad * 2)
        c_img = img[ry0:ry1, rx0:rx1].copy()
        color = (0, 0, 255) if p["cls"] == 0 else (255, 160, 0)
        cv2.rectangle(c_img, (x0 - rx0, y0 - ry0), (x1 - rx0, y1 - ry0), color, 1)
        c_bg = bg_med[ry0:ry1, rx0:rx1].copy()
        z1 = cv2.resize(c_img, (150, 150), interpolation=cv2.INTER_NEAREST)
        z2 = cv2.resize(c_bg, (150, 150), interpolation=cv2.INTER_NEAREST)
        tag = f"{p['id']} {p['source']} {p['score']:.2f}"
        cv2.putText(z1, tag, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(z2, "bg", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(np.hstack([z1, z2]))

    for old in staging_dir.glob("crops_*.jpg"):
        old.unlink()
    per_sheet = 20
    for si in range(0, len(tiles), per_sheet):
        chunk = tiles[si : si + per_sheet]
        cols = 4
        rows = (len(chunk) + cols - 1) // cols
        while len(chunk) < rows * cols:
            chunk.append(np.zeros_like(chunk[0]))
        grid = np.vstack([np.hstack(chunk[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(staging_dir / f"crops_{si // per_sheet:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def cmd_autolabel(args):
    staging_dir = Path(args.staging_dir)
    img_dir = staging_dir / "images"
    prop_path = staging_dir / "proposals.json"

    if args.apply:
        data = json.loads(prop_path.read_text())
        decisions = json.loads(Path(args.apply).read_text())
        by_id = {p["id"]: p for p in data["proposals"]}
        approved_ids = set(decisions.get("approve_proposals", []))
        reclass = decisions.get("reclassify", {})
        extra_boxes = decisions.get("extra_boxes", {})
        approved_empty = set(decisions.get("approve_empty", []))

        by_frame = {}
        for pid in approved_ids:
            if pid not in by_id:
                continue
            p = dict(by_id[pid])
            if pid in reclass:
                p["cls"] = int(reclass[pid])
            by_frame.setdefault(p["frame"], []).append(
                (p["cls"], p["cx"], p["cy"], p["w"], p["h"])
            )
        for fname, boxes in extra_boxes.items():
            for box in boxes:
                by_frame.setdefault(fname, []).append(tuple(box))
        for fname in approved_empty:
            by_frame.setdefault(fname, [])

        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        added_frames = 0
        added_boxes = 0
        for fname, boxes in sorted(by_frame.items()):
            src = img_dir / fname
            if not src.is_file():
                continue
            shutil.copy2(src, IMAGES_DIR / fname)
            lines = [f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
            (LABELS_DIR / f"{Path(fname).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            added_frames += 1
            added_boxes += len(lines)
        print(f"Applied {added_frames} verified frames ({added_boxes} boxes) into {DATASET_DIR}")
        return

    import app as tracker_app

    model_path = Path(args.model) if args.model else (MODELS_DIR / "aquarium-yolo11n.onnx")
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")
    yolo = tracker_app.YoloOnnxDetector(model_path, conf=args.min_conf, iou=0.45)
    cv_tracker = tracker_app.AquariumTracker(yolo_detector=None) if args.motion_proposals else None

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    img_dir.mkdir(parents=True, exist_ok=True)

    url = (args.rtsp_url or os.getenv("CAMERA_RTSP_URL", "")).strip()
    if not url:
        raise SystemExit("Pass --rtsp-url or set CAMERA_RTSP_URL")
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Could not open RTSP stream: {url}")

    rotate_180 = not args.no_rotate
    frames_by_name = {}
    proposals = []
    frame_names = []
    frame_triggers = {}
    last_saved_ts = 0.0
    last_check_ts = 0.0
    started_ts = time.perf_counter()
    bg_ema = None
    bg_checks = 0
    recent_centers = []
    pid_counter = 0
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    try:
        while len(frame_names) < args.count:
            now = time.perf_counter()
            if args.active and args.duration > 0 and (now - started_ts) >= args.duration:
                break
            if args.active and (now - last_check_ts) < 0.5:
                if not cap.grab():
                    time.sleep(0.3)
                continue
            ok, raw = cap.read()
            if not ok:
                time.sleep(0.5)
                continue
            last_check_ts = now
            if (raw.shape[1], raw.shape[0]) != FRAME_SIZE:
                frame = cv2.resize(raw, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
            else:
                frame = raw
            if rotate_180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            cv_dets = cv_tracker.update(frame, dt=0.05) if cv_tracker is not None else []
            if cv_tracker is not None and cv_tracker.warming_up:
                continue

            if args.active:
                blur = cv2.GaussianBlur(frame, (5, 5), 0)
                if bg_ema is None:
                    bg_ema = blur.astype(np.float32)
                    bg_checks = 1
                    continue
                bg_checks += 1
                alpha = 0.12 if bg_checks <= 15 else 0.008
                cv2.accumulateWeighted(blur, bg_ema, alpha)
                if bg_checks <= 15:
                    continue
                if last_saved_ts != 0.0 and (now - last_saved_ts) < args.min_gap:
                    continue

                ydets = yolo.detect(frame, None)
                frame_boxes = [d["box"] for d in ydets]
                triggers = []
                # 1. Borderline confidence hits (hard negatives & tricky shrimp)
                if any(args.min_conf <= d["score"] <= 0.48 for d in ydets):
                    triggers.append("borderline")
                # 2. Novel spatial positions or open-water/left-glass detections
                for d in ydets:
                    if d["score"] < 0.30:
                        continue
                    cx, cy = float(d["cx"]), float(d["cy"])
                    is_novel = all(np.hypot(cx - rx, cy - ry) >= 45.0 for rx, ry in recent_centers[-12:])
                    if is_novel or cx < 640.0 or cy < 310.0:
                        triggers.append("novel_loc")
                        break
                # 3. Localized mid-water/glass motion missed by YOLO
                motion_boxes = []
                bg_u8 = cv2.convertScaleAbs(bg_ema)
                diff = tracker_app.max_channel_diff(blur, bg_u8)
                hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
                h_c, s_c, v_c = cv2.split(hsv)
                green_m = (h_c >= 25) & (h_c <= 90) & (s_c >= 40) & (v_c >= 30)
                mm = ((diff > 28) & (~green_m)).astype(np.uint8)
                mm[:150, :] = 0
                mm[650:, :] = 0
                mm[:, :55] = 0
                mm[:, 1225:] = 0
                mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, k_open)
                mm = cv2.morphologyEx(mm, cv2.MORPH_CLOSE, k_close)
                nc, _, st, _ = cv2.connectedComponentsWithStats(mm)
                for ci in range(1, nc):
                    mx, my, mw, mh, marea = st[ci]
                    if marea < 140 or marea > 12000:
                        continue
                    mb = np.array([mx, my, mx + mw, my + mh], dtype=np.float32)
                    if any(tracker_app.box_iou(mb, yb) >= 0.10 or tracker_app.box_gap(mb, yb) < 16.0 for yb in frame_boxes):
                        continue
                    motion_boxes.append((mb, float(marea)))
                if motion_boxes:
                    triggers.append("missed_motion")
                # 4. Periodic heartbeat for quiet/negative lighting diversity
                if last_saved_ts == 0.0 or (now - last_saved_ts) >= args.heartbeat:
                    triggers.append("heartbeat")
                if not triggers:
                    continue
            else:
                if last_saved_ts != 0.0 and (now - last_saved_ts) < args.interval:
                    continue
                ydets = yolo.detect(frame, None)
                frame_boxes = [d["box"] for d in ydets]
                motion_boxes = []
                triggers = ["timer"]

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            fname = f"auto_{stamp}.jpg"
            cv2.imwrite(str(img_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames_by_name[fname] = frame
            frame_names.append(fname)
            frame_triggers[fname] = triggers
            last_saved_ts = now

            fh, fw = frame.shape[:2]
            for d in ydets:
                x0, y0, x1, y1 = d["box"]
                cls_id = 0 if d["yolo_label"] == "shrimp" else 1
                recent_centers.append((float(d["cx"]), float(d["cy"])))
                proposals.append(
                    {
                        "id": f"P{pid_counter:03d}",
                        "frame": fname,
                        "cls": cls_id,
                        "cx": float((x0 + x1) * 0.5 / fw),
                        "cy": float((y0 + y1) * 0.5 / fh),
                        "w": float((x1 - x0) / fw),
                        "h": float((y1 - y0) / fh),
                        "score": round(float(d["score"]), 3),
                        "source": "yolo",
                    }
                )
                pid_counter += 1

            for mb, marea in motion_boxes[:3]:
                x0, y0, x1, y1 = mb
                proposals.append(
                    {
                        "id": f"P{pid_counter:03d}",
                        "frame": fname,
                        "cls": 1 if marea >= 900 else 0,
                        "cx": float((x0 + x1) * 0.5 / fw),
                        "cy": float((y0 + y1) * 0.5 / fh),
                        "w": float((x1 - x0) / fw),
                        "h": float((y1 - y0) / fh),
                        "score": round(min(0.99, marea / 500.0), 3),
                        "source": "mot",
                    }
                )
                pid_counter += 1

            for cd in cv_dets:
                if any(tracker_app.box_iou(cd["box"], yb) >= 0.15 for yb in frame_boxes):
                    continue
                x0, y0, x1, y1 = cd["box"]
                cls_id = 0 if cd["label"] == "shrimp" else 1
                proposals.append(
                    {
                        "id": f"P{pid_counter:03d}",
                        "frame": fname,
                        "cls": cls_id,
                        "cx": float((x0 + x1) * 0.5 / fw),
                        "cy": float((y0 + y1) * 0.5 / fh),
                        "w": float((x1 - x0) / fw),
                        "h": float((y1 - y0) / fh),
                        "score": round(float(cd["score"]), 3),
                        "source": "cv",
                    }
                )
                pid_counter += 1

            n_here = sum(1 for p in proposals if p["frame"] == fname)
            print(
                f"[{len(frame_names)}/{args.count}] {fname} triggers={','.join(triggers)} proposals={n_here}",
                flush=True,
            )
    finally:
        cap.release()

    if not frame_names:
        raise SystemExit("No frames captured.")
    bg_sample = [frames_by_name[n] for n in frame_names[:: max(1, len(frame_names) // 15)]]
    bg_med = np.median(np.stack(bg_sample, axis=0), axis=0).astype(np.uint8)
    cv2.imwrite(str(staging_dir / "bg_median.jpg"), bg_med, [cv2.IMWRITE_JPEG_QUALITY, 90])
    _render_staging_sheets(staging_dir, frames_by_name, proposals, bg_med)
    prop_path.write_text(
        json.dumps({"frames": frame_names, "triggers": frame_triggers, "proposals": proposals}, indent=2) + "\n"
    )
    print(
        f"Staged {len(frame_names)} frames and {len(proposals)} proposals in {staging_dir}",
        flush=True,
    )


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
    p_tr.add_argument("--epochs", type=int, default=120)
    p_tr.add_argument("--patience", type=int, default=35)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--imgsz", type=int, nargs=2, default=[960, 544], metavar=("W", "H"))
    p_tr.add_argument("--val-ratio", type=float, default=0.15)
    p_tr.add_argument("--group-val", action="store_true")
    p_tr.add_argument("--max-burst-frames", type=int, default=0)
    p_tr.add_argument("--hsv-h", type=float, default=0.015)
    p_tr.add_argument("--hsv-s", type=float, default=0.4)
    p_tr.add_argument("--bgr", type=float, default=0.0)
    p_tr.add_argument("--out-onnx", default="")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--device", default="")
    p_tr.add_argument("--conf", type=float, default=0.30)
    p_tr.add_argument("--name", default="aquarium-yolo11n")
    p_tr.set_defaults(func=cmd_train)

    p_al = sub.add_parser("autolabel", help="Bootstrap candidate labels from YOLO + OpenCV for verification")
    p_al.add_argument("--count", type=int, default=40)
    p_al.add_argument("--interval", type=float, default=3.0)
    p_al.add_argument("--min-conf", type=float, default=0.15)
    p_al.add_argument("--active", action="store_true")
    p_al.add_argument("--duration", type=float, default=900.0)
    p_al.add_argument("--min-gap", type=float, default=6.0)
    p_al.add_argument("--heartbeat", type=float, default=75.0)
    p_al.add_argument("--model", default="")
    p_al.add_argument("--rtsp-url", default="")
    p_al.add_argument("--no-rotate", action="store_true")
    p_al.add_argument("--motion-proposals", action="store_true")
    p_al.add_argument("--staging-dir", default=str(STAGING_DIR))
    p_al.add_argument("--apply", default="")
    p_al.set_defaults(func=cmd_autolabel)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
