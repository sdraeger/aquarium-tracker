import os, time
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']='rtsp_transport;tcp'
import cv2
import mlx.core as mx
import numpy as np
from PIL import Image
from mlx_vlm.utils import load_model, get_model_path
from mlx_vlm.models.sam3.generate import Sam3Predictor, nms
from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor


def detect_multi(predictor, image, prompts, threshold, cache=None):
    inputs = predictor.processor.preprocess_image(image)
    pixel_values = mx.array(inputs['pixel_values'])
    det = predictor.model.detector_model
    if cache is None or cache.get('features') is None:
        features, _, _ = det.vision_encoder(pixel_values, need_det=True, need_interactive=False, need_propagation=False)
        pos = [det._pos_enc(feat) for feat in features]
        if cache is not None:
            cache['features'] = features
            cache['pos'] = pos
    else:
        features = cache['features']
        pos = cache['pos']
    src = features[-1].reshape(1, -1, features[-1].shape[-1])
    pos_flat = pos[-1].reshape(1, -1, pos[-1].shape[-1])
    mx.eval(src, pos_flat)
    W, H = image.size
    boxes_all, masks_all, scores_all, labels_all = [], [], [], []
    for prompt in prompts:
        embeds, mask = predictor._get_input_embeddings(prompt)
        encoded = det.detr_encoder(src, pos_flat, embeds, mask)
        hs, ref_boxes, presence = det.detr_decoder(
            vision_features=encoded,
            inputs_embeds=embeds,
            vision_pos_encoding=pos_flat,
            text_mask=mask,
            spatial_shape=features[-1].shape[1:3],
        )
        pred_boxes = ref_boxes[-1]
        cx, cy, w, h = [pred_boxes[..., i] for i in range(4)]
        xyxy = mx.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], axis=-1)
        logits = det.dot_product_scoring(hs, embeds, mask)[-1].squeeze(-1)
        seg = det.mask_decoder(hs[-1], list(features), encoder_hidden_states=encoded, prompt_features=embeds, prompt_mask=mask)
        outputs = {
            'pred_logits': logits if logits.ndim == 2 else logits[None],
            'pred_boxes': xyxy if xyxy.ndim == 3 else xyxy[None],
            'pred_masks': seg['pred_masks'],
            'presence_logits': presence[-1] if presence[-1].ndim == 2 else presence[-1][None],
        }
        result = predictor._postprocess(outputs, (W, H), threshold)
        if len(result.scores):
            result = nms(result)
            boxes_all.append(result.boxes)
            masks_all.append(result.masks)
            scores_all.append(result.scores)
            labels_all.extend([prompt] * len(result.scores))
    if not scores_all:
        return [], [], [], []
    return np.concatenate(boxes_all), np.concatenate(masks_all), np.concatenate(scores_all), labels_all

url = os.getenv("CAMERA_RTSP_URL", "").strip()
if not url:
    raise SystemExit("CAMERA_RTSP_URL environment variable is required")
model_path = get_model_path('mlx-community/sam3.1-bf16')
model = load_model(model_path)
processor = Sam31Processor.from_pretrained(str(model_path))
predictor = Sam3Predictor(model, processor, score_threshold=0.1)
cap=cv2.VideoCapture(url, cv2.CAP_FFMPEG)
for _ in range(5):
    ok, frame=cap.read()
cap.release()
for size in ((640,360),(1280,720)):
    image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(size)
    for cache_every in (1,5):
        cache={}
        for i in range(5):
            if cache_every == 1:
                cache={}
            elif i % cache_every == 0:
                cache={}
            t=time.perf_counter()
            boxes,masks,scores,labels=detect_multi(predictor,image,['shrimp','fish'],0.1,cache)
            print(size, 'cache_every',cache_every,'iter',i,'time',round(time.perf_counter()-t,3),'n',len(scores), {p:[round(float(s),2) for s,l in zip(scores,labels) if l==p][:5] for p in ('shrimp','fish')})
