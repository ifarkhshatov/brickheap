"""Brick detector: YOLO (v8/v11, single class) inference with ONNX Runtime.

Pure numpy + Pillow + onnxruntime — no torch, no ultralytics needed at
inference time. Optional dependency group ``brickheap[scan]``.

The model is a single-class ("brick") YOLO detector exported to ONNX at a
fixed input size (typically 640×640). Ultralytics exports the raw head as
``(1, 4 + nc, N)``; we also accept the transposed ``(1, N, 4 + nc)`` layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:  # Pillow >= 9.1
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover - old Pillow
    _BILINEAR = getattr(Image, "BILINEAR")


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original image pixels
    score: float
    cls: int = 0
    votes: int = 1  # how many detection passes agreed on this box (multipass merge)


def letterbox(img: Image.Image, size: int = 640, color: int = 114):
    """Resize keeping aspect ratio, pad to a square. Returns canvas, scale, pad_x, pad_y."""
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    resized = img.resize((nw, nh), _BILINEAR)
    canvas = Image.new("RGB", (size, size), (color, color, color))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (px, py))
    return canvas, r, px, py


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    """Greedy non-maximum suppression. boxes: (N, 4) xyxy."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def decode_yolo_output(raw: np.ndarray, *, imgsz: int, scale: float, pad_x: float, pad_y: float,
                       img_w: int, img_h: int, conf: float = 0.25, iou: float = 0.45) -> list[Detection]:
    """Turn a raw YOLO head output into Detection boxes in original-image pixels.

    ``raw``: (1, 4+nc, N) or (1, N, 4+nc). Boxes are cx, cy, w, h in letterbox pixels.
    """
    o = np.asarray(raw, dtype=np.float32)
    if o.ndim == 3:
        o = o[0]
    if o.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {raw.shape}")
    if o.shape[0] < o.shape[1]:  # (4+nc, N) → (N, 4+nc)
        o = o.T
    elif o.shape[1] < 5 <= o.shape[0]:  # tiny N in a (4+nc, N) layout
        o = o.T
    if o.shape[1] < 5:
        raise ValueError(f"unexpected YOLO output shape {raw.shape} (need >= 5 columns)")
    boxes_cxcywh = o[:, :4]
    cls_scores = o[:, 4:]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(o)), cls_ids]
    mask = scores >= conf
    if not mask.any():
        return []
    b = boxes_cxcywh[mask]
    s = scores[mask]
    c = cls_ids[mask]

    cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1 = (cx - w / 2 - pad_x) / scale
    y1 = (cy - h / 2 - pad_y) / scale
    x2 = (cx + w / 2 - pad_x) / scale
    y2 = (cy + h / 2 - pad_y) / scale
    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, img_w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, img_h)

    out: list[Detection] = []
    # class-aware NMS (only one class in practice)
    for cls in np.unique(c):
        idx = np.where(c == cls)[0]
        keep = nms(xyxy[idx], s[idx], iou)
        for k in keep:
            j = idx[k]
            x1_, y1_, x2_, y2_ = (float(v) for v in xyxy[j])
            if x2_ - x1_ < 1 or y2_ - y1_ < 1:
                continue
            out.append(Detection(box=(x1_, y1_, x2_, y2_), score=float(s[j]), cls=int(cls)))
    out.sort(key=lambda d: -d.score)
    return out


class Detector:
    """YOLO ONNX detector. ``detect()`` returns boxes sorted by score (desc)."""

    def __init__(self, model_path, imgsz: int = 640, conf: float = 0.25, iou: float = 0.45,
                 providers=None):
        import onnxruntime as ort  # local import: only needed for scan

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"detector model not found: {model_path}")
        self.session = ort.InferenceSession(
            str(model_path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

    @staticmethod
    def load_image(path) -> Image.Image:
        """Open an image, apply EXIF orientation, convert to RGB."""
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")

    def detect(self, image: Image.Image) -> list[Detection]:
        img = image if image.mode == "RGB" else image.convert("RGB")
        canvas, scale, px, py = letterbox(img, self.imgsz)
        x = np.asarray(canvas, dtype=np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]  # 1,3,H,W
        raw = self.session.run(None, {self.input_name: x})[0]
        return decode_yolo_output(
            np.asarray(raw), imgsz=self.imgsz, scale=scale, pad_x=px, pad_y=py,
            img_w=img.size[0], img_h=img.size[1], conf=self.conf, iou=self.iou,
        )
