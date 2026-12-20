"""Multi-pass detection: paint-out rounds, 90° rotations, tiling, consensus merge.

A single YOLO pass over a dense pile misses pieces (NMS collisions, small
objects, overlapping parts). The stopgap/own detector is single-class and
cheap, so we run it many times and merge the evidence:

  * **paint-out rounds** — after each pass, fill the detected boxes with the
    local background colour and run the detector again; pieces that were
    hidden behind a confident detection or suppressed by NMS show up;
  * **rotations** — run the same thing on the image rotated 0/90/180/270°
    (YOLO boxes are axis-aligned; a brick lying vertically is a different
    box from one lying horizontally);
  * **tiling** — split the photo into overlapping tiles and detect on each
    (small bricks are bigger relative to the network input);
  * **consensus merge** — all boxes from all passes are clustered by IoU
    (or containment); a cluster keeps the score-weighted mean box and counts
    how many passes voted for it (``votes``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .detector import Detection


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def rotate_image(image: Image.Image, k: int) -> Image.Image:
    """Rotate 90° clockwise ``k`` times (PIL rotate is counter-clockwise for +)."""
    k %= 4
    if k == 0:
        return image
    return image.rotate(-90 * k, expand=True)


def forward_box(box, k: int, w: int, h: int):
    """Box in the original W×H image → box in the image rotated k×90° CW."""
    x1, y1, x2, y2 = box
    k %= 4
    if k == 0:
        return (x1, y1, x2, y2)
    if k == 1:  # 90° CW: (x, y) → (h - y, x)
        return (h - y2, x1, h - y1, x2)
    if k == 2:
        return (w - x2, h - y2, w - x1, h - y1)
    return (y1, w - x2, y2, w - x1)  # 270° CW


def unrotate_box(box, k: int, w: int, h: int):
    """Box in the image rotated k×90° CW → box in the original W×H image."""
    x1, y1, x2, y2 = box
    k %= 4
    if k == 0:
        return (x1, y1, x2, y2)
    if k == 1:  # 90° CW: orig (x, y) → (h - y, x); inverse: x = y', y = h - x'
        return (y1, h - x2, y2, h - x1)
    if k == 2:
        return (w - x2, h - y2, w - x1, h - y1)
    return (w - y2, x1, w - y1, x2)  # 270° CW: orig (x, y) → (y, w - x)


def tile_boxes(w: int, h: int, tiles: int, overlap: float = 0.2):
    """``tiles × tiles`` covering rectangles with overlap, clamped to the image."""
    tiles = max(1, int(tiles))
    if tiles == 1:
        return [(0, 0, w, h)]
    step_x, step_y = w / tiles, h / tiles
    out = []
    for iy in range(tiles):
        for ix in range(tiles):
            x0 = max(0, int(ix * step_x - overlap * step_x))
            y0 = max(0, int(iy * step_y - overlap * step_y))
            x1 = min(w, int((ix + 1) * step_x + overlap * step_x))
            y1 = min(h, int((iy + 1) * step_y + overlap * step_y))
            out.append((x0, y0, x1, y1))
    return out


# --------------------------------------------------------------------------
# box arithmetic + merge
# --------------------------------------------------------------------------

def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _iou(a, b):
    inter = _inter(a, b)
    if inter <= 0:
        return 0.0
    return inter / (_area(a) + _area(b) - inter + 1e-9)


def merge_detections(dets, iou_thr: float = 0.45, contain_thr: float = 0.75) -> list[Detection]:
    """Cluster boxes from all passes into one detection per piece.

    Two boxes belong together when IoU ≥ ``iou_thr`` or one is mostly inside
    the other (intersection / smaller area ≥ ``contain_thr``). A cluster keeps
    the score-weighted mean box, its max score and ``votes`` = number of boxes
    merged into it.
    """
    clusters: list[dict] = []
    for d in sorted(dets, key=lambda x: -x.score):
        box = tuple(float(v) for v in d.box)
        target = None
        for c in clusters:
            inter = _inter(box, c["box"])
            if inter <= 0:
                continue
            small = min(_area(box), _area(c["box"]))
            if _iou(box, c["box"]) >= iou_thr or (small > 0 and inter / small >= contain_thr):
                target = c
                break
        if target is None:
            clusters.append({"box": box, "wbox": [d.score * v for v in box], "wsum": d.score,
                             "score": d.score, "votes": 1, "cls": getattr(d, "cls", 0)})
        else:
            target["votes"] += 1
            target["score"] = max(target["score"], d.score)
            w = d.score
            target["wsum"] += w
            for i in range(4):
                target["wbox"][i] += w * box[i]
    out = []
    for c in clusters:
        m = [v / c["wsum"] for v in c["wbox"]]
        mean = (float(m[0]), float(m[1]), float(m[2]), float(m[3]))
        out.append(Detection(box=mean, score=float(c["score"]), cls=int(c["cls"]), votes=int(c["votes"])))
    out.sort(key=lambda x: -x.score)
    return out


# --------------------------------------------------------------------------
# paint-out
# --------------------------------------------------------------------------

def _ring_colour(arr: np.ndarray, box, pad: int = 8):
    """Median colour of the ring around a box (local background estimate)."""
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    region = arr[ry1:ry2, rx1:rx2]
    mask = np.ones(region.shape[:2], dtype=bool)
    ix1, iy1 = max(0, x1 - rx1), max(0, y1 - ry1)
    ix2, iy2 = min(rx2 - rx1, x2 - rx1), min(ry2 - ry1, y2 - ry1)
    mask[iy1:iy2, ix1:ix2] = False
    ring = region[mask]
    if len(ring) < 8:
        return None
    return np.median(ring, axis=0)


def paint_boxes(arr: np.ndarray, boxes, pad: int = 8) -> int:
    """Fill boxes (in place) with the colour of the ring around each box.

    Returns how many boxes were painted. ``arr`` is a uint8 H×W×3 RGB array.
    """
    h, w = arr.shape[:2]
    painted = 0
    fallback = np.median(arr.reshape(-1, arr.shape[2]), axis=0) if arr.size else np.zeros(3)
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        x1, y1 = max(0, x1 - 1), max(0, y1 - 1)
        x2, y2 = min(w, x2 + 1), min(h, y2 + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        col = _ring_colour(arr, box, pad=pad)
        if col is None:
            col = fallback
        arr[y1:y2, x1:x2] = np.asarray(col, dtype=np.uint8)
        painted += 1
    return painted


def paint_masks(arr: np.ndarray, masks, pad: int = 8) -> int:
    """Fill piece masks (not their boxes) with the ring colour around each mask.

    With a SAM segmenter the paint-out can erase exactly the piece silhouette,
    so a neighbour that shared the same box stays visible for the next round.
    """
    painted = 0
    fallback = np.median(arr.reshape(-1, arr.shape[2]), axis=0) if arr.size else np.zeros(3)
    for m in masks:
        m = np.asarray(m, dtype=bool)
        if m.shape[:2] != arr.shape[:2] or not m.any():
            continue
        ys, xs = np.where(m)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        col = _ring_colour(arr, box, pad=pad)
        if col is None:
            col = fallback
        mm = m
        try:
            import cv2
            mm = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
        except Exception:  # noqa: BLE001 — cv2 missing: paint the raw mask
            pass
        arr[mm] = np.asarray(col, dtype=np.uint8)
        painted += 1
    return painted


# --------------------------------------------------------------------------
# the multi-pass loop
# --------------------------------------------------------------------------

def detect_multipass(detector, image: Image.Image, *, angles=(0, 90, 180, 270), tiles: int = 1,
                     overlap: float = 0.2, max_rounds: int = 6, paint: str = "box",
                     segmenter=None, log=None) -> list[Detection]:
    """Run ``detector.detect`` over rotations × tiles × paint-out rounds; merge."""
    W, H = image.size
    image = image.convert("RGB")
    all_dets: list[Detection] = []
    total_rounds = 0
    for k in angles:
        rot = rotate_image(image, k)
        rw, rh = rot.size
        for (tx0, ty0, tx1, ty1) in tile_boxes(rw, rh, tiles, overlap):
            tile = rot.crop((tx0, ty0, tx1, ty1))
            arr = np.asarray(tile).copy()
            for r in range(max_rounds if paint else 1):
                dets = detector.detect(Image.fromarray(arr))
                total_rounds += 1
                if not dets:
                    break
                for d in dets:
                    x1, y1, x2, y2 = d.box
                    gbox = (x1 + tx0, y1 + ty0, x2 + tx0, y2 + ty0)
                    all_dets.append(Detection(
                        box=tuple(float(v) for v in unrotate_box(gbox, k, W, H)),
                        score=float(d.score), cls=int(getattr(d, "cls", 0)),
                    ))
                if not paint:
                    break
                painted_masks = False
                if paint == "mask" and segmenter is not None:
                    try:
                        segmenter.set_image(arr)
                        mks = segmenter.predict([d.box for d in dets])
                        paint_masks(arr, mks)
                        painted_masks = True
                    except Exception:  # noqa: BLE001 — fall back to box paint
                        painted_masks = False
                if not painted_masks:
                    paint_boxes(arr, [d.box for d in dets])
                if log:
                    what = "masks painted" if painted_masks else "boxes painted"
                    log(f"  angle {k}° tile {tx0},{ty0}: round {r + 1} → {len(dets)} dets ({what})")
    merged = merge_detections(all_dets)
    if log:
        log(f"  multipass: {len(all_dets)} raw boxes from {total_rounds} detector calls → "
            f"{len(merged)} pieces after merge")
    return merged
