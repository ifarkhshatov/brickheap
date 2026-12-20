"""Per-piece masks: refine a detection box into the piece's own silhouette.

YOLO gives axis-aligned boxes; boxes overlap on dense piles and a box is not
"the piece". For every box we run GrabCut inside the box (with a little
context around it) to get the piece's own area, then trace its contour into a
polygon. The polygon is what the overlay draws (fill + outline), and its area
is stored in the scan report.

Low-contrast cases (grey brick on grey cardboard): GrabCut works on the
CLAHE-enhanced image, so the piece/background separation is a bit stronger.
"""

from __future__ import annotations

import numpy as np

try:  # cv2 is part of the optional scan extras (numpy, pillow, onnxruntime)
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


def _enhance(rgb: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel (helps grey-on-grey)."""
    if cv2 is None:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def refine_mask(rgb: np.ndarray, box, *, pad: int = 4, iters: int = 4,
                min_area_frac: float = 0.08) -> np.ndarray | None:
    """Bool mask (full image H×W) of the piece inside ``box``; None on failure.

    ``rgb``: uint8 H×W×3. ``box``: (x1, y1, x2, y2) in image pixels.
    """
    if cv2 is None:
        return None
    H, W = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 3 or y2 - y1 < 3:
        return None
    # local crop with context so the piece is not glued to the crop border
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
    crop = rgb[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    rect = (x1 - cx1, y1 - cy1, max(2, x2 - x1), max(2, y2 - y1))
    if rect[0] + rect[2] > cw - 1 or rect[1] + rect[3] > ch - 1:
        rect = (rect[0], rect[1], min(rect[2], cw - 1 - rect[0]), min(rect[3], ch - 1 - rect[1]))
    if rect[2] < 2 or rect[3] < 2:
        return None

    try:
        work = _enhance(crop)
        gc = np.zeros((ch, cw), np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(work, gc, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)

    # clean up: close small holes, drop specks
    k3 = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    box_area = max(1, rect[2] * rect[3])
    best, best_a = 0, 0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a > best_a:
            best, best_a = i, a
    if best == 0 or best_a < min_area_frac * box_area:
        return None
    sel = labels == best
    full = np.zeros((H, W), dtype=bool)
    full[cy1:cy2, cx1:cx2] = sel
    return full


def mask_to_polygon(mask: np.ndarray, eps_frac: float = 0.012, max_points: int = 80) -> list[list[float]] | None:
    """Largest external contour of a bool mask → simplified polygon [[x, y], …]."""
    if cv2 is None or mask is None:
        return None
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    eps = max(0.5, eps_frac * cv2.arcLength(c, True))
    ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
    pts = [[float(p[0]), float(p[1])] for p in ap]
    if len(pts) > max_points:
        step = len(pts) / max_points
        pts = [pts[int(i * step)] for i in range(max_points)]
    return pts if len(pts) >= 3 else None


def box_polygon(box) -> list[list[float]]:
    x1, y1, x2, y2 = box
    return [[float(x1), float(y1)], [float(x2), float(y1)], [float(x2), float(y2)], [float(x1), float(y2)]]


class SamSegmenter:
    """Box-prompt silhouette segmentation with MobileSAM (Apache-2.0).

    Needs the ``mobile_sam`` package (``pip install git+https://github.com/ChaoningZhang/MobileSAM.git``)
    and the ``mobile_sam.pt`` checkpoint (~39 MB). One image embedding per photo,
    then one cheap prompt per box; CPU is fine (a 1536×2048 photo with 100 boxes
    takes ~40 s on the 4-core ARM VM).
    """

    def __init__(self, checkpoint):
        from mobile_sam import SamPredictor, sam_model_registry

        sam = sam_model_registry["vit_t"](checkpoint=str(checkpoint))
        sam.to("cpu")
        self.predictor = SamPredictor(sam)

    def set_image(self, rgb) -> None:
        """Compute the embedding of one RGB uint8 H×W×3 image (cache it for prompts)."""
        self.predictor.set_image(rgb)

    def predict(self, boxes) -> list:
        """Box prompts on the image set by ``set_image`` → list of bool masks (H×W)."""
        import numpy as np

        out = []
        for box in boxes:
            bx = np.array([box[0], box[1], box[2], box[3]], dtype=np.float32)
            masks, _scores, _ = self.predictor.predict(box=bx, multimask_output=False)
            out.append(np.asarray(masks[0], dtype=bool))
        return out

    def masks_for_boxes(self, rgb, boxes) -> list:
        """RGB uint8 H×W×3 + list of (x1,y1,x2,y2) → list of bool masks (H×W)."""
        self.set_image(rgb)
        return self.predict(boxes)
