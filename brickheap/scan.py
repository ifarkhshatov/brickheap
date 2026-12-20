"""Scan a photo of a LEGO pile: detect → crop → identify → colour → inventory.

Pipeline (stage 2):

    photo.jpg
      │  YOLO11n detector (ONNX, single class "brick")       detector.py
      ▼
    boxes (each piece)
      │  square crop with a small margin → PNG
      ├─► Brickognize API (optional, 1 request per crop)     identify.py
      │      → BrickLink id + score + candidates
      ▼
    Rebrickable part number (part_mappings, BL → RB)
      + colour guess from the crop's central pixels          color.py
      ▼
    inventory {(part, colour): qty}  +  per-item report
      └─► matcher.match(...) → builds with missing parts      matcher.py
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict, dataclass, field

from PIL import Image

from . import color as color_mod
from .inventory import bl_to_rebrickable

NO_COLOR = -1  # sentinel colour id when colours are not estimated (shape-only inventory)


@dataclass
class ScanItem:
    index: int
    box: tuple[float, float, float, float]
    det_score: float
    votes: int = 1
    status: str = "review"          # "ok" | "review"
    bl_id: str | None = None
    part_num: str | None = None     # Rebrickable part number
    name: str | None = None
    id_score: float | None = None
    candidates: list[dict] = field(default_factory=list)   # [{id, name, score}]
    color_id: int | None = None
    color: str | None = None
    color_delta: float | None = None
    color_confidence: str | None = None
    area: float | None = None                # piece mask area, px²
    polygon: list[list[float]] | None = None  # silhouette polygon [[x, y], ...]
    obs_aspect: float | None = None          # silhouette aspect (long/short side, minAreaRect)
    expected_aspect: float | None = None     # aspect of the accepted part from LDraw dims
    reason: str | None = None       # why status == "review"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["box"] = [round(v, 1) for v in self.box]
        if self.id_score is not None:
            d["id_score"] = round(self.id_score, 3)
        if self.color_delta is not None:
            d["color_delta"] = round(self.color_delta, 1)
        if self.obs_aspect is not None:
            d["obs_aspect"] = round(self.obs_aspect, 2)
        if self.expected_aspect is not None:
            d["expected_aspect"] = round(self.expected_aspect, 2)
        if self.polygon is not None:
            d["polygon"] = [[round(x, 1), round(y, 1)] for x, y in self.polygon]
        return d


@dataclass
class ScanResult:
    photo: str
    width: int
    height: int
    items: list[ScanItem]
    inventory: dict[tuple[str, int], int]
    detected: int
    identified: int

    @property
    def ok_items(self) -> list[ScanItem]:
        return [it for it in self.items if it.status == "ok"]

    @property
    def review_items(self) -> list[ScanItem]:
        return [it for it in self.items if it.status == "review"]

    def inventory_items(self) -> list[dict]:
        """Inventory rows in the same shape as ``inventory from-set``."""
        # attach names/colours via the items we saw
        meta: dict[tuple[str, int], tuple[str | None, str | None]] = {}
        for it in self.ok_items:
            if it.part_num and it.color_id is not None:
                meta.setdefault((it.part_num, it.color_id), (it.name, it.color))
        rows = []
        for (part, cid), qty in sorted(self.inventory.items(), key=lambda kv: (-kv[1], kv[0])):
            name, cname = meta.get((part, cid), (None, None))
            rows.append({"part_num": part, "color_id": cid, "color": cname, "qty": qty})
        return rows

    def as_dict(self) -> dict:
        return {
            "photo": self.photo,
            "width": self.width,
            "height": self.height,
            "detected": self.detected,
            "identified": self.identified,
            "items": [it.as_dict() for it in self.items],
            "inventory": self.inventory_items(),
        }


def _crop_png(image, box, pad_frac: float = 0.12, min_side: int = 24) -> bytes:
    """Square crop around the box with a small margin, as PNG bytes."""
    w, h = image.size
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    side = max(bw, bh) * (1 + 2 * pad_frac)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx1, sy1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    sx2, sy2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    if sx2 - sx1 < 2 or sy2 - sy1 < 2:
        sx1, sy1, sx2, sy2 = int(x1), int(y1), int(x2), int(y2)
    crop = image.crop((sx1, sy1, sx2, sy2)).convert("RGB")
    # pad to square with white so the part stays centred (helps the classifier)
    cw, ch = crop.size
    s = max(cw, ch)
    if cw != ch:
        canvas = Image.new("RGB", (s, s), (255, 255, 255))
        canvas.paste(crop, ((s - cw) // 2, (s - ch) // 2))
        crop = canvas
    if s < min_side:
        crop = crop.resize((min_side, min_side))
    buf = io.BytesIO()
    crop.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _pick_candidates(resp: dict, top: int = 5) -> list[dict]:
    items = (resp or {}).get("items") or []
    out = []
    for it in items[:top]:
        out.append({"id": it.get("id"), "name": it.get("name"), "score": float(it.get("score") or 0.0)})
    return out


def scan_photo(
    conn,
    image_path,
    detector,
    *,
    client=None,
    min_id_score: float = 0.30,
    colors: bool = True,
    workers: int = 4,
    multipass: bool = False,
    angles=(0, 90, 180, 270),
    tiles: int = 1,
    overlap: float = 0.2,
    rounds: int = 6,
    masks: bool = True,
    sam_checkpoint: str | None = None,
    mask_paint: bool = False,
    log=None,
) -> ScanResult:
    """Detect every brick on the photo, identify and colour it.

    ``detector``: a ``detector.Detector``; ``client``: a
    ``identify.BrickognizeClient`` (created automatically if None).
    When ``client`` is None and identification is impossible, items stay in
    ``review`` — the caller decides what to do with that.

    ``multipass=True`` runs the detector in the rotating paint-out loop
    (see ``multipass.py``): 4 rotations × tiles × paint-out rounds, merged by
    consensus; each item then carries ``votes``.
    """
    image = detector.load_image(image_path) if hasattr(detector, "load_image") else None
    if image is None:
        raise ValueError("detector has no load_image()")
    seg = None
    if sam_checkpoint and (masks or mask_paint):
        try:
            from .masks import SamSegmenter
            seg = SamSegmenter(sam_checkpoint)
        except Exception as exc:  # noqa: BLE001 — SAM is optional
            seg = None
            if log:
                log(f"SAM unavailable ({exc})")
    if multipass:
        from .multipass import detect_multipass
        detections = detect_multipass(
            detector, image, angles=angles, tiles=tiles, overlap=overlap,
            max_rounds=rounds,
            paint="mask" if (seg is not None and mask_paint) else "box",
            segmenter=seg, log=log,
        )
    else:
        detections = detector.detect(image)
    # stable reading order: top-to-bottom, left-to-right
    detections.sort(key=lambda d: (round(d.box[1] / 40), d.box[0]))

    items = [
        ScanItem(index=i + 1, box=(float(d.box[0]), float(d.box[1]), float(d.box[2]), float(d.box[3])),
                 det_score=float(d.score), votes=int(getattr(d, "votes", 1)))
        for i, d in enumerate(detections)
    ]

    # ---- per-piece silhouette (box → SAM / GrabCut mask → polygon) ------
    if masks and items:
        try:
            import numpy as np
            from . import masks as masks_mod
            rgb = np.asarray(image.convert("RGB"))
            sam_masks = None
            sam_seg = seg
            if sam_checkpoint and sam_seg is None:
                try:
                    sam_seg = masks_mod.SamSegmenter(sam_checkpoint)
                except Exception as exc:  # noqa: BLE001 — fall back to GrabCut
                    sam_seg = None
                    if log:
                        log(f"SAM unavailable ({exc}); using GrabCut masks")
            if sam_seg is not None:
                try:
                    sam_masks = sam_seg.masks_for_boxes(rgb, [it.box for it in items])
                    if log:
                        log(f"SAM masks: {len(sam_masks)} boxes")
                except Exception as exc:  # noqa: BLE001 — fall back to GrabCut
                    sam_masks = None
                    if log:
                        log(f"SAM masks failed ({exc}); using GrabCut masks")
            for i, it in enumerate(items):
                if sam_masks is not None and i < len(sam_masks):
                    m = sam_masks[i]
                else:
                    m = masks_mod.refine_mask(rgb, it.box)
                if m is None or not m.any():
                    it.area = float(max(0.0, it.box[2] - it.box[0]) * max(0.0, it.box[3] - it.box[1]))
                    it.polygon = masks_mod.box_polygon(it.box)
                else:
                    it.area = float(m.sum())
                    it.polygon = masks_mod.mask_to_polygon(m) or masks_mod.box_polygon(it.box)
        except ImportError:  # numpy missing → leave polygons empty
            pass

    # ---- identify -------------------------------------------------------
    if client is not None and items:
        crops = []
        for it in items:
            x1, y1, x2, y2 = it.box
            crops.append(_crop_png(image, (x1, y1, x2, y2)))
        if log:
            log(f"identifying {len(crops)} crops with Brickognize ({workers} workers) ...")
        responses = client.identify_many(crops)
        from . import shape as shape_mod
        dims = shape_mod.load_aspects(conn)
        shape_rejected = 0
        for it, resp in zip(items, responses):
            if isinstance(resp, Exception):
                it.reason = f"identifier error: {resp}"
                continue
            cands = _pick_candidates(resp)
            it.candidates = cands
            if not cands:
                it.reason = "no candidates"
                continue
            # observed silhouette aspect (rotation-invariant) vs the deterministic
            # LDraw proportions of each candidate: pick the first one that fits
            obs = shape_mod.polygon_aspect(it.polygon, it.box) if it.polygon else shape_mod.box_aspect(it.box)
            it.obs_aspect = obs
            chosen = None
            for c in cands:
                rb = bl_to_rebrickable(conn, str(c["id"]))
                if not rb:
                    continue
                exp = dims.get(rb[0])
                if (exp is None or not exp.get("reliable", True) or obs is None
                        or shape_mod.compatible(obs, exp["aspect"])):
                    chosen = (c, rb[0], exp)
                    break
            if chosen is None:
                top = cands[0]
                it.bl_id = str(top["id"])
                it.id_score = float(top["score"])
                it.name = top.get("name")
                rb_top = bl_to_rebrickable(conn, str(top["id"]))
                exp_top = dims.get(rb_top[0]) if rb_top else None
                extra = f" (expected aspect {exp_top['aspect']:.2f})" if exp_top else ""
                it.reason = f"shape mismatch: silhouette aspect {obs:.2f} vs '{top.get('name')}'{extra}"
                shape_rejected += 1
                continue
            c, part_num, exp = chosen
            if c is not cands[0]:
                shape_rejected += 1
            it.bl_id = str(c["id"])
            it.id_score = float(c["score"])
            it.part_num = part_num
            it.name = c.get("name")
            if exp is not None:
                it.expected_aspect = exp["aspect"]
            if it.id_score < min_id_score:
                it.reason = f"low identification score ({it.id_score:.2f})"
                continue
            it.status = "ok"
        if log and shape_rejected:
            log(f"shape prior: {shape_rejected} candidate(s) rejected / re-ranked")
    else:
        for it in items:
            it.reason = "no identifier configured"

    # ---- colour ---------------------------------------------------------
    if colors:
        palette = color_mod.load_palette(conn)
        for it in items:
            if it.status != "ok":
                continue
            guess = color_mod.estimate_color(image, it.box, palette)
            if guess is None:
                it.reason = "colour not estimated"
                it.status = "review"
                continue
            it.color_id = guess.color_id
            it.color = guess.name
            it.color_delta = guess.delta
            it.color_confidence = guess.confidence
    else:
        for it in items:
            if it.status == "ok":
                it.color_id = NO_COLOR

    # ---- inventory --------------------------------------------------------
    inventory: dict[tuple[str, int], int] = {}
    for it in items:
        if it.status == "ok" and it.part_num and it.color_id is not None:
            key = (it.part_num, int(it.color_id))
            inventory[key] = inventory.get(key, 0) + 1

    identified = sum(1 for it in items if it.bl_id is not None)
    return ScanResult(
        photo=str(image_path),
        width=image.size[0], height=image.size[1],
        items=items, inventory=inventory,
        detected=len(items), identified=identified,
    )


def scan_fingerprint(result: ScanResult) -> str:
    """Short stable hash of an inventory (for caches / filenames)."""
    payload = json.dumps(sorted([[p, c, q] for (p, c), q in result.inventory.items()]))
    return hashlib.sha1(payload.encode()).hexdigest()[:10]
