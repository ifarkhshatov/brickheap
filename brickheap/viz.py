"""Draw a scan report on the photo: piece silhouettes (polygons) + ids.

    brickheap draw scan.json photo.jpg -o overlay.jpg

Green = identified (status ok), orange = needs review. The piece's own
silhouette polygon is filled semi-transparently and outlined; a box fallback
is used when the scan was produced with --no-masks.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:  # noqa: BLE001
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow
        return ImageFont.load_default()


def draw_scan(photo_path, scan: dict, out_path, size: int | None = None,
              alpha: int = 70, only_ok: bool = False, numbers: bool = True):
    base = Image.open(photo_path).convert("RGB")
    if size and max(base.size) > size:  # downscale for preview
        scale = size / max(base.size)
        base = base.resize((int(base.size[0] * scale), int(base.size[1] * scale)))
    else:
        scale = 1.0
    W, H = base.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(overlay)
    try:
        font = _font(max(16, int(22 * (1 if scale == 1.0 else 0.8))))
    except Exception:  # noqa: BLE001
        font = None

    for it in scan.get("items", []):
        ok = it.get("status") == "ok"
        if only_ok and not ok:
            continue
        poly = it.get("polygon")
        if not poly:
            x1, y1, x2, y2 = it["box"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        pts = [(p[0] * scale, p[1] * scale) for p in poly]
        col = (0, 190, 0) if ok else (255, 140, 0)
        dr.polygon(pts, fill=col + (alpha,), outline=col + (255,))
        # thicker outline (PIL has no width in polygon outline on all versions)
        if len(pts) >= 3:
            dr.line(pts + [pts[0]], fill=col + (255,), width=max(2, int(3 * scale)))
        if numbers:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            tx, ty = min(xs) + 2, max(0, min(ys) + 2)
            dr.text((tx, ty), str(it.get("index", "")), fill=(255, 255, 255, 255), font=font,
                    stroke_width=2, stroke_fill=(0, 0, 0, 255))

    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    out.save(out_path, quality=88)
    return out_path
