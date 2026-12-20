"""Colour estimation: photo crop → nearest Rebrickable colour (CIE Lab).

Classical CV, no ML. We take the central part of the detection box, take the
median RGB (robust to highlights/outlines) and look up the nearest colour in
the Rebrickable palette (sRGB → Lab, ΔE76).

This is a best-effort hint: shadows, white balance and transparent parts make
it wrong sometimes, so the scan output carries the ΔE and the caller can always
re-run the matcher with colours ignored (``--no-color``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class ColorGuess:
    color_id: int
    name: str
    delta: float          # Lab ΔE to the palette colour (lower = better)
    confidence: str       # "high" | "medium" | "low"
    rgb: tuple[int, int, int]


def hex_to_rgb(value: str) -> tuple[int, int, int] | None:
    if not value:
        return None
    s = value.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return None


def rgb_to_lab(rgb) -> np.ndarray:
    """sRGB (0..255) → CIE Lab (D65), vectorised over the last axis."""
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = a @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a_ = 500 * (f[..., 0] - f[..., 1])
    b_ = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a_, b_], axis=-1)


def load_palette(conn, max_colors: int | None = 45) -> list[dict]:
    """Rebrickable colours with valid RGB.

    The full palette has 250+ colours, many of them exotic near-duplicates
    (Modulex, Chrome, Pearl Titanium, HO …) — a Lab nearest-neighbour guess
    lands on those instead of the basic colours. So by default we keep only
    the ``max_colors`` most used colours of the catalogue (Black, White, Light
    Bluish Gray, Red, Blue, …), computed from ``build_parts``.
    """
    freq: dict[int, int] = {}
    for cid, q in conn.execute("SELECT color_id, SUM(qty) FROM build_parts GROUP BY color_id"):
        freq[int(cid)] = int(q or 0)
    rows = list(conn.execute("SELECT id, name, rgb, is_trans FROM colors ORDER BY id"))
    rows = [r for r in rows if "[" not in r[1]]
    if max_colors is not None:
        rows.sort(key=lambda r: -freq.get(int(r[0]), 0))
        rows = rows[:max_colors]
    out = []
    for cid, name, rgb_hex, is_trans in rows:
        rgb = hex_to_rgb(rgb_hex or "")
        if rgb is None or "unknown" in name.lower():
            continue
        out.append({
            "id": int(cid), "name": name, "rgb": rgb,
            "lab": rgb_to_lab(rgb), "is_trans": bool(is_trans),
        })
    return out


def _sample_rgb(image: Image.Image, box) -> tuple[int, int, int]:
    """Median RGB of the central area of a box."""
    w, h = image.size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    # inner 50% of the box (less background, fewer outline pixels)
    cx1 = int(max(0, x1 + bw * 0.25))
    cy1 = int(max(0, y1 + bh * 0.25))
    cx2 = int(min(w, x2 - bw * 0.25))
    cy2 = int(min(h, y2 - bh * 0.25))
    if cx2 <= cx1 or cy2 <= cy1:
        cx1, cy1, cx2, cy2 = int(x1), int(y1), int(x2), int(y2)
    region = np.asarray(image.crop((cx1, cy1, cx2, cy2)).convert("RGB")).reshape(-1, 3)
    if len(region) == 0:
        return 0, 0, 0
    # drop very bright specular pixels and very dark shadow pixels
    lum = region.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    keep = region[(lum > 25) & (lum < 250)]
    if len(keep) < max(10, len(region) // 10):
        keep = region
    med = np.median(keep, axis=0)
    return int(med[0]), int(med[1]), int(med[2])


def estimate_color(image: Image.Image, box, palette: list[dict],
                   exclude_trans: bool = False) -> ColorGuess | None:
    """Nearest palette colour for the central pixels of ``box``."""
    if not palette:
        return None
    rgb = _sample_rgb(image, box)
    lab = rgb_to_lab(rgb)
    best = None
    for c in palette:
        if exclude_trans and c["is_trans"]:
            continue
        d = float(np.linalg.norm(lab - c["lab"]))
        if best is None or d < best[1]:
            best = (c, d)
    if best is None:
        return None
    c, d = best
    conf = "high" if d < 12 else ("medium" if d < 28 else "low")
    return ColorGuess(color_id=c["id"], name=c["name"], delta=round(d, 1), confidence=conf, rgb=rgb)
