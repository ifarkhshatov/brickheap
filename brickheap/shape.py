"""Shape priors: deterministic LEGO proportions vs the observed silhouette.

LEGO geometry is fixed: stud pitch 8 mm, a 2×4 brick is exactly 4×2 studs, a
2×2 corner plate is 1:1, a 1×6 plate is 6:1. LDraw gives every part's true
bounding box (see ``ldraw.py`` → ``part_dims`` table).

On a photo we measure the observed aspect ratio of the piece mask with
``cv2.minAreaRect`` (rotation-invariant: a brick lying at 45° still measures
its true L:W). A Brickognize candidate that contradicts the measured aspect
cannot be this piece — so candidates are re-ranked: the first candidate whose
expected aspect fits the silhouette wins.
"""

from __future__ import annotations

import sqlite3


def box_aspect(box) -> float:
    w = max(1e-6, box[2] - box[0])
    h = max(1e-6, box[3] - box[1])
    return max(w, h) / min(w, h)


def polygon_aspect(polygon, box=None) -> float | None:
    """Rotation-invariant aspect (long/short side) of a silhouette polygon."""
    if polygon and len(polygon) >= 3:
        try:
            import cv2
            import numpy as np

            pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
            (_cx, _cy), (w, h), _ang = cv2.minAreaRect(pts)
            if w > 0 and h > 0:
                return max(w, h) / min(w, h)
        except Exception:  # noqa: BLE001 — cv2 missing → box fallback
            pass
    if box is not None:
        return box_aspect(box)
    return None


def compatible(obs_aspect: float, expected_aspect: float, tol_factor: float = 1.6) -> bool:
    """True when the observed aspect can be the expected part's aspect.

    ``tol_factor`` is a ratio (not a difference): observed 2.0 fits expected
    1.33 (2×2 corner? no — 1.33) loosely, observed 2.0 does not fit 1.0.
    """
    if obs_aspect is None or expected_aspect is None:
        return True
    if obs_aspect <= 0 or expected_aspect <= 0:
        return True
    ratio = max(obs_aspect / expected_aspect, expected_aspect / obs_aspect)
    return ratio <= tol_factor


def _clean(v: float, tol: float = 0.08) -> bool:
    """Near an integer or half-integer number of studs (e.g. 4.0, 2.0, 1.5)."""
    return abs(v - round(v * 2) / 2) < tol


def load_aspects(conn) -> dict[str, dict]:
    """part_num → {aspect, length, width, height, reliable}.

    ``reliable`` is True only for solid rectangular-footprint parts: both
    footprint sides are (half-)integer studs and the part is not a thin pane
    (LDraw bounding boxes of glass panes, hoses, sails, organic parts are not
    their LEGO footprint and must not be used as a shape prior).
    """
    try:
        rows = conn.execute(
            "SELECT part_num, aspect, length_studs, width_studs, height_plates FROM part_dims"
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    out = {}
    for r in rows:
        length, width = float(r[2]), float(r[3])
        out[r[0]] = {
            "aspect": float(r[1]), "length": length, "width": width, "height": float(r[4]),
            "reliable": bool(_clean(length) and _clean(width) and width >= 0.9),
        }
    return out
