"""LDraw part geometry → exact bounding box → deterministic LEGO proportions.

LEGO units are fixed by definition: a stud pitch is 8 mm (20 LDU), a plate is
3.2 mm (8 LDU), a brick is 9.6 mm (24 LDU), 1 LDU = 0.4 mm. LDraw models every
part in these units, so the bounding box of the part's `.dat` file gives its
true footprint (length × width in studs) and height (in plates) — the shape
prior we use to check what a detection can and cannot be.

The parser handles the geometry lines of the LDraw format:
  1  colour x y z a b c d e f g h i file   (sub-file reference, affine transform)
  2/3/4/5 …                                (line / triangle / quad / cond. line)
"""

from __future__ import annotations

import os
from pathlib import Path

LDU_PER_MM = 2.5
STUD_PITCH_LDU = 20.0   # 8 mm
PLATE_HEIGHT_LDU = 8.0  # 3.2 mm
BRICK_HEIGHT_LDU = 24.0  # 9.6 mm


def _parse_geom(line: str):
    parts = line.split()
    if len(parts) < 2:
        return None
    t = parts[0]
    if t == "1" and len(parts) >= 15:
        try:
            x, y, z = (float(v) for v in parts[2:5])
            m = tuple(float(v) for v in parts[5:14])
            fname = " ".join(parts[14:])
            return ("ref", x, y, z, m, fname)
        except ValueError:
            return None
    if t in ("2", "3", "4", "5"):
        n = {"2": 2, "3": 3, "4": 4, "5": 4}[t]
        try:
            vals = [float(v) for v in parts[2:2 + 3 * n]]
        except ValueError:
            return None
        if len(vals) < 3 * n:
            return None
        return ("pts", [(vals[3 * i], vals[3 * i + 1], vals[3 * i + 2]) for i in range(n)])
    return None


class LDrawLibrary:
    """Bounding boxes (LDU) of LDraw part files with an index of all files."""

    def __init__(self, root):
        self.root = Path(root)
        # index: lowercase relative path → path
        self.index: dict[str, Path] = {}
        for sub in ("parts", "p"):
            base = self.root / sub
            if not base.is_dir():
                continue
            for dirpath, _dirs, files in os.walk(base):
                for fn in files:
                    if fn.lower().endswith(".dat"):
                        p = Path(dirpath) / fn
                        rel = p.relative_to(self.root).as_posix().lower()
                        self.index[rel] = p
        self._cache: dict[str, tuple | None] = {}

    def resolve(self, name: str) -> Path | None:
        n = name.strip().replace("\\", "/").lower()
        for cand in (n, f"parts/{n}", f"p/{n}", f"parts/s/{n}", f"p/{n}"):
            if cand in self.index:
                return self.index[cand]
        return None

    def bbox(self, name: str):
        """(minx,miny,minz,maxx,maxy,maxz) in LDU, or None."""
        key = name.lower()
        if key in self._cache:
            return self._cache[key]
        self._cache[key] = None  # cycle guard
        path = self.index.get(key) if key.endswith(".dat") and key in self.index else self.resolve(name)
        if path is None:
            return None
        mn = [float("inf")] * 3
        mx = [float("-inf")] * 3
        try:
            text = path.read_text(encoding="latin-1", errors="ignore")
        except OSError:
            return None
        for line in text.splitlines():
            g = _parse_geom(line)
            if g is None:
                continue
            if g[0] == "pts":
                for (x, y, z) in g[1]:
                    for i, v in enumerate((x, y, z)):
                        if v < mn[i]:
                            mn[i] = v
                        if v > mx[i]:
                            mx[i] = v
                continue
            _t, x, y, z, m, fname = g
            sub = self.bbox(fname)
            if sub is None:
                continue
            a, b, c, d, e, f, gg, h, ii = m
            smn, smx = sub[:3], sub[3:]
            for cx in (smn[0], smx[0]):
                for cy in (smn[1], smx[1]):
                    for cz in (smn[2], smx[2]):
                        X = a * cx + b * cy + c * cz + x
                        Y = d * cx + e * cy + f * cz + y
                        Z = gg * cx + h * cy + ii * cz + z
                        for i, v in enumerate((X, Y, Z)):
                            if v < mn[i]:
                                mn[i] = v
                            if v > mx[i]:
                                mx[i] = v
        if mn[0] == float("inf"):
            return None
        res = (mn[0], mn[1], mn[2], mx[0], mx[1], mx[2])
        self._cache[key] = res
        return res

    def dims(self, part_file: str) -> dict | None:
        """Footprint in studs + height in plates, e.g. 3001 → 4 × 2 × 3 plates."""
        bb = self.bbox(part_file)
        if bb is None:
            return None
        dx = abs(bb[3] - bb[0]) / STUD_PITCH_LDU
        dy = abs(bb[4] - bb[1]) / PLATE_HEIGHT_LDU
        dz = abs(bb[5] - bb[2]) / STUD_PITCH_LDU
        length, width = max(dx, dz), min(dx, dz)
        if length <= 0 or width <= 0:
            return None
        return {
            "length_studs": round(length, 2),
            "width_studs": round(width, 2),
            "height_plates": round(dy, 2),
            "aspect": round(length / width, 3),
            "bbox_ldu": [round(v, 2) for v in bb],
        }


# ---- table in the catalog DB ------------------------------------------------

DIMS_SCHEMA = """
CREATE TABLE IF NOT EXISTS part_dims (
    part_num TEXT PRIMARY KEY,
    ldraw_id TEXT,
    length_studs REAL NOT NULL,
    width_studs REAL NOT NULL,
    height_plates REAL NOT NULL,
    aspect REAL NOT NULL
);
"""


def build_dims_table(conn, ldraw_root, log=print) -> dict:
    """Fill ``part_dims`` for every Rebrickable part with an LDraw mapping."""
    lib = LDrawLibrary(ldraw_root)
    conn.executescript(DIMS_SCHEMA)
    conn.execute("DELETE FROM part_dims")
    # Rebrickable part → LDraw id (part_mappings, system 'LD')
    rows = conn.execute(
        "SELECT part_num, ext_id FROM part_external WHERE system='LD'"
    ).fetchall()
    by_ldraw: dict[str, str] = {}
    for part_num, ld in rows:
        by_ldraw.setdefault(ld, part_num)
    ok = 0
    missing = 0
    for ld, part_num in by_ldraw.items():
        d = lib.dims(ld + ".dat") if not ld.lower().endswith(".dat") else lib.dims(ld)
        if d is None:
            missing += 1
            continue
        conn.execute(
            "INSERT OR REPLACE INTO part_dims(part_num, ldraw_id, length_studs, width_studs, height_plates, aspect)"
            " VALUES (?,?,?,?,?,?)",
            (part_num, ld, d["length_studs"], d["width_studs"], d["height_plates"], d["aspect"]),
        )
        ok += 1
    conn.commit()
    log(f"  part_dims: {ok} parts from {len(by_ldraw)} LDraw ids ({missing} without geometry)")
    return {"ok": ok, "missing": missing}
