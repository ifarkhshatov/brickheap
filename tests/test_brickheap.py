"""Tests for brickheap: catalog import (tiny CSV fixture) + matcher + CLI."""

from __future__ import annotations

import csv
import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from brickheap import catalog
from brickheap.cli import main as cli_main
from brickheap.inventory import load_inventory_file, resolve_inventory
from brickheap.matcher import match

try:  # optional scan extras: numpy + pillow
    import numpy as _np  # noqa: F401
    import PIL  # noqa: F401
    HAVE_SCAN_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_SCAN_DEPS = False

PARTS = [
    ("3001", "Brick 2 x 4", 11, "Plastic"),
    ("3003", "Brick 2 x 2", 11, "Plastic"),
    ("3005", "Brick 1 x 1", 11, "Plastic"),
    ("3020", "Plate 2 x 4", 12, "Plastic"),
    ("3023", "Plate 1 x 2", 12, "Plastic"),
    ("3024", "Plate 1 x 1", 12, "Plastic"),
    ("A1", "Brick 1 x 2 (old mould)", 11, "Plastic"),
    ("A2", "Brick 1 x 2", 11, "Plastic"),
]
COLORS = [("0", "Black", "05131D", "False"), ("1", "Blue", "0055BF", "False"),
          ("4", "Red", "C91A09", "False"), ("15", "White", "F2F2F2", "False")]
SETS = [
    ("S-1", "Two red bricks", 2020, 1, 2),
    ("S-2", "Red and blue", 2021, 1, 4),
    ("S-3", "Spare brick", 2022, 1, 1),
    ("S-4", "Combo of two S-1", 2023, 1, 4),
    ("S-5", "Minifig set", 2024, 1, 1),
    ("S-6", "Mould set", 2025, 1, 1),
    ("S-7", "Two 1x1 (v2 inventory)", 2026, 1, 2),
]
INVENTORIES = [
    ("1", 1, "S-1"), ("2", 1, "S-2"), ("3", 1, "S-3"), ("4", 1, "S-4"),
    ("5", 1, "S-5"), ("6", 1, "S-6"),
    ("8", 1, "S-7"), ("9", 2, "S-7"),
    ("10", 1, "fig-0001"),
]
INV_PARTS = [
    # inv, part, color, qty, spare
    ("1", "3001", 4, 2, "False"),
    ("2", "3001", 4, 2, "False"), ("2", "3003", 1, 2, "False"),
    ("3", "3001", 4, 1, "False"), ("3", "3001", 4, 1, "True"),
    ("5", "3005", 0, 1, "False"),
    ("6", "A2", 4, 1, "False"),
    ("8", "3005", 15, 1, "False"),
    ("9", "3005", 15, 2, "False"),
    ("10", "3005", 0, 1, "False"),
]


def _write_gz(path: Path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def make_fixture(tmp: Path) -> Path:
    """Write a tiny Rebrickable-shaped dump and build a catalog DB from it."""
    raw = tmp / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    _write_gz(raw / "themes.csv.gz", ["id", "name", "parent_id"], [("1", "Basic", "")])
    _write_gz(raw / "colors.csv.gz", ["id", "name", "rgb", "is_trans"], COLORS)
    _write_gz(raw / "part_categories.csv.gz", ["id", "name"], [("11", "Bricks"), ("12", "Plates")])
    _write_gz(raw / "parts.csv.gz", ["part_num", "name", "part_cat_id", "part_material"], PARTS)
    _write_gz(raw / "part_mappings.csv.gz",
              ["part_num", "ext_system", "ext_id", "is_export_id", "is_import_id"],
              [("3001", "BL", "3001", "True", "True")])
    _write_gz(raw / "part_relationships.csv.gz",
              ["rel_type", "child_part_num", "parent_part_num"],
              [("M", "A1", "A2"), ("P", "3001", "3001pr0001")])
    _write_gz(raw / "sets.csv.gz", ["set_num", "name", "year", "theme_id", "num_parts", "img_url"],
              [(s[0], s[1], str(s[2]), str(s[3]), str(s[4]), "http://img/" + s[0]) for s in SETS])
    _write_gz(raw / "inventories.csv.gz", ["id", "version", "set_num"],
              [tuple(str(x) for x in r) for r in INVENTORIES])
    _write_gz(raw / "inventory_parts.csv.gz",
              ["inventory_id", "part_num", "color_id", "quantity", "is_spare", "img_url"],
              [(a, b, str(c), str(d), e, "") for a, b, c, d, e in INV_PARTS])
    _write_gz(raw / "inventory_sets.csv.gz", ["inventory_id", "set_num", "quantity"],
              [("4", "S-1", "2")])
    _write_gz(raw / "inventory_minifigs.csv.gz", ["inventory_id", "fig_num", "quantity"],
              [("5", "fig-0001", "1")])
    db = tmp / "test.sqlite"
    catalog.build_db(raw, db, log=lambda *_: None)
    return db


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.db = make_fixture(cls.tmp)
        import sqlite3
        cls.conn = sqlite3.connect(cls.db)
        cls.conn.row_factory = sqlite3.Row

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls._tmp.cleanup()

    def build(self, set_num):
        return self.conn.execute("SELECT * FROM builds WHERE set_num=?", (set_num,)).fetchone()


class CatalogImportTests(Base):
    def test_builds_and_counts(self):
        nums = {r[0] for r in self.conn.execute("SELECT set_num FROM builds")}
        self.assertEqual(nums, {"S-1", "S-2", "S-3", "S-4", "S-5", "S-6", "S-7"})

    def test_spare_parts_excluded(self):
        self.assertEqual(self.build("S-3")["parts_required"], 1)

    def test_nested_sets_expanded(self):
        b = self.build("S-4")
        self.assertEqual(b["parts_required"], 4)
        rows = self.conn.execute(
            "SELECT part_num, color_id, qty FROM build_parts WHERE set_num='S-4'").fetchall()
        self.assertEqual([tuple(r) for r in rows], [("3001", 4, 4)])

    def test_latest_inventory_version_chosen(self):
        self.assertEqual(self.build("S-7")["parts_required"], 2)
        rows = self.conn.execute(
            "SELECT color_id, qty FROM build_parts WHERE set_num='S-7'").fetchall()
        self.assertEqual([tuple(r) for r in rows], [(15, 2)])

    def test_minifig_inventory_ignored_and_counted(self):
        self.assertIsNone(self.conn.execute("SELECT 1 FROM builds WHERE set_num='fig-0001'").fetchone())
        self.assertEqual(self.build("S-5")["minifigs"], 1)

    def test_alias_groups(self):
        aliases = dict(self.conn.execute("SELECT part_num, canon FROM part_aliases"))
        self.assertEqual(aliases.get("A1"), "A2")
        self.assertNotIn("A2", aliases)
        # printed variant must NOT be folded
        self.assertNotIn("3001pr0001", aliases)
        # demand of S-6 is stored under the canonical id
        row = self.conn.execute("SELECT part_num FROM build_parts WHERE set_num='S-6'").fetchone()
        self.assertEqual(row[0], "A2")

    def test_external_mapping(self):
        rows = self.conn.execute(
            "SELECT part_num FROM part_external WHERE system='BL' AND ext_id='3001'").fetchall()
        self.assertEqual([r[0] for r in rows], ["3001"])


class MatcherTests(Base):
    def test_exact_inventory_finds_the_set(self):
        inv = {("3001", 4): 4}
        res = match(self.conn, inv, limit=10, max_missing=0, min_coverage=1.0)
        # everything with missing 0 is listed, easiest (smallest) first
        self.assertEqual([r.set_num for r in res], ["S-3", "S-1", "S-4"])
        self.assertTrue(all(r.missing == 0 for r in res))

    def test_missing_one_and_details(self):
        inv = {("3001", 4): 2, ("3003", 1): 1}
        res = match(self.conn, inv, limit=10, max_missing=1, min_coverage=0.6)
        sn = [r.set_num for r in res]
        # missing 0 group comes first (easy → hard): S-3 (1 pc), S-1 (2 pcs)
        self.assertEqual(sn[:2], ["S-3", "S-1"])
        s2 = next(r for r in res if r.set_num == "S-2")
        self.assertEqual(s2.missing, 1)
        self.assertEqual(s2.matched, 3)
        self.assertAlmostEqual(s2.coverage, 0.75)
        self.assertEqual(len(s2.missing_parts), 1)
        m = s2.missing_parts[0]
        self.assertEqual((m.part_num, m.color, m.qty, m.name), ("3003", "Blue", 1, "Brick 2 x 2"))

    def test_missing_counts_order(self):
        # inventory that makes S-2 miss 2 but S-1 fully: with max_missing=2 both appear, 0 before 2
        inv = {("3001", 4): 2}
        res = match(self.conn, inv, limit=10, max_missing=2, min_coverage=0.5)
        misses = [r.missing for r in res]
        self.assertEqual(misses, sorted(misses))
        self.assertEqual([r.set_num for r in res if r.missing == 0], ["S-3", "S-1"])
        s2 = next(r for r in res if r.set_num == "S-2")
        self.assertEqual(s2.missing, 2)
        self.assertEqual(s2.coverage, 0.5)

    def test_coverage_filter(self):
        inv = {("3001", 4): 1}
        strict = match(self.conn, inv, limit=10, max_missing=5, min_coverage=0.6)
        self.assertNotIn("S-2", [r.set_num for r in strict])
        loose = match(self.conn, inv, limit=10, max_missing=5, min_coverage=0.2)
        self.assertIn("S-2", [r.set_num for r in loose])

    def test_colour_flex(self):
        # wrong colour: nothing matches exactly, but the shape is the same
        inv = {("3001", 15): 2}
        res = match(self.conn, inv, limit=10, max_missing=2, min_coverage=0.0)
        s1 = next(r for r in res if r.set_num == "S-1")
        self.assertEqual(s1.missing, 2)
        self.assertEqual(s1.flex_missing, 0)

    def test_minifigs_excluded_by_default(self):
        inv = {("3005", 0): 1}
        default = match(self.conn, inv, limit=10, max_missing=1, min_coverage=0.9)
        self.assertNotIn("S-5", [r.set_num for r in default])
        with_figs = match(self.conn, inv, limit=10, max_missing=1, min_coverage=0.9,
                          include_minifigs=True)
        self.assertIn("S-5", [r.set_num for r in with_figs])
        self.assertEqual(next(r for r in with_figs if r.set_num == "S-5").missing, 0)

    def test_alias_inventory_matches_canonical_demand(self):
        inv, warnings = resolve_inventory(self.conn, [{"part_num": "A1", "color": "Red", "qty": 1}])
        self.assertEqual(inv, {("A2", 4): 1})
        self.assertEqual(warnings, [])
        res = match(self.conn, inv, limit=5, max_missing=0, min_coverage=1.0)
        self.assertEqual(res[0].set_num, "S-6")

    def test_sort_matched_prefers_bigger_use(self):
        inv = {("3001", 4): 2, ("3003", 1): 2}
        by_missing = match(self.conn, inv, limit=10, max_missing=0, min_coverage=1.0, sort="missing")
        by_matched = match(self.conn, inv, limit=10, max_missing=0, min_coverage=1.0, sort="matched")
        self.assertEqual(by_missing[0].set_num, "S-3")   # easiest first
        self.assertEqual(by_matched[0].set_num, "S-2")   # uses the most found pieces

    def test_empty_inventory(self):
        self.assertEqual(match(self.conn, {}, limit=10), [])


class InventoryInputTests(Base):
    def test_colors_by_name_and_id(self):
        inv, warnings = resolve_inventory(self.conn, [
            {"part_num": "3001", "color": "Red", "qty": 2},
            {"part_num": "3003", "color_id": 1, "quantity": 3},
        ])
        self.assertEqual(inv, {("3001", 4): 2, ("3003", 1): 3})
        self.assertEqual(warnings, [])

    def test_unknown_part_and_color_warn(self):
        inv, warnings = resolve_inventory(self.conn, [
            {"part_num": "nope", "color": "Red", "qty": 1},
            {"part_num": "3001", "color": "chartreuse", "qty": 1},
        ])
        self.assertEqual(inv, {})
        self.assertTrue(any("unknown part" in w for w in warnings))
        self.assertTrue(any("unknown color" in w for w in warnings))

    def test_bricklink_external_lookup(self):
        inv, _ = resolve_inventory(self.conn, [{"part_num": "3001", "ext": "bl", "color": "Red", "qty": 1}])
        self.assertEqual(inv, {("3001", 4): 1})

    def test_json_and_csv_loaders(self):
        p_json = self.tmp / "inv.json"
        p_json.write_text(json.dumps({"parts": [{"part_num": "3001", "color": "Red", "qty": 2}]}))
        self.assertEqual(load_inventory_file(p_json),
                         [{"part_num": "3001", "color": "Red", "qty": 2}])
        p_csv = self.tmp / "inv.csv"
        p_csv.write_text("part_num,color,qty\n3001,Red,2\n3003,Blue,1\n")
        self.assertEqual(load_inventory_file(p_csv), [
            {"part_num": "3001", "color": "Red", "qty": 2},
            {"part_num": "3003", "color": "Blue", "qty": 1},
        ])
        p_csv2 = self.tmp / "inv2.csv"
        p_csv2.write_text("3001,Red,2\n")
        self.assertEqual(load_inventory_file(p_csv2), [{"part_num": "3001", "color": "Red", "qty": 2}])


class CliTests(Base):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(list(argv))
        return code, buf.getvalue()

    def test_builds_json(self):
        inv = self.tmp / "inv_cli.json"
        inv.write_text(json.dumps({"parts": [{"part_num": "3001", "color": "Red", "qty": 2}]}))
        code, out = self.run_cli("--db", str(self.db), "builds", "--inventory", str(inv),
                                 "--json", "--max-missing", "1", "--min-coverage", "0.5")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["inventory"]["pieces"], 2)
        self.assertEqual(data["builds"][0]["set_num"], "S-3")

    def test_builds_table(self):
        inv = self.tmp / "inv_cli.csv"
        inv.write_text("part_num,color,qty\n3001,Red,2\n")
        code, out = self.run_cli("--db", str(self.db), "builds", "-i", str(inv))
        self.assertEqual(code, 0)
        self.assertIn("missing 0", out)
        self.assertIn("S-1", out)

    def test_inventory_from_set(self):
        code, out = self.run_cli("--db", str(self.db), "inventory", "from-set", "S-1")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["parts"][0]["part_num"], "3001")
        self.assertEqual(data["parts"][0]["qty"], 2)


@unittest.skipUnless(HAVE_SCAN_DEPS, "scan extras (numpy, pillow) are not installed")
class ScanComponentsTests(Base):
    """Detector decoding, colour lab and colour-agnostic matching (no model, no network)."""

    def test_decode_yolo_output(self):
        import numpy as np
        from brickheap.detector import decode_yolo_output

        raw = np.zeros((1, 5, 6), dtype=np.float32)
        raw[0, :, 0] = [100, 100, 40, 20, 0.90]   # kept: box (80, 90, 120, 110)
        raw[0, :, 1] = [102, 100, 40, 20, 0.80]   # overlaps #0 → suppressed by NMS
        raw[0, :, 2] = [300, 300, 40, 20, 0.70]   # kept: box (280, 290, 320, 310)
        raw[0, :, 3] = [500, 500, 40, 20, 0.20]   # below conf
        dets = decode_yolo_output(raw, imgsz=640, scale=1.0, pad_x=0, pad_y=0,
                                  img_w=640, img_h=640, conf=0.25, iou=0.45)
        self.assertEqual(len(dets), 2)
        self.assertAlmostEqual(dets[0].score, 0.90, places=5)
        for got, want in zip(dets[0].box, (80, 90, 120, 110)):
            self.assertAlmostEqual(got, want, places=3)
        for got, want in zip(dets[1].box, (280, 290, 320, 310)):
            self.assertAlmostEqual(got, want, places=3)

    def test_decode_letterbox_mapping(self):
        import numpy as np
        from brickheap.detector import decode_yolo_output

        raw = np.zeros((1, 5, 6), dtype=np.float32)
        raw[0, :, 0] = [100, 100, 40, 20, 0.9]
        # scale 0.5, pad_x 20, pad_y 0: x=(cx-20±w/2)/0.5, y=(cy±h/2)/0.5
        dets = decode_yolo_output(raw, imgsz=640, scale=0.5, pad_x=20, pad_y=0,
                                  img_w=1280, img_h=640, conf=0.25, iou=0.45)
        self.assertEqual(len(dets), 1)
        for got, want in zip(dets[0].box, (120, 180, 200, 220)):
            self.assertAlmostEqual(got, want, places=3)

    def test_rgb_to_lab(self):
        from brickheap.color import rgb_to_lab
        white = rgb_to_lab((255, 255, 255))
        self.assertAlmostEqual(float(white[0]), 100.0, places=1)
        self.assertAlmostEqual(float(white[1]), 0.0, places=1)
        self.assertAlmostEqual(float(white[2]), 0.0, places=1)
        black = rgb_to_lab((0, 0, 0))
        self.assertAlmostEqual(float(black[0]), 0.0, places=3)

    def test_estimate_color_red(self):
        from PIL import Image
        from brickheap.color import estimate_color, load_palette
        palette = load_palette(self.conn)
        img = Image.new("RGB", (100, 100), (200, 30, 10))
        guess = estimate_color(img, (10, 10, 90, 90), palette)
        self.assertIsNotNone(guess)
        assert guess is not None
        self.assertEqual(guess.name, "Red")
        self.assertLess(guess.delta, 10)

    def test_matcher_ignore_colors(self):
        inv = {("3001", 15): 2}  # two WHITE 2x4 bricks; S-1 needs RED ones
        res = match(self.conn, inv, limit=10, max_missing=0, min_coverage=1.0, ignore_colors=True)
        self.assertEqual([r.set_num for r in res], ["S-3", "S-1"])
        res2 = match(self.conn, inv, limit=10, max_missing=0, min_coverage=1.0)
        self.assertEqual(res2, [])

    def test_matcher_ignore_colors_missing_details(self):
        inv = {("3001", 4): 1}
        res = match(self.conn, inv, limit=10, max_missing=1, min_coverage=0.3, ignore_colors=True)
        s1 = next(r for r in res if r.set_num == "S-1")
        self.assertEqual(s1.missing, 1)
        self.assertEqual(len(s1.missing_parts), 1)
        self.assertEqual((s1.missing_parts[0].part_num, s1.missing_parts[0].qty), ("3001", 1))

    def test_multipart_body(self):
        from brickheap.identify import _multipart
        body, boundary = _multipart("query_image", "crop.png", b"PNGDATA")
        self.assertIn(b'name="query_image"', body)
        self.assertIn(b"PNGDATA", body)
        self.assertIn(boundary.encode(), body)

    def test_scan_report_inventory_is_loadable(self):
        inv_file = self.tmp / "scan_like.json"
        inv_file.write_text(json.dumps({
            "photo": "x.jpg", "detected": 2,
            "inventory": [{"part_num": "3001", "color_id": 4, "color": "Red", "qty": 2}],
        }))
        self.assertEqual(load_inventory_file(inv_file),
                         [{"part_num": "3001", "color_id": 4, "color": "Red", "qty": 2}])


    def test_rotate_unrotate_roundtrip(self):
        import numpy as np
        from PIL import Image
        from brickheap.multipass import rotate_image, unrotate_box
        img = Image.new("RGB", (100, 60), (0, 0, 0))
        for x in range(10, 30):
            for y in range(20, 40):
                img.putpixel((x, y), (255, 255, 255))
        for k in (1, 2, 3):
            rot = rotate_image(img, k)
            arr = np.asarray(rot)[:, :, 0]
            ys, xs = np.where(arr > 128)
            bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            back = unrotate_box(bbox, k, 100, 60)
            for got, want in zip(back, (10, 20, 30, 40)):
                self.assertAlmostEqual(got, want, delta=1.5)

    def test_merge_detections_votes(self):
        from brickheap.detector import Detection
        from brickheap.multipass import merge_detections
        dets = [Detection(box=(10, 10, 50, 40), score=0.9),
                Detection(box=(11, 11, 51, 41), score=0.7),   # same piece, another pass
                Detection(box=(200, 200, 260, 230), score=0.8)]
        merged = merge_detections(dets)
        self.assertEqual(len(merged), 2)
        big = next(d for d in merged if d.box[0] < 100)
        self.assertEqual(big.votes, 2)
        self.assertAlmostEqual(big.score, 0.9)
        for got, want in zip(big.box, (10.4, 10.4, 50.4, 40.4)):
            self.assertAlmostEqual(got, want, delta=0.6)

    def test_paint_boxes_fills_with_ring_colour(self):
        import numpy as np
        from brickheap.multipass import paint_boxes
        arr = np.full((60, 60, 3), 200, dtype=np.uint8)
        arr[20:40, 20:40] = 10  # dark piece on a light background
        n = paint_boxes(arr, [(20, 20, 40, 40)])
        self.assertEqual(n, 1)
        self.assertGreater(int(arr[25:35, 25:35].mean()), 180)

    def test_detect_multipass_fake_detector(self):
        import numpy as np
        from PIL import Image
        from brickheap.multipass import detect_multipass

        class Fake:
            def detect(self, im):
                arr = np.asarray(im.convert("L"))
                ys, xs = np.where(arr < 60)
                if len(xs) == 0:
                    return []
                return [SimpleNamespace(
                    box=(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                    score=0.9, cls=0,
                )]

        img = Image.new("RGB", (200, 120), (220, 220, 220))
        img.paste((10, 10, 10), (20, 30, 60, 50))  # one dark brick
        dets = detect_multipass(Fake(), img, angles=(0, 90, 180, 270), tiles=1, max_rounds=3)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0].votes, 4)  # seen in all four rotations
        for got, want in zip(dets[0].box, (20, 30, 60, 50)):
            self.assertAlmostEqual(got, want, delta=2)


class ShapePriorTests(unittest.TestCase):
    """LDraw bounding boxes → deterministic stud proportions; shape compatibility."""

    def test_ldraw_parser_dims(self):
        from brickheap.ldraw import LDrawLibrary
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "parts").mkdir()
            (root / "p").mkdir()
            (root / "p" / "stud.dat").write_text(
                "0 stud\n" + "".join(f"3 16 0 0 0 {x} {y} {z}\n" for x, y, z in [
                    (10, 4, 10), (-10, 4, 10), (0, 0, 0)]))
            (root / "parts" / "3001.dat").write_text(
                "0 Brick 2 x 4\n"
                # 40 × 24 × 80 LDU box via two quads + a sub-file (stud)
                "4 16 -20 0 -40 20 0 -40 20 0 40 -20 0 40\n"
                "4 16 -20 -24 -40 20 -24 -40 20 -24 40 -20 -24 40\n"
                "1 16 0 -24 0 1 0 0 0 1 0 0 0 1 stud.dat\n")
            lib = LDrawLibrary(root)
            d = lib.dims("3001.dat")
            self.assertIsNotNone(d)
            self.assertAlmostEqual(d["length_studs"], 4.0, places=1)
            self.assertAlmostEqual(d["width_studs"], 2.0, places=1)
            self.assertAlmostEqual(d["height_plates"], 3.0, places=1)  # 24 LDU in this fixture
            self.assertAlmostEqual(d["aspect"], 2.0, places=2)

    def test_compatible(self):
        from brickheap.shape import compatible
        self.assertTrue(compatible(2.0, 2.0))
        self.assertTrue(compatible(1.3, 1.0))
        self.assertFalse(compatible(5.0, 1.0))
        self.assertFalse(compatible(2.0, 1.0))
        self.assertTrue(compatible(1.0, 1.0))

    def test_load_aspects_reliability(self):
        import sqlite3 as _sq
        from brickheap.shape import load_aspects
        conn = _sq.connect(":memory:")
        conn.executescript(
            "CREATE TABLE part_dims(part_num TEXT, ldraw_id TEXT, length_studs REAL,"
            " width_studs REAL, height_plates REAL, aspect REAL);"
            "INSERT INTO part_dims VALUES ('3001','3001',4.0,2.0,3.5,2.0);"
            "INSERT INTO part_dims VALUES ('11477','11477',4.37,1.0,7.91,4.37);"
            "INSERT INTO part_dims VALUES ('60602','60602',9.0,1.0,3.0,9.0);")
        d = load_aspects(conn)
        self.assertTrue(d["3001"]["reliable"])
        self.assertFalse(d["11477"]["reliable"])   # non-half-integer footprint
        self.assertTrue(d["60602"]["reliable"])

    def test_polygon_aspect(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("cv2 not installed")
        from brickheap.shape import polygon_aspect
        # rotated 30° rectangle 80 × 40 → aspect 2.0 regardless of rotation
        import math
        pts = []
        for x, y in [(-40, -20), (40, -20), (40, 20), (-40, 20)]:
            c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
            pts.append([100 + x * c - y * s, 100 + x * s + y * c])
        self.assertAlmostEqual(polygon_aspect(pts), 2.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
