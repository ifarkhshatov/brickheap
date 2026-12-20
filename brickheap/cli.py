"""Command line interface: ``python -m brickheap`` / ``brickheap``."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

from . import __version__
from . import catalog
from .inventory import load_inventory_file, resolve_inventory, write_inventory_json
from .matcher import SORTS, inventory_summary, match


def default_home() -> Path:
    env = os.environ.get("BRICKHEAP_HOME")
    return Path(env) if env else Path.home() / ".cache" / "brickheap"


def db_path(args) -> Path:
    return Path(args.db) if getattr(args, "db", None) else default_home() / "brickheap.sqlite"


def raw_dir(args) -> Path:
    return Path(args.raw) if getattr(args, "raw", None) else default_home() / "raw"


def open_db(path: Path) -> sqlite3.Connection:
    if not path.exists():
        sys.exit(
            f"catalog not found: {path}\n"
            "Run:  brickheap catalog update"
        )
    conn = sqlite3.connect(path)
    try:
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.OperationalError:
        row = None
    if row is None or row[0] != str(catalog.SCHEMA_VERSION):
        sys.exit(
            f"catalog at {path} has an incompatible schema ({row and row[0]} != {catalog.SCHEMA_VERSION}).\n"
            "Run:  brickheap catalog update --force"
        )
    return conn


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------

def _clip(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "…"


def _print_table(results, show_missing: int = 0, out=print) -> None:
    """Print results grouped by missing count (0, 1, 2 ...), easiest first."""
    if not results:
        out("  No builds matched. Try --max-missing / --min-coverage or scan more parts.")
        return
    groups: dict[int, list] = {}
    for r in results:
        groups.setdefault(r.missing, []).append(r)

    for missing in sorted(groups):
        items = groups[missing]
        if missing == 0:
            head = f"missing 0 — ready to build"
        elif missing == 1:
            head = "missing 1 piece"
        elif missing < 5:
            head = f"missing {missing} pieces"
        else:
            head = f"missing {missing} pieces"
        out("")
        out(f"── {head} — {len(items)} variant(s), easy → hard " + "─" * 12)
        out(f"  {'#':>3}  {'SET':<12} {'YEAR':<5} {'PIECES':>6} {'MATCH':>5} {'COVER':>6}  NAME")
        for i, r in enumerate(items, 1):
            out(
                f"  {i:>3}  {_clip(r.set_num, 12):<12} {str(r.year or ''):<5} {r.parts_required:>6} "
                f"{r.matched:>5} {r.coverage * 100:>5.0f}%  {_clip(r.name, 46)}"
            )
        if show_missing:
            for r in items[:show_missing]:
                if not r.missing_parts:
                    continue
                lacks = ", ".join(
                    f"{m.qty}× {m.name} ({m.color})" for m in r.missing_parts[:8]
                )
                more = "" if len(r.missing_parts) <= 8 else f" … +{len(r.missing_parts) - 8} more"
                out(f"      {r.set_num}: missing {lacks}{more}")


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_catalog_update(args) -> int:
    raw = raw_dir(args)
    db = db_path(args)
    print(f"Downloading Rebrickable CSV dumps → {raw}")
    catalog.download(raw, force=args.force)
    print(f"Building catalog → {db}")
    stats = catalog.build_db(raw, db)
    # if the LDraw library is present, (re)build the deterministic part dims too
    ldraw_root = default_home() / "ldraw" / "ldraw"
    if ldraw_root.exists():
        from . import ldraw as ldraw_mod
        conn = sqlite3.connect(db)
        try:
            ldraw_mod.build_dims_table(conn, ldraw_root, log=print)
        finally:
            conn.close()
    print(f"OK: {stats['builds']} builds, {stats['build_parts']} part rows, {stats['parts']} parts")
    return 0


def cmd_builds(args) -> int:
    conn = open_db(db_path(args))
    try:
        items = load_inventory_file(args.inventory)
    except (OSError, ValueError) as exc:
        sys.exit(f"cannot read inventory {args.inventory}: {exc}")
    inv, warnings = resolve_inventory(conn, items)
    for w in warnings[:20]:
        print(f"warning: {w}", file=sys.stderr)
    if len(warnings) > 20:
        print(f"warning: … and {len(warnings) - 20} more", file=sys.stderr)

    summary = inventory_summary(conn, inv)
    results = match(
        conn, inv,
        limit=args.limit, max_missing=args.max_missing, min_coverage=args.min_coverage,
        min_pieces=args.min_pieces, include_minifigs=args.include_minifigs, sort=args.sort,
    )
    if args.json:
        print(json.dumps({
            "inventory": summary,
            "builds": [r.as_dict() for r in results],
        }, ensure_ascii=False, indent=1))
        return 0
    print(
        f"Inventory: {summary['pieces']} pcs · {summary['distinct_parts']} distinct parts · "
        f"{summary['distinct_colors']} colors"
    )
    _print_table(results, show_missing=args.show_missing)
    return 0


def _set_inventory_rows(conn, set_num: str):
    rows = conn.execute(
        "SELECT bp.part_num, p.name, bp.color_id, c.name, bp.qty "
        "FROM build_parts bp "
        "LEFT JOIN parts p ON p.part_num = bp.part_num "
        "LEFT JOIN colors c ON c.id = bp.color_id "
        "WHERE bp.set_num = ? ORDER BY bp.qty DESC, bp.part_num",
        (set_num,),
    ).fetchall()
    return [(r[0], r[1] or r[0], r[2], r[3] or str(r[2]), r[4]) for r in rows]


def cmd_inventory_from_set(args) -> int:
    conn = open_db(db_path(args))
    row = conn.execute(
        "SELECT name FROM builds WHERE set_num = ?", (args.set_num,)
    ).fetchone()
    if row is None:
        sys.exit(f"set not found: {args.set_num}")
    rows = _set_inventory_rows(conn, args.set_num)
    items = [
        {"part_num": p, "color_id": cid, "color": cname, "qty": q}
        for p, _pname, cid, cname, q in rows
    ]
    text = write_inventory_json(items, args.out)
    if not args.out:
        print(text)
    else:
        print(f"wrote {len(items)} part lines → {args.out}")
    return 0


def cmd_show(args) -> int:
    conn = open_db(db_path(args))
    row = conn.execute(
        "SELECT set_num, name, year, theme, num_parts, parts_required, parts_distinct, minifigs, img_url "
        "FROM builds WHERE set_num = ?", (args.set_num,)
    ).fetchone()
    if row is None:
        sys.exit(f"set not found: {args.set_num}")
    print(f"{row[0]}  {row[1]}")
    print(f"  year: {row[2]} · theme: {row[3]} · declared pieces: {row[4]}")
    print(f"  required parts: {row[5]} ({row[6]} distinct) · minifigs: {row[7]}")
    print(f"  image: {row[8]}")
    print(f"  inventory ({args.parts} shown):")
    for p, pname, cid, cname, q in _set_inventory_rows(conn, args.set_num)[: args.parts]:
        print(f"    {q:>3}×  {p:<12} {cname:<22} {pname}")
    return 0


def cmd_demo(args) -> int:
    conn = open_db(db_path(args))
    row = conn.execute(
        "SELECT set_num, name, parts_required FROM builds "
        "WHERE minifigs = 0 AND parts_required BETWEEN 80 AND 160 "
        "ORDER BY parts_required, set_num LIMIT 1"
    ).fetchone()
    if row is None:
        sys.exit("catalog has no suitable demo set")
    target, name, required = row
    rows = _set_inventory_rows(conn, target)
    inv = {(p, cid): q for p, _pn, cid, _cn, q in rows}
    # drop one piece of the most numerous part → target now misses exactly 1 piece
    drop_part, drop_color = max(((p, cid) for p, _pn, cid, _cn, q in rows), key=lambda k: (inv[k], k))
    inv[ (drop_part, drop_color) ] -= 1
    if inv[(drop_part, drop_color)] == 0:
        del inv[(drop_part, drop_color)]

    print(f"Demo set: {target} — {name} ({required} pcs). Simulated pile = its inventory minus 1 piece.")
    print("(1) full inventory (no drop):")
    full = {(p, cid): q for p, _pn, cid, _cn, q in rows}
    res_full = match(conn, full, limit=5, max_missing=0, min_coverage=1.0)
    ok_full = bool(res_full) and res_full[0].set_num == target
    _print_table(res_full)
    print(f"    → check: target is #1 with missing 0: {'PASS' if ok_full else 'FAIL'}")

    print("")
    print("(2) one piece missing:")
    res = match(conn, inv, limit=10, max_missing=1, min_coverage=0.9)
    _print_table(res, show_missing=3)
    rank = next((i for i, r in enumerate(res, 1) if r.set_num == target), None)
    print(f"    → check: target found with missing 1: {'PASS (rank %d)' % rank if rank else 'FAIL'}")
    return 0 if ok_full and rank else 1


def cmd_scan(args) -> int:
    conn = open_db(db_path(args))
    model = args.model or os.environ.get("BRICKHEAP_MODEL") or str(
        default_home() / "models" / "brick-det.onnx")
    if not Path(model).exists():
        sys.exit(
            f"detector model not found: {model}\n"
            "Put a single-class YOLO ONNX detector ('brick') there, or pass --model PATH,\n"
            "or set BRICKHEAP_MODEL. See README → 'Scan a photo'."
        )
    try:
        from .detector import Detector
        from .scan import scan_photo
    except ImportError as exc:  # numpy / pillow / onnxruntime missing
        sys.exit(
            f"scan needs extra packages ({exc}). Install:  pip install 'brickheap[scan]'"
        )

    detector = Detector(model, conf=args.conf, iou=args.iou)
    client = None
    if not args.no_identify:
        from .identify import BrickognizeClient
        client = BrickognizeClient(workers=args.workers)

    result = scan_photo(
        conn, args.photo, detector, client=client, min_id_score=args.min_id_score,
        colors=not args.no_color, workers=args.workers,
        multipass=args.multi, tiles=args.tiles, rounds=args.rounds,
        masks=not args.no_masks, sam_checkpoint=args.sam, mask_paint=args.mask_paint, log=print,
    )

    if args.out:
        Path(args.out).write_text(
            json.dumps(result.as_dict(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"scan report → {args.out}")

    inv = result.inventory
    summary = inventory_summary(conn, inv)

    if args.json:
        results = match(
            conn, inv, limit=args.limit, max_missing=args.max_missing,
            min_coverage=args.min_coverage, min_pieces=args.min_pieces,
            include_minifigs=args.include_minifigs, sort=args.sort,
            ignore_colors=args.no_color,
        )
        print(json.dumps({"scan": result.as_dict(), "builds": [r.as_dict() for r in results]},
                         ensure_ascii=False, indent=1))
        return 0

    print(f"Photo: {result.photo} ({result.width}×{result.height})")
    print(f"Detected {result.detected} pieces · identified {result.identified}")
    print()
    print(f"  {'#':>3}  {'V':>2}  {'BOX (x1,y1→x2,y2)':<24} {'PART':<11} {'NAME':<32} {'ID':>5}  COLOR")
    for it in result.items[: args.show_items]:
        box = f"{it.box[0]:.0f},{it.box[1]:.0f}→{it.box[2]:.0f},{it.box[3]:.0f}"
        score = f"{it.id_score:.2f}" if it.id_score is not None else "  - "
        if it.color:
            col = f"{it.color} (ΔE {it.color_delta:.0f})"
        elif it.status == "review":
            col = "—  " + (it.reason or "review")
        else:
            col = ""
        print(f"  {it.index:>3}  {it.votes:>2}  {box:<24} {_clip(it.part_num or '?', 11):<11} "
              f"{_clip(it.name or '?', 32):<32} {score:>5}  {col}")
    if len(result.items) > args.show_items:
        print(f"  … {len(result.items) - args.show_items} more items (see --out / --show-items)")
    review = result.review_items
    if review:
        print(f"  needs review: {len(review)} — " +
              "; ".join(f"#{it.index}: {it.reason}" for it in review[:4]))
    print()
    if args.no_color:
        print(f"Inventory: {summary['pieces']} pcs · {summary['distinct_parts']} distinct parts "
              f"(colour ignored)")
    else:
        print(f"Inventory: {summary['pieces']} pcs · {summary['distinct_parts']} distinct parts · "
              f"{summary['distinct_colors']} colors")
    if args.no_builds:
        return 0
    results = match(
        conn, inv, limit=args.limit, max_missing=args.max_missing,
        min_coverage=args.min_coverage, min_pieces=args.min_pieces,
        include_minifigs=args.include_minifigs, sort=args.sort,
        ignore_colors=args.no_color,
    )
    _print_table(results, show_missing=args.show_missing)
    return 0


def cmd_dims(args) -> int:
    """Build the part_dims table from the LDraw parts library."""
    import urllib.request
    import zipfile

    from . import ldraw as ldraw_mod

    home = default_home()
    root = Path(args.ldraw) if args.ldraw else home / "ldraw" / "ldraw"
    if args.fetch or not root.exists():
        zip_path = home / "ldraw" / "complete.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if args.fetch or not zip_path.exists():
            print("downloading LDraw complete.zip (~137 MB) ...")
            urllib.request.urlretrieve("https://library.ldraw.org/library/updates/complete.zip", zip_path)
        print("extracting ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(zip_path.parent)
        if not root.exists() and (zip_path.parent / "ldraw").exists():
            root = zip_path.parent / "ldraw"
    conn = open_db(db_path(args))
    stats = ldraw_mod.build_dims_table(conn, root, log=print)
    print(f"OK: part_dims = {stats['ok']} parts")
    return 0


def cmd_draw(args) -> int:
    scan = json.loads(Path(args.scan).read_text(encoding="utf-8"))
    from .viz import draw_scan
    out = draw_scan(args.photo, scan, args.out, size=args.size or None,
                    alpha=args.alpha, only_ok=args.only_ok)
    print(f"wrote {out}")
    return 0


# --------------------------------------------------------------------------
# argument parser
# --------------------------------------------------------------------------

def add_build_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--limit", "-n", type=int, default=25, help="max builds to show (default 25)")
    parser.add_argument("--max-missing", type=int, default=5, help="max missing pieces (default 5)")
    parser.add_argument("--min-coverage", type=float, default=0.6,
                        help="min share of the build's parts you must already have (default 0.6)")
    parser.add_argument("--min-pieces", type=int, default=0,
                        help="skip builds smaller than N pieces (e.g. 20 to hide 1-piece promo sets)")
    parser.add_argument("--sort", choices=SORTS, default="missing",
                        help="missing = fewest missing first, easiest first (default); "
                             "matched = also maximise used found parts; coverage; easy")
    parser.add_argument("--include-minifigs", action="store_true",
                        help="also suggest sets that require minifigures (off by default)")
    parser.add_argument("--show-missing", type=int, default=2, metavar="N",
                        help="after each group print missing-parts list for first N builds (0 = off)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="brickheap",
        description="LEGO pile → inventory → what you can build (MIT, open source).",
    )
    p.add_argument("--version", action="version", version=f"brickheap {__version__}")
    p.add_argument("--db", help="path to the SQLite catalog (default: $BRICKHEAP_HOME/brickheap.sqlite)")
    p.add_argument("--raw", help="directory with Rebrickable CSV dumps (default: $BRICKHEAP_HOME/raw)")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("catalog", help="catalog management")
    csub = c.add_subparsers(dest="catalog_command", required=True)
    cu = csub.add_parser("update", help="download Rebrickable CSV dumps and build the SQLite catalog")
    cu.add_argument("--force", action="store_true", help="re-download CSV files even if present")
    cu.set_defaults(func=cmd_catalog_update)

    b = sub.add_parser("builds", help="what can I build with this inventory?")
    b.add_argument("--inventory", "-i", required=True, help="inventory JSON/CSV file")
    add_build_options(b)
    b.add_argument("--json", action="store_true", help="machine-readable output")
    b.set_defaults(func=cmd_builds)

    sc = sub.add_parser("scan", help="photo of a pile → detected parts → inventory → builds")
    sc.add_argument("photo", help="photo file (jpg/png, original quality is better)")
    sc.add_argument("--model", help="YOLO ONNX detector (default: $BRICKHEAP_MODEL or "
                                    "$BRICKHEAP_HOME/models/brick-det.onnx)")
    sc.add_argument("--conf", type=float, default=0.25, help="detector confidence threshold (default 0.25)")
    sc.add_argument("--iou", type=float, default=0.45, help="detector NMS IoU threshold (default 0.45)")
    sc.add_argument("--workers", type=int, default=4, help="parallel identification requests (default 4)")
    sc.add_argument("--min-id-score", type=float, default=0.30, dest="min_id_score",
                    help="min Brickognize confidence to accept a part (default 0.30)")
    sc.add_argument("--multi", action="store_true",
                    help="multi-pass detection: paint-out rounds × 4 rotations, consensus merge "
                         "(slower, finds more pieces)")
    sc.add_argument("--tiles", type=int, default=1,
                    help="split the photo into N×N tiles for detection (2 = better for dense piles)")
    sc.add_argument("--rounds", type=int, default=6,
                    help="max paint-out rounds per view in --multi mode (default 6)")
    sc.add_argument("--no-identify", action="store_true",
                    help="detect only (no API calls): shows boxes, inventory will be empty")
    sc.add_argument("--no-color", action="store_true",
                    help="ignore colours: shape-only matching (a red 2x4 counts as any 2x4)")
    sc.add_argument("--no-masks", action="store_true",
                    help="skip per-piece silhouette masks (GrabCut) — faster, boxes only")
    sc.add_argument("--sam", metavar="CHECKPOINT",
                    help="MobileSAM checkpoint (.pt, ~39 MB) → silhouette masks via SAM box prompts "
                         "instead of GrabCut (needs the optional mobile_sam package; Apache-2.0)")
    sc.add_argument("--mask-paint", action="store_true", dest="mask_paint",
                    help="with --multi + --sam: paint out each detected piece's SAM mask instead of "
                         "its whole box, so neighbours that shared a box stay visible")
    sc.add_argument("--no-builds", action="store_true", help="stop after the inventory (no build suggestions)")
    sc.add_argument("--out", metavar="FILE", help="write the full scan report JSON")
    sc.add_argument("--show-items", type=int, default=40, dest="show_items",
                    help="how many detected items to print (default 40)")
    add_build_options(sc)
    sc.add_argument("--json", action="store_true", help="machine-readable output (scan + builds)")
    sc.set_defaults(func=cmd_scan)

    inv = sub.add_parser("inventory", help="inventory helpers")
    isub = inv.add_subparsers(dest="inventory_command", required=True)
    ifs = isub.add_parser("from-set", help="write an inventory JSON for a set (for demos/tests)")
    ifs.add_argument("set_num")
    ifs.add_argument("-o", "--out", help="output file (default: stdout)")
    ifs.set_defaults(func=cmd_inventory_from_set)

    s = sub.add_parser("show", help="show a set and its inventory")
    s.add_argument("set_num")
    s.add_argument("--parts", type=int, default=15, help="how many inventory lines to print")
    s.set_defaults(func=cmd_show)

    d = sub.add_parser("demo", help="self-check: a set's inventory must find the set itself")
    d.set_defaults(func=cmd_demo)

    dm = sub.add_parser("dims", help="build part_dims (LDraw bounding boxes → exact stud proportions)")
    dm.add_argument("--ldraw", help="LDraw library dir (contains parts/ and p/); "
                                    "default: $BRICKHEAP_HOME/ldraw/ldraw")
    dm.add_argument("--fetch", action="store_true",
                    help="download + extract LDraw complete.zip (~137 MB) first")
    dm.set_defaults(func=cmd_dims)

    dr = sub.add_parser("draw", help="draw a scan report on the photo (silhouettes + ids)")
    dr.add_argument("scan", help="scan report JSON (brickheap scan --out scan.json)")
    dr.add_argument("photo", help="original photo")
    dr.add_argument("-o", "--out", required=True, help="output image (jpg)")
    dr.add_argument("--size", type=int, default=1800, help="max side of the preview (0 = original)")
    dr.add_argument("--alpha", type=int, default=70, help="fill opacity 0..255 (default 70)")
    dr.add_argument("--only-ok", action="store_true", dest="only_ok",
                    help="draw only identified pieces")
    dr.set_defaults(func=cmd_draw)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
