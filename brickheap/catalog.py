"""Rebrickable catalog: download CSV dumps and build a local SQLite database.

Data source: https://rebrickable.com/downloads/ (free, attribution required:
"LEGO data from Rebrickable"). Nothing is bundled in this repository — the
user downloads the dump at runtime.

What we precompute here is a "build" view: for every official set, the full
multiset of required parts (spares dropped, nested sets expanded, alternate
moulds folded onto one canonical part number).
"""

from __future__ import annotations

import csv
import gzip
import shutil
import sqlite3
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

CDN = "https://cdn.rebrickable.com/media/downloads/"
CSV_FILES = (
    "themes",
    "colors",
    "parts",
    "part_categories",
    "sets",
    "inventories",
    "inventory_parts",
    "inventory_sets",
    "inventory_minifigs",
    "part_relationships",
    "part_mappings",
)

SCHEMA_VERSION = 1

# Relationship types that mean "physically interchangeable for building":
#   A = alternate, M = mould variant.
# P (print), T (pattern), B (sub-part), R (pair) are NOT aliases.
ALIAS_REL_TYPES = ("A", "M")

SCHEMA = """
CREATE TABLE meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE themes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    parent_id INTEGER
);

CREATE TABLE colors (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    rgb TEXT,
    is_trans INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE parts (
    part_num TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    cat_id INTEGER,
    category TEXT,
    material TEXT
);

CREATE TABLE part_aliases (
    part_num TEXT PRIMARY KEY,
    canon TEXT NOT NULL
);

CREATE TABLE part_external (
    part_num TEXT NOT NULL,
    system TEXT NOT NULL,
    ext_id TEXT NOT NULL
);
CREATE INDEX idx_part_external ON part_external(system, ext_id);

CREATE TABLE builds (
    set_num TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    year INTEGER,
    theme TEXT,
    num_parts INTEGER,        -- as declared by Rebrickable (includes minifig parts)
    parts_required INTEGER,   -- sum of qty of regular, non-spare parts (nested sets expanded)
    parts_distinct INTEGER,
    minifigs INTEGER NOT NULL DEFAULT 0,
    img_url TEXT
);
CREATE INDEX idx_builds_required ON builds(parts_required);

CREATE TABLE build_parts (
    set_num TEXT NOT NULL,
    part_num TEXT NOT NULL,
    color_id INTEGER NOT NULL,
    qty INTEGER NOT NULL,
    PRIMARY KEY (set_num, part_num, color_id)
) WITHOUT ROWID;
CREATE INDEX idx_build_parts_part ON build_parts(part_num);
"""


def _rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        yield from csv.DictReader(fh)


def download(raw_dir, force: bool = False, log=print) -> Path:
    """Fetch the Rebrickable CSV dumps into ``raw_dir`` (skips existing files)."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    for name in CSV_FILES:
        dest = raw / f"{name}.csv.gz"
        if dest.exists() and dest.stat().st_size > 1000 and not force:
            continue
        log(f"  downloading {name}.csv.gz ...")
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(
            CDN + f"{name}.csv.gz",
            headers={"User-Agent": "brickheap/0.1 (+https://github.com/ifarkhshatov/brickheap)"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(dest)
    return raw


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        root = x
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(x, x) != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        self.add(a)
        self.add(b)
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _theme_paths(themes: dict[int, tuple[str, int | None]]) -> dict[int, str]:
    cache: dict[int, str] = {}

    def path(tid: int, depth: int = 0) -> str:
        if tid in cache:
            return cache[tid]
        name, parent = themes.get(tid, (str(tid), None))
        if parent and parent in themes and depth < 4:
            cache[tid] = f"{path(parent, depth + 1)} / {name}"
        else:
            cache[tid] = name
        return cache[tid]

    for tid in themes:
        path(tid)
    return cache


def build_db(raw_dir, db_path, log=print) -> dict:
    """Build the SQLite catalog from the CSV dumps in ``raw_dir``.

    Returns a dict of stats. The database is written atomically (temp file →
    rename), so an interrupted build never leaves a half-written catalog.
    """
    t0 = time.time()
    raw = Path(raw_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    conn.executescript(SCHEMA)

    # ---- themes & colors -------------------------------------------------
    themes = {}
    for r in _rows(raw / "themes.csv.gz"):
        themes[int(r["id"])] = (r["name"], int(r["parent_id"]) if r["parent_id"] else None)
    theme_paths = _theme_paths(themes)
    conn.executemany(
        "INSERT INTO themes(id, name, parent_id) VALUES (?,?,?)",
        [(tid, name, parent) for tid, (name, parent) in themes.items()],
    )

    colors = {}
    for r in _rows(raw / "colors.csv.gz"):
        colors[int(r["id"])] = r["name"]
        conn.execute(
            "INSERT INTO colors(id, name, rgb, is_trans) VALUES (?,?,?,?)",
            (int(r["id"]), r["name"], r["rgb"], int(r["is_trans"] == "True")),
        )

    categories = {r["id"]: r["name"] for r in _rows(raw / "part_categories.csv.gz")}

    # ---- parts -----------------------------------------------------------
    parts: dict[str, str] = {}
    part_rows = []
    for r in _rows(raw / "parts.csv.gz"):
        parts[r["part_num"]] = r["name"]
        part_rows.append(
            (r["part_num"], r["name"], int(r["part_cat_id"]) if r["part_cat_id"] else None,
             categories.get(r["part_cat_id"]), r.get("part_material"))
        )
    conn.executemany("INSERT INTO parts(part_num, name, cat_id, category, material) VALUES (?,?,?,?,?)", part_rows)
    log(f"  parts: {len(part_rows)}")

    # ---- sets ------------------------------------------------------------
    sets: dict[str, dict] = {}
    for r in _rows(raw / "sets.csv.gz"):
        sets[r["set_num"]] = {
            "name": r["name"],
            "year": int(r["year"]) if r["year"] else None,
            "theme_id": int(r["theme_id"]) if r["theme_id"] else None,
            "num_parts": int(r["num_parts"]) if r["num_parts"] else 0,
            "img_url": r["img_url"],
        }
    log(f"  sets: {len(sets)}")

    # ---- inventories: pick the latest version of each set's inventory ---
    inv_by_set: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for r in _rows(raw / "inventories.csv.gz"):
        if r["set_num"] in sets:  # skips minifig inventories ("fig-...")
            inv_by_set[r["set_num"]].append((int(r["version"]), r["id"]))
    chosen = {sn: max(versions)[1] for sn, versions in inv_by_set.items()}
    chosen_ids = set(chosen.values())

    # ---- inventory rows ----------------------------------------------------
    ip: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    usage: dict[str, int] = defaultdict(int)  # how often a part is used, to pick the canonical id
    for r in _rows(raw / "inventory_parts.csv.gz"):
        if r["inventory_id"] not in chosen_ids:
            continue
        if r["is_spare"] == "True":
            continue
        qty = int(r["quantity"])
        if qty <= 0:
            continue
        ip[r["inventory_id"]].append((r["part_num"], int(r["color_id"]), qty))
        usage[r["part_num"]] += qty
    log(f"  inventory rows (non-spare, chosen inventories): {sum(len(v) for v in ip.values())}")

    iset: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for r in _rows(raw / "inventory_sets.csv.gz"):
        if r["inventory_id"] in chosen_ids:
            iset[r["inventory_id"]].append((r["set_num"], int(r["quantity"])))
    ifig: dict[str, int] = defaultdict(int)
    for r in _rows(raw / "inventory_minifigs.csv.gz"):
        if r["inventory_id"] in chosen_ids:
            ifig[r["inventory_id"]] += int(r["quantity"])

    # ---- aliases: alternate / mould variants → one canonical part --------
    uf = _UnionFind()
    for r in _rows(raw / "part_relationships.csv.gz"):
        if r["rel_type"] in ALIAS_REL_TYPES:
            uf.union(r["child_part_num"], r["parent_part_num"])
    groups: dict[str, list[str]] = defaultdict(list)
    for p in uf.parent:
        groups[uf.find(p)].append(p)

    def canon_order(p: str):
        return (-usage.get(p, 0), len(p), p)

    alias_map: dict[str, str] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        canon = min(members, key=canon_order)
        for m in members:
            if m != canon:
                alias_map[m] = canon
    conn.executemany("INSERT INTO part_aliases(part_num, canon) VALUES (?,?)", list(alias_map.items()))
    log(f"  alias groups: {sum(1 for g in groups.values() if len(g) > 1)}, aliased part ids: {len(alias_map)}")

    # ---- part_mappings (BrickLink / LEGO / BrickOwl / LDraw ids) ---------
    ext_rows = []
    for r in _rows(raw / "part_mappings.csv.gz"):
        ext_rows.append((r["part_num"], r["ext_system"], r["ext_id"]))
    conn.executemany("INSERT INTO part_external(part_num, system, ext_id) VALUES (?,?,?)", ext_rows)
    log(f"  external part mappings: {len(ext_rows)}")

    # ---- expand each set into its flat part multiset ---------------------
    nested_children = {child for rows in iset.values() for child, _ in rows}
    cache: dict[str, tuple[dict[tuple[str, int], int], int]] = {}

    def expand(set_num: str, seen: frozenset[str] = frozenset()):
        if set_num in cache:
            return cache[set_num]
        inv = chosen.get(set_num)
        if inv is None:
            return {}, 0
        acc: dict[tuple[str, int], int] = defaultdict(int)
        for p, c, q in ip.get(inv, ()):
            acc[(p, c)] += q
        figs = ifig.get(inv, 0)
        for child, mult in iset.get(inv, ()):
            if child == set_num or child in seen:
                continue
            child_parts, child_figs = expand(child, seen | {set_num})
            for key, q in child_parts.items():
                acc[key] += q * mult
            figs += child_figs * mult
        result = (dict(acc), figs)
        if set_num in nested_children:
            cache[set_num] = result
        return result

    build_rows = []
    part_rows_db = []
    for n, (sn, meta) in enumerate(sets.items(), 1):
        acc, figs = expand(sn)
        if not acc:
            continue
        # fold aliases onto canonical part numbers and merge duplicates
        folded: dict[tuple[str, int], int] = defaultdict(int)
        for (p, c), q in acc.items():
            folded[(alias_map.get(p, p), c)] += q
        required = sum(folded.values())
        build_rows.append(
            (sn, meta["name"], meta["year"], theme_paths.get(meta["theme_id"]),
             meta["num_parts"], required, len(folded), figs, meta["img_url"])
        )
        for (p, c), q in folded.items():
            part_rows_db.append((sn, p, c, q))
        if n % 5000 == 0:
            log(f"  expanded {n}/{len(sets)} sets ...")

    conn.executemany(
        "INSERT INTO builds(set_num, name, year, theme, num_parts, parts_required, parts_distinct, minifigs, img_url)"
        " VALUES (?,?,?,?,?,?,?,?,?)",
        build_rows,
    )
    log(f"  builds: {len(build_rows)} ({len(part_rows_db)} part rows)")

    batch = 50_000
    for i in range(0, len(part_rows_db), batch):
        conn.executemany(
            "INSERT INTO build_parts(set_num, part_num, color_id, qty) VALUES (?,?,?,?)",
            part_rows_db[i:i + batch],
        )
    conn.executemany(
        "INSERT INTO meta(key, value) VALUES (?,?)",
        [
            ("schema_version", str(SCHEMA_VERSION)),
            ("built_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
            ("source", "https://rebrickable.com/downloads/"),
            ("builds", str(len(build_rows))),
            ("build_parts", str(len(part_rows_db))),
        ],
    )
    conn.commit()
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()

    tmp_path.replace(db_path)
    stats = {
        "db": str(db_path),
        "builds": len(build_rows),
        "build_parts": len(part_rows_db),
        "parts": len(part_rows),
        "seconds": round(time.time() - t0, 1),
    }
    log(f"  done in {stats['seconds']} s → {db_path} ({db_path.stat().st_size / 1e6:.0f} MB)")
    return stats
