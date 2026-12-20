"""Inventory files: parsing and resolution against the catalog.

An inventory is a multiset of parts: how many pieces of each (part, colour)
you have. Two input shapes are accepted:

* JSON — ``{"parts": [{"part_num": "3001", "color": "Red", "qty": 2}, ...]}``
  (a bare list also works; keys ``part``/``color_id``/``color_name``/
  ``quantity``/``count`` are accepted as aliases).
* CSV — header ``part_num,color,qty`` (``part,color,quantity`` also works) or
  headerless rows ``3001,Red,2``.

Colours may be given by Rebrickable id (``4``) or by name (``Red``,
case-insensitive). Parts may be Rebrickable part numbers, BrickLink ids
(``"ext": "bl"`` on an item, or ``bl:3001``), or known alias ids.
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path


def load_inventory_file(path) -> list[dict]:
    """Read an inventory file (JSON or CSV) into a list of raw item dicts."""
    text = Path(path).read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(text)
        if isinstance(data, dict):
            items = data.get("parts", data.get("inventory", data.get("items", [])))
        else:
            items = data
        if not isinstance(items, list):
            raise ValueError("inventory JSON must contain a list of parts")
        return items
    # CSV
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(cell.strip() for cell in r)]
    if not rows:
        return []
    first = [c.strip().lower() for c in rows[0]]
    if "part_num" in first or "part" in first:
        header, body = first, rows[1:]
        p_i = first.index("part_num") if "part_num" in first else first.index("part")
        c_i = next((i for i, h in enumerate(first) if h in ("color", "color_id", "color_name")), None)
        q_i = next((i for i, h in enumerate(first) if h in ("qty", "quantity", "count")), None)
    else:
        p_i, c_i, q_i = 0, 1, 2
        body = rows
    out = []
    for r in body:
        if len(r) <= p_i:
            continue
        item = {"part_num": r[p_i].strip()}
        if c_i is not None and len(r) > c_i and r[c_i].strip() != "":
            item["color"] = r[c_i].strip()
        if q_i is not None and len(r) > q_i and r[q_i].strip() != "":
            item["qty"] = int(float(r[q_i]))
        out.append(item)
    return out


def _item_get(item: dict, *names, default=None):
    for n in names:
        if n in item and item[n] is not None:
            return item[n]
    return default


def bl_to_rebrickable(conn, ext_id: str) -> list[str]:
    """Rebrickable part numbers for a BrickLink id, best candidate first."""
    rows = [r[0] for r in conn.execute(
        "SELECT part_num FROM part_external WHERE system='BL' AND ext_id=?", (str(ext_id),))]
    rows.sort(key=lambda p: (p != ext_id, len(p), p))
    return rows


def resolve_inventory(conn, items: list[dict]):
    """Resolve raw items against the catalog.

    Returns ``(inventory, warnings)`` where inventory is
    ``{(canonical_part_num, color_id): qty}``.
    """
    warnings: list[str] = []

    color_by_name = {name.lower(): cid for cid, name in conn.execute("SELECT id, name FROM colors")}
    color_ids = {cid for cid, _ in conn.execute("SELECT id, name FROM colors")}

    def resolve_color(raw):
        if raw is None or raw == "":
            return None
        if isinstance(raw, int):
            return raw if raw in color_ids else None
        s = str(raw).strip()
        if s.lstrip("-").isdigit():
            cid = int(s)
            return cid if cid in color_ids else None
        return color_by_name.get(s.lower())

    part_exists = {r[0] for r in conn.execute("SELECT part_num FROM parts")}
    aliases = {r[0]: r[1] for r in conn.execute("SELECT part_num, canon FROM part_aliases")}

    def lookup_bl(ext_id: str):
        rows = [r[0] for r in conn.execute(
            "SELECT part_num FROM part_external WHERE system='BL' AND ext_id=?", (ext_id,))]
        rows = [p for p in rows if p in part_exists]
        # prefer the plain part number when several Rebrickable ids share a BrickLink id
        rows.sort(key=lambda p: (p != ext_id, len(p), p))
        return rows

    def resolve_part(raw, ext=None):
        s = str(raw).strip()
        if not s:
            return None
        if ext and str(ext).lower() in ("bl", "bricklink"):
            cands = lookup_bl(s)
            if not cands:
                return None
            if len(cands) > 1:
                warnings.append(f"BrickLink id {s} maps to several Rebrickable parts {cands}; using {cands[0]}")
            return cands[0]
        if s.lower().startswith("bl:"):
            cands = lookup_bl(s[3:])
            return cands[0] if cands else None
        if s in part_exists:
            return s
        # case-insensitive part number
        for p in part_exists:
            if p.lower() == s.lower():
                return p
        cands = lookup_bl(s)
        if cands:
            return cands[0]
        return None

    inv: dict[tuple[str, int], int] = defaultdict(int)
    unknown_parts: dict[str, int] = defaultdict(int)
    unknown_colors: dict[str, int] = defaultdict(int)

    for item in items:
        if not isinstance(item, dict):
            warnings.append(f"skipping malformed item: {item!r}")
            continue
        raw_part = _item_get(item, "part_num", "part", "id")
        raw_color = _item_get(item, "color", "color_id", "color_name")
        qty = _item_get(item, "qty", "quantity", "count", default=1)
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            warnings.append(f"bad quantity {qty!r} for part {raw_part!r}")
            continue
        if qty <= 0:
            continue
        ext = _item_get(item, "ext", "system", "id_system")
        part = resolve_part(raw_part, ext)
        if part is None:
            unknown_parts[str(raw_part)] += qty
            continue
        cid = resolve_color(raw_color)
        if cid is None:
            unknown_colors[str(raw_color)] += qty
            continue
        canon = aliases.get(part, part)
        inv[(canon, cid)] += qty

    for p, q in sorted(unknown_parts.items()):
        warnings.append(f"unknown part skipped: {p} (x{q})")
    for c, q in sorted(unknown_colors.items()):
        warnings.append(f"unknown color skipped: {c!r} (x{q})")

    return dict(inv), warnings


def write_inventory_json(items: list[dict], out=None) -> str:
    """Serialise items (part_num, color_id, color, qty) as a JSON inventory."""
    payload = {"parts": items}
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    return text
