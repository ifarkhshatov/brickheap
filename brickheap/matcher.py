"""The build matcher: given an inventory, what can you build and what is missing?

Scoring for a set with demand D (a multiset of (part, colour) → qty) and
inventory S:

    matched   = Σ_(p,c) min(S[p,c], D[p,c])          # pieces you actually have in the right colour
    missing   = Σ D − matched                        # pieces you must find/buy
    coverage  = matched / Σ D
    flex_missing = Σ D − Σ_p min(S_p, D_p)           # missing if colour did not matter

Ranking (``sort``):
    "missing"  — fewest missing first, then smallest build first (easy → hard).
                 This is the default: it answers "what can I build right now,
                 then what needs 1, 2, 3 parts..."
    "matched"  — fewest missing, then the build that consumes the most of your
                 found pieces first (maximises the found parts).
    "coverage" — best coverage first.
    "easy"     — smallest build first.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

SORTS = ("missing", "matched", "coverage", "easy")


def _chunks(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


@dataclass
class MissingPart:
    part_num: str
    name: str
    color_id: int
    color: str
    qty: int


@dataclass
class BuildMatch:
    set_num: str
    name: str
    year: int | None
    theme: str | None
    num_parts: int | None
    parts_required: int
    parts_distinct: int
    matched: int
    missing: int
    coverage: float
    flex_missing: int
    minifigs: int
    img_url: str | None
    missing_parts: list[MissingPart] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["coverage"] = round(self.coverage, 4)
        return d


def match(
    conn,
    inventory: dict[tuple[str, int], int],
    *,
    limit: int = 25,
    max_missing: int = 5,
    min_coverage: float = 0.6,
    min_pieces: int = 0,
    include_minifigs: bool = False,
    sort: str = "missing",
    ignore_colors: bool = False,
    exclude: set[str] | None = None,
) -> list[BuildMatch]:
    """Find builds that ``inventory`` can make (fully or with a few missing parts).

    ``ignore_colors=True`` treats the inventory as a multiset of part shapes:
    a red 2×4 satisfies a blue 2×4 (``missing`` is then the shape-only count;
    colours of the missing pieces in ``missing_parts`` are the demanded ones).
    """
    if not inventory:
        return []
    if sort not in SORTS:
        raise ValueError(f"unknown sort {sort!r}, expected one of {SORTS}")

    have = inventory
    have_shape: dict[str, int] = defaultdict(int)
    for (part, _color), qty in have.items():
        have_shape[part] += qty

    # 1) candidate builds: any set that needs at least one part we have
    cand: set[str] = set()
    for chunk in _chunks(sorted(have_shape), 400):
        ph = ",".join("?" * len(chunk))
        for (sn,) in conn.execute(
            f"SELECT DISTINCT set_num FROM build_parts WHERE part_num IN ({ph})", chunk
        ):
            cand.add(sn)
    if exclude:
        cand -= set(exclude)
    if not cand:
        return []

    # 2) metadata for candidates
    meta: dict[str, tuple] = {}
    for chunk in _chunks(sorted(cand), 500):
        ph = ",".join("?" * len(chunk))
        for row in conn.execute(
            "SELECT set_num, name, year, theme, num_parts, parts_required, parts_distinct, minifigs, img_url"
            f" FROM builds WHERE set_num IN ({ph})", chunk
        ):
            meta[row[0]] = row

    # 3) demand rows for candidates
    demand: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for chunk in _chunks(sorted(cand), 300):
        ph = ",".join("?" * len(chunk))
        for sn, part, color_id, qty in conn.execute(
            f"SELECT set_num, part_num, color_id, qty FROM build_parts WHERE set_num IN ({ph})", chunk
        ):
            demand[sn].append((part, color_id, qty))

    # 4) score
    scored: list[tuple[tuple, BuildMatch, list[tuple[str, int, int]]]] = []
    for sn, rows in demand.items():
        m = meta.get(sn)
        if m is None:
            continue
        required = m[5]
        if required <= 0 or required < min_pieces:
            continue
        dshape: dict[str, int] = defaultdict(int)
        for part, _color_id, qty in rows:
            dshape[part] += qty
        shape_matched = sum(min(have_shape[p], q) for p, q in dshape.items())
        if ignore_colors:
            matched = shape_matched
        else:
            matched = 0
            for part, color_id, qty in rows:
                got = have.get((part, color_id), 0)
                matched += qty if got >= qty else got
        missing = required - matched
        if missing > max_missing:
            continue
        coverage = matched / required
        if coverage < min_coverage:
            continue
        minifigs = m[7]
        if not include_minifigs and minifigs > 0:
            continue
        flex_missing = required - shape_matched
        bm = BuildMatch(
            set_num=sn, name=m[1], year=m[2], theme=m[3], num_parts=m[4],
            parts_required=required, parts_distinct=m[6], matched=matched,
            missing=missing, coverage=coverage, flex_missing=flex_missing,
            minifigs=minifigs, img_url=m[8],
        )
        if sort == "missing":
            key = (missing, required, -coverage, sn)
        elif sort == "matched":
            key = (missing, -matched, required, sn)
        elif sort == "coverage":
            key = (-coverage, missing, required, sn)
        else:  # easy
            key = (required, missing, sn)
        scored.append((key, bm, rows))

    scored.sort(key=lambda t: t[0])
    top = scored[:limit]

    # 5) missing-part details for the returned builds only
    part_names: dict[str, str] = {}
    color_names: dict[int, str] = {}
    if top:
        parts_needed = {p for _, _, rows in top for p, _, _ in rows}
        for chunk in _chunks(sorted(parts_needed), 500):
            ph = ",".join("?" * len(chunk))
            for pn, name in conn.execute(f"SELECT part_num, name FROM parts WHERE part_num IN ({ph})", chunk):
                part_names[pn] = name
        cids = sorted({c for _, _, rows in top for _, c, _ in rows})
        for chunk in _chunks(cids, 500):
            ph = ",".join("?" * len(chunk))
            for cid, name in conn.execute(f"SELECT id, name FROM colors WHERE id IN ({ph})", chunk):
                color_names[cid] = name
        for _, bm, rows in top:
            lacks: list[MissingPart] = []
            if ignore_colors:
                # shape-only: allocate the available pieces of each part across
                # the demanded colours (largest demand first)
                for part in sorted({p for p, _, _ in rows}):
                    supply = have_shape.get(part, 0)
                    part_rows = sorted((r for r in rows if r[0] == part), key=lambda r: (-r[2], r[1]))
                    for _p, color_id, qty in part_rows:
                        take = min(qty, supply)
                        supply -= take
                        lack = qty - take
                        if lack > 0:
                            lacks.append(MissingPart(
                                part_num=part, name=part_names.get(part, part),
                                color_id=color_id, color=color_names.get(color_id, str(color_id)),
                                qty=lack,
                            ))
            else:
                for part, color_id, qty in rows:
                    lack = qty - have.get((part, color_id), 0)
                    if lack > 0:
                        lacks.append(MissingPart(
                            part_num=part, name=part_names.get(part, part),
                            color_id=color_id, color=color_names.get(color_id, str(color_id)),
                            qty=lack,
                        ))
            lacks.sort(key=lambda x: (-x.qty, x.name, x.part_num))
            bm.missing_parts = lacks

    return [bm for _, bm, _ in top]


def inventory_summary(conn, inventory: dict[tuple[str, int], int]) -> dict:
    """Small human-readable summary of a resolved inventory."""
    colors = {cid for _, cid in inventory}
    return {
        "pieces": sum(inventory.values()),
        "distinct_parts": len({p for p, _ in inventory}),
        "distinct_colors": len(colors),
    }
