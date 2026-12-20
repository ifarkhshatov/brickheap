# brickheap

**A photo of a LEGO pile → inventory → what you can build from it (and what is still missing).**

`brickheap` is an open-source (MIT) engine for the "scan my pile of bricks" idea:
point it at a photo of loose bricks, get a collection, and see which builds you can
make right now — or with 1, 2, 3, 4… parts missing, easiest builds first.

```
Status  stage 1 — catalog + matcher + CLI (working):
        ✓ catalog  — Rebrickable CSV dumps → local SQLite, 21k buildable sets
        ✓ matcher  — inventory → ranked builds with exact missing-parts list
        ✓ CLI      — bricks in a JSON/CSV inventory → suggestions

        stage 2 — scan a photo (code is here, needs a detector model file):
        · scan photo.jpg → detect pieces → identify → inventory → builds
```

No dependencies for stage 1 — Python 3.9+ standard library only.
Stage 2 (`scan`) needs the optional extras: `pip install 'brickheap[scan]'`.

## Quick start

```bash
git clone https://github.com/ifarkhshatov/brickheap
cd brickheap

# 1) build the catalog: downloads Rebrickable CSV dumps (~18 MB) and builds ~88 MB SQLite
python3 -m brickheap catalog update

# 2) self-check: take a real set's inventory, drop one piece, find the set again
python3 -m brickheap demo
```

`demo` output:

```
── missing 0 — ready to build — 1 variant(s), easy → hard ────────────
    #  SET          YEAR  PIECES MATCH  COVER  NAME
    1  10115-1      2001      80    80   100%  Jumper Bricks

── missing 1 piece — 1 variant(s), easy → hard ────────────
    #  SET          YEAR  PIECES MATCH  COVER  NAME
    1  10115-1      2001      80    79    99%  Jumper Bricks
      10115-1: missing 1× Plate Special 1 x 2 with 1 Stud (Jumper) (White)
```

(full part name in the real output: `Plate Special 1 x 2 with 1 Stud with Groove and Inside Stud Holder (Jumper)`)

Optional: `pip install -e .` gives you the `brickheap` command instead of `python3 -m brickheap`.
Data lives in `~/.cache/brickheap` (override with `--db`, `--raw` or `BRICKHEAP_HOME`).

## What can I build with my bricks?

Write an inventory — a list of how many pieces of each part and colour you have.

`inventory.json`:

```json
{"parts": [
  {"part_num": "3001", "color": "Red", "qty": 4},
  {"part_num": "3003", "color": "Blue", "qty": 2},
  {"part_num": "3023", "color_id": 1, "qty": 6}
]}
```

or `inventory.csv`:

```csv
part_num,color,qty
3001,Red,4
3003,Blue,2
```

```bash
python3 -m brickheap builds -i inventory.json
```

Output is grouped **by missing piece count** — `missing 0` (ready to build), then
`missing 1`, `missing 2`, … — and inside each group **easy → hard** (smallest build
first). For every suggested build you get the exact shopping list of what is missing:

```
Inventory: 174 pcs · 60 distinct parts · 11 colors

── missing 0 — ready to build — 1 variant(s), easy → hard ────────────
    #  SET          YEAR  PIECES MATCH  COVER  NAME
    1  31058-1      2017     174   174   100%  Mighty Dinosaurs
```

### Options

| Flag | Default | Meaning |
|---|---|---|
| `-i, --inventory FILE` | — | JSON or CSV inventory (formats above) |
| `-n, --limit N` | 25 | max builds to show |
| `--max-missing N` | 5 | how many missing pieces still count as a suggestion |
| `--min-coverage F` | 0.6 | min share of the build's parts you must already have (0–1) |
| `--min-pieces N` | 0 | hide builds smaller than N pieces (e.g. 20 skips 1-piece promo sets) |
| `--sort MODE` | `missing` | `missing` — fewest missing, then smallest first (easy → hard); `matched` — fewest missing, then the build that **uses the most of your found pieces** first; `coverage`; `easy` |
| `--include-minifigs` | off | also suggest sets that need minifigures (they are excluded by default — a brick pile scan can't see minifigs yet) |
| `--show-missing N` | 2 | after each group, print the missing-parts list for the first N builds |
| `--json` | off | machine-readable output for scripts |

Other commands:

```bash
python3 -m brickheap show 31058-1                    # set info + its inventory
python3 -m brickheap inventory from-set 31058-1 -o inv.json   # inventory JSON from a set (for tests/demos)
python3 -m brickheap builds -i inv.json --sort matched --max-missing 4
```

## Scan a photo

```bash
pip install 'brickheap[scan]'          # numpy + pillow + onnxruntime (only for scan)
# put a single-class YOLO ONNX detector ("brick") at the default path:
#   ~/.cache/brickheap/models/brick-det.onnx   (or pass --model PATH / set BRICKHEAP_MODEL)

python3 -m brickheap scan pile.jpg
python3 -m brickheap scan pile.jpg --multi            # paint-out rounds × 4 rotations + consensus merge
python3 -m brickheap scan pile.jpg --multi --tiles 2  # + 2×2 overlapping tiles for dense piles
python3 -m brickheap scan pile.jpg --no-color         # ignore colours: shape-only matching
python3 -m brickheap scan pile.jpg --out scan.json    # keep every item: box, score, candidates, colour
```

**Multi-pass detection (`--multi`)** — a single YOLO pass over a dense pile
misses pieces (NMS collisions, small objects, overlapping parts), so the
detector runs many times and the evidence is merged (`brickheap/multipass.py`):

* **paint-out rounds** — after each pass the detected boxes are filled with the
  local background colour (the median of the ring around the box) and the
  detector runs again; pieces hidden behind a confident detection or suppressed
  by NMS appear;
* **rotations** — the same on the image rotated 0/90/180/270° (axis-aligned
  YOLO boxes on a brick lying vertically are different from horizontal);
* **tiles (`--tiles N`)** — split the photo into N×N overlapping tiles, detect
  on each (small bricks are bigger relative to the network input);
* **consensus merge** — boxes from all passes are clustered by IoU/containment;
  each piece keeps the score-weighted mean box and `votes` = how many passes
  found it (shown in the `V` column).

**Silhouettes, not boxes.** Every detection box is turned into the piece's own
outline (`brickheap/masks.py`): GrabCut inside the box on a CLAHE-enhanced
image by default, or MobileSAM box prompts with `--sam mobile_sam.pt`
(Apache-2.0, needs the `mobile_sam` package) for tighter outlines — a 1536×2048
photo with 100 pieces takes ~40 s on CPU. The scan report stores `area` (px²)
and `polygon` per piece, and

```bash
python3 -m brickheap draw scan.json pile.jpg -o overlay.jpg
```

draws the silhouettes on the photo (green = identified, orange = needs review)
with item numbers.

**Deterministic shapes (LDraw dimensions).** LEGO units are fixed — stud pitch
8 mm, a plate 3.2 mm, a brick 9.6 mm — and LDraw models every part at that
scale. `brickheap dims --fetch` (or `--ldraw DIR`) downloads the LDraw parts
library (~137 MB) and builds `part_dims` (12 918 parts: length × width in
studs, height in plates, aspect). In `scan` every silhouette is measured with a
rotation-invariant minimum-area rectangle (`obs_aspect`), and the Brickognize
candidates are checked against the LDraw proportions: a candidate that
contradicts the measured aspect (by more than 1.6×) is skipped and the next
candidate wins; if none fits, the item goes to `review` with
`shape mismatch: silhouette aspect 5.8 vs 'Plate 2 x 2' (expected aspect 1.00)`.
Parts whose LDraw bounding box is not a rectangular footprint (glass panes,
hoses, organic shapes) are not used for the check (`reliable=false`).

What happens:

1. **Detect** — a single-class YOLO11n detector (ONNX Runtime, CPU) finds every
   brick on the photo and returns boxes.
2. **Identify** — each box becomes a square crop; the crop goes to the
   [Brickognize](https://brickognize.com) API (optional: `--no-identify` skips
   it). One request per crop, 4 workers by default, automatic retry on HTTP 429.
   BrickLink ids from Brickognize are mapped to Rebrickable part numbers through
   `part_mappings`.
3. **Colour** — median RGB of the crop's centre → nearest Rebrickable colour in
   CIE Lab (the ΔE is printed; `--no-color` skips this).
4. Anything uncertain (low identification score, no catalogue mapping, no colour)
   lands in `needs review` and is not counted in the inventory.
5. **Builds** — the same matcher as `builds`, with the scan's inventory.
   `--no-color` runs the matcher in shape-only mode (a red 2×4 counts as any 2×4).

The full report (`--out scan.json` / `--json`) contains every detection: box
coordinates, detector score, BrickLink id, candidates, Rebrickable part, colour
with its ΔE — and an `inventory` array that `brickheap builds -i scan.json`
accepts directly, so you can edit the inventory by hand and re-run.

Photo tips: bricks spread in a single layer, plain matte background that is not
white (white bricks/plates disappear on white), even light from above, camera
50–100 cm above, send the original file — messengers compress small parts away.

> Brickognize is free and keyless, but its terms are personal, non-commercial
> use — it is an optional connector, not a dependency of the MIT code.
> See [THIRD_PARTY.md](THIRD_PARTY.md).

## How the matcher works

For a build with demand `D` — a multiset of `(part, colour) → qty` — and your
inventory `S`:

```
matched      = Σ_(p,c) min(S[p,c], D[p,c])     pieces you already have in the right colour
missing      = Σ D − matched                   pieces you must find or buy
coverage     = matched / Σ D
flex_missing = Σ D − Σ_p min(S_p, D_p)         missing if colour did not matter
```

Ranking:

* `missing` (default): missing ↑, then build size ↑ (easy → hard), then coverage ↓.
* `matched`: missing ↑, then **matched ↓** (maximises the found pieces used), then size.
* `coverage`: coverage ↓, missing ↑.
* `easy`: build size ↑.

Filters: `missing ≤ --max-missing`, `coverage ≥ --min-coverage`,
`pieces ≥ --min-pieces`, sets with minifigs are skipped unless `--include-minifigs`.

### Catalog quirks handled at import

* **Latest inventory version** is used when a set has several (Rebrickable
  re-releases/corrections).
* **Spare parts** (`is_spare=True`) are excluded from demand.
* **Nested sets** (`inventory_sets`) are expanded recursively, quantities multiplied.
* **Minifigures** (`inventory_minifigs`) are counted as `minifigs` and excluded from
  the parts demand; such sets are hidden by default.
* **Alias parts** — alternate (`A`) and mould (`M`) relationships are folded onto one
  canonical part id, so a 1×2 from an older mould still counts as a 1×2. Printed
  (P), patterned (T), sub-part (B) and pair (R) relationships are **not** aliases.
* **BrickLink ids** — `part_mappings` are imported, so an inventory item can say
  `{"part_num": "3001", "ext": "bl"}` (BrickLink id) and it resolves to the
  Rebrickable part.
* **Colours** — by Rebrickable id (`4`) or by name (`"Red"`, `"Light Bluish Gray"`).
* Sets with no regular (non-minifig) parts are dropped: 21,120 buildable sets out of
  28,952 in the dump.

## Data & attribution

* **Catalog data:** [Rebrickable](https://rebrickable.com/downloads/) daily CSV
  dumps. Free for personal and commercial use **with attribution** — this project
  is not affiliated with Rebrickable; LEGO data comes from Rebrickable.
* Nothing from Rebrickable (or LEGO) is bundled in this repository; the downloader
  fetches the dumps at runtime, and the SQLite file stays in the user's cache.
* **LEGO®** is a trademark of the LEGO Group, which does not sponsor, authorize or
  endorse this project.

### Licence hygiene

We only take in what is compatible with MIT: MIT/BSD/ISC/Apache-2.0 code (with its
notice kept), CC0/CC-BY data with attribution, and never anything without a real
licence file or with non-commercial/copyleft terms. Every external component, its
licence and its verdict are listed in [THIRD_PARTY.md](THIRD_PARTY.md) — that file
is updated in the same PR that adds the component. The MIT licence covers this
repository's code; external data (e.g. Rebrickable) keeps its own terms.

## Limitations (now)

* `scan` needs a detector model file (single-class YOLO ONNX, "brick"): the repo
  ships no weights — bring your own or train one on
  [Spiled_LEGO_Bricks](https://www.kaggle.com/datasets/migueldilalla/spiled-lego-bricks)
  (Apache-2.0, 1803 real pile photos, YOLO labels; a YOLO11n trained on it is
  what this project uses).
* Part identification in `scan` uses the Brickognize API; without it
  (`--no-identify`) you only get boxes. No local classifier yet.
* Colour is a Lab nearest-neighbour guess from the crop's centre — good for
  basic colours on clean photos, unreliable for light greys/transparent parts.
  Use `--no-color` (shape-only matching) when in doubt.
* Colour matching in the matcher is exact: a red 2×4 does not satisfy a blue
  2×4. Use `flex_missing` (in `--json`) to see whether a build is only missing
  colours.
* Official sets only (Rebrickable catalog), no MOC/alternate builds yet.
* Minifigures and decorated (printed/patterned) parts are not modelled.

## Roadmap

1. **Stage 2 — done (v1)**: `brickheap scan photo.jpg` — YOLO11n detector →
   crops → Brickognize → colours → inventory → builds. Next: highlight the
   needed parts on the original photo, a review/edit step in the scan output.
2. Step-by-step instructions for builds that have an LDraw model (LDraw OMR).
3. Own part classifier (pvrancx/legobricks + real photos) instead of the API,
   and a colour-tolerant matcher mode.

## License

[MIT](LICENSE) © Ildar Farkhshatov and brickheap contributors.
