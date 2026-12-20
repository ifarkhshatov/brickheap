# Third-party components, data and licences

This project is released under the [MIT licence](LICENSE). Nothing from the list
below is bundled in this repository: every external thing is either downloaded by
the user at runtime or is an optional connector that the user enables.

Rule of thumb for this repo: **if we didn't write it, it must be MIT-compatible
(or CC-BY / public domain for data) and it must be listed here.** If a project has
no `LICENSE` file — even when its README claims MIT — it is **not** used.

## Used now

| Component | How it is used | Licence / terms | MIT-compatible? |
|---|---|---|---|
| [Rebrickable CSV dumps](https://rebrickable.com/downloads/) | Downloaded at runtime by `brickheap catalog update` into the user's cache; not in git. Catalog data: sets, parts, colours, inventories. | Free for personal and commercial use **provided Rebrickable is acknowledged as the data source**; the data belongs to Rebrickable. | ✅ with attribution (in README and here). Code and data stay separate: the MIT licence covers our code, not Rebrickable's data. |
| Python standard library | Everything: CLI, SQLite, HTTP, gzip, csv, json, unittest | PSF licence | ✅ |
| numpy, Pillow, onnxruntime, opencv-python-headless (extra `brickheap[scan]`) | Optional inference dependencies for `brickheap scan` (masks use OpenCV GrabCut) | BSD-3 (numpy), MIT-CMU (Pillow), MIT (onnxruntime), Apache-2.0 (opencv-python-headless) | ✅ installed by pip, not vendored |
| [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) (`mobile_sam` package + `mobile_sam.pt` checkpoint) | Optional silhouette masks (`--sam mobile_sam.pt`): box-prompt segmentation of each detected piece | Apache-2.0 | ✅ optional, installed by the user from GitHub; not bundled |
| [Brickognize API](https://api.brickognize.com/docs) | Optional part identifier inside `brickheap scan`: crop → top-k part candidates. Skipped with `--no-identify`, never called by the matcher. | Free, keyless. ToS: materials "for personal, non-commercial transitory viewing only"; uploaded content is licensed to the service (incl. training ML models). | ⚠️ Personal use only. Not a dependency of the MIT code; for a commercial build — written permission or our own classifier. Documented in the scan help and README. |
| [Spiled_LEGO_Bricks](https://www.kaggle.com/datasets/migueldilalla/spiled-lego-bricks) | Our detector weights are trained on it (1803 real pile photos, YOLO labels, single class "brick"). Dataset is not bundled — downloaded from Kaggle. | Apache-2.0 | ✅ attribution (this file). The weights trained on it are our own artefact. |
| [Brickssifier_Studwise](https://github.com/MiguelDiLalla/Brickssifier_Studwise) brick detector weights | Stopgap single-class brick detector (`bricks_model_*.pt`) used for the first test scans while our own YOLO11n is training. Not bundled, not a dependency. | Apache-2.0, © Miguel Di Lalla (`LICENSE` in the upstream repo) | ✅ attribution here; optional, user downloads it manually |
| [LDraw Parts Library](https://www.ldraw.org/) (`complete.zip`, ~137 MB) | `brickheap dims`: parses the part `.dat` geometry → exact bounding box → `part_dims` (stud footprint, plate height, aspect) used as the shape prior in `scan` | LDraw licence — CC BY 4.0 per part file headers, attribution required | ✅ downloaded at runtime, not bundled |

No third-party code has been copied into this repository. No pip dependencies for
the catalog/matcher core.

## Planned / optional (next stages)

| Component | Planned use | Licence / terms | Verdict |
|---|---|---|---|
| [pvrancx/legobricks](https://huggingface.co/datasets/pvrancx/legobricks) | Training data for our own part classifier (1000 parts × 400 renders) | Apache-2.0 | ✅ attribution + licence notice if we redistribute the dataset or a model trained on it; not bundled in git |
| [LDraw OMR](https://omr.ldraw.org/) | Official-set 3D models for instruction rendering (planned) | LDraw licence (CC BY, per file headers) | ✅ attribution; not bundled in git |
| [codepawl/ldraw-bricks-glb](https://huggingface.co/datasets/codepawl/ldraw-bricks-glb) | Optional GLB conversion of LDraw parts for browser rendering | CC BY 4.0 | ✅ attribution; not bundled in git |
| [brickfolio](https://github.com/drwjkirkpatrick-web/brickfolio), [brickscope](https://github.com/NazarLysyi/brickscope) | Reference for ideas; if any code is copied — MIT notice + copyright line in the file/commit | MIT | ✅ only with the MIT copyright notice preserved |
| [Tramacsoft Brickognize dataset](https://www.tramacsoft.com/wp-content/uploads/2022/12/brickognize_dataset.zip) | Optional benchmark for detection | Terms not stated on the page | ❓ check before use; benchmark-only unless licence is explicit |

## Not used — licence / terms don't allow it

| Thing | Why not |
|---|---|
| [brickator3000](https://github.com/nicoptere/brickator3000) code and ONNX weights | README says MIT, but there is **no LICENSE file** → all rights reserved. Reference/reading only; no code, no weights in this repo. |
| [oomlout LEGO brick identification datasets](https://huggingface.co/datasets/oomlout/lego-brick-identification-96mm-synthetic-crops-by-oomp) | No redistribution licence assigned ("private review edition"). |
| [oomlout DINOv3 model](https://huggingface.co/oomlout/lego-brick-identification-dinov3-by-oomp) | `dinov3-license` (custom, restricts use). |
| GPL / AGPL / LGPL / non-commercial / source-available code | Copyleft or non-commercial terms are incompatible with shipping an MIT project. |
| Anything with no licence file (even if README says MIT) | No licence = no permission. |

## Checklist for every PR that adds an external thing

1. Find the actual licence file in the upstream repo/HF dataset page (not the README's claim).
2. Code: MIT / BSD-2 / BSD-3 / ISC / Apache-2.0 (keep its NOTICE) / CC0 → allowed.
   Data/weights: CC0 / CC-BY (attribution) → allowed; CC-BY-SA, NC, ND, "research only",
   "no redistribution", unspecified → not allowed in this repo.
3. Nothing large is committed to git: data, models, dumps, SQLite files are downloaded
   at runtime (see `.gitignore`).
4. Add or update a row in this file in the same PR: component, use, licence, verdict.
5. Attribution must also be visible in README (currently: Rebrickable — yes).

_LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or
endorse this project. ReBrickable, BrickLink, BrickOwl, LDraw, Brickognize and
other names are the property of their respective owners._
