# Stage 4.0 – Final Four-Class Dataset Integration Report

**Project:** AI-Powered Multimodal Vehicle Fault Detection and Diagnosis System  
**Output Dataset:** `data/processed/stage4_0_four_class/`  
**Status:** **PASS — GO for Stage 4.1 Model Training** (Dataset integration & validation only; no model trained)

---

## 1. Executive Summary

All four independently cleaned and audited Stage 4.0 component datasets (`engine_bay_clean`, `battery_clean`, `coolant_reservoir`, and `fuse_box`) have been integrated into a unified YOLOv8 four-class object-detection dataset at `data/processed/stage4_0_four_class/`.

- **Incoming Cleaned Records:** `984` images and `986` bounding boxes across the four cleaned datasets (`1` documented hard-negative empty label retained from `engine_bay_clean`).
- **Cross-Dataset Deduplication & Multi-Class Merging:** Exact, perceptual (`dHash`), flipped, and visual inspection identified **`261` cross-dataset shared photographs** (`99` `battery + coolant_reservoir` pairs and `162` `battery + fuse_box` pairs). Zero overlaps occurred with `engine_bay_clean`, and zero groups exceeded 2 source images. Each shared photograph was merged into a single unified multi-class label file, retaining the higher-resolution original-aspect `battery` image and archiving the `261` secondary stretched copies in `duplicate_groups/secondary_copies/`.
- **Final Integrated Dataset:** **`723` unique images** and **`986` bounding boxes** across **`507` train (`70.12%`) / `145` val (`20.06%`) / `71` test (`9.82%`)**.
- **Leakage & Integrity:** Zero corrupt images, zero exact SHA-256 duplicates, zero intra/inter-split near-duplicates (`dHash <= 4`), zero cross-split near-duplicate leakage (`dHash <= 6`), and zero cross-split mirrored leakage (`flip dHash <= 4`).
- **Automated Verification:** Full Stage 4 pytest suite passed **`24 passed in 34.33s`** (`5/5` new integration tests + `19/19` upstream cleaning/conversion tests).

---

## 2. Source Dataset Details & Class Mapping

All integration inputs were read exclusively from the Stage 4.0 cleaned datasets (source datasets, raw ZIP archives, Stage 3 datasets, and `ml/weights/` remain untouched; Windshield Washer and Radiator remain excluded):

| Target ID | Target Class | Cleaned Source Dataset | Source Class ID -> Target ID | Incoming Cleaned Images (train / val / test = total) | Incoming Validated Boxes | Hard-Negative Empty Labels |
|---|---|---|---|---|---|---|
| `0` | `engine_bay` | `data/processed/stage4_0_cleaning/engine_bay_clean/` | `0 -> 0` | `129 / 34 / 17 = 180` | `179` | `1` (`test`) |
| `1` | `battery` | `data/processed/stage4_0_cleaning/battery_clean/` | `1 -> 1` | `296 / 91 / 40 = 427` | `427` | `0` |
| `2` | `coolant_reservoir` | `data/processed/stage4_0_cleaning/coolant_reservoir/` | `2 -> 2` *(upstream merged `0` & `1`)* | `135 / 35 / 20 = 190` | `193` | `0` |
| `3` | `fuse_box` | `data/processed/stage4_0_cleaning/fuse_box/` | `0 -> 3` | `136 / 35 / 16 = 187` | `187` | `0` |
| **Total** | **4 classes** | **Four cleaned datasets** | **Deterministic by source** | **`696 / 195 / 93 = 984`** | **`986`** | **`1`** |

Final `data.yaml` configuration:
- `path: .`, `train: train/images`, `val: val/images`, `test: test/images`
- `nc: 4`
- `names`: `{0: engine_bay, 1: battery, 2: coolant_reservoir, 3: fuse_box}`

---

## 3. Original vs. Final Image and Annotation Counts

Across upstream cleaning and final Stage 4.0 integration:
- **Upstream Cleaning Quarantines Preserved in `data/processed/stage4_0_cleaning/`:** `71` unsuitable/duplicate single-dataset items (`24` coolant_reservoir, `18` fuse_box, `12` engine_bay duplicate groups resolved, `17` battery [`4` unpaired `(1).jpg` copies + `13` near-duplicates]).
- **Final Integration Deduplication (Multi-Component Merging):** `261` secondary stretched image copies from cross-dataset overlaps (`battery + coolant_reservoir` and `battery + fuse_box`) were merged by keeping 1 physical image per group (`984 - 261 = 723` unique images) while preserving **all `986` annotated bounding boxes**.
- **Final Integration Quarantines (`quarantine/`):** `0` additional images dropped or discarded (`quarantine/README.md`).

| Metric | Incoming Cleaned Totals | Cross-Dataset Merged Pairs | Final Integrated Totals | Change Reason |
|---|---|---|---|---|
| Images | `984` | `-261` duplicate copies merged | **`723`** | 261 shared photos collapsed to 1 image each |
| Bounding Boxes | `986` | `0` lost (`+261` secondary boxes merged into shared labels) | **`986`** | 100% of validated annotations retained |
| Empty Labels | `1` | `0` | **`1`** | Documented hard negative (`test/s4_eb_0167.txt`) |

---

## 4. Class Distribution & Bounding-Box Counts

Values below match `class_distribution.csv` and `integration_manifest.json` (`total_images` and `total_boxes` by class):

| Class ID | Class Name | Train Imgs | Train Boxes | Val Imgs | Val Boxes | Test Imgs | Test Boxes | Total Imgs (with class) | Total Boxes |
|---|---|---|---|---|---|---|---|---|---|
| `0` | `engine_bay` | `129` | `129` | `34` | `34` | `16` | `16` | `179` | `179` |
| `1` | `battery` | `299` | `299` | `89` | `89` | `39` | `39` | `427` | `427` |
| `2` | `coolant_reservoir` | `135` | `136` | `35` | `37` | `20` | `20` | `190` | `193` |
| `3` | `fuse_box` | `136` | `136` | `35` | `35` | `16` | `16` | `187` | `187` |

*(Note: `test` has `16` `engine_bay` labeled images plus `1` documented empty-label hard-negative image `test/s4_eb_0167.txt`, totaling `17` images sourced from `engine_bay_clean/test/`.)*

---

## 5. Train / Validation / Test Distribution

Values below match `split_distribution.csv`:

| Split | Images | Image % | Labels | Total Boxes | Multi-Class Images | Empty Labels | cls 0 (`engine_bay`) | cls 1 (`battery`) | cls 2 (`coolant_reservoir`) | cls 3 (`fuse_box`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `train` | `507` | `70.12%` | `507` | `700` | `192` | `0` | `129` | `299` | `136` | `136` |
| `val` | `145` | `20.06%` | `145` | `195` | `48` | `0` | `34` | `89` | `37` | `35` |
| `test` | `71` | `9.82%` | `71` | `91` | `21` | `1` | `16` | `39` | `20` | `16` |
| **Total** | **`723`** | **`100.00%`** | **`723`** | **`986`** | **`261`** | **`1`** | **`179`** | **`427`** | **`193`** | **`187`** |

---

## 6. Cross-Dataset Duplicate Groups & Split Reassignment Policy

Cross-dataset hashing (`dHash` / horizontal-flip `dHash` / SHA-256) and connected-component grouping across all `984` incoming images found **`261` multi-dataset groups** (all size 2):
- **`99` groups** matched `battery` + `coolant_reservoir` (`98` `(1, 2)` and `1` multi-instance `(1, 2, 2, 2)`).
- **`162` groups** matched `battery` + `fuse_box` (`(1, 3)`).
- **`0` groups** overlapped with `engine_bay_clean`, and **`0` groups** overlapped directly between `coolant_reservoir` and `fuse_box`.

### Split Breakdown Before & After Group Alignment
- **137 groups already split-aligned:** `134` in `train`, `2` in `val`, `1` in `test`.
- **124 cross-split groups:** Originated because Roboflow exports of the Battery, Coolant Reservoir, and Fuse Box datasets randomly split shared base photographs independently (`('train', 'val'): 83`, `('test', 'train'): 30`, `('test', 'val'): 11`).
- **Resolution Policy:** Retain the higher-resolution original-aspect `battery` photograph (avoiding `512x512` squished copies from coolant/fuse-box exports) and assign each overlapping group to the **minority component's split** (`coolant_reservoir` or `fuse_box`). This eliminates all `124` cross-split leaks while maintaining balanced `~70% / 20% / 10%` class proportions:
  - Reassignments applied (all moving the paired `battery` entry in `split_reassignments`): `val -> train`: `44`, `train -> val`: `39`, `train -> test`: `16`, `test -> train`: `14`, `test -> val`: `7`, `val -> test`: `4` (total `124` documented reassignments in `integration_manifest.json`).

---

## 7. Multi-Component Image Merging & Filename Standardization

- All `261` merged groups have unified multi-class labels written with sorted target class IDs and preserved normalized YOLO coordinates.
- No bounding-box collisions occurred: maximum IoU between paired boxes across all `261` merged photographs was strictly `<= 0.30` (`HIGH_IOU_CONFLICTS (>0.30): 0`), and visual overlay inspection on all `9` pairs with `dHash >= 2` (`G013, G019, G073, G159, G160, G162, G175, G239, G259`) confirmed pixel-for-pixel normalized coordinate alignment on the retained `battery` image.
- Secondary squished copies (`261` files) are archived under `duplicate_groups/secondary_copies/`.
- To eliminate Windows `MAX_PATH` (>260 char) failures present in raw Roboflow filenames, all output files use short unique standardized stems (`s4_eb_####`, `s4_bat_####`, `s4_cool_####`, `s4_fb_####`, `s4_mc_bc_####`, `s4_mc_bf_####`), with full original-to-new provenance recorded in `integration_manifest.json`.

---

## 8. Upstream Annotation Corrections Preserved

- **Coolant Reservoir (`cleaning_manifest.json`):** Merged Roboflow classes `0` (`Engine Coolant Reservoir`) and `1` (`engine coolant reservoir`) into class ID `2` (`coolant_reservoir`) across `193` boxes after semantic verification; quarantined `24` unsuitable/duplicate images.
- **Fuse Box (`cleaning_manifest.json`):** Recovered `3` missing image-label pairs from the original ZIP, corrected `1` mislocated annotation (`valid/44_PNG.rf.18f8db325fe59bcd6cf16b555b621d9b.jpg` remapped to the visible Toyota 86/BRZ left-fender fuse box), reassigned `test/img-16_jpg...` to `train` to resolve visual session leakage, and quarantined `18` unsuitable/ambiguous images.
- **Engine Bay (`deduplication_manifest.json`):** Resolved `12` duplicate/mirrored/near-duplicate groups, retained `180` images (`179` boxes + `1` documented hard-negative empty label).
- **Battery (`battery_cleaning_manifest.json`):** Quarantined `4` unpaired `(1).jpg` SHA-256 duplicates and `13` reviewed intra-split near-duplicates (`17` total quarantined), retaining `427` images and `427` boxes.

---

## 9. Final Validation & Automated Test Results

### Dataset Integrity Checks (`integration_manifest.json -> validation`)
- Image-label pairing errors: **`0`** (`723` images paired with `723` label files)
- Syntax / token count errors: **`0`**
- Out-of-bounds (`[0, 1]`) or non-positive dimension errors: **`0`**
- Invalid class IDs (outside `{0, 1, 2, 3}`): **`0`**
- Unintended empty labels: **`0`** (`1` documented hard negative: `test/s4_eb_0167.txt`)
- Corrupt images: **`0`**
- Duplicate filenames: **`0`** (all filenames `<= 40` chars, full paths `< 240` chars)
- Exact SHA-256 duplicates: **`0`**
- Near duplicates (`dHash <= 4`): **`0`**
- Cross-split near-duplicate leakage (`dHash <= 6`): **`0`**
- Cross-split mirrored leakage (`flip dHash <= 4`): **`0`**

### Automated Pytest Suite Execution
Executed from repository root via `.venv\Scripts\python.exe`:
```text
pytest tests\test_stage4_integration.py tests\test_battery_cleaning.py tests\test_engine_bay_deduplication.py tests\test_engine_bay_conversion.py tests\test_stage4_cleaning.py -v
```
Result: **`24 passed in 34.33s`** (`0` failed, `0` skipped):
- `tests/test_stage4_integration.py`: `5 passed`
- `tests/test_battery_cleaning.py`: `4 passed`
- `tests/test_engine_bay_deduplication.py`: `4 passed`
- `tests/test_engine_bay_conversion.py`: `3 passed`
- `tests/test_stage4_cleaning.py`: `8 passed`

---

## 10. Visual Annotation Preview Review & Remaining Risks

- **Reviewed Visual Previews:**
  - `annotation_previews/class_0_engine_bay_preview.jpg` — tight full-bay boxes matching `0: engine_bay`.
  - `annotation_previews/class_1_battery_preview.jpg` — accurate localization of exposed and cover-mounted batteries (`1: battery`).
  - `annotation_previews/class_2_coolant_reservoir_preview.jpg` — clear localization of expansion/coolant reservoirs (`2: coolant_reservoir`).
  - `annotation_previews/class_3_fuse_box_preview.jpg` — open and closed under-hood fuse/relay boxes (`3: fuse_box`).
  - `annotation_previews/multiclass_merged_preview.jpg` & `duplicate_groups/merged_multicomponent_samples.jpg` — verified multi-class overlays (`1+2`, including multi-box `1+2+2+2`, and `1+3`) with zero shifted boxes on higher-res retained images.
- **Remaining Risks & Limitations:**
  1. **`engine_bay` Isolation:** Because `engine_bay_clean` came from an independent vehicle segmentation dataset, it has `0` cross-dataset overlaps with classes `1, 2, 3`, meaning `engine_bay` images contain class `0` alone (without auxiliary battery/coolant/fuse boxes labeled inside those frames) while close-up component datasets do not carry an outer `engine_bay` box. During Stage 4.1 evaluation/inference, verify per-class AP and NMS behavior since `engine_bay` is a container class while classes `1–3` are sub-components.
  2. **Class Imbalance & Domain Skew:** `battery` (`427` boxes) has roughly `2.2x–2.4x` more instances than `engine_bay` (`179`), `coolant_reservoir` (`193`), and `fuse_box` (`187`), and `fuse_box` carries upstream Honda-heavy make representation and stock-watermark images documented in Stage 4 Task 4.

---

## 11. Final Recommendation

**GO — Dataset approved for Stage 4.1 Four-Class YOLOv8 Training.** All integrity, pairing, class mapping, multi-class merge, deduplication, anti-leakage, visual preview, and automated test checks pass cleanly with zero unresolved critical blockers.
