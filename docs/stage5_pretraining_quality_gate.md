# Stage 5 — Pre-Training Research Quality Gate Report

**Date:** 2026-12-18  
**Reviewed Staging Dataset:** `data/stage5_battery_defects_staging/`  
**Active Target Dataset (Untouched):** `data/stage5_battery_defects/`  
**Source Archive (Untouched):** `media_1797571540589_c4578fd6.zip` (`Car Battery Terminal Corrosion.v1i.yolov8-obb.zip`, `SHA-256: 35289f6cd8c6890895e84fdd69c7da4f2f5c0f7ba5bd87d51ca4bfeb085bdaab`)  
**Decision:** **CONDITIONAL NO-GO FOR PRODUCTION / PROTOTYPE-ONLY GO AFTER REQUIRED FIXES** *(Training NOT started; staging NOT promoted)*

---

## 1. Executive Summary & Technical Readiness

| Dimension | Verdict | Key Evidence |
|---|---|---|
| Technical Pipeline & Format Integrity | **PASS** | `299 / 299` paired images/labels (`191 train / 68 val / 40 test`), `276` valid `[0, 1]` class-`0` boxes, `0` corrupt images, `0` exact/near duplicates, `0` cross-split leaks |
| Synthetic / Real Data Quality | **CONCERN (Synthetic Dominance)** | `270 / 271` (`99.6%`) positives are synthetic/AI-generated `512x512` macro scenes (`27` base prompts x `10` variations) + `1` watermarked external photo (`image_png`) |
| Annotation Quality | **FIX REQUIRED (2 Images)** | `10` rotated OBB images converted cleanly (`11` boxes), but `s5_corr_gen_8481c56c8b_09` (`4` nested overlapping boxes) and `_10` (`3` boxes with `IoU = 0.992` duplicate) contain noisy multi-box stacks |
| Split & Hard-Negative Balance | **CONCERN (Domain Shortcut)** | Group separation is leak-free, but train has only `10` full-battery hard negatives vs `181` close-up `512x512` macro positives (`5.2%` neg) |
| License & Attribution | **UNVERIFIED (BLOCKER FOR EXTERNAL USE)** | ZIP lacks `README.dataset.txt`; `0` EXIF/ZIP comments; origin Roboflow workspace license & AI-generation terms unverified |
| Hardware / RTX 3050 Readiness | **UNVERIFIED LOCALLY** | Current machine is CPU-only (`torch 2.15.0+cpu`, `CUDA avail: False`); RTX 3050 4 GB config must still be `--dry-run` & `--benchmark` tested on the actual laptop |

---

## 2. Synthetic Data Assessment
- **Empirical Evidence Across the `28` Prefix Groups:**
  - `27` groups follow `generated-<10hex>-1..10` (`270` images, `512x512` stretch) and `1` singleton (`image_png.rf.361b69eac209dacbe5041dbb9ddd6bd0.jpg`) carries an Arabic automotive watermark badge.
  - Visual inspection of `generated-189bad223d-01..10` confirmed AI-generated imagery rather than physical camera captures of the same car battery:
    - Stickers vary inconsistently across images in the same prefix group (e.g., `_01`: `12V 60Ah 540A (EN)`, `_05`: impossible `12V 12Ah 420CCA` with garbled subtext, `_10`: contradictory `12V 60Ah 45Ah 480 CCA`).
    - Intra-group pairwise `dHash` distances across all `27` 10-image groups span `min=11`, `median=29`, `max=46` (`0/1215` pairs `<= 6`), confirming distinct generated scenes within shared theme buckets.
- **Visual Variation:** Good local variety in terminal clamp styles, blue/green/white copper/lead-sulfate crystal textures, rust mix, camera angles, and shop bench lighting—**but narrow framing variety**.
- **Real-World Generalization Risks:**
  1. **Tight Macro vs. Engine-Bay Crop Shift:** `270/271` positives are tight single-terminal `512x512` close-ups (`median box area = 18.96%` of image), whereas Stage 4 Model 1 crops cover the **whole battery housing** (`2` posts, red plastic terminal boots, hold-down straps, wiring/hose clutter) where a terminal spans a much smaller fraction (`~1–5%`) at lower resolution.
  2. **Corrosion Severity Bias:** Synthetic examples predominantly feature heavy turquoise/white sulfate blooms; mild early-stage gray/brown oxidation or partially covered positive posts may yield false negatives on real engine bays.

---

## 3. Annotation Quality Assessment
- **Overall Box Statistics:** `276` positive boxes across `271` images (`area min=0.0140, median=0.1896, max=0.5049`; `0` tiny `<1%` specks; `0` degenerate boxes; `4` valid boxes flush against image border `>=0.998`).
- **Rotated OBB Conversions (`11` boxes across `10` images):** Visually reviewed all `10` images (`rotated_obb_vs_aabb.jpg`). All axis-aligned `[min_x, min_y, max_x, max_y]` boxes cleanly enclose the corroded clamp and terminal without clipping defect regions (with expected diagonal corner margin on angled clamps like `8481c56c8b_08`). Orientation angles are discarded.
- **Identified Annotation Defects (`2` images in `train`):**
  1. **`train/s5_corr_gen_8481c56c8b_09.jpg`:** Contains **`4` nested/overlapping boxes** (`pairwise IoUs = 0.0, 0.049, 0.07, 0.292, 0.319, 0.637`), including a redundant outer wrapper, inner post box, left-edge strip, and a tiny corner box over barely tarnished plastic housing.
  2. **`train/s5_corr_gen_8481c56c8b_10.jpg`:** Contains **`3` overlapping boxes** (`pairwise IoUs = 0.63, 0.992, 0.629`), where two labels (`IoU = 0.992`) duplicate the exact same corroded post within 1–2 px.

---

## 4. Split Quality & Domain Shortcut Analysis
- **Group Separation:** `train` (`19` pos groups = `181` imgs), `val` (`6` pos groups = `60` imgs), `test` (`3` pos groups = `30` imgs) share `0` groups and `0` near-duplicate pairs (`dHash <= 6` or `flip <= 4`).
- **Test Isolation:** `test` (`30` pos + `10` Stage 4 clean neg = `40` imgs) is strictly isolated and untouched.
- **Hard-Negative Representativeness Gap:**
  - `28/28` clean hard negatives (`10` train / `8` val / `10` test) come from real Stage 4.0 **full-battery crops** (`0/28` square `512x512`), whereas `271/271` positives are **square `512x512` single-terminal macro close-ups**.
  - Train split has only `5.2%` hard negatives (`10` vs `181`), creating a **aspect-ratio & framing shortcut risk**: the detector could memorize "zoomed square terminal = corrosion, wide full-battery crop = clean".

---

## 5. License Verification
- Inspected ZIP comment (`b''`), JPEG EXIF/info (`0` EXIF/extra tags across all `271` JPEGs), `data.yaml`, and `README.roboflow.txt`.
- **Missing Metadata:** Archive lacks `README.dataset.txt` and declares **no license (`CC BY`, `CC0`, `MIT`, etc.) or author attribution**; public Roboflow Universe search returned no matching public index entry.
- **Required Evidence Before External / Academic Submission:** Screenshot or export of the source Roboflow project license page (`README.dataset.txt`), confirmation of AI image generator terms for the `generated-*` scenes, and attribution/replacement check for watermarked `image_png`.

---

## 6. Recommended Stage 5 Training Configuration (Pending Fixes)
For [ml/config/stage5_battery_defects_yolov8n.yaml](../ml/config/stage5_battery_defects_yolov8n.yaml) once staging fixes pass:
- **Classes:** Point to single-class `nc: 1` (`0: terminal_corrosion`) `data.yaml` (not `nc: 2` with an empty `casing_damage` class).
- **Scale & Augmentations:** `imgsz: 640`, keep `batch: 2`, `workers: 0`, `cache: false`, `amp: false` (`amp_verify_before_enable: true` for RTX 3050 4 GB VRAM safety — **not yet verified on RTX 3050 laptop**), `optimizer: AdamW`, `lr0: 0.001`, `epochs: 100`, `patience: 20`, `seed: 42`, `deterministic: true`. Consider tightening `scale: 0.5` and keeping `mosaic: 0.5` so large macro terminals also appear at smaller Stage-4-crop relative scales during training.

---

## 7. Final Go / No-Go & Exact Prerequisites

**Gate Decision:** **NO-GO for final/real-world deployment training as-is; CONDITIONAL GO for a prototype/baseline terminal-corrosion run ONLY AFTER resolving items 1–4 below:**

1. **Deduplicate the `2` broken multi-box label files** (`train/s5_corr_gen_8481c56c8b_09.txt` and `_10.txt`) down to clean non-duplicate tight terminal box(es) in staging.
2. **Mitigate the framing shortcut (strongly recommended before training):** Add `~15–30` clean single-terminal close-up crops (cropped cleanly around clean posts of existing visually verified Stage 4 clean batteries, keeping exact `train/val/test` splits!) AND annotate `~10–30` real automotive terminal corrosion examples (e.g., from `s4_bat_0120` / verified CC-BY/original captures) especially inside `val`/`test` so evaluation reflects real engine-bay battery crops rather than synthetic `512x512` macros alone.
3. **Confirm license & synthetic disclosure:** Verify originating Roboflow project license/attribution (`README.dataset.txt`) and explicitly document the synthetic training origin in academic/project reports.
4. **Verify on target hardware:** Run `--dry-run` and `--benchmark` on the actual RTX 3050 Laptop before launching full training (or explicitly approve CPU execution on this workstation).
