# Stage 5 — Dataset Quality Improvement Report

**Date:** 2026-12-18  
**Staging Dataset Improved:** `data/stage5_battery_defects_staging/`  
**Active Target Dataset (`data/stage5_battery_defects/`), Stage 4 Data/Checkpoints & Uploaded ZIP:** **Untouched**  
**Model Training / GitHub Push:** **None Executed**

---

## 1. Corrected Annotation Summary (Task 1)
Reviewed all multi-box files (`n > 1`) in `data/stage5_battery_defects_staging/` via individual color-coded bounding-box renders (`multibox_individual_inspection.jpg` -> `corrected_8481c56c8b_09_10.jpg`):

| File | Before Boxes | After Boxes | Kept Coordinate Line | Reasoning |
|---|---:|---:|---|---|
| `train/labels/s5_corr_gen_8481c56c8b_09.txt` | `4` | **`1`** | `0 0.450944 0.518672 0.519442 0.548382` | Removed `#0` (false corner fleck on clean black plastic), `#1` (truncated left-wing box), and `#3` (cropped ring cutting through right/left clamp sulfate); retained `#2` which encloses the complete corroded terminal clamp. |
| `train/labels/s5_corr_gen_8481c56c8b_10.txt` | `3` | **`1`** | `0 0.544860 0.579522 0.515243 0.383730` | Removed `#0` and `#2` (oversized `IoU=0.992` duplicates framing empty casing/metal above the post); retained `#1` which tightly encloses the corroded post, clamp, scattered crystals, and bare wire lug. |

---

## 2. Hard-Negative Close-Up Terminal Collection (Task 2)
Inspected `55` Stage 4.0 clean battery crops across `train`, `val`, and `test`, extracted `28` candidate `1:1` square terminal close-ups, rejected `7` blurry/low-res/ambiguous crops (`0013`, `0038`, `0043`, `0051`, `0058`, `0114`, `0150`), and kept **`21` visually verified defect-free close-up terminals** with empty `.txt` labels (preserving exact original Stage 4 splits):
- **`train` (`+10`):** `s4_bat_0008`, `0014`, `0017`, `0018`, `0024` (x2: negative post + positive cap), `0032`, `0039`, `0060`, `0061` (with wrench)
- **`val` (`+6`):** `s4_bat_0116`, `0125`, `0129`, `0130`, `0132`, `0148` (hand placing clean clamp)
- **`test` (`+5`):** `s4_bat_0154`, `0155`, `0160`, `0165`, `0166`

Combined hard negatives in staging increased from `28` (`10/8/10`) to **`49`** (`20 train / 14 val / 15 test`).

---

## 3. Genuine Automotive Corrosion Source Audit (Task 3)
No external genuine positive images with verified licenses could be added cleanly right now (`+0` genuine positives imported):

| Candidate Source | URL & Author | License & Attribution | Quality & Relevance Check | Outcome / Blocker |
|---|---|---|---|---|
| **Wikimedia Commons (`File:Battery_Terminal_Corrision.jpg`)** | https://commons.wikimedia.org/wiki/File:Battery_Terminal_Corrision.jpg (Author: `MarkBuckawicki`) | **CC0 1.0 Public Domain** (`AttributionRequired=false`) | Real vehicle corroded 12V terminal; clear boxable sulfate crust. | Blocked automatically (`HTTP 429 Too many requests` from lab network IP); only ~1 relevant 12V photo found on Commons. |
| **Roboflow Universe (`pevmx/car-faults-detection-mp8ax`)** | https://universe.roboflow.com/pevmx/car-faults-detection-mp8ax (Author: `pevmx`) | **CC BY 4.0** (attribution required to `pevmx`) | Contains `Corroded battery Terminals` & `Healthy Battery` classification photos; requires manual bounding-box annotation. | Blocked on Roboflow account / API credentials for archive export. |
| **Stage 4 Suspect Crops (`s4_bat_0120`, `0153`, `0020`, `0023`, `0109`)** | Internal Stage 4.0 (`data/processed/stage4_0_four_class/`) | Internal project dataset | Visual inspection showed specular silver glare (`0120`) or minor clamp/bracket surface rust (`0020`, `0023`, `0153`), NOT unmistakable labelable sulfate corrosion boxes. | Excluded cleanly (`0` fabricated/guessed boxes). |
| **Kaggle / Zenodo / Hugging Face** | `Corrosion Detect`, `EV Battery QC`, `EV Circularity` | Mixed / auth-gated | Structural steel/pipe rust or EV Li-ion pack telemetry — domain mismatch for 12V automotive terminals. | Rejected. |

---

## 4. Updated Split Distribution & Framing-Bias Audit (Task 4)

| Split | Pos Groups | Pos Images | Full-Battery Negs | Close-Up Negs | Total Negs | Total Images | Class `0` Boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | `19` | `181` | `10` | `10` | `20` (`9.95%`) | **`201`** | **`181`** |
| `val` | `6` | `60` | `8` | `6` | `14` (`18.92%`) | **`74`** | **`60`** |
| `test` | `3` | `30` | `10` | `5` | `15` (`33.33%`) | **`45`** | **`30`** |
| **Total** | **`28`** | **`271`** | **`28`** | **`21`** | **`49` (`15.31%`)** | **`320`** | **`271`** |

### Comparative Framing & Shortcut Analysis
- **Dimensions & Aspect Ratio:**
  - `Positives (271)`: `100%` `(512, 512)`, `AR = 1.00`, normalized box area `min=0.0536`, `median=0.1886`, `max=0.5049` (~`222x222 px` median).
  - `Full-Battery Negatives (28)`: `w=[141..2578]`, `h=[128..3035]`, `AR=[0.75..2.68]`, `0/28` square.
  - `Close-Up Terminal Negatives (21)`: `w=[169..512]`, `h=[169..512]`, **`AR = 1.00`, `21/21` (`100%`) square** — closing the square-crop aspect shortcut!
- **Remaining Dataset Shortcuts & Limitations:**
  1. **Synthetic vs. Real Origin Split:** `270/271` positives are synthetic/AI-generated (`generated-*`) with vivid turquoise/white sulfate blooms, whereas `49/49` negatives are real engine-bay photographs. A detector may partially latch onto AI lighting/texture cues unless validated on real corroded batteries.
  2. **Framing Scale Split:** `0` full-battery crops are positive (every positive is a single-post close-up). Detecting corrosion inside wider Model 1 full-battery crops still relies on `mosaic`/`scale` augmentations until real full-battery positives are added.
  3. **Positive-Heavy Training Ratio:** `train` negatives (`20`) make up `9.95%` (`9.05:1` ratio vs positives).

---

## 5. Final Verification & Readiness Decision (Task 5)
- `stage5_battery_defect_audit.py --data-dir data/stage5_battery_defects_staging`: **`YAML Valid: True` | `Integrity OK: True` | `Ready for Train: True`** (`320` paired images/labels, `271` valid boxes, `0` corrupt, `0` SHA-256 duplicates, `0` `dHash <= 4` near-duplicates, `0` cross-split leaks).
- **License Evidence Status:** Archive license remains **unverified** (`README.dataset.txt` absent; `README.roboflow.txt` omits license/author).
- **Decision:** **CONDITIONAL GO FOR INTERNAL PROTOTYPE TRAINING ONLY (upon your explicit approval to promote staging & acknowledge synthetic/unverified external-license status); NO-GO FOR COMMERCIAL/PUBLIC RELEASE until license evidence and real automotive corroded test photos are added.**
