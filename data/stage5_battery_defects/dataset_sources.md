# Stage 5 Battery Defect Dataset Sources & Licensing Ledger

**Primary Target (Friday 18 Dec MVP):**
- `0`: `terminal_corrosion` — Lead-acid / automotive 12V battery post & clamp sulfation, white/blue-green oxidation crust, or heavy scaly terminal rust
*(Secondary placeholder preserved in `data.yaml`: `1: casing_damage`)*

**Current Audited State (2026-12-18):** **`28` visually verified clean-terminal hard-negative crops (`10 train / 8 val / 10 test`) + `0` positive `terminal_corrosion` labels -> NOT READY for training.**

---

## 1. Repository & Local Data Audit
- Inspected `data/raw/`, `data/annotations/`, `data/processed/stage4_0_four_class/`, and `~/Downloads`:
  - **Result:** Zero pre-annotated battery terminal corrosion images exist locally.
  - Visual inspection of `data/processed/stage4_0_four_class/` battery crop sheets (`stage4_bat_crops_train_01`, `val_01`, `test_01`) confirmed that **not all Stage 4 batteries are defect-free**:
    - Suspect/oxidized/rusted or obscured crops intentionally **excluded** from hard negatives: `s4_bat_0120` (white chalky terminal crust), `s4_bat_0109`, `s4_bat_0110`, `s4_bat_0113`, `s4_bat_0127`, `s4_bat_0153` (rust/tarnish on clamps), `s4_bat_0020`, `s4_bat_0023` (heavy bracket/clamp rust), `s4_bat_0002`, `s4_bat_0005`, `s4_bat_0009`, `s4_bat_0010`, `s4_bat_0164` (stock watermarks), plus blurry/occluded crops.

---

## 2. Public Dataset Verification (2026-12-18)

| Source Name | URL / Reference | Relevant Content | Verified License | Availability / Blocker on Current Workstation |
|---|---|---|---|---|
| **Car Faults Detection (`pevmx`)** | https://universe.roboflow.com/pevmx/car-faults-detection-mp8ax (also indexed as `car-faults-detection-z2sgz`) | ~`150–244` car-fault images (`Corroded battery Terminals`, `Healthy Battery`, etc.) | **CC BY 4.0** (Attribution required to author `pevmx`) | Export/ZIP download requires authenticated Roboflow login or Roboflow API key; requires manual bounding-box labeling of terminals (source project is classification-level). |
| **Wikimedia Commons (`File:Battery_Terminal_Corrision.jpg`)** | https://commons.wikimedia.org/wiki/File:Battery_Terminal_Corrision.jpg (Author: `MarkBuckawicki`) | Real close-up corroded automotive battery terminal | **CC0 1.0 Public Domain Dedication** | Only ~`1` relevant 12V car terminal photo found on Commons; direct image download from this shared network IP returned `HTTP 429 Too many requests`. |
| **Kaggle (`Corrosion Detect`, `Rust-Iron-Dataset`)** | https://www.kaggle.com | General structural steel / pipe rust | Varies per upload | Domain mismatch (industrial steel/pipe rust, not 12V battery sulfate corrosion) + requires Kaggle API credentials. |
| **Internal Stage 4.0 Verified Clean Battery Crops** | `data/processed/stage4_0_four_class/` (`s4_bat_*`) | `28` visually verified defect-free automotive 12V battery crops | Project-internal Stage 4 data (split-aligned) | **Extracted today** (`10 train / 8 val / 10 test`) with empty `.txt` hard-negative labels preserving exact Stage 4 split separation. |

---

## 3. Provenance Ledger

| Entry ID | Source Name | Source Reference | Verified License | Date | Split Target | Images Added | Notes |
|---|---|---|---|---|---|---:|---|
| `SRC-01` | Internal Stage 4.0 Battery Crops (`stage4_0_four_class`) | `s4_bat_{0001,0004,0008,0013,0014,0015,0017,0018,0019,0024}` (`train`); `{0111,0112,0114,0116,0123,0124,0125,0126}` (`val`); `{0149,0150,0151,0154,0155,0159,0160,0162,0165,0166}` (`test`) | Internal project dataset (Stage 4 split-preserved) | 2026-12-18 | `train` (10), `val` (8), `test` (10) | **28** | Visually verified clean terminals (`0`-line empty `.txt` hard negatives); excluded corroded/watermarked/obscured frames |
| *(pending)* | `pevmx/car-faults-detection-mp8ax` + manual collection | https://universe.roboflow.com/pevmx/car-faults-detection-mp8ax | **CC BY 4.0** | Pending user auth export | `train` / `val` / `test` | `0` | Blocked on Roboflow API/browser auth + manual bbox annotation |
