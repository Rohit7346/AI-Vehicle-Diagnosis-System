# Stage 5 Battery Defect Dataset Audit Report

**Audit Date:** 2026-12-18  
**Dataset Root:** `data/stage5_battery_defects/`  
**Validator Command:** `python -m ml.datasets.stage5_battery_defect_audit`  
**Training Readiness Status:** **NOT READY (`ready_for_training: False` — `0` positive `terminal_corrosion` boxes yet)**

---

## 1. Structural & Integrity Verification
- `data.yaml`: Valid (`nc: 2`, `0: terminal_corrosion`, `1: casing_damage`)
- Image-label pairing: `28 / 28` (`100%`)
- Corrupted images: `0`
- Exact SHA-256 duplicates: `0`
- Cross-split `dHash` / flipped leakage: `0`
- Integrity errors: **`0` (`integrity_ok: True`)**

## 2. Current Image & Annotation Counts

| Split | Images | Labels | Empty Hard Negatives (Clean Verified) | `0: terminal_corrosion` Boxes | `1: casing_damage` Boxes |
|---|---:|---:|---:|---:|---:|
| `train` | `10` | `10` | `10` | `0` | `0` |
| `val` | `8` | `8` | `8` | `0` | `0` |
| `test` | `10` | `10` | `10` | `0` | `0` |
| **Total** | **`28`** | **`28`** | **`28`** | **`0`** | **`0`** |

## 3. Active Training Readiness Blockers
Training cannot begin until:
1. Real `terminal_corrosion` images are collected (`~90–150` positive images -> `~120–180` total with verified hard negatives) and manually boxed with `class 0` (`terminal_corrosion`).
2. `train >= 40` images, `val >= 10` images, and positive `terminal_corrosion` bounding boxes meet minimum thresholds without any duplicate or cross-split leakage.
3. Optional single-class focus: once `terminal_corrosion` reaches sufficient volume (`>= 40` train / `>= 10` val / `>= 15` boxes), run `train_stage5_battery_defects.py` (or adjust `min_boxes_per_class` / pass `--target-class 0` if training `terminal_corrosion` prior to collecting `casing_damage`).
