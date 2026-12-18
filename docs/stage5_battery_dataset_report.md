# Stage 5 Battery Defect Dataset Report

**Generated:** 2026-12-16  
**Dataset Location:** `data/stage5_battery_defects/`  
**Classes (`nc: 2`):** `0: terminal_corrosion`, `1: casing_damage`  
**Current Status:** **Scaffold Prepared & Verified (`0` images collected; NOT READY for training)**

---

## 1. Local Availability Findings
- Inspected `data/raw/`, `data/annotations/`, `data/processed/`, and `ml/config/fault_config.yaml`.
- While `fault_config.yaml` defines 12 conceptual generic fault classes (`terminal_oxidation`, `structural_dent_crack`, etc.), **no actual fault images or defect annotations exist anywhere in the repository**.
- Stage 4.0 `data/processed/stage4_0_four_class/` provides `427` labeled `battery` component boxes (`299` train / `89` val / `39` test), which localize batteries within full engine bays—not defects inside the battery ROI.

## 2. Candidate Public Dataset Assessment
Public search (2026-12-16) showed no single drop-in YOLO object-detection dataset covering cropped automotive 12V `terminal_corrosion` + `casing_damage` with pre-verified permissive licensing:
- `pevmx/car-faults-detection-z2sgz` (Roboflow Universe): contains `Corroded battery Terminals` and `Healthy Battery` classes; requires license verification on the Universe export page, visual inspection, and YOLO bounding-box labeling.
- `carsdamagesdetecting/car_corrosion` & `workspace-cars/car-rust-corrosion` (Roboflow Universe): general automotive rust; only usable after strict manual filtering for actual battery terminal hardware.
- Kaggle EV cell datasets (`EV Battery QC`, `Battery Electrode Coating`): rejected (synthetic / industrial lithium-ion manufacturing domain mismatch).
- **Recommended hybrid pipeline for Thursday:** Combine split-preserving battery crops from Stage 4.0 (as verified real healthy hard negatives and any clearly visible terminal corrosion) with manually curated & box-annotated automotive battery terminal corrosion + cracked casing photographs, logged with exact source URLs, licenses, and download dates in [data/stage5_battery_defects/dataset_sources.md](../data/stage5_battery_defects/dataset_sources.md).

## 3. Automated Validation & Readiness Gate
Implemented in [ml/datasets/stage5_battery_defect_audit.py](../ml/datasets/stage5_battery_defect_audit.py):
- Checks `data.yaml` class ontology (`0: terminal_corrosion`, `1: casing_damage`)
- Verifies 1:1 image-label pairing (supporting empty `.txt` labels for healthy hard-negative crops)
- Validates 5-token YOLO syntax and `[0, 1]` bounding-box bounds
- Runs PIL image corruption verification, SHA-256 exact duplicate checks, and `dHash` / flip-`dHash` cross-split leakage checks
- Blocks training unless `train >= 40`, `val >= 10`, and `>= 15` bounding boxes exist per class (`--dry-run` safely reports current blockers).
