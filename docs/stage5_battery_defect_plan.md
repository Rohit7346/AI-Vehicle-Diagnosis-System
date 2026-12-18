# Stage 5 Battery Defect Detection Plan (Dec 16 – Dec 18, 2026)

**Project:** AI-Powered Multimodal Vehicle Fault Detection and Diagnosis System  
**Baseline Component Detector (Model 1):** Stage 4.1 YOLOv8n (`runs/detect/stage4_1_yolov8n_cpu/weights/best.pt`)  
**Target Defect Detector (Model 2):** Stage 5 YOLOv8n Battery Defect Detector (`runs/detect/stage5_battery_defects_yolov8n/`)  
**Priority Defect Classes:**
- `0`: `terminal_corrosion`
- `1`: `casing_damage`

---

## 1. Day-by-Day Roadmap Toward Friday Prototype

### Wednesday, 16 December 2026 (Completed Today — Audit & Preparation)
1. Completed repository, Git, environment, and Stage 4.0/4.1 baseline audit (`723` images / `986` boxes intact; `58`-epoch CPU checkpoint at `runs/detect/stage4_1_yolov8n_cpu/weights/best.pt`, validation `mAP50 = 0.580`, battery `mAP50 = 0.753`).
2. Verified zero pre-existing battery defect images or labels in `data/`.
3. Researched candidate public datasets and established `data/stage5_battery_defects/` (`data.yaml`, `dataset_sources.md`, `annotation_guidelines.md`, `dataset_audit_report.md`).
4. Implemented dataset integrity & leakage auditor (`ml/datasets/stage5_battery_defect_audit.py`).
5. Implemented isolated training, evaluation, crop prediction, and two-stage pipeline modules (`stage5_battery_defects_yolov8n.yaml`, `train_stage5_battery_defects.py`, `validate_stage5_battery_defects.py`, `predict_stage5_battery_defects.py`, `stage5_battery_pipeline.py`).
6. Added initial dataset and two-stage pipeline automated unit/integration tests.

### Thursday, 17 December 2026 (Dataset Collection, Annotation & Initial Training)
1. **Collect Real Battery Crop Images:**
   - Extract split-aligned clean battery crops from Stage 4.0 `battery` ground truth (`train/val/test` preserved identically!) for healthy baselines and any visually confirmed corrosion cases.
   - Audit and filter candidate public sets (`pevmx/car-faults-detection-z2sgz`, verified corrosion sets) plus targeted automotive battery crack/damage images; verify licenses & log every source in `dataset_sources.md`.
2. **Annotate Manually in YOLO Format:**
   - Target initial dataset: `>= 120–180` cropped battery images (`70%` train, `20%` val, `10%` test), aiming for balanced `terminal_corrosion`, `casing_damage`, and clean hard negatives.
3. **Validate & Benchmark:**
   - Run `python -m ml.datasets.stage5_battery_defect_audit` until `ready_for_training == True` with zero cross-split leakage.
   - Run `python ml/training/train_stage5_battery_defects.py --benchmark` on target hardware (RTX 3050 GPU or CPU `threads=8`, `batch=2`).
   - Execute Model 2 training (`runs/detect/stage5_battery_defects_yolov8n/`).

### Friday, 18 December 2026 (Evaluation, Threshold Selection & E2E Demo)
1. Run `python ml/evaluation/validate_stage5_battery_defects.py --split val` to select operating confidence/IoU thresholds purely on validation data.
2. Run **single final** held-out evaluation on `--split test` and complete `docs/stage5_evaluation_report_template.md`.
3. Sync verified Model 1 & Model 2 checkpoints (only after approval) and verify full end-to-end two-stage predictions (`Model 1 -> Battery Crop -> Model 2 -> JSON diagnosis`).
