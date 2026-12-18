# Stage 5 Battery Defect Evaluation Report Template

**Model Architecture:** YOLOv8 Nano (`yolov8n.pt`, Model 2 — Battery Defect Detector)  
**Checkpoint Evaluated:** `runs/detect/stage5_battery_defects_yolov8n/weights/best.pt` *(Pending Training)*  
**Dataset YAML:** `data/stage5_battery_defects/data.yaml`  
**Evaluation Date:** `YYYY-MM-DD`  
**Hardware / Compute:** `RTX 3050 Laptop GPU (4 GB) / CPU`

---

## 1. Validation Split Metrics (`val` — Used for Confidence/NMS Tuning)

| Class ID | Class Name | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| `0` | `terminal_corrosion` | — | — | — | — | — | — |
| `1` | `casing_damage` | — | — | — | — | — | — |
| **ALL** | **Overall** | — | — | — | — | — | — |

Selected operating confidence threshold (tuned ONLY on `val`): `—`

---

## 2. Held-Out Test Split Metrics (`test` — Single Final Run Only)

| Class ID | Class Name | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| `0` | `terminal_corrosion` | — | — | — | — | — | — |
| `1` | `casing_damage` | — | — | — | — | — | — |
| **ALL** | **Overall** | — | — | — | — | — | — |

---

## 3. Two-Stage Integration Spot Check (Model 1 Component -> Crop -> Model 2 Defect)
- Battery crops passed cleanly without boundary clipping: `PASS / FAIL`
- Healthy battery false-positive rate on hard negatives: `—`
- Saved Plots & Confusion Matrix Path: `runs/detect/stage5_battery_defects_val/`
