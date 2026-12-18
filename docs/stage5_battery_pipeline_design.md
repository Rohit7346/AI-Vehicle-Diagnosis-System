# Stage 5 Two-Stage Battery Defect Pipeline Design

**Module:** [ml/inference/stage5_battery_pipeline.py](../ml/inference/stage5_battery_pipeline.py)  
**Crop Defect Predictor:** [ml/inference/predict_stage5_battery_defects.py](../ml/inference/predict_stage5_battery_defects.py)

---

## 1. Two-Stage Data Flow

```text
Full Vehicle / Engine-Bay Image
        │
        ▼
[1. Model 1: ComponentDetector (Stage 4.1 YOLOv8n)]
        │  classes: 0=engine_bay, 1=battery, 2=coolant_reservoir, 3=fuse_box
        ▼
   Filter `battery` (conf >= component_conf)
        ├── None detected ──► Return {component_detected: false, diagnosis_status: "battery_not_detected"}
        │
        ▼ Highest-confidence battery bbox [x1, y1, x2, y2]
[2. Boundary-Safe Cropper (crop_battery_region)]
        │  +8% fractional padding, clamped to [0..W, 0..H]
        │  Preserves native crop resolution (bicubic upscale only if short side < 128 px)
        ▼
[3. Model 2: BatteryDefectDetector (Stage 5 YOLOv8n)]
        ├── Weights absent ──► Return {component_detected: true, defect_model_ready: false,
        │                              visible_defects: [], diagnosis_status: "awaiting_defect_model_weights"}
        ▼ Weights loaded (0=terminal_corrosion, 1=casing_damage)
[4. Map Crop Boxes -> Full-Image Coordinates + Build Recommendations]
        └── Return structured JSON response
```

---

## 2. Coordinate Safety & Resolution Rules
1. `clamp_and_pad_bbox()` validates positive box width/height and image dimensions before adding fractional padding (`0.08` default) and clamping strictly to `[0, image_width]` x `[0, image_height]`.
2. `crop_battery_region()` keeps full crop pixel detail rather than forcing lossy downscaling; if a distant engine-bay photo yields a tiny battery (`short_side < 128 px`), bicubic upscaling preserves aspect ratio (`upscale_factor` recorded) so `map_crop_box_to_original()` reverses both offset and scale losslessly.

---

## 3. Hardware Profiles (4 GB VRAM RTX 3050 vs. CPU Workstation)
- **Training (`stage5_battery_defects_yolov8n.yaml`):** Uses `batch=2`, `imgsz=640`, `workers=0`, `cache=false`, `patience=20`, and gated `amp` (`verify_cuda_amp_compatibility()` enables FP16 only when CUDA + `torchvision::nms` CUDA + finite `GradScaler` pass; CPU forces `amp=false` and `cpu_threads=8`).
- **Inference:** Runs real predictions from `runs/detect/stage4_1_yolov8n_cpu/weights/best.pt` (Model 1) and `runs/detect/stage5_battery_defects_yolov8n/weights/best.pt` (Model 2 once trained). Zero fake/mocked defect boxes are ever returned.
