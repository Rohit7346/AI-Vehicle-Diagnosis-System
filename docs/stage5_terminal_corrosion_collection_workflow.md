# Stage 5 Battery Terminal Corrosion — Manual Collection, Annotation & Training Workflow

This workflow resolves the two verified blockers preventing immediate Model 2 training on `2026-12-18`:
1. Zero annotated positive `terminal_corrosion` images in `data/stage5_battery_defects/` (due to authenticated download requirements on Roboflow/Kaggle and HTTP 429 rate-limiting on Wikimedia from shared lab IP).
2. Absence of an NVIDIA RTX 3050 GPU on the current workstation (`Student.RUASDT-2526-192` has `Intel(R) Graphics` / `torch 2.15.0+cpu` only).

---

## Step 1: Collect Real Automotive 12V Battery Terminal Corrosion Images (Target: ~95–150 Positives)
1. **Export `pevmx/car-faults-detection-mp8ax` (CC BY 4.0) via browser/Roboflow account:**
   - Open `https://universe.roboflow.com/pevmx/car-faults-detection-mp8ax`, sign in to Roboflow, inspect the `Corroded battery Terminals` and `Healthy Battery` splits, and export/download. Keep only sharp automotive 12V battery photos showing real terminal sulfation/corrosion.
2. **Download Wikimedia Commons `CC0 1.0` photo manually in browser:**
   - Save `https://commons.wikimedia.org/wiki/File:Battery_Terminal_Corrision.jpg` (attribution: `MarkBuckawicki, CC0 1.0`).
3. **Collect original workshop / personal 12V battery photos (50–100+ photos recommended):**
   - Capture close-up photos (from multiple angles, lighting, and distances — avoid burst duplicates!) of corroded battery posts (white/green/blue sulfate crust, heavily rusted clamps) and clean terminals across multiple vehicles.
   - Optionally extract additional visually confirmed clean or corroded crops from `data/processed/stage4_0_four_class/` **strictly keeping each crop in its original Stage 4 `train`/`val`/`test` split** (e.g. suspect cases `s4_bat_0120`, `s4_bat_0153`, `s4_bat_0020`, `s4_bat_0023` must be visually inspected and manually boxed if corroded — never auto-labeled).
4. **Log every source** (URL, verified license, date, split assignment) in `data/stage5_battery_defects/dataset_sources.md`.

---

## Step 2: Assign Leak-Free Splits & Annotate Bounding Boxes (`0: terminal_corrosion`)
1. Group images by **source vehicle / photo session / domain** BEFORE splitting:
   - `train` (~70%, e.g., `85–125` images including existing `10` verified hard negatives)
   - `val` (~20%, e.g., `25–35` images including existing `8` verified hard negatives)
   - `test` (~10%, e.g., `15–20` images including existing `10` verified hard negatives)
2. Annotate tight YOLO bounding boxes (`class_id = 0` for `terminal_corrosion`) using **LabelImg**, **CVAT**, or **Roboflow Annotate** following `data/stage5_battery_defects/annotation_guidelines.md`:
   - Label separate corroded posts (`+` and `-`) as separate class `0` boxes.
   - Keep `0`-line empty `.txt` labels for healthy clean-terminal hard negatives.
3. Place images in `data/stage5_battery_defects/images/{train,val,test}/` and matching `.txt` files in `data/stage5_battery_defects/labels/{train,val,test}/`.

---

## Step 3: Validate Integrity Before Any Training
```powershell
.\.venv\Scripts\python.exe -m ml.datasets.stage5_battery_defect_audit
```
Confirm: `Integrity OK : True`, `exact_duplicates: []`, `cross_split_leaks: []`, and sufficient `class 0` boxes across `train` and `val`.

---

## Step 4: RTX 3050 Laptop Benchmark, Training, Evaluation & Integration
Run on the RTX 3050 (`4 GB` VRAM, CUDA PyTorch) laptop:
```powershell
# 1. Pre-flight check & AMP compatibility check
python ml\training\train_stage5_battery_defects.py --dry-run

# 2. Conservative 4 GB VRAM GPU benchmark (batch=2, imgsz=640, workers=0)
python ml\training\train_stage5_battery_defects.py --benchmark

# 3. Launch Stage 5 training (saves separate weights under runs/detect/stage5_battery_defects_yolov8n/)
python ml\training\train_stage5_battery_defects.py

# 4. Tune confidence/IoU ONLY on validation split
python ml\evaluation\validate_stage5_battery_defects.py --split val

# 5. Single final held-out test evaluation (no further threshold tuning)
python ml\evaluation\validate_stage5_battery_defects.py --split test

# 6. End-to-end two-stage battery diagnosis + visual prediction check
python ml\inference\stage5_battery_pipeline.py path\to\engine_bay_test.jpg
```
*(If running single-class `terminal_corrosion` before collecting `casing_damage` (`class 1`), verify `stage5_battery_defect_audit.py` / `stage5_battery_defects_yolov8n.yaml` thresholds match the single active class before launching training.)*
