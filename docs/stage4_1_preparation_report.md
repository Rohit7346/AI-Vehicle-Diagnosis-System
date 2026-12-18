# Stage 4.1 — YOLOv8 Nano Training Preparation Report

**Project:** AI-Powered Multimodal Vehicle Fault Detection and Diagnosis System  
**Configuration File:** [ml/config/stage4_1_yolov8n.yaml](../ml/config/stage4_1_yolov8n.yaml)  
**Training Script:** [ml/training/train_stage4_components.py](../ml/training/train_stage4_components.py)  
**Output Directory:** `runs/detect/stage4_1_yolov8n/`  
**Execution Status:** **NOT STARTED** (Awaiting explicit user approval before training)

---

## 1. Environment Compatibility

### A. Live Environment Observed on Current Session Workstation (`Student.RUASDT-2526-192`)
| Component | Observed Value | Notes |
|---|---|---|
| Python | `3.12.10` (`.venv\Scripts\python.exe`) | System Python is also `3.12.10` |
| PyTorch | `2.15.0+cpu` (`CUDA compiled: None`) | **CPU-only wheel** |
| Torchvision | `0.29.2+cpu` | CPU-only wheel (`torchvision.ops.nms` verified on CPU) |
| Ultralytics | `8.4.229` | Loaded cleanly (`torch_safe_load` present) |
| CUDA Available | `False` (`nvidia-smi` not present) | **No discrete NVIDIA GPU on this machine** |
| Display Hardware | `Intel(R) Graphics` (`AdapterRAM: 4293918720` bytes) | Integrated GPU only |
| System RAM | `2.18 GB` free / `15.46 GB` total (`14.1%` free) | Tight free RAM due to open background apps |

> **Important Honesty Note:** Because this IDE session is currently running on the CPU-only workstation (`Student.RUASDT-2526-192`), CUDA execution with `Python 3.13.3` + `PyTorch 2.6.0+cu124` + `RTX 3050` could not be directly executed here and must be verified with `--dry-run` on your laptop before launching training.

### B. Target RTX 3050 Laptop Stack Assessment (`Python 3.13.3`, `PyTorch 2.6.0+cu124`, `Ultralytics 8.4.210`, `RTX 3050 4 GB`)
1. **Python `3.13.3` + PyTorch `2.6.0+cu124`:** Supported officially (PyTorch 2.6 was the first stable release providing `cp313-win_amd64` `cu124` wheels). Standard eager training + CUDA cuDNN works well on Windows, while `torch.compile` / Triton is unsupported on Windows (not used by default in YOLOv8).
2. **PyTorch `2.6.0` `weights_only=True` Change:** PyTorch 2.6 changed `torch.load(..., weights_only=True)` by default. Ultralytics `8.4.x` (`8.4.210`) wraps checkpoint loading via `torch_safe_load` / `SerializationPatch`; nonetheless, loading `yolov8n.pt` on Python `3.13.3` + PyTorch `2.6.0+cu124` should be verified in a 5-second non-training check before a full 100-epoch run.
3. **`torchvision` CUDA Alignment:** A frequent Windows `pip` failure occurs when `torch==2.6.0+cu124` is installed alongside a CPU-only `torchvision` wheel, triggering `NotImplementedError: Could not run 'torchvision::nms' with arguments from the 'CUDA' backend` during validation NMS. `train_stage4_components.py` now runs an explicit CUDA `torchvision.ops.nms` probe inside `verify_cuda_amp_compatibility()`.
4. **AMP Compatibility Gate:** Rather than blindly enabling `amp: true`, [ml/config/stage4_1_yolov8n.yaml](../ml/config/stage4_1_yolov8n.yaml) defaults to `amp: false` with `amp_verify_before_enable: true`. At runtime on GPU `0`, `verify_cuda_amp_compatibility()` tests compute capability (`>= 7.0`; RTX 3050 Ampere is `sm_86`), CUDA `torchvision.ops.nms`, and a finite FP16 `torch.amp.autocast("cuda")` + `GradScaler` step before enabling AMP.

---

## 2. Dataset Verification

Verified `data/processed/stage4_0_four_class/data.yaml` (read-only; `0` files modified):
- **Classes (`nc: 4`):** `0: engine_bay`, `1: battery`, `2: coolant_reservoir`, `3: fuse_box`
- **Paths & Pairing:** `train/images`, `val/images`, `test/images` and paired `labels/` all resolve with 100% 1:1 pairing:
  - `train`: `507` images, `507` labels, `700` boxes (`{0: 129, 1: 299, 2: 136, 3: 136}`, `0` empty)
  - `val`: `145` images, `145` labels, `195` boxes (`{0: 34, 1: 89, 2: 37, 3: 35}`, `0` empty)
  - `test`: `71` images, `71` labels, `91` boxes (`{0: 16, 1: 39, 2: 20, 3: 16}`, `1` documented hard-negative empty label `test/s4_eb_0167.txt`)
  - **Total:** `723` images, `723` labels, `986` boxes
- **Automated Dataset Suite (`tests/test_stage4_integration.py`):** **`5 passed in 20.63s`** (`0` corrupt images, `0` SHA-256 duplicates, `0` cross-split leakage, all coordinates normalized in `[0, 1]`).

---

## 3. GPU, Checkpoints, and Memory Assessment

- **Existing Checkpoints & Output Directory Audit:**
  - `ml/weights/` contains only `.gitkeep` and `README.md` (no Stage 3 checkpoint exists here; nothing overwritten).
  - `runs/detect/stage4_1_yolov8n/weights/` exists and is **empty** (`0` `.pt` files).
  - `train_stage4_components.py` aborts if `runs/detect/stage4_1_yolov8n/weights/best.pt` already exists unless `--overwrite` is explicitly passed, and never writes into `ml/weights/`.
- **RTX 3050 Laptop (4 GB VRAM) Memory Assessment:**
  - Windows WDDM desktop compositor (`dwm.exe`) + open IDE/browsers typically consume `0.4–0.9 GB` VRAM, leaving `~3.1–3.6 GB` free.
  - With `yolov8n.pt` (~3.2M parameters), `imgsz: 640`, and **`batch: 2`**, peak VRAM stays comfortably around `~0.9–1.3 GB` (FP32) or `~0.7–1.0 GB` (verified AMP FP16), leaving substantial headroom even during `mosaic: 1.0` batches and `plots: true` validation.
  - System RAM: Ensure at least `4+ GB` free system RAM on the laptop before launching (`workers: 0` avoids worker-process RAM duplication on Windows). On this lab workstation, only `2.18 GB` of `15.46 GB` RAM was free during inspection.

---

## 4. Prepared Training Configuration

Updated in [ml/config/stage4_1_yolov8n.yaml](../ml/config/stage4_1_yolov8n.yaml) and executed via [ml/training/train_stage4_components.py](../ml/training/train_stage4_components.py):

| Parameter | Value | Rationale |
|---|---|---|
| `data` | `data/processed/stage4_0_four_class/data.yaml` | Stage 4.0 validated 4-class dataset |
| `model` | `yolov8n.pt` | YOLOv8 Nano backbone (transfer learning) |
| `imgsz` | `640` | Standard input resolution |
| `epochs` | `100` | Initial full training schedule (`patience: 25`) |
| `batch` | `2` | Initial conservative batch size for 4 GB VRAM safety |
| `workers` | `0` | Main-process loading for Windows stability |
| `optimizer` | `AdamW` | `lr0: 0.001`, `lrf: 0.01`, `weight_decay: 0.0005`, `warmup_epochs: 3.0` |
| `seed` / `deterministic` | `42` / `true` | Reproducible run initialization and cuDNN determinism |
| `device` | `"0"` | CUDA GPU `0` (script aborts safely if CUDA is unavailable) |
| `amp` / `amp_verify_before_enable` | `false` / `true` | AMP enabled **only** if runtime CUDA FP16 + `torchvision::nms` check passes |
| `project` / `name` | `runs/detect` / `stage4_1_yolov8n` | Separate output folder (`save: true`, `save_period: 10`, `plots: true`) |

---

## 5. Potential Risks

1. **`batch=2` BatchNorm Variance:** Smaller batch sizes (`2` images/step across `254` steps/epoch for `507` train images) produce noisier BatchNorm running statistics than `batch=8/16`, though Mosaic + AdamW + YOLO EMA help mitigate oscillation.
2. **Pretrained Weight Fetch (`yolov8n.pt`):** `yolov8n.pt` is not currently present in the workspace; first launch requires internet access (~6.2 MB download) unless placed manually in the root directory.
3. **PyTorch `2.6.0` + Python `3.13.3` Weight Deserialization / CUDA Wheel Pairing:** Must confirm `torchvision` matches `+cu124` (not `+cpu`) and `YOLO("yolov8n.pt")` deserializes cleanly under PyTorch `2.6.0` on Python `3.13.3`.
4. **WDDM VRAM Contention & `deterministic=True`:** Background Chromium/IDE windows on a 4 GB laptop GPU can reduce free VRAM below safe limits; `deterministic=True` may slow training ~5–15% on some convolution backward ops.
5. **Dataset Class Characteristics:** `battery` (`427` boxes) outnumbers `engine_bay` (`179`), `coolant_reservoir` (`193`), and `fuse_box` (`187`) by ~2.3x, and `engine_bay` images do not carry sub-component boxes (`battery`/`coolant`/`fuse_box`).
6. **Current Workstation vs. Laptop Sync:** Local repo edits on `Student.RUASDT-2526-192` (`batch: 2`, gated AMP) are not yet pushed until committed/pushed from an authenticated session (and previous commit `29a22be` is already synced with `origin/main`).

---

## 6. Required Pre-Launch Fixes / Checks on RTX 3050 Laptop

1. **Before running on the RTX 3050 laptop**, verify exact CUDA wheel alignment and pretrained load compatibility in the laptop's Python `3.13.3` environment:
   ```powershell
   python ml/training/train_stage4_components.py --dry-run
   python -c "from ultralytics import YOLO; m = YOLO('yolov8n.pt'); print('Loaded OK:', len(m.model.names))"
   ```
2. Close heavy GPU/RAM browser tabs before launch so `free_vram_mb >= 3000 MB` and system RAM has ample headroom.
3. Keep `batch=2` initially for epoch 1–5; monitor peak VRAM (`nvidia-smi`), and only increase to `batch=4` in a later run if `>= 1.5 GB` VRAM remains free and validation convergence warrants smoother BatchNorm statistics.

---

## 7. Final Recommendation

- **On RTX 3050 Laptop (`Python 3.13.3`, `PyTorch 2.6.0+cu124`, `Ultralytics 8.4.210`):** **CONDITIONAL GO** — configuration, dataset, and safety checks are ready; execute `--dry-run` + `YOLO('yolov8n.pt')` verification on the laptop first to confirm `torchvision::nms` CUDA + AMP pass cleanly, then await your explicit approval to launch training.
- **On Current Lab Workstation (`Intel(R) Graphics`, `Python 3.12.10`, `torch 2.15.0+cpu`):** **NO-GO for GPU training** (hardware GPU and CUDA PyTorch are absent here; `--dry-run` verifies config/dataset only).
