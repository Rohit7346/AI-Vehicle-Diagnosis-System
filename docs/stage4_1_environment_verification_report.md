# Stage 4.1 Environment Verification Report

**Project:** AI-Powered Multimodal Vehicle Fault Detection and Diagnosis System  
**Target Training Config:** [ml/config/stage4_1_yolov8n.yaml](../ml/config/stage4_1_yolov8n.yaml) (`training_config.yaml`)  
**Target Training Script:** [ml/training/train_stage4_components.py](../ml/training/train_stage4_components.py)  
**Expected Run Directory:** `runs/detect/stage4_1_yolov8n/`  
**Training Status:** **NOT STARTED** (Awaiting user approval & CUDA/GPU resolution)

---

## 1. Environment Audit Results (Observed on Current Machine)

| Check Item | Observed Value | Status / Note |
|---|---|---|
| Python Executable | `C:\Users\Student.RUASDT-2526-192\Desktop\AI-Vehicle-Diagnosis-System\.venv\Scripts\python.exe` | Active project `.venv` |
| Python Version | `3.12.10` (`MSC v.1943 64 bit (AMD64)`) | OK |
| PyTorch Version | `2.15.0+cpu` | **CPU-only build (`CUDA compiled: None`)** |
| Torchvision Version | `0.29.2+cpu` | **CPU-only build** |
| Ultralytics Version | `8.4.229` | OK |
| `torch.cuda.is_available()` | `False` | **CUDA Unavailable** |
| Hardware Display GPU | `Intel(R) Graphics` (`AdapterRAM: 4293918720` bytes, Driver `32.0.101.8991`) | **No NVIDIA RTX 3050 detected on this workstation** |
| `nvidia-smi` | Not found (`CommandNotFoundException`, absent from `System32` / `NVSMI`) | No NVIDIA GPU driver active |
| Host CPU & RAM | `Intel(R) Core(TM) Ultra 5 235` (`14` cores / `14` threads), `15.46 GB` RAM | Available for CPU fallback if requested |
| Available Disk Space (`C:`) | `351.5 GB` free (`122.36 GB` used / `473.86 GB` total) | Sufficient for checkpoints & logs |
| `yolov8n.pt` Base Weights | Not currently cached locally in project or user cache | Ultralytics downloads (~6 MB) on first launch |

Other verified dependencies from `scripts/verify_environment.py`: FastAPI `0.165.2`, Uvicorn `0.55.0`, Pydantic `2.14.4`, Pillow `13.0.0`, NumPy `1.26.4`, PyYAML `6.0.4`, OpenCV `4.11.0`.

---

## 2. Critical Compatibility Findings (No Packages Modified)

Per Stage 4.1 rules, Python and PyTorch packages were **not** altered automatically:

1. **Missing Discrete NVIDIA Hardware on Current Workstation:** Device Manager (`Get-PnpDevice -Class Display`) reports only integrated `Intel(R) Graphics`. The expected `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)` is not present on this machine.
2. **CPU-Only PyTorch Installation (`2.15.0+cpu`):** Even if transferred to or run on a machine with an RTX 3050 GPU, this `.venv` currently contains CPU-only `torch 2.15.0+cpu` and `torchvision 0.29.2+cpu` (`torch.version.cuda == None`).
3. **Training Script Safeguard:** `ml/training/train_stage4_components.py` defaults to `device: "0"` per `stage4_1_yolov8n.yaml` and **aborts before training** when `torch.cuda.is_available()` is `False`, preventing accidental multi-hour CPU training unless the user explicitly passes `--device cpu`.

---

## 3. GPU Memory Risks (Target RTX 3050 Laptop GPU â€” 4 GB VRAM)

When launching this configuration on the target **RTX 3050 Laptop GPU (4 GB VRAM)**:
- **Initial Setting (`batch: 4`, `imgsz: 640`, `amp: true`, `workers: 0`):** Chosen conservatively to keep peak training allocation well under `4 GB` (typically ~1.2â€“1.6 GB VRAM with AMP FP16 enabled).
- **WDDM Desktop Overhead Risk:** Windows reserves ~`0.3â€“0.6 GB` of the 4 GB VRAM for the display compositor (`dwm.exe`) and browsers/IDEs. Before launching, verify `free_vram_mb >= 3000 MB` via `nvidia-smi` or PyTorch pre-flight output.
- **Transient OOM Spikes:** Closing heavy GPU-backed applications (browsers, secondary Electron windows) and keeping `mosaic: 1.0` with `batch: 4` avoids first-epoch allocation failures during validation `plots=True` and NMS. Do **not** raise `batch` above `4` or enable `cache=ram` without verifying free VRAM first.
- **Windows Stability (`workers: 0`):** Avoids Windows `DataLoader` `spawn` IPC overhead and shared-memory exhaustion (`PAGEFILE` / commit spikes).

---

## 4. Recommended Next Options (Awaiting User Approval)

- **Option A (Recommended for RTX 3050 Laptop):** Transfer repo/Stage 4.0 dataset (`stage4_0_four_class/`) to the RTX 3050 Laptop, install CUDA-enabled PyTorch + Torchvision matching its NVIDIA driver, verify `train_stage4_components.py --dry-run` detects CUDA GPU 0, then launch training.
- **Option B (CPU-Only Fallback on Current Workstation):** Keep `.venv` unchanged and run `python ml/training/train_stage4_components.py --device cpu` (AMP automatically disabled on CPU; expect slow execution across 100 epochs of 507 images at `640x640`, or approve a smaller test epoch count first).
