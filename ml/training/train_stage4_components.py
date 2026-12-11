"""
Stage 4.1 Four-Class YOLOv8 Nano Training Pipeline.

Prepares, validates, and (when explicitly executed without --dry-run) runs YOLOv8n
training on the verified Stage 4.0 dataset (`data/processed/stage4_0_four_class/data.yaml`).

Safety guarantees:
- Read-only verification of Stage 4.0 dataset before training.
- Never overwrites Stage 3 datasets, checkpoints, or `ml/weights/component_detector_best.pt`.
- Verifies CUDA GPU and PyTorch CUDA compatibility before attempting GPU training.
- Supports `--dry-run` for zero-training pre-flight configuration & hardware inspection.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPECTED_FOUR_CLASSES = {
    0: "engine_bay",
    1: "battery",
    2: "coolant_reservoir",
    3: "fuse_box",
}


def inspect_environment() -> Dict[str, Any]:
    """Inspects Python, PyTorch, Torchvision, Ultralytics, CUDA, and GPU state."""
    import torch
    import torchvision
    import ultralytics

    cuda_available = torch.cuda.is_available()
    gpus: List[Dict[str, Any]] = []
    if cuda_available:
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_vram_mb": round(props.total_memory / (1024**2), 1),
                    "free_vram_mb": round(free_b / (1024**2), 1),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )

    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torchvision_version": torchvision.__version__,
        "ultralytics_version": ultralytics.__version__,
        "cuda_available": cuda_available,
        "gpus": gpus,
    }


def verify_stage4_dataset(dataset_yaml_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    Validates Stage 4.0 dataset YAML, split directories, 1:1 image-label pairing,
    class IDs (0..3), and normalized YOLO bounding-box coordinates without modifying files.
    """
    if not dataset_yaml_path.exists():
        return False, {"error": f"Dataset YAML not found: {dataset_yaml_path}"}

    with open(dataset_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    names = data_cfg.get("names", {})
    nc = data_cfg.get("nc")
    normalized_names = {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {}
    if nc != 4 or normalized_names != EXPECTED_FOUR_CLASSES:
        return False, {
            "error": f"Class specification mismatch: nc={nc}, names={normalized_names}, expected={EXPECTED_FOUR_CLASSES}"
        }

    raw_base = data_cfg.get("path", ".")
    base_dir = Path(raw_base) if Path(raw_base).is_absolute() else (dataset_yaml_path.parent / raw_base).resolve()

    split_summary: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    for split in ("train", "val", "test"):
        rel = data_cfg.get(split)
        if not rel:
            errors.append(f"Missing '{split}' key in {dataset_yaml_path}")
            continue
        img_dir = (base_dir / rel).resolve()
        lbl_dir = img_dir.parent / "labels"

        if not img_dir.is_dir():
            errors.append(f"Missing image directory for {split}: {img_dir}")
            continue
        if not lbl_dir.is_dir():
            errors.append(f"Missing label directory for {split}: {lbl_dir}")
            continue

        imgs = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS}
        lbls = {p.stem: p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}

        missing_lbls = sorted(imgs.keys() - lbls.keys())
        orphan_lbls = sorted(lbls.keys() - imgs.keys())
        if missing_lbls:
            errors.append(f"{split}: {len(missing_lbls)} images missing labels")
        if orphan_lbls:
            errors.append(f"{split}: {len(orphan_lbls)} orphan labels")

        box_counts = {c: 0 for c in range(4)}
        empty_labels: List[str] = []
        for stem, lp in sorted(lbls.items()):
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels.append(f"{split}/{lp.name}")
                continue
            for ln_idx, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"{split}/{lp.name}:{ln_idx} invalid token count ({len(parts)})")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{split}/{lp.name}:{ln_idx} non-numeric label values")
                    continue
                if cid not in EXPECTED_FOUR_CLASSES:
                    errors.append(f"{split}/{lp.name}:{ln_idx} invalid class ID {cid}")
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"{split}/{lp.name}:{ln_idx} out-of-bounds box ({xc}, {yc}, {w}, {h})")
                    continue
                box_counts[cid] += 1

        split_summary[split] = {
            "images": len(imgs),
            "labels": len(lbls),
            "boxes": sum(box_counts.values()),
            "class_boxes": box_counts,
            "empty_labels": empty_labels,
        }

    return len(errors) == 0, {
        "dataset_yaml": str(dataset_yaml_path.resolve()),
        "base_dir": str(base_dir),
        "nc": nc,
        "names": normalized_names,
        "splits": split_summary,
        "errors": errors,
    }


def load_training_config(cfg_path: Path) -> Dict[str, Any]:
    """Loads Stage 4.1 hyperparameter and training configuration YAML."""
    if not cfg_path.exists():
        raise FileNotFoundError(f"Training configuration file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4.1 YOLOv8n Four-Class Component Training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/config/stage4_1_yolov8n.yaml"),
        help="Path to Stage 4.1 training YAML configuration",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional override path to Stage 4.0 data.yaml",
    )
    parser.add_argument("--device", type=str, default=None, help="Override compute device (e.g. '0' or 'cpu')")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--dry-run", action="store_true", help="Verify environment, dataset, and config without training")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an experiment directory that already contains weights/best.pt",
    )
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    cfg = load_training_config(cfg_path)

    data_yaml = resolve_path(args.data or cfg["data"])
    env = inspect_environment()
    ds_ok, ds_info = verify_stage4_dataset(data_yaml)

    target_device = str(args.device if args.device is not None else cfg.get("device", "0"))
    target_batch = int(args.batch if args.batch is not None else cfg.get("batch", 4))
    target_epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 100))
    project_dir = resolve_path(cfg.get("project", "runs/detect"))
    run_name = str(cfg.get("name", "stage4_1_yolov8n"))
    run_dir = project_dir / run_name
    existing_best = run_dir / "weights" / "best.pt"

    print("=" * 72)
    print(" Stage 4.1 YOLOv8n Training Pre-Flight Check")
    print("=" * 72)
    print(f" Config File       : {cfg_path}")
    print(f" Dataset YAML      : {data_yaml}")
    print(f" Output Directory  : {run_dir}")
    print(f" Model / Imgsz     : {cfg.get('model', 'yolov8n.pt')} / {cfg.get('imgsz', 640)}")
    print(f" Epochs / Batch    : {target_epochs} / {target_batch}")
    print(f" Optimizer / Workers: {cfg.get('optimizer', 'AdamW')} / {cfg.get('workers', 0)}")
    print(f" Seed / Deterministic: {cfg.get('seed', 42)} / {cfg.get('deterministic', True)}")
    print(f" AMP / Target Dev  : {cfg.get('amp', True)} / {target_device}")
    print(f" Python / PyTorch  : {env['python_version']} / {env['torch_version']}")
    print(f" CUDA Compiled     : {env['torch_cuda_version']} (available={env['cuda_available']})")
    if env["gpus"]:
        for g in env["gpus"]:
            print(f" GPU[{g['index']}]            : {g['name']} ({g['total_vram_mb']} MB total, {g['free_vram_mb']} MB free)")
    else:
        print(" GPU               : None detected by PyTorch CUDA")
    print("=" * 72)

    if not ds_ok:
        print("[ERROR] Stage 4.0 dataset verification failed:", file=sys.stderr)
        for err in ds_info.get("errors", [ds_info.get("error", "Unknown error")]):
            print(f"  - {err}", file=sys.stderr)
        return 1

    for sp in ("train", "val", "test"):
        s = ds_info["splits"][sp]
        print(f" Dataset {sp:<5}     : {s['images']} images, {s['labels']} labels, {s['boxes']} boxes {s['class_boxes']}")

    if existing_best.exists() and not args.overwrite:
        print(
            f"[ABORT] Existing checkpoint found at {existing_best}. Pass --overwrite to reuse this directory.",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        print("\n[DRY-RUN] Verification complete. Training was NOT started.")
        if target_device != "cpu" and not env["cuda_available"]:
            print(
                "[WARNING] Target config requests CUDA device '0', but CUDA is not available in the current "
                "PyTorch/hardware environment. Install CUDA PyTorch on an RTX 3050 machine, or pass `--device cpu` "
                "for slow CPU fallback.",
                file=sys.stderr,
            )
        return 0

    if target_device != "cpu" and not env["cuda_available"]:
        print(
            "[ABORT] GPU device requested ('%s'), but torch.cuda.is_available() is False (PyTorch %s). "
            "Do NOT start unintended CPU training silently. Run on an RTX 3050 workstation with CUDA-enabled PyTorch, "
            "or pass `--device cpu` explicitly." % (target_device, env["torch_version"]),
            file=sys.stderr,
        )
        return 1

    from ultralytics import YOLO

    model = YOLO(str(cfg.get("model", "yolov8n.pt")))
    model.train(
        data=str(data_yaml),
        epochs=target_epochs,
        batch=target_batch,
        imgsz=int(cfg.get("imgsz", 640)),
        device=target_device,
        workers=int(cfg.get("workers", 0)),
        amp=bool(cfg.get("amp", True)),
        seed=int(cfg.get("seed", 42)),
        deterministic=bool(cfg.get("deterministic", True)),
        optimizer=str(cfg.get("optimizer", "AdamW")),
        lr0=float(cfg.get("lr0", 0.001)),
        lrf=float(cfg.get("lrf", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
        warmup_epochs=float(cfg.get("warmup_epochs", 3.0)),
        patience=int(cfg.get("patience", 25)),
        hsv_h=float(cfg.get("hsv_h", 0.015)),
        hsv_s=float(cfg.get("hsv_s", 0.7)),
        hsv_v=float(cfg.get("hsv_v", 0.4)),
        degrees=float(cfg.get("degrees", 10.0)),
        translate=float(cfg.get("translate", 0.1)),
        scale=float(cfg.get("scale", 0.5)),
        fliplr=float(cfg.get("fliplr", 0.5)),
        mosaic=float(cfg.get("mosaic", 1.0)),
        close_mosaic=int(cfg.get("close_mosaic", 10)),
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        save=bool(cfg.get("save", True)),
        save_period=int(cfg.get("save_period", 10)),
        val=bool(cfg.get("val", True)),
        plots=bool(cfg.get("plots", True)),
        verbose=bool(cfg.get("verbose", True)),
    )
    print(f"\n[SUCCESS] Stage 4.1 training completed. Checkpoints saved under: {run_dir / 'weights'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
