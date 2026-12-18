"""
Stage 5 Battery Defect Detection Training Pipeline (Model 2).

Trains YOLOv8 Nano on cropped battery defect data (`data/stage5_battery_defects/`).
Strictly enforces dataset readiness, corruption/leakage checks, separate checkpointing,
and pre-launch runtime/AMP compatibility checks before training starts.
"""

import argparse
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.stage5_battery_defect_audit import audit_stage5_dataset
from ml.training.train_stage4_components import (
    inspect_environment,
    load_training_config,
    resolve_path,
    verify_cuda_amp_compatibility,
    write_runtime_dataset_yaml,
)


def resolve_amp_setting(cfg: Dict[str, Any], target_device: str, amp_arg: str) -> tuple[bool, str]:
    """Determines whether AMP should be enabled based on hardware and compatibility verification."""
    if target_device.lower() == "cpu":
        return False, "CPU execution requested; CUDA AMP disabled."
    if amp_arg == "false":
        return False, "Explicitly disabled via --amp false."
    if amp_arg == "true" or cfg.get("amp_verify_before_enable", True):
        return verify_cuda_amp_compatibility(target_device)
    amp_val = bool(cfg.get("amp", False))
    return amp_val, f"Configured directly (amp={amp_val})."


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5 Battery Defect Detector (YOLOv8n) Training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("ml/config/stage5_battery_defects_yolov8n.yaml"),
        help="Path to Stage 5 YAML config",
    )
    parser.add_argument("--data", type=Path, default=None, help="Override path to Stage 5 data.yaml")
    parser.add_argument("--device", type=str, default=None, help="Override device ('0' or 'cpu')")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--amp", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Run pre-flight checks only without training")
    parser.add_argument("--benchmark", action="store_true", help="Run 1-epoch temporary benchmark before training")
    parser.add_argument("--overwrite", action="store_true", help="Allow reusing an existing best.pt directory")
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    cfg = load_training_config(cfg_path)
    data_yaml = resolve_path(args.data or cfg["data"])
    data_root = data_yaml.parent

    target_device = str(args.device if args.device is not None else cfg.get("device", "0"))
    target_batch = int(args.batch if args.batch is not None else cfg.get("batch", 2))
    target_epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 100))
    cpu_threads = cfg.get("cpu_threads")
    if target_device.lower() == "cpu" and cpu_threads:
        import torch
        torch.set_num_threads(int(cpu_threads))

    env = inspect_environment()
    amp_enabled, amp_reason = resolve_amp_setting(cfg, target_device, args.amp)
    audit = audit_stage5_dataset(
        data_root,
        min_train_images=int(cfg.get("min_train_images", 40)),
        min_val_images=int(cfg.get("min_val_images", 10)),
        min_boxes_per_class=int(cfg.get("min_boxes_per_class", 15)),
    )

    project_dir = resolve_path(cfg.get("project", "runs/detect"))
    run_name = str(cfg.get("name", "stage5_battery_defects_yolov8n"))
    run_dir = project_dir / run_name
    existing_best = run_dir / "weights" / "best.pt"

    print("=" * 72)
    print(" Stage 5 Battery Defect Detector Pre-Flight Check")
    print("=" * 72)
    print(f" Config File       : {cfg_path}")
    print(f" Dataset YAML      : {data_yaml}")
    print(f" Output Directory  : {run_dir}")
    print(f" Target Device     : {target_device} | Batch={target_batch} | Epochs={target_epochs}")
    print(f" AMP Resolved      : {amp_enabled} ({amp_reason})")
    print(f" System RAM        : {env['ram_available_gb']} GB free / {env['ram_total_gb']} GB total")
    print(f" Dataset Integrity : {audit['integrity_ok']} | Ready: {audit['ready_for_training']}")
    print(f" Images / Boxes    : {audit['total_images']} images / {audit['total_boxes']} boxes {audit['class_boxes']}")
    print("=" * 72)

    if args.dry_run:
        if not audit["ready_for_training"]:
            print("[DRY-RUN] Dataset is NOT ready for training:")
            for issue in audit.get("readiness_issues", []) + audit.get("errors", []):
                print(f"  - {issue}")
        print("[DRY-RUN] Pre-flight check completed. Training was NOT started.")
        return 0 if audit["integrity_ok"] else 1

    if not audit["ready_for_training"]:
        print("[ABORT] Stage 5 dataset failed readiness gate:", file=sys.stderr)
        for issue in audit.get("errors", []) + audit.get("readiness_issues", []):
            print(f"  - {issue}", file=sys.stderr)
        return 1

    if existing_best.exists() and not args.overwrite:
        print(f"[ABORT] Existing checkpoint found at {existing_best}. Pass --overwrite to reuse.", file=sys.stderr)
        return 1

    if target_device.lower() != "cpu" and not env["cuda_available"]:
        print("[ABORT] CUDA GPU requested, but CUDA is unavailable. Pass --device cpu if intended.", file=sys.stderr)
        return 1

    from ultralytics import YOLO

    runtime_yaml = write_runtime_dataset_yaml(data_yaml, PROJECT_ROOT / "temp", )
    # Keep runtime YAML cleanly named per stage so it never collides with Stage 4
    stage5_runtime_yaml = PROJECT_ROOT / "temp" / "runtime_stage5_battery_defects.yaml"
    shutil.move(str(runtime_yaml), str(stage5_runtime_yaml))

    model = YOLO(str(cfg.get("model", "yolov8n.pt")))

    if args.benchmark:
        bench_name = "_bench_stage5_tmp"
        bench_dir = project_dir / bench_name
        if bench_dir.exists():
            shutil.rmtree(bench_dir)
        t0 = time.perf_counter()
        model.train(
            data=str(stage5_runtime_yaml),
            epochs=1,
            batch=target_batch,
            imgsz=int(cfg.get("imgsz", 640)),
            device=target_device,
            workers=int(cfg.get("workers", 0)),
            amp=amp_enabled,
            cache=bool(cfg.get("cache", False)),
            val=True,
            save=False,
            plots=False,
            project=str(project_dir),
            name=bench_name,
            exist_ok=True,
        )
        elapsed = time.perf_counter() - t0
        if bench_dir.exists():
            shutil.rmtree(bench_dir)
        print(f"[BENCHMARK] 1-epoch Stage 5 benchmark completed in {elapsed:.2f}s (estimated {target_epochs} epochs: {elapsed * target_epochs / 60:.1f} min).")
        return 0

    model.train(
        data=str(stage5_runtime_yaml),
        epochs=target_epochs,
        batch=target_batch,
        imgsz=int(cfg.get("imgsz", 640)),
        device=target_device,
        workers=int(cfg.get("workers", 0)),
        amp=amp_enabled,
        seed=int(cfg.get("seed", 42)),
        deterministic=bool(cfg.get("deterministic", True)),
        optimizer=str(cfg.get("optimizer", "AdamW")),
        lr0=float(cfg.get("lr0", 0.001)),
        lrf=float(cfg.get("lrf", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
        warmup_epochs=float(cfg.get("warmup_epochs", 3.0)),
        patience=int(cfg.get("patience", 20)),
        hsv_h=float(cfg.get("hsv_h", 0.015)),
        hsv_s=float(cfg.get("hsv_s", 0.5)),
        hsv_v=float(cfg.get("hsv_v", 0.4)),
        degrees=float(cfg.get("degrees", 10.0)),
        translate=float(cfg.get("translate", 0.1)),
        scale=float(cfg.get("scale", 0.3)),
        fliplr=float(cfg.get("fliplr", 0.5)),
        mosaic=float(cfg.get("mosaic", 0.5)),
        close_mosaic=int(cfg.get("close_mosaic", 10)),
        cache=bool(cfg.get("cache", False)),
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        save=bool(cfg.get("save", True)),
        save_period=int(cfg.get("save_period", 10)),
        val=bool(cfg.get("val", True)),
        plots=bool(cfg.get("plots", True)),
        verbose=bool(cfg.get("verbose", True)),
    )
    print(f"[SUCCESS] Stage 5 training finished. Checkpoints saved under: {run_dir / 'weights'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
