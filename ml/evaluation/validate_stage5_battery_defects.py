"""
Stage 5 Battery Defect Validation & Evaluation Script.

Evaluates a trained Stage 5 checkpoint strictly on `val` by default
(reserving `test` for one final un-tuned evaluation) without mutating datasets.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.base_model import ModelWeightsNotFoundError
from ml.training.train_stage4_components import resolve_path, write_runtime_dataset_yaml


def evaluate_stage5_model(
    weights_path: Path,
    data_yaml: Path,
    split: str = "val",
    device: str = "cpu",
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    output_dir: Path = Path("runs/detect/stage5_battery_defects_val"),
) -> Dict[str, Any]:
    """Runs YOLO evaluation on the specified split and exports structured metrics."""
    weights = resolve_path(weights_path)
    data_cfg = resolve_path(data_yaml)
    if not weights.is_file():
        raise ModelWeightsNotFoundError(
            f"Stage 5 battery defect weights not found at '{weights}'. Train Model 2 first."
        )
    if not data_cfg.is_file():
        raise FileNotFoundError(f"Stage 5 dataset YAML not found: {data_cfg}")

    from ultralytics import YOLO

    runtime_yaml = write_runtime_dataset_yaml(data_cfg, PROJECT_ROOT / "temp")
    eval_yaml = PROJECT_ROOT / "temp" / "runtime_stage5_eval.yaml"
    shutil.move(str(runtime_yaml), str(eval_yaml))

    out_path = resolve_path(output_dir)
    model = YOLO(str(weights))
    val_kwargs: Dict[str, Any] = {
        "data": str(eval_yaml),
        "split": split,
        "device": device,
        "project": str(out_path.parent),
        "name": out_path.name,
        "exist_ok": True,
        "plots": True,
        "verbose": False,
    }
    if conf is not None:
        val_kwargs["conf"] = conf
    if iou is not None:
        val_kwargs["iou"] = iou

    metrics = model.val(**val_kwargs)
    names = {int(k): str(v) for k, v in model.names.items()} if model.names else {}
    per_class: Dict[str, Dict[str, float]] = {}
    if hasattr(metrics.box, "ap_class_index"):
        for idx, cid in enumerate(metrics.box.ap_class_index.tolist()):
            p, r, ap50, ap50_95 = metrics.box.class_result(idx)
            per_class[names.get(int(cid), str(cid))] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "mAP50": round(float(ap50), 4),
                "mAP50_95": round(float(ap50_95), 4),
            }

    summary = {
        "weights_path": str(weights),
        "split": split,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "per_class": per_class,
    }

    metrics_json = out_path / f"metrics_{split}.json"
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 5 Battery Defect Detector")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/detect/stage5_battery_defects_yolov8n/weights/best.pt"),
    )
    parser.add_argument("--data", type=Path, default=Path("data/stage5_battery_defects/data.yaml"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    args = parser.parse_args()

    try:
        res = evaluate_stage5_model(args.weights, args.data, args.split, args.device, args.conf, args.iou)
        print(json.dumps(res, indent=2))
        return 0
    except ModelWeightsNotFoundError as exc:
        print(f"[AWAITING_WEIGHTS] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
