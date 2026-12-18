"""
Stage 5 Battery Defect Dataset Validator & Integrity Auditor.

Verifies `data/stage5_battery_defects/` before training:
- Dataset YAML (`nc: 2`, `0: terminal_corrosion`, `1: casing_damage`, resolved split dirs)
- 1:1 image-label pairing (supporting empty `.txt` labels for healthy hard-negative crops)
- YOLO 5-token syntax, valid class IDs `{0, 1}`, normalized `[0, 1]` coordinates, positive box dims
- Image corruption check, exact SHA-256 duplicate check, and `dHash` cross-split leakage check
- Training readiness gate (`ready_for_training` requires minimum labeled image thresholds)
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import ImageQualityAuditor, SUPPORTED_IMAGE_EXTS, make_long_path

EXPECTED_DEFECT_CLASSES = {
    0: "terminal_corrosion",
    1: "casing_damage",
}

SUPPORTED_STAGE5_ONTOLOGIES = (
    {0: "terminal_corrosion"},
    {0: "terminal_corrosion", 1: "casing_damage"},
)


def audit_stage5_dataset(
    dataset_root: Path = Path("data/stage5_battery_defects"),
    min_train_images: int = 40,
    min_val_images: int = 10,
    min_boxes_per_class: int = 15,
    near_dup_threshold: int = 4,
    cross_split_dhash_threshold: int = 6,
) -> Dict[str, Any]:
    """Audits Stage 5 battery defect dataset structure, labels, corruption, and leakage."""
    root = Path(dataset_root).resolve()
    yaml_path = root / "data.yaml"
    errors: List[str] = []
    warnings: List[str] = []

    if not yaml_path.is_file():
        return {
            "dataset_root": str(root),
            "yaml_valid": False,
            "integrity_ok": False,
            "ready_for_training": False,
            "errors": [f"Missing dataset YAML: {yaml_path}"],
            "warnings": [],
            "splits": {},
            "total_images": 0,
            "total_boxes": 0,
            "class_boxes": {0: 0, 1: 0},
        }

    with open(make_long_path(yaml_path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    raw_names = cfg.get("names", {})
    names = {int(k): str(v) for k, v in raw_names.items()} if isinstance(raw_names, dict) else {}
    active_classes = names if (cfg.get("nc") == len(names) and names in SUPPORTED_STAGE5_ONTOLOGIES) else None
    yaml_valid = active_classes is not None
    if not yaml_valid:
        errors.append(
            f"Invalid data.yaml classes: nc={cfg.get('nc')}, names={names}, expected one of {SUPPORTED_STAGE5_ONTOLOGIES}"
        )
        active_classes = EXPECTED_DEFECT_CLASSES

    raw_base = cfg.get("path", ".")
    base_dir = Path(raw_base) if Path(raw_base).is_absolute() else (root / raw_base).resolve()

    auditor = ImageQualityAuditor(near_duplicate_hamming_dist=near_dup_threshold)
    splits_out: Dict[str, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    total_class_boxes = Counter({cid: 0 for cid in active_classes})

    for sp in ("train", "val", "test"):
        rel_img = cfg.get(sp)
        if not rel_img:
            errors.append(f"Missing split key '{sp}' in data.yaml")
            continue
        img_dir = (base_dir / rel_img).resolve()
        # Support both `images/<split>` -> `labels/<split>` and `<split>/images` -> `<split>/labels`
        if img_dir.parent.name == "images":
            lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        else:
            lbl_dir = img_dir.parent / "labels"

        if not img_dir.is_dir():
            errors.append(f"Missing image directory: {img_dir}")
            continue
        if not lbl_dir.is_dir():
            errors.append(f"Missing label directory: {lbl_dir}")
            continue

        imgs = {p.stem: p for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS}
        lbls = {p.stem: p for p in sorted(lbl_dir.iterdir()) if p.is_file() and p.suffix.lower() == ".txt"}

        missing_lbls = sorted(imgs.keys() - lbls.keys())
        orphan_lbls = sorted(lbls.keys() - imgs.keys())
        for m in missing_lbls:
            errors.append(f"{sp}: image '{m}' missing label file")
        for o in orphan_lbls:
            errors.append(f"{sp}: orphan label '{o}.txt'")

        split_boxes = Counter({cid: 0 for cid in active_classes})
        empty_labels: List[str] = []
        corrupt_images: List[str] = []

        for stem, ip in imgs.items():
            q = auditor.inspect_single_image(ip)
            if q["is_corrupted"]:
                corrupt_images.append(ip.name)
                errors.append(f"{sp}/{ip.name}: corrupted image ({q.get('corruption_error')})")
                continue
            sha = hashlib.sha256(Path(make_long_path(ip)).read_bytes()).hexdigest()
            with Image.open(make_long_path(ip)) as im:
                rgb = im.convert("RGB")
                dh = auditor.compute_dhash(rgb)
                fdh = auditor.compute_dhash(ImageOps.mirror(rgb))
            records.append({"split": sp, "name": ip.name, "sha": sha, "dhash": dh, "fdh": fdh})

        for stem, lp in lbls.items():
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels.append(f"{sp}/{lp.name}")
                continue
            for ln_no, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"{sp}/{lp.name}:{ln_no} invalid token count {len(parts)}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    errors.append(f"{sp}/{lp.name}:{ln_no} non-numeric coordinate values")
                    continue
                if cid not in active_classes:
                    errors.append(f"{sp}/{lp.name}:{ln_no} invalid class ID {cid}")
                    continue
                eps = 1e-3
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(f"{sp}/{lp.name}:{ln_no} out-of-range YOLO coords ({xc}, {yc}, {w}, {h})")
                    continue
                if (xc - w / 2) < -eps or (xc + w / 2) > 1.0 + eps or (yc - h / 2) < -eps or (yc + h / 2) > 1.0 + eps:
                    errors.append(f"{sp}/{lp.name}:{ln_no} bbox extends outside normalized [0, 1] boundary")
                    continue
                split_boxes[cid] += 1
                total_class_boxes[cid] += 1

        splits_out[sp] = {
            "images": len(imgs),
            "labels": len(lbls),
            "boxes": sum(split_boxes.values()),
            "class_boxes": dict(split_boxes),
            "empty_labels": empty_labels,
            "corrupt_images": corrupt_images,
        }

    # Exact SHA-256 and dHash duplicate / cross-split leakage checks
    sha_map: Dict[str, List[str]] = {}
    for rec in records:
        sha_map.setdefault(rec["sha"], []).append(f"{rec['split']}/{rec['name']}")
    exact_dups = [paths for paths in sha_map.values() if len(paths) > 1]
    for grp in exact_dups:
        errors.append(f"Exact SHA-256 duplicate across: {grp}")

    near_dups: List[Dict[str, Any]] = []
    cross_split_leaks: List[Dict[str, Any]] = []
    for i in range(len(records)):
        r1 = records[i]
        for j in range(i + 1, len(records)):
            r2 = records[j]
            dist = auditor.hamming_distance(r1["dhash"], r2["dhash"])
            fdist = auditor.hamming_distance(r1["fdh"], r2["dhash"])
            if dist <= near_dup_threshold:
                near_dups.append({"a": f"{r1['split']}/{r1['name']}", "b": f"{r2['split']}/{r2['name']}", "dhash": dist})
                warnings.append(f"Near duplicate (dHash={dist}): {r1['split']}/{r1['name']} vs {r2['split']}/{r2['name']}")
            if r1["split"] != r2["split"] and (dist <= cross_split_dhash_threshold or fdist <= near_dup_threshold):
                cross_split_leaks.append({
                    "a": f"{r1['split']}/{r1['name']}",
                    "b": f"{r2['split']}/{r2['name']}",
                    "dhash": dist,
                    "flip_dhash": fdist,
                })
                errors.append(f"Cross-split leakage: {r1['split']}/{r1['name']} vs {r2['split']}/{r2['name']} (dHash={dist}, flip={fdist})")

    total_images = sum(s["images"] for s in splits_out.values())
    total_boxes = sum(s["boxes"] for s in splits_out.values())

    train_n = splits_out.get("train", {}).get("images", 0)
    val_n = splits_out.get("val", {}).get("images", 0)
    readiness_issues: List[str] = []
    if total_images == 0:
        readiness_issues.append("Dataset is currently empty (0 images). Collection and annotation required.")
    if train_n < min_train_images:
        readiness_issues.append(f"Train images={train_n} < minimum required {min_train_images}.")
    if val_n < min_val_images:
        readiness_issues.append(f"Validation images={val_n} < minimum required {min_val_images}.")
    for cid, cname in active_classes.items():
        if total_class_boxes[cid] < min_boxes_per_class:
            readiness_issues.append(f"Class {cid} ({cname}) boxes={total_class_boxes[cid]} < minimum {min_boxes_per_class}.")

    integrity_ok = len(errors) == 0
    ready_for_training = integrity_ok and len(readiness_issues) == 0

    return {
        "dataset_root": str(root),
        "yaml_valid": yaml_valid,
        "integrity_ok": integrity_ok,
        "ready_for_training": ready_for_training,
        "readiness_issues": readiness_issues,
        "errors": errors,
        "warnings": warnings,
        "splits": splits_out,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "class_boxes": dict(total_class_boxes),
        "exact_duplicates": exact_dups,
        "near_duplicates": near_dups,
        "cross_split_leaks": cross_split_leaks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Stage 5 Battery Defect Dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage5_battery_defects"))
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    result = audit_stage5_dataset(args.data_dir)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=" * 68)
        print(" Stage 5 Battery Defect Dataset Audit")
        print("=" * 68)
        print(f" Root             : {result['dataset_root']}")
        print(f" YAML Valid       : {result['yaml_valid']}")
        print(f" Integrity OK     : {result['integrity_ok']}")
        print(f" Ready for Train  : {result['ready_for_training']}")
        print(f" Total Images     : {result['total_images']}")
        print(f" Total Boxes      : {result['total_boxes']} {result['class_boxes']}")
        for sp, s in result["splits"].items():
            print(f"   {sp:<5}: {s['images']} imgs, {s['labels']} lbls, {s['boxes']} boxes {s['class_boxes']}")
        if result["readiness_issues"]:
            print(" Readiness Blockers:")
            for issue in result["readiness_issues"]:
                print(f"   - {issue}")
        if result["errors"]:
            print(" Integrity Errors:")
            for err in result["errors"]:
                print(f"   - {err}")
    return 0 if result["integrity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
