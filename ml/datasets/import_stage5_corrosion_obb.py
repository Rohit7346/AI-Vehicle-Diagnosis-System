"""
Stage 5 Battery Terminal Corrosion OBB Dataset Staging Importer.

Safely imports `Car Battery Terminal Corrosion.v1i.yolov8-obb.zip` into an isolated
staging directory (`data/stage5_battery_defects_staging/`), combining it with the
visually verified clean hard-negative battery crops from `data/stage5_battery_defects/`.

Strictly read-only toward:
- The original uploaded ZIP archive
- Stage 4.0 integrated datasets & Stage 4.1 checkpoints
- Existing `data/stage5_battery_defects/` scaffold (never overwritten before user approval)
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any, Dict, List, Tuple
import zipfile
import yaml
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.stage5_battery_defect_audit import audit_stage5_dataset

DEFAULT_ZIP_PATH = Path(
    r"C:/Users/Student.RUASDT-2526-192/.gemini/antigravity/brain/0f523fd9-e262-49fd-9a62-63b9c9da251c/.user_uploaded/media_1797571540589_c4578fd6.zip"
)


def extract_prefix_group(filename: str) -> str:
    """Extracts the shared base scene/session prefix so variants stay in one split."""
    stem = filename.split(".rf.")[0]
    m = re.match(r"^(generated-[0-9a-f]+)-\d+$", stem)
    if m:
        return m.group(1)
    return re.sub(r"[-_]\d+$", "", stem)


def convert_obb_line_to_aabb(line: str) -> Dict[str, Any]:
    """
    Converts one YOLOv8 OBB annotation line (`cls x1 y1 x2 y2 x3 y3 x4 y4`) into
    standard axis-aligned YOLO detection (`cls xc yc w h`), recording rotation loss.
    """
    parts = line.strip().split()
    if len(parts) != 9:
        raise ValueError(f"Expected 9 OBB tokens, got {len(parts)}: '{line}'")

    cls_id = int(parts[0])
    if cls_id != 0:
        raise ValueError(f"Expected class ID 0, got {cls_id}")

    coords = [float(v) for v in parts[1:]]
    xs = [min(1.0, max(0.0, v)) for v in coords[0::2]]
    ys = [min(1.0, max(0.0, v)) for v in coords[1::2]]

    is_rotated = len({round(x, 4) for x in xs}) > 2 or len({round(y, 4) for y in ys}) > 2
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    xc = (min_x + max_x) / 2.0
    yc = (min_y + max_y) / 2.0
    w = max_x - min_x
    h = max_y - min_y

    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"Converted AABB out of bounds: ({xc}, {yc}, {w}, {h})")

    return {
        "class_id": cls_id,
        "xc": xc,
        "yc": yc,
        "w": w,
        "h": h,
        "yolo_line": f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}",
        "obb_points": [(xs[i], ys[i]) for i in range(4)],
        "is_rotated_obb": is_rotated,
    }


def _render_preview_sheet(items: List[Tuple[str, Path, List[Dict[str, Any]]]], out_path: Path, title_mode: str = "aabb") -> None:
    cols = 4
    rows = max(1, (len(items) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * 320, rows * 280), (22, 24, 30))
    d_sheet = ImageDraw.Draw(sheet)

    for idx, (caption, img_path, boxes) in enumerate(items):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        w, h = rgb.size
        dr = ImageDraw.Draw(rgb)
        for b in boxes:
            if title_mode == "obb_vs_aabb" and "obb_points" in b:
                pts = [(px * w, py * h) for px, py in b["obb_points"]]
                dr.polygon(pts + [pts[0]], outline=(0, 235, 255), width=3)
            xc, yc, bw, bh = b["xc"], b["yc"], b["w"], b["h"]
            x1, y1 = (xc - bw / 2) * w, (yc - bh / 2) * h
            x2, y2 = (xc + bw / 2) * w, (yc + bh / 2) * h
            dr.rectangle([x1, y1, x2, y2], outline=(255, 220, 0), width=2)
        rgb.thumbnail((310, 245))
        r, c = divmod(idx, cols)
        sheet.paste(rgb, (c * 320 + 5, r * 280 + 25))
        d_sheet.text((c * 320 + 6, r * 280 + 5), caption[:42], fill=(235, 240, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=92)


def run_staging_import(
    zip_path: Path = DEFAULT_ZIP_PATH,
    existing_negatives_dir: Path = Path("data/stage5_battery_defects"),
    staging_dir: Path = Path("data/stage5_battery_defects_staging"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Converts OBB archive into a grouped 70/20/10 split and stages with verified hard negatives."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Source OBB ZIP not found: {zip_path}")

    zip_sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    for sp in ("train", "val", "test"):
        (staging_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (staging_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    archive_docs: Dict[str, str] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for doc_name in ("README.roboflow.txt", "README.dataset.txt", "data.yaml"):
            if doc_name in zf.namelist():
                archive_docs[doc_name] = zf.read(doc_name).decode("utf-8", errors="replace")

        img_entries = sorted(n for n in zf.namelist() if "/images/" in n and not n.endswith("/"))
        for img_entry in img_entries:
            fn = Path(img_entry).name
            stem = Path(img_entry).stem
            orig_split = img_entry.split("/")[0]
            lbl_entry = f"{orig_split}/labels/{stem}.txt"
            if lbl_entry not in zf.namelist():
                raise FileNotFoundError(f"Missing label in archive for {img_entry}: {lbl_entry}")

            raw_lbl_lines = [ln.strip() for ln in zf.read(lbl_entry).decode("utf-8").splitlines() if ln.strip()]
            converted = [convert_obb_line_to_aabb(ln) for ln in raw_lbl_lines]
            grp = extract_prefix_group(fn)
            groups[grp].append(
                {
                    "img_entry": img_entry,
                    "lbl_entry": lbl_entry,
                    "orig_filename": fn,
                    "orig_split": orig_split,
                    "group": grp,
                    "boxes": converted,
                }
            )

        # Deterministic group-level ~70/20/10 split (seed=42)
        group_keys = sorted(groups.keys())
        rng = random.Random(seed)
        rng.shuffle(group_keys)

        n_groups = len(group_keys)
        n_train = round(n_groups * 0.70)  # 20 for 28, or 19
        # Check exact balance: 19/6/3 keeps 190/60/21 (~70/22/8%) when singletons exist, or 19/6/3
        n_val = max(1, round(n_groups * 0.20))
        n_train = n_groups - n_val - max(1, round(n_groups * 0.10))
        train_groups = set(group_keys[:n_train])
        val_groups = set(group_keys[n_train : n_train + n_val])
        test_groups = set(group_keys[n_train + n_val :])

        group_to_split = {}
        for g in train_groups:
            group_to_split[g] = "train"
        for g in val_groups:
            group_to_split[g] = "val"
        for g in test_groups:
            group_to_split[g] = "test"

        pos_counts = Counter()
        box_counts = Counter()
        rotated_boxes = 0
        axis_aligned_boxes = 0
        rotated_preview_items = []
        split_sample_items = {"train": [], "val": [], "test": []}
        manifest_items = []

        for grp in sorted(group_keys):
            sp = group_to_split[grp]
            for idx, rec in enumerate(sorted(groups[grp], key=lambda x: x["orig_filename"]), 1):
                new_stem = f"s5_corr_{grp.replace('generated-', 'gen_')}_{idx:02d}"
                out_img = staging_dir / "images" / sp / f"{new_stem}.jpg"
                out_lbl = staging_dir / "labels" / sp / f"{new_stem}.txt"

                img_bytes = zf.read(rec["img_entry"])
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(out_img, format="JPEG", quality=95)

                out_lbl.write_text("\n".join(b["yolo_line"] for b in rec["boxes"]) + "\n", encoding="utf-8")

                pos_counts[sp] += 1
                box_counts[sp] += len(rec["boxes"])
                has_rot = any(b["is_rotated_obb"] for b in rec["boxes"])
                for b in rec["boxes"]:
                    if b["is_rotated_obb"]:
                        rotated_boxes += 1
                    else:
                        axis_aligned_boxes += 1

                if has_rot:
                    rotated_preview_items.append((f"{sp}: {new_stem}", out_img, rec["boxes"]))
                if len(split_sample_items[sp]) < 4:
                    split_sample_items[sp].append((f"{sp} (+): {new_stem}", out_img, rec["boxes"]))

                manifest_items.append(
                    {
                        "type": "imported_positive",
                        "split": sp,
                        "group": grp,
                        "new_filename": f"{new_stem}.jpg",
                        "orig_filename": rec["orig_filename"],
                        "orig_split": rec["orig_split"],
                        "num_boxes": len(rec["boxes"]),
                        "has_rotated_obb": has_rot,
                    }
                )

    # Copy existing visually verified clean hard-negative images preserving Stage 4 splits
    neg_counts = Counter()
    for sp in ("train", "val", "test"):
        neg_img_dir = existing_negatives_dir / "images" / sp
        neg_lbl_dir = existing_negatives_dir / "labels" / sp
        for ip in sorted(neg_img_dir.glob("*.jpg")):
            lp = neg_lbl_dir / f"{ip.stem}.txt"
            shutil.copy2(ip, staging_dir / "images" / sp / ip.name)
            shutil.copy2(lp, staging_dir / "labels" / sp / lp.name)
            neg_counts[sp] += 1
            if len(split_sample_items[sp]) < 6:
                split_sample_items[sp].append((f"{sp} (HN): {ip.stem}", staging_dir / "images" / sp / ip.name, []))
            manifest_items.append(
                {
                    "type": "verified_hard_negative",
                    "split": sp,
                    "group": f"stage4_{sp}_{ip.stem}",
                    "new_filename": ip.name,
                    "orig_filename": ip.name,
                    "orig_split": sp,
                    "num_boxes": 0,
                }
            )

    # Write staging data.yaml (nc: 1 focused on terminal_corrosion)
    yaml_cfg = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "terminal_corrosion"},
    }
    (staging_dir / "data.yaml").write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    # Render visual verification sheets
    if rotated_preview_items:
        _render_preview_sheet(
            rotated_preview_items,
            staging_dir / "previews" / "rotated_obb_vs_aabb.jpg",
            title_mode="obb_vs_aabb",
        )
    all_samples = split_sample_items["train"] + split_sample_items["val"] + split_sample_items["test"]
    _render_preview_sheet(all_samples, staging_dir / "previews" / "split_samples_preview.jpg", title_mode="aabb")

    # Run automated Stage 5 integrity audit on staging dir
    audit_res = audit_stage5_dataset(staging_dir, min_train_images=40, min_val_images=10, min_boxes_per_class=15)

    # Document sources & license status
    has_license_doc = "README.dataset.txt" in archive_docs
    sources_md = f"""# Stage 5 Staging Dataset Sources & Attribution (`stage5_battery_defects_staging`)

**Target Class (`nc: 1`):** `0: terminal_corrosion` (mapped from source `0: battery terminal corrosion`)

## 1. Imported Positive Source
- **Archive Name:** `Car Battery Terminal Corrosion.v1i.yolov8-obb.zip` (uploaded file `media_1797571540589_c4578fd6.zip`)
- **Archive SHA-256:** `{zip_sha256}`
- **Roboflow Export Note (`README.roboflow.txt`):** `Car Battery Terminal Corrosion - v1 2026-12-16 3:14pm`, exported December 16, 2026 at 9:45 AM GMT; `271` images stretched to `512x512`, `276` YOLOv8 OBB polygons, originally placed 100% in `train`.
- **Origin & Domain Notice:** `270` of `271` images carry `generated-<10hex>-1..10` filenames across `27` base scene groups (`10` images/group), plus `1` image `image_png.rf.361b69...` with a corner logo/watermark. The `generated-*` scenes appear synthetic/AI-generated variations of 27 terminal corrosion scenarios and are grouped strictly per scene prefix (`28` total independent groups) to eliminate split leakage.
- **License & Attribution Status:** **`README.dataset.txt` is NOT included in the ZIP archive (`has_license_doc={has_license_doc}`).** Because `README.roboflow.txt` does not declare a license (`CC BY 4.0`, `CC0`, `MIT`, etc.) or original author handle, **external licensing & attribution remain UNVERIFIED** and must be confirmed in the originating Roboflow project before external/commercial publication.
- **Annotation Conversion:** Converted `276` 8-coordinate OBB polygons (`265` axis-aligned + `11` rotated across `10` images) into standard axis-aligned YOLO bounding boxes (`[min_x, min_y, max_x, max_y]`). Orientation/angle information is discarded in this conversion.

## 2. Combined Clean Hard Negatives (`28` images)
- Copied read-only from `data/stage5_battery_defects/` (visually verified clean 12V batteries extracted from Stage 4.0 `battery` crops, preserving exact original `train` (`10`) / `val` (`8`) / `test` (`10`) splits).
"""
    (staging_dir / "dataset_sources.md").write_text(sources_md, encoding="utf-8")

    summary_manifest = {
        "source_zip_sha256": zip_sha256,
        "seed": seed,
        "total_prefix_groups": len(group_keys),
        "group_splits": {sp: sorted([g for g, s in group_to_split.items() if s == sp]) for sp in ("train", "val", "test")},
        "positive_images": dict(pos_counts),
        "negative_images": dict(neg_counts),
        "boxes": dict(box_counts),
        "obb_conversion": {
            "total_obb_annotations": rotated_boxes + axis_aligned_boxes,
            "axis_aligned_count": axis_aligned_boxes,
            "rotated_obb_count": rotated_boxes,
            "rotated_images_count": len(rotated_preview_items),
            "orientation_information_lost": True,
        },
        "license_file_present_in_zip": has_license_doc,
        "audit": audit_res,
        "items": manifest_items,
    }
    (staging_dir / "import_manifest.json").write_text(json.dumps(summary_manifest, indent=2), encoding="utf-8")
    return summary_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Stage 5 OBB Battery Terminal Corrosion Import")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--staging-dir", type=Path, default=Path("data/stage5_battery_defects_staging"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = run_staging_import(zip_path=args.zip, staging_dir=args.staging_dir, seed=args.seed)
    print("Group counts:", {k: len(v) for k, v in res["group_splits"].items()})
    print("Positive images:", res["positive_images"], "Total:", sum(res["positive_images"].values()))
    print("Negative images:", res["negative_images"], "Total:", sum(res["negative_images"].values()))
    print("Boxes:", res["boxes"], "Total:", sum(res["boxes"].values()))
    print("OBB stats:", res["obb_conversion"])
    print("Audit integrity_ok:", res["audit"]["integrity_ok"], "| ready_for_training:", res["audit"]["ready_for_training"])
    print("Audit exact_dups:", len(res["audit"]["exact_duplicates"]), "| near_dups:", len(res["audit"]["near_duplicates"]), "| cross_split_leaks:", len(res["audit"]["cross_split_leaks"]))
    return 0 if res["audit"]["integrity_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
