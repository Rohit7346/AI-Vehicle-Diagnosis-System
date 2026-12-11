"""
Automated validation tests for Stage 4.0 Final Four-Class Dataset Integration (`stage4_0_four_class/`).

Verifies:
- Cleaned source datasets remain unmodified
- Class ID remapping & ontology (0=engine_bay, 1=battery, 2=coolant_reservoir, 3=fuse_box)
- Multi-class annotation merging (261 groups: 99 battery+coolant, 162 battery+fuse_box)
- Duplicate-group split assignment & zero cross-split leakage
- 100% image-label pairing with 1 documented hard-negative empty label (test/s4_eb_0167.txt)
- Bounding-box validity and normalized coordinate bounds
- data.yaml validation & path resolution
- Unique short filenames (<240 chars full path)
- Zero corrupted images, exact SHA-256 duplicates, near-duplicates, or cross-split mirrored leakage
"""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import ImageQualityAuditor, SUPPORTED_IMAGE_EXTS, make_long_path

CLEAN_ROOT = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning"
OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "stage4_0_four_class"


def _list_files(directory: Path, exts: set[str]) -> dict[str, Path]:
    lp = make_long_path(directory)
    out = {}
    if not os.path.exists(lp):
        return out
    for fn in sorted(os.listdir(lp)):
        p = directory / fn
        if os.path.isfile(make_long_path(p)) and p.suffix.lower() in exts:
            out[p.stem] = p
    return out


def test_cleaned_source_datasets_unmodified():
    expected = {
        CLEAN_ROOT / "engine_bay_clean": {"train": 129, "val": 34, "test": 17},
        CLEAN_ROOT / "battery_clean": {"train": 296, "val": 91, "test": 40},
        CLEAN_ROOT / "coolant_reservoir": {"train": 135, "valid": 35, "test": 20},
        CLEAN_ROOT / "fuse_box": {"train": 136, "valid": 35, "test": 16},
    }
    for root, splits in expected.items():
        for sp, count in splits.items():
            assert len(_list_files(root / sp / "images", SUPPORTED_IMAGE_EXTS)) == count


def test_data_yaml_and_required_artifacts():
    yaml_path = OUT_ROOT / "data.yaml"
    assert yaml_path.is_file()
    with open(make_long_path(yaml_path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["nc"] == 4
    assert cfg["names"] == {
        0: "engine_bay",
        1: "battery",
        2: "coolant_reservoir",
        3: "fuse_box",
    }
    names_lower = {str(v).lower() for v in cfg["names"].values()}
    assert not any("washer" in n or "radiator" in n for n in names_lower)

    base = (yaml_path.parent / cfg.get("path", ".")).resolve()
    for sp in ["train", "val", "test"]:
        assert (base / cfg[sp]).is_dir()

    required_files = [
        OUT_ROOT / "integration_manifest.json",
        OUT_ROOT / "class_distribution.csv",
        OUT_ROOT / "split_distribution.csv",
        OUT_ROOT / "quarantine" / "README.md",
        OUT_ROOT / "duplicate_groups" / "merged_multicomponent_samples.jpg",
        OUT_ROOT / "annotation_previews" / "class_0_engine_bay_preview.jpg",
        OUT_ROOT / "annotation_previews" / "class_1_battery_preview.jpg",
        OUT_ROOT / "annotation_previews" / "class_2_coolant_reservoir_preview.jpg",
        OUT_ROOT / "annotation_previews" / "class_3_fuse_box_preview.jpg",
        OUT_ROOT / "annotation_previews" / "multiclass_merged_preview.jpg",
    ]
    for rf in required_files:
        assert rf.is_file() and rf.stat().st_size > 0


def test_pairing_bounds_classes_and_csv_consistency():
    expected_splits = {"train": 507, "val": 145, "test": 71}
    expected_box_totals = {0: 179, 1: 427, 2: 193, 3: 187}

    all_filenames = []
    empty_labels = []
    split_box_counts = {sp: Counter() for sp in expected_splits}
    split_img_counts = {sp: Counter() for sp in expected_splits}
    multi_class_counts = Counter()

    for sp, exp_n in expected_splits.items():
        imgs = _list_files(OUT_ROOT / sp / "images", SUPPORTED_IMAGE_EXTS)
        lbls = _list_files(OUT_ROOT / sp / "labels", {".txt"})
        assert len(imgs) == exp_n
        assert set(imgs.keys()) == set(lbls.keys())

        for stem, ip in imgs.items():
            assert len(ip.name) <= 40
            assert len(str(ip.resolve())) < 240
            all_filenames.append(ip.name)

            lp = lbls[stem]
            lines = [ln.strip() for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_labels.append(f"{sp}/{lp.name}")
                continue

            seen_cls = set()
            for ln in lines:
                parts = ln.split()
                assert len(parts) == 5
                cid = int(parts[0])
                assert cid in {0, 1, 2, 3}
                xc, yc, w, h = map(float, parts[1:])
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                eps = 1e-3
                assert -eps <= (xc - w / 2) and (xc + w / 2) <= 1.0 + eps
                assert -eps <= (yc - h / 2) and (yc + h / 2) <= 1.0 + eps
                split_box_counts[sp][cid] += 1
                seen_cls.add(cid)

            for cid in seen_cls:
                split_img_counts[sp][cid] += 1
            if len(seen_cls) >= 2:
                multi_class_counts[sp] += 1

    # Unique filenames across the whole dataset
    assert len(all_filenames) == 723
    assert len(set(all_filenames)) == 723

    # Only the single documented Engine Bay hard-negative image may be empty
    assert empty_labels == ["test/s4_eb_0167.txt"]

    # Class box counts match source cleaned boxes 100%
    total_cls_boxes = sum(split_box_counts.values(), Counter())
    assert dict(total_cls_boxes) == expected_box_totals
    assert sum(total_cls_boxes.values()) == 986

    # Multi-class image totals match 261 merged groups
    assert dict(multi_class_counts) == {"train": 192, "val": 48, "test": 21}
    assert sum(multi_class_counts.values()) == 261

    # CSV consistency check
    with open(OUT_ROOT / "class_distribution.csv", encoding="utf-8", newline="") as f:
        rows = {int(r["class_id"]): r for r in csv.DictReader(f)}
    for cid in range(4):
        assert int(rows[cid]["train_boxes"]) == split_box_counts["train"][cid]
        assert int(rows[cid]["val_boxes"]) == split_box_counts["val"][cid]
        assert int(rows[cid]["test_boxes"]) == split_box_counts["test"][cid]
        assert int(rows[cid]["train_images"]) == split_img_counts["train"][cid]
        assert int(rows[cid]["val_images"]) == split_img_counts["val"][cid]
        assert int(rows[cid]["test_images"]) == split_img_counts["test"][cid]

    with open(OUT_ROOT / "split_distribution.csv", encoding="utf-8", newline="") as f:
        srows = {r["split"]: r for r in csv.DictReader(f)}
    for sp, exp_n in expected_splits.items():
        assert int(srows[sp]["images"]) == exp_n
        assert int(srows[sp]["multi_class_images"]) == multi_class_counts[sp]


def test_multiclass_merging_and_duplicate_group_manifest():
    manifest = json.loads((OUT_ROOT / "integration_manifest.json").read_text(encoding="utf-8"))
    groups = manifest["duplicate_groups_merged"]
    reassignments = manifest["split_reassignments"]

    assert len(groups) == 261
    assert len(reassignments) == 124

    combo_counts = Counter()
    for g in groups:
        classes_set = frozenset(g["merged_classes"])
        assert classes_set in {frozenset({1, 2}), frozenset({1, 3})}
        combo_counts[classes_set] += 1

        sp = g["assigned_split"]
        fn = g["new_filename"]
        lbl_path = OUT_ROOT / sp / "labels" / (Path(fn).stem + ".txt")
        assert lbl_path.is_file()
        cids = [int(line.split()[0]) for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert frozenset(cids) == classes_set
        assert sorted(cids) == sorted(g["merged_classes"])

    assert combo_counts[frozenset({1, 2})] == 99
    assert combo_counts[frozenset({1, 3})] == 162

    sec_dir = OUT_ROOT / "duplicate_groups" / "secondary_copies"
    sec_files = [p for p in sec_dir.rglob("*") if p.is_file()]
    assert len(sec_files) == 261


def test_zero_corruption_duplicates_and_cross_split_leakage():
    auditor = ImageQualityAuditor()
    records = []

    for sp in ["train", "val", "test"]:
        for ip in _list_files(OUT_ROOT / sp / "images", SUPPORTED_IMAGE_EXTS).values():
            q = auditor.inspect_single_image(ip)
            assert not q["is_corrupted"], f"Corrupt image: {ip}"

            sha = hashlib.sha256(ip.read_bytes()).hexdigest()
            with Image.open(ip) as img:
                rgb = img.convert("RGB")
                dh = auditor.compute_dhash(rgb)
                fdh = auditor.compute_dhash(ImageOps.mirror(rgb))
            records.append((sp, ip.name, sha, dh, fdh))

    assert len(records) == 723
    assert len({r[2] for r in records}) == 723, "Exact SHA-256 duplicate found!"

    for i in range(len(records)):
        sp1, fn1, _, dh1, fdh1 = records[i]
        for j in range(i + 1, len(records)):
            sp2, fn2, _, dh2, _ = records[j]
            dist = auditor.hamming_distance(dh1, dh2)
            assert dist > 4, f"Near-duplicate dHash={dist}: {sp1}/{fn1} vs {sp2}/{fn2}"
            if sp1 != sp2:
                assert dist > 6, f"Cross-split near leakage dHash={dist}: {sp1}/{fn1} vs {sp2}/{fn2}"
                fdist = auditor.hamming_distance(fdh1, dh2)
                assert fdist > 4, f"Cross-split flip leakage dHash={fdist}: {sp1}/{fn1} vs {sp2}/{fn2}"
