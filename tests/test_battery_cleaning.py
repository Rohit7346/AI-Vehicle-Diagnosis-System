"""
Automated validation tests for Stage 4.0 Battery Dataset Cleaning (`battery_clean/`).
Verifies recovered source untouched, exact split counts (296/91/40=427),
17 quarantined items preserved, 100% pairing, valid normalized boxes,
class ID 1 consistency, zero duplicates (dHash<=6), and zero cross-split leakage.
"""

import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import ImageQualityAuditor, SUPPORTED_IMAGE_EXTS, make_long_path

SRC_BAT = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning" / "battery" / "stage2_5_battery"
CLEAN_BAT = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning" / "battery_clean"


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


def test_recovered_battery_source_unmodified():
    s1_train = len(_list_files(SRC_BAT / "source1_epd" / "images" / "train", SUPPORTED_IMAGE_EXTS))
    s1_val = len(_list_files(SRC_BAT / "source1_epd" / "images" / "valid", SUPPORTED_IMAGE_EXTS))
    s2_train = len(_list_files(SRC_BAT / "source2_ebp" / "images" / "train", SUPPORTED_IMAGE_EXTS))
    assert (s1_train, s1_val, s2_train) == (210, 77, 98)


def test_battery_clean_counts_and_quarantine():
    counts = {sp: len(_list_files(CLEAN_BAT / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in ["train", "val", "test"]}
    assert counts == {"train": 296, "val": 91, "test": 40}
    assert sum(counts.values()) == 427

    manifest = json.loads(open(make_long_path(CLEAN_BAT / "battery_cleaning_manifest.json"), encoding="utf-8").read())
    assert len(manifest["unpaired_duplicates_quarantined"]) == 4
    for u in manifest["unpaired_duplicates_quarantined"]:
        assert os.path.isfile(make_long_path(CLEAN_BAT / u["quarantine_path"]))

    total_near_quar = sum(len(g["quarantined"]) for g in manifest["near_duplicate_groups"])
    assert total_near_quar == 13
    for g in manifest["near_duplicate_groups"]:
        k = g["kept"]
        assert os.path.isfile(make_long_path(CLEAN_BAT / k["split"] / "images" / k["filename"]))
        for q in g["quarantined"]:
            assert os.path.isfile(make_long_path(CLEAN_BAT / q["quarantine_path"]))


def test_battery_clean_pairing_bounds_class_and_yaml():
    with open(make_long_path(CLEAN_BAT / "data.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["nc"] == 1
    assert cfg["names"] == {1: "battery"}
    for k in ["train", "val", "test"]:
        assert os.path.exists(make_long_path((CLEAN_BAT / cfg[k]).resolve()))

    total_boxes = 0
    for sp in ["train", "val", "test"]:
        imgs = _list_files(CLEAN_BAT / sp / "images", SUPPORTED_IMAGE_EXTS)
        lbls = _list_files(CLEAN_BAT / sp / "labels", {".txt"})
        assert set(imgs.keys()) == set(lbls.keys())
        for lp in lbls.values():
            lines = [l.strip() for l in open(make_long_path(lp), encoding="utf-8").read().splitlines() if l.strip()]
            assert len(lines) > 0
            for line in lines:
                parts = line.split()
                assert len(parts) == 5
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                assert cid == 1
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                eps = 1e-3
                assert -eps <= (xc - w / 2) and (xc + w / 2) <= 1.0 + eps
                assert -eps <= (yc - h / 2) and (yc + h / 2) <= 1.0 + eps
                total_boxes += 1

    assert total_boxes == 427


def test_battery_clean_zero_duplicates_and_leakage():
    auditor = ImageQualityAuditor()
    recs = []
    for sp in ["train", "val", "test"]:
        for ip in _list_files(CLEAN_BAT / sp / "images", SUPPORTED_IMAGE_EXTS).values():
            q = auditor.inspect_single_image(ip)
            assert not q["is_corrupted"]
            recs.append((sp, ip.name, q["sha256"], q["dhash"]))

    shas = [r[2] for r in recs]
    assert len(shas) == len(set(shas))
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            d = ImageQualityAuditor.hamming_distance(recs[i][3], recs[j][3])
            assert d > 6, f"Near-dup (d={d}): {recs[i][0]}/{recs[i][1]} vs {recs[j][0]}/{recs[j][1]}"
