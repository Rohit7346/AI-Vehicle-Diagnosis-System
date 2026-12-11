"""
Automated Validation Tests for Stage 4.0 Task 4: Cleaned Coolant Reservoir & Fuse Box Datasets.
Verifies source preservation, 3-file ZIP recovery, image-label pairing, YOLO syntax/bounds,
class unification (coolant_reservoir -> 2), annotation correction (44_PNG), quarantine
completeness, zero duplicates/cross-split leakage, and YAML path resolution.
"""

import json
import os
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import ImageQualityAuditor, SUPPORTED_IMAGE_EXTS, make_long_path

SRC_ROOT = PROJECT_ROOT / "data" / "stage4_new_components"
CLEAN_ROOT = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning"
SPLITS = ["train", "valid", "test"]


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


def test_source_datasets_and_archives_untouched():
    """Original source folders and ZIPs must remain completely unmodified."""
    coolant_src_counts = {sp: len(_list_files(SRC_ROOT / "coolant_reservoir" / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}
    fuse_src_counts = {sp: len(_list_files(SRC_ROOT / "fuse_box" / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}
    assert coolant_src_counts == {"train": 150, "valid": 43, "test": 21}
    assert fuse_src_counts == {"train": 142, "valid": 41, "test": 19}

    with open(make_long_path(SRC_ROOT / "coolant_reservoir" / "data.yaml"), encoding="utf-8") as f:
        cy = yaml.safe_load(f)
    assert cy["nc"] == 2
    assert cy["names"] == ["Engine Coolant Reservoir", "engine coolant reservoir"]

    with zipfile.ZipFile(SRC_ROOT / "archives" / "fuse box-.v2i.yolov8.zip") as zf:
        imgs = [n for n in zf.namelist() if Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTS]
        assert len(imgs) == 205


def test_cleaned_split_counts_and_recovered_files():
    """Verify exact post-cleaning counts and that all 3 missing ZIP files were recovered."""
    coolant_counts = {sp: len(_list_files(CLEAN_ROOT / "coolant_reservoir" / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}
    fuse_counts = {sp: len(_list_files(CLEAN_ROOT / "fuse_box" / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}

    assert coolant_counts == {"train": 135, "valid": 35, "test": 20}
    assert sum(coolant_counts.values()) == 190

    assert fuse_counts == {"train": 136, "valid": 35, "test": 16}
    assert sum(fuse_counts.values()) == 187

    manifest = json.loads(open(make_long_path(CLEAN_ROOT / "cleaning_manifest.json"), encoding="utf-8").read())
    assert len(manifest["recovered_files"]) == 3
    for rec in manifest["recovered_files"]:
        ip = CLEAN_ROOT / "fuse_box" / rec["split"] / "images" / rec["image"]
        lp = CLEAN_ROOT / "fuse_box" / rec["split"] / "labels" / rec["label"]
        assert os.path.isfile(make_long_path(ip))
        assert os.path.isfile(make_long_path(lp))


@pytest.mark.parametrize("ds_name,valid_cids", [("coolant_reservoir", {2}), ("fuse_box", {0})])
def test_pairing_syntax_bounds_and_class_consistency(ds_name: str, valid_cids: set[int]):
    """100% pairing, valid 5-token normalized boxes, non-empty labels, and strict class IDs."""
    ds_dir = CLEAN_ROOT / ds_name
    for sp in SPLITS:
        imgs = _list_files(ds_dir / sp / "images", SUPPORTED_IMAGE_EXTS)
        lbls = _list_files(ds_dir / sp / "labels", {".txt"})
        assert set(imgs.keys()) == set(lbls.keys()), f"Pairing mismatch in {ds_name}/{sp}"

        for stem, lp in lbls.items():
            lines = [l.strip() for l in open(make_long_path(lp), encoding="utf-8") if l.strip()]
            assert len(lines) > 0, f"Unexpected empty label: {ds_name}/{sp}/{lp.name}"
            for line in lines:
                parts = line.split()
                assert len(parts) == 5, f"Invalid YOLO column count in {lp.name}"
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                assert cid in valid_cids, f"Unexpected class ID {cid} in {ds_name}/{sp}/{lp.name}"
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                eps = 1e-3
                assert -eps <= (xc - w / 2) and (xc + w / 2) <= 1.0 + eps
                assert -eps <= (yc - h / 2) and (yc + h / 2) <= 1.0 + eps


def test_fuse_box_correction_and_session_reassignment():
    """Verify 44_PNG bbox correction and img-16_jpg move from test -> train."""
    valid_imgs = _list_files(CLEAN_ROOT / "fuse_box" / "valid" / "images", SUPPORTED_IMAGE_EXTS)
    matches = [p for p in valid_imgs.values() if p.name.startswith("44_PNG.rf.")]
    assert len(matches) == 1
    lbl_p = CLEAN_ROOT / "fuse_box" / "valid" / "labels" / f"{matches[0].stem}.txt"
    parts = open(make_long_path(lbl_p), encoding="utf-8").read().strip().split()
    assert int(parts[0]) == 0
    xc, yc, w, h = map(float, parts[1:])
    assert abs(xc - 0.0845) < 1e-4 and abs(yc - 0.5750) < 1e-4

    train_imgs = _list_files(CLEAN_ROOT / "fuse_box" / "train" / "images", SUPPORTED_IMAGE_EXTS)
    test_imgs = _list_files(CLEAN_ROOT / "fuse_box" / "test" / "images", SUPPORTED_IMAGE_EXTS)
    assert any(p.name.startswith("img-16_jpg.rf.") for p in train_imgs.values())
    assert not any(p.name.startswith("img-16_jpg.rf.") for p in test_imgs.values())


@pytest.mark.parametrize("ds_name", ["coolant_reservoir", "fuse_box"])
def test_zero_duplicates_zero_leakage_and_yaml_valid(ds_name: str):
    """Zero exact SHA-256 duplicates, zero dHash<=4 near-duplicates, zero corrupt images, valid YAML."""
    ds_dir = CLEAN_ROOT / ds_name
    with open(make_long_path(ds_dir / "data.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k in ["train", "val", "test"]:
        assert os.path.exists(make_long_path((ds_dir / cfg[k]).resolve()))

    auditor = ImageQualityAuditor()
    records = []
    for sp in SPLITS:
        for ip in _list_files(ds_dir / sp / "images", SUPPORTED_IMAGE_EXTS).values():
            q = auditor.inspect_single_image(ip)
            assert not q["is_corrupted"], f"Corrupt image: {ip.name}"
            records.append((sp, ip.name, q["sha256"], q["dhash"]))

    shas = [r[2] for r in records]
    assert len(shas) == len(set(shas)), f"Exact duplicates remain in {ds_name}"

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            d = ImageQualityAuditor.hamming_distance(records[i][3], records[j][3])
            assert d > 4, f"Near-duplicate (d={d}) in {ds_name}: {records[i][0]}/{records[i][1]} vs {records[j][0]}/{records[j][1]}"


def test_quarantine_completeness_and_no_windshield_washer():
    """All 42 quarantined items preserved in quarantine/; no windshield washer present."""
    manifest = json.loads(open(make_long_path(CLEAN_ROOT / "cleaning_manifest.json"), encoding="utf-8").read())
    assert len(manifest["quarantined"]) == 42  # 24 coolant + 18 fuse_box
    for q in manifest["quarantined"]:
        q_img = CLEAN_ROOT / "quarantine" / q["dataset"] / q["split"] / "images" / q["filename"]
        q_lbl = CLEAN_ROOT / "quarantine" / q["dataset"] / q["split"] / "labels" / f"{Path(q['filename']).stem}.txt"
        assert os.path.isfile(make_long_path(q_img))
        assert os.path.isfile(make_long_path(q_lbl))

    assert not (CLEAN_ROOT / "windshield_washer").exists()
