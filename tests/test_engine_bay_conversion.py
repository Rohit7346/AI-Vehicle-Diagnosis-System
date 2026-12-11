"""
Automated validation tests for Engine Bay segmentation-to-detection conversion.
"""

import json
import os
import sys
import zipfile
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import SUPPORTED_IMAGE_EXTS, make_long_path

SRC_ZIP = PROJECT_ROOT / "data" / "stage4_new_components" / "archives" / "Vehicle Component Detection.v1i.yolov8.zip"
OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning" / "engine_bay"


def _list_files(directory: Path, exts: set[str]) -> dict[str, Path]:
    lp = make_long_path(directory)
    out = {}
    for fn in sorted(os.listdir(lp)):
        p = directory / fn
        if os.path.isfile(make_long_path(p)) and p.suffix.lower() in exts:
            out[p.stem] = p
    return out


def test_engine_bay_structure_counts_and_yaml():
    assert os.path.exists(make_long_path(OUT_ROOT / "data.yaml"))
    assert os.path.exists(make_long_path(OUT_ROOT / "conversion_report.md"))
    assert os.path.exists(make_long_path(OUT_ROOT / "conversion_log.json"))
    assert os.path.exists(make_long_path(OUT_ROOT / "annotation_previews"))

    with open(make_long_path(OUT_ROOT / "data.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["nc"] == 1
    assert cfg["names"] == ["engine_bay"]
    for k in ["train", "val", "test"]:
        assert os.path.exists(make_long_path((OUT_ROOT / cfg[k]).resolve()))

    counts = {sp: len(_list_files(OUT_ROOT / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in ["train", "val", "test"]}
    assert counts == {"train": 135, "val": 38, "test": 19}
    assert sum(counts.values()) == 192


def test_engine_bay_pairing_syntax_and_conversion_totals():
    total_boxes = 0
    empty_files = []
    for sp in ["train", "val", "test"]:
        imgs = _list_files(OUT_ROOT / sp / "images", SUPPORTED_IMAGE_EXTS)
        lbls = _list_files(OUT_ROOT / sp / "labels", {".txt"})
        assert set(imgs.keys()) == set(lbls.keys())
        for lp in lbls.values():
            lines = [l.strip() for l in open(make_long_path(lp), encoding="utf-8").read().splitlines() if l.strip()]
            if not lines:
                empty_files.append(f"{sp}/{lp.name}")
                continue
            for line in lines:
                parts = line.split()
                assert len(parts) == 5, f"Expected 5 tokens in {lp.name}, got {len(parts)}"
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                assert cid == 0
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                eps = 1e-3
                assert -eps <= (xc - w / 2) and (xc + w / 2) <= 1.0 + eps
                assert -eps <= (yc - h / 2) and (yc + h / 2) <= 1.0 + eps
                total_boxes += 1

    assert total_boxes == 191
    assert len(empty_files) == 1
    assert empty_files[0].startswith("test/Ford-Ranger-XLT")

    log = json.loads(open(make_long_path(OUT_ROOT / "conversion_log.json"), encoding="utf-8").read())
    assert log["totals"]["original_annotations"] == 191
    assert log["totals"]["converted_total_bboxes"] == 191
    assert log["totals"]["failed_conversions"] == 0
    assert log["totals"]["converted_from_polygon"] == 185
    assert log["totals"]["preserved_5token_bbox"] == 6


def test_source_zip_intact():
    with zipfile.ZipFile(SRC_ZIP, "r") as zf:
        imgs = [n for n in zf.namelist() if Path(n).suffix.lower() in SUPPORTED_IMAGE_EXTS]
        assert len(imgs) == 192
