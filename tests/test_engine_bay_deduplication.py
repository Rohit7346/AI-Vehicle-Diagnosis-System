"""
Automated validation tests for Stage 4.0 Engine Bay Deduplication (`engine_bay_clean/`).
Verifies source `engine_bay/` untouched, exact split counts (129/34/17=180),
quarantine preservation (12 pairs), pairing, box bounds, class ID 0,
and zero exact, near-duplicate (dHash<=6), shared-stem, or flip-duplicate (<=5) leakage.
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.audit_staged_images import ImageQualityAuditor, SUPPORTED_IMAGE_EXTS, make_long_path

SRC_EB = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning" / "engine_bay"
CLEAN_EB = PROJECT_ROOT / "data" / "processed" / "stage4_0_cleaning" / "engine_bay_clean"
SPLITS = ["train", "val", "test"]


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


def test_source_converted_engine_bay_unmodified():
    counts = {sp: len(_list_files(SRC_EB / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}
    assert counts == {"train": 135, "val": 38, "test": 19}


def test_clean_engine_bay_counts_and_quarantine():
    counts = {sp: len(_list_files(CLEAN_EB / sp / "images", SUPPORTED_IMAGE_EXTS)) for sp in SPLITS}
    assert counts == {"train": 129, "val": 34, "test": 17}
    assert sum(counts.values()) == 180

    manifest = json.loads(open(make_long_path(CLEAN_EB / "deduplication_manifest.json"), encoding="utf-8").read())
    assert len(manifest["duplicate_groups_resolved"]) == 12
    for g in manifest["duplicate_groups_resolved"]:
        q = g["quarantined"]
        assert os.path.isfile(make_long_path(CLEAN_EB / q["quarantine_path"]))
        q_lbl = CLEAN_EB / "quarantine" / q["original_split"] / "labels" / f"{Path(q['filename']).stem}.txt"
        assert os.path.isfile(make_long_path(q_lbl))
        k = g["kept"]
        assert os.path.isfile(make_long_path(CLEAN_EB / k["original_path"]))


def test_clean_engine_bay_pairing_bounds_and_yaml():
    with open(make_long_path(CLEAN_EB / "data.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["nc"] == 1
    assert cfg["names"] == ["engine_bay"]
    for k in ["train", "val", "test"]:
        assert os.path.exists(make_long_path((CLEAN_EB / cfg[k]).resolve()))

    total_boxes = 0
    empty_files = []
    for sp in SPLITS:
        imgs = _list_files(CLEAN_EB / sp / "images", SUPPORTED_IMAGE_EXTS)
        lbls = _list_files(CLEAN_EB / sp / "labels", {".txt"})
        assert set(imgs.keys()) == set(lbls.keys())
        for lp in lbls.values():
            lines = [l.strip() for l in open(make_long_path(lp), encoding="utf-8").read().splitlines() if l.strip()]
            if not lines:
                empty_files.append(f"{sp}/{lp.name}")
                continue
            for line in lines:
                parts = line.split()
                assert len(parts) == 5
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                assert cid == 0
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                eps = 1e-3
                assert -eps <= (xc - w / 2) and (xc + w / 2) <= 1.0 + eps
                assert -eps <= (yc - h / 2) and (yc + h / 2) <= 1.0 + eps
                total_boxes += 1

    assert total_boxes == 179
    assert len(empty_files) == 1
    assert empty_files[0].startswith("test/Ford-Ranger-XLT")


def test_zero_duplicates_and_zero_leakage():
    auditor = ImageQualityAuditor()
    recs = []
    stem_groups = defaultdict(list)
    for sp in SPLITS:
        for ip in _list_files(CLEAN_EB / sp / "images", SUPPORTED_IMAGE_EXTS).values():
            q = auditor.inspect_single_image(ip)
            assert not q["is_corrupted"]
            with Image.open(make_long_path(ip)) as im:
                fdh = ImageQualityAuditor.compute_dhash(ImageOps.mirror(im))
            recs.append((sp, ip.name, q["sha256"], q["dhash"], fdh))
            stem_groups[ip.name.split(".rf.")[0]].append(f"{sp}/{ip.name}")

    assert all(len(v) == 1 for v in stem_groups.values()), f"Shared stems remain: {stem_groups}"
    shas = [r[2] for r in recs]
    assert len(shas) == len(set(shas))

    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            dn = ImageQualityAuditor.hamming_distance(recs[i][3], recs[j][3])
            df = ImageQualityAuditor.hamming_distance(recs[i][4], recs[j][3])
            assert dn > 6, f"Near-dup (d={dn}): {recs[i][0]}/{recs[i][1]} vs {recs[j][0]}/{recs[j][1]}"
            assert df > 5, f"Flip-dup (df={df}): {recs[i][0]}/{recs[i][1]} vs {recs[j][0]}/{recs[j][1]}"
