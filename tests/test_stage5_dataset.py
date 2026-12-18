"""
Automated tests for Stage 5 Battery Defect dataset structure, validation rules,
duplicate/leakage checks, and training readiness gates.
"""

import json
from pathlib import Path
import sys
import pytest
import yaml
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.datasets.import_stage5_corrosion_obb import convert_obb_line_to_aabb, extract_prefix_group
from ml.datasets.stage5_battery_defect_audit import audit_stage5_dataset
from ml.training.train_stage5_battery_defects import resolve_amp_setting


def _make_dataset_scaffold(root: Path) -> None:
    for sp in ("train", "val", "test"):
        (root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": {0: "terminal_corrosion", 1: "casing_damage"},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _write_distinct_img(path: Path, seed_color: tuple[int, int, int], pattern_x: int) -> None:
    im = Image.new("RGB", (256, 256), seed_color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([pattern_x, 30, pattern_x + 60, 180], fill=(240, 220, 40))
    draw.ellipse([20, pattern_x % 120 + 20, 100, pattern_x % 120 + 100], fill=(40, 20, 200))
    im.save(path, format="JPEG", quality=92)


def test_real_stage5_scaffold_honest_not_ready():
    data_root = PROJECT_ROOT / "data" / "stage5_battery_defects"
    assert (data_root / "data.yaml").is_file()
    assert (data_root / "dataset_sources.md").is_file()
    assert (data_root / "annotation_guidelines.md").is_file()
    assert (data_root / "dataset_audit_report.md").is_file()

    cfg = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))
    assert cfg.get("names") is not None

    has_local_images = (data_root / "images" / "train").is_dir() and any(
        (data_root / "images").rglob("*.jpg")
    )
    if not has_local_images:
        pytest.skip("Clean clone detected: Stage 5 dataset images/labels are excluded by .gitignore.")

    res = audit_stage5_dataset(data_root)
    assert res["yaml_valid"] is True
    assert res["integrity_ok"] is True
    assert res["total_images"] >= 28
    assert res["ready_for_training"] is False


def test_stage5_validator_accepts_valid_and_hard_negatives(tmp_path: Path):
    ds = tmp_path / "ds_valid"
    _make_dataset_scaffold(ds)
    _write_distinct_img(ds / "images" / "train" / "bat_01.jpg", (40, 50, 60), 30)
    (ds / "labels" / "train" / "bat_01.txt").write_text("0 0.50 0.50 0.25 0.25\n1 0.25 0.70 0.20 0.20\n", encoding="utf-8")
    _write_distinct_img(ds / "images" / "val" / "bat_02.jpg", (180, 70, 50), 120)
    # Empty hard-negative label allowed cleanly
    (ds / "labels" / "val" / "bat_02.txt").write_text("", encoding="utf-8")

    res = audit_stage5_dataset(ds, min_train_images=1, min_val_images=1, min_boxes_per_class=1)
    assert res["integrity_ok"] is True
    assert res["ready_for_training"] is True
    assert res["class_boxes"] == {0: 1, 1: 1}
    assert res["splits"]["val"]["empty_labels"] == ["val/bat_02.txt"]


def test_stage5_validator_catches_invalid_labels_corruption_and_leakage(tmp_path: Path):
    ds = tmp_path / "ds_bad"
    _make_dataset_scaffold(ds)
    img1 = ds / "images" / "train" / "a.jpg"
    img2 = ds / "images" / "test" / "a_leak.jpg"
    _write_distinct_img(img1, (30, 80, 120), 50)
    # Exact cross-split duplicate copy
    img2.write_bytes(img1.read_bytes())

    # Out-of-range class ID 3 (reused Stage 4 class) & OOB coordinate
    (ds / "labels" / "train" / "a.txt").write_text("3 0.50 0.50 0.20 0.20\n0 1.20 0.50 0.30 0.30\n", encoding="utf-8")
    (ds / "labels" / "test" / "a_leak.txt").write_text("0 0.40 0.40 0.15 0.15\n", encoding="utf-8")

    # Corrupted image file
    (ds / "images" / "val" / "corrupt.jpg").write_bytes(b"NOT_A_JPEG")
    (ds / "labels" / "val" / "corrupt.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    res = audit_stage5_dataset(ds, min_train_images=1, min_val_images=1, min_boxes_per_class=1)
    assert res["integrity_ok"] is False
    assert res["ready_for_training"] is False
    assert len(res["exact_duplicates"]) == 1
    assert any("invalid class ID 3" in e for e in res["errors"])
    assert any("out-of-range" in e for e in res["errors"])
    assert any("corrupted image" in e for e in res["errors"])


def test_stage5_config_and_amp_cpu_safety():
    cfg_path = PROJECT_ROOT / "ml" / "config" / "stage5_battery_defects_yolov8n.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["project"] == "runs/detect"
    assert cfg["name"] == "stage5_battery_defects_yolov8n"
    assert cfg["batch"] == 2
    assert cfg["workers"] == 0
    assert cfg["amp"] is False

    amp_enabled, reason = resolve_amp_setting(cfg, "cpu", "auto")
    assert amp_enabled is False
    assert "CPU" in reason


def test_obb_conversion_and_prefix_grouping():
    assert extract_prefix_group("generated-8481c56c8b-10.rf.abc123.jpg") == "generated-8481c56c8b"
    assert extract_prefix_group("image_png.rf.361b69.jpg") == "image_png"

    # Axis-aligned OBB polygon
    res_aa = convert_obb_line_to_aabb("0 0.6 0.2 0.2 0.2 0.2 0.8 0.6 0.8")
    assert res_aa["class_id"] == 0
    assert res_aa["is_rotated_obb"] is False
    assert round(res_aa["xc"], 4) == 0.4
    assert round(res_aa["yc"], 4) == 0.5
    assert round(res_aa["w"], 4) == 0.4
    assert round(res_aa["h"], 4) == 0.6

    # Rotated diamond OBB polygon -> enclosing AABB
    res_rot = convert_obb_line_to_aabb("0 0.5 0.2 0.8 0.5 0.5 0.8 0.2 0.5")
    assert res_rot["is_rotated_obb"] is True
    assert round(res_rot["xc"], 4) == 0.5
    assert round(res_rot["yc"], 4) == 0.5
    assert round(res_rot["w"], 4) == 0.6
    assert round(res_rot["h"], 4) == 0.6


def test_staging_import_integrity_group_splits_and_non_overwrite():
    orig_dir = PROJECT_ROOT / "data" / "stage5_battery_defects"
    staging_dir = PROJECT_ROOT / "data" / "stage5_battery_defects_staging"
    has_orig = (orig_dir / "images" / "train").is_dir() and any((orig_dir / "images").rglob("*.jpg"))
    has_staging = staging_dir.is_dir() and (staging_dir / "import_manifest.json").is_file()
    if not (has_orig and has_staging):
        pytest.skip("Clean clone detected: local Stage 5 datasets/staging are excluded by .gitignore.")

    orig_res = audit_stage5_dataset(orig_dir)
    assert orig_res["total_images"] == 28
    assert orig_res["ready_for_training"] is False

    assert (staging_dir / "dataset_audit_report.md").is_file()
    assert (staging_dir / "previews" / "rotated_obb_vs_aabb.jpg").is_file()
    assert (staging_dir / "previews" / "split_samples_preview.jpg").is_file()

    st_res = audit_stage5_dataset(staging_dir, min_train_images=40, min_val_images=10, min_boxes_per_class=15)
    assert st_res["yaml_valid"] is True
    assert st_res["integrity_ok"] is True
    assert st_res["ready_for_training"] is True
    assert st_res["total_images"] == 320
    assert st_res["total_boxes"] == 271
    assert st_res["class_boxes"] == {0: 271}
    assert st_res["splits"]["train"]["images"] == 201
    assert st_res["splits"]["val"]["images"] == 74
    assert st_res["splits"]["test"]["images"] == 45
    assert len(st_res["splits"]["train"]["empty_labels"]) == 20
    assert len(st_res["splits"]["val"]["empty_labels"]) == 14
    assert len(st_res["splits"]["test"]["empty_labels"]) == 15
    assert st_res["exact_duplicates"] == []
    assert st_res["near_duplicates"] == []
    assert st_res["cross_split_leaks"] == []

    # Verify multi-box duplicates were cleaned to 1 box each
    for fn in ("s5_corr_gen_8481c56c8b_09.txt", "s5_corr_gen_8481c56c8b_10.txt"):
        lines = [l.strip() for l in (staging_dir / "labels" / "train" / fn).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 1

    manifest = json.loads((staging_dir / "import_manifest.json").read_text(encoding="utf-8"))
    gs = manifest["group_splits"]
    assert set(gs["train"]).isdisjoint(set(gs["val"]))
    assert set(gs["train"]).isdisjoint(set(gs["test"]))
    assert set(gs["val"]).isdisjoint(set(gs["test"]))
