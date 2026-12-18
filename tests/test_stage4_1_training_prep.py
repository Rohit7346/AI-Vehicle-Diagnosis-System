"""
Tests for Stage 4.1 YOLOv8n training preparation artifacts.
Verifies hyperparameters, dataset linkage, verification reports, AMP gating, and dry-run check without starting training.
"""

import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.train_stage4_components import verify_cuda_amp_compatibility, verify_stage4_dataset


def test_stage4_1_config_and_output_structure():
    cfg_path = PROJECT_ROOT / "ml" / "config" / "stage4_1_yolov8n.yaml"
    script_path = PROJECT_ROOT / "ml" / "training" / "train_stage4_components.py"
    env_doc = PROJECT_ROOT / "docs" / "stage4_1_environment_verification_report.md"
    ds_doc = PROJECT_ROOT / "docs" / "stage4_1_dataset_verification_report.md"
    prep_doc = PROJECT_ROOT / "docs" / "stage4_1_preparation_report.md"

    assert cfg_path.is_file()
    assert script_path.is_file()
    assert env_doc.is_file()
    assert ds_doc.is_file()
    assert prep_doc.is_file()

    # Local run directory may be absent in fresh clones (runs/ is gitignored)
    run_dir = PROJECT_ROOT / "runs" / "detect" / "stage4_1_yolov8n"
    if run_dir.exists():
        assert (run_dir / "weights").is_dir()
        assert not (run_dir / "weights" / "best.pt").exists()
        assert not (run_dir / "weights" / "last.pt").exists()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert cfg["data"] == "data/processed/stage4_0_four_class/data.yaml"
    assert cfg["model"] == "yolov8n.pt"
    assert cfg["imgsz"] == 640
    assert cfg["epochs"] == 100
    assert cfg["batch"] == 2
    assert cfg["optimizer"] == "AdamW"
    assert cfg["workers"] == 0
    assert cfg["seed"] == 42
    assert cfg["deterministic"] is True
    assert cfg["device"] == "0"
    assert cfg["amp"] is False
    assert cfg["amp_verify_before_enable"] is True
    assert cfg["save"] is True
    assert cfg["plots"] is True
    assert cfg["project"] == "runs/detect"
    assert cfg["name"] == "stage4_1_yolov8n"


def test_stage4_1_dataset_preflight_amp_gate_and_dry_run():
    data_yaml = PROJECT_ROOT / "data" / "processed" / "stage4_0_four_class" / "data.yaml"
    ok, info = verify_stage4_dataset(data_yaml)
    assert ok is True
    assert info["errors"] == []
    assert info["splits"]["train"]["images"] == 507
    assert info["splits"]["val"]["images"] == 145
    assert info["splits"]["test"]["images"] == 71

    amp_ok, amp_msg = verify_cuda_amp_compatibility("cpu")
    assert amp_ok is False
    assert "CPU" in amp_msg

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "ml" / "training" / "train_stage4_components.py"), "--dry-run"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "[DRY-RUN] Verification complete. Training was NOT started." in proc.stdout
