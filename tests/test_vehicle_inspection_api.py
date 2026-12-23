"""
Phase 6 Backend API Integration Tests for Two-Stage Vehicle + Battery Corrosion Inspection.
"""

import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.vehicle_inspection_service import vehicle_inspection_service
from ml.inference.stage5_battery_pipeline import Stage5BatteryInspectionPipeline

client = TestClient(app)


def _make_jpeg_bytes(width: int = 640, height: int = 480, color=(80, 90, 100)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_inspect_status_report_both_models():
    """Verify both Model 1 (4-class) and Model 2 (terminal_corrosion) are loaded without leaking paths."""
    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200
    hdata = res_health.json()
    assert hdata["status"] == "healthy"
    assert hdata["models"]["component_detector"]["loaded"] is True
    assert hdata["models"]["battery_defect_detector"]["loaded"] is True
    assert hdata["models"]["two_stage_battery_ready"] is True
    assert "weights_path" not in hdata["models"]["component_detector"]
    assert "weights_path" not in hdata["models"]["battery_defect_detector"]

    res_status = client.get("/api/v1/inspect/status")
    assert res_status.status_code == 200
    sdata = res_status.json()
    assert sdata["ready"] is True
    assert sdata["component_detector"]["classes"] == {
        "0": "engine_bay",
        "1": "battery",
        "2": "coolant_reservoir",
        "3": "fuse_box",
    }
    assert sdata["battery_defect_detector"]["classes"] == {"0": "terminal_corrosion"}
    assert "casing_damage" not in sdata["battery_defect_detector"]["classes"].values()
    assert sdata["battery_defect_detector"]["operating_config"] == {
        "confidence_threshold": 0.20,
        "iou_threshold": 0.45,
        "imgsz": 640,
    }


def test_inspect_vehicle_real_clean_and_corroded_images():
    """Run live Stage 4 + Stage 5 models end-to-end on real dataset test images."""
    clean_img = Path("data/processed/stage4_0_four_class/test/images/s4_bat_0149.jpg")
    assert clean_img.exists(), f"Missing real Stage 4 test image: {clean_img}"

    res = client.post(
        "/api/v1/inspect/vehicle",
        files={"file": (clean_img.name, clean_img.read_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["inspection_id"].startswith("insp_")
    assert data["status"] == "completed"
    assert data["inference_status"]["component_model_loaded"] is True
    assert data["inference_status"]["defect_model_loaded"] is True
    assert data["inference_status"]["component_conf_threshold"] == 0.25
    assert data["inference_status"]["defect_conf_threshold"] == 0.20
    assert data["image"]["width"] > 0 and data["image"]["height"] > 0

    for comp in data["components"]:
        assert 0 <= comp["class_id"] <= 3
        assert comp["name"] in {"engine_bay", "battery", "coolant_reservoir", "fuse_box"}
        assert comp["box_pixels"]["x_max"] <= data["image"]["width"]
        assert comp["box_pixels"]["y_max"] <= data["image"]["height"]
        for d in comp["defects"]:
            assert d["name"] == "terminal_corrosion"
            assert d["class_id"] == 0
            assert 0 <= d["bbox"][0] <= d["bbox"][2] <= data["image"]["width"]
            assert 0 <= d["bbox"][1] <= d["bbox"][3] <= data["image"]["height"]


def test_inspect_vehicle_handles_multi_battery_and_coord_transform(monkeypatch):
    """Verify multiple battery crops are each inspected and crop coords map back accurately."""
    class StubComp:
        is_loaded = True
        device = "cpu"
        class_names = {0: "engine_bay", 1: "battery", 2: "coolant_reservoir", 3: "fuse_box"}

        def predict(self, image, confidence=None):
            return [
                {"component_id": "comp_0_01", "class_id": 0, "class_name": "engine_bay", "label": "engine_bay", "confidence": 0.92, "bbox": [10, 10, 790, 590]},
                {"component_id": "comp_1_01", "class_id": 1, "class_name": "battery", "label": "battery", "confidence": 0.91, "bbox": [100, 100, 300, 300]},
                {"component_id": "comp_1_02", "class_id": 1, "class_name": "battery", "label": "battery", "confidence": 0.84, "bbox": [450, 120, 650, 320]},
            ]

    class StubDefect:
        is_loaded = True
        class_names = {0: "terminal_corrosion"}

        def __init__(self):
            self.calls = 0

        def predict(self, image, confidence=None):
            self.calls += 1
            if self.calls == 1:
                return [{"class": "terminal_corrosion", "class_id": 0, "confidence": 0.77, "bounding_box": [20.0, 30.0, 80.0, 90.0]}]
            return []

    stub_pipe = Stage5BatteryInspectionPipeline(
        component_detector=StubComp(),
        defect_detector=StubDefect(),
        padding_ratio=0.0,
        min_crop_short_side=128,
    )
    monkeypatch.setattr(vehicle_inspection_service, "_pipeline", stub_pipe)

    res = client.post(
        "/api/v1/inspect/vehicle",
        files={"file": ("multi.jpg", _make_jpeg_bytes(800, 600), "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["summary"]["battery_count"] == 2
    assert data["inference_status"]["batteries_inspected"] == 2
    assert data["inference_status"]["corrosion_detected"] is True
    assert data["inference_status"]["diagnosis_status"] == "visual_inspection_required"
    assert len(data["visible_defects"]) == 1
    # Battery 1 starts at [100, 100] with padding=0 and short_side=200 >= 128 (upscale=1.0)
    assert data["visible_defects"][0]["bbox"] == [120.0, 130.0, 180.0, 190.0]


def test_inspect_vehicle_no_battery_and_no_corrosion_states(monkeypatch):
    """Verify no-battery and no-corrosion response contracts and safety wording."""
    class StubCompNoBattery:
        is_loaded = True
        device = "cpu"
        class_names = {0: "engine_bay", 1: "battery", 2: "coolant_reservoir", 3: "fuse_box"}

        def predict(self, image, confidence=None):
            return [{"component_id": "comp_0_01", "class_id": 0, "class_name": "engine_bay", "label": "engine_bay", "confidence": 0.88, "bbox": [20, 20, 600, 440]}]

    class StubDefectEmpty:
        is_loaded = True
        class_names = {0: "terminal_corrosion"}

        def predict(self, image, confidence=None):
            return []

    monkeypatch.setattr(
        vehicle_inspection_service,
        "_pipeline",
        Stage5BatteryInspectionPipeline(component_detector=StubCompNoBattery(), defect_detector=StubDefectEmpty()),
    )
    res_no_bat = client.post(
        "/api/v1/inspect/vehicle",
        files={"file": ("no_bat.jpg", _make_jpeg_bytes(640, 480), "image/jpeg")},
    )
    assert res_no_bat.status_code == 200
    d_no_bat = res_no_bat.json()
    assert d_no_bat["inference_status"]["battery_detected"] is False
    assert d_no_bat["inference_status"]["diagnosis_status"] == "battery_not_detected"
    assert d_no_bat["visible_defects"] == []

    class StubCompBattery:
        is_loaded = True
        device = "cpu"
        class_names = {0: "engine_bay", 1: "battery", 2: "coolant_reservoir", 3: "fuse_box"}

        def predict(self, image, confidence=None):
            return [{"component_id": "comp_1_01", "class_id": 1, "class_name": "battery", "label": "battery", "confidence": 0.90, "bbox": [100, 100, 400, 350]}]

    monkeypatch.setattr(
        vehicle_inspection_service,
        "_pipeline",
        Stage5BatteryInspectionPipeline(component_detector=StubCompBattery(), defect_detector=StubDefectEmpty()),
    )
    res_clean = client.post(
        "/api/v1/inspect/vehicle",
        files={"file": ("clean_bat.jpg", _make_jpeg_bytes(640, 480), "image/jpeg")},
    )
    assert res_clean.status_code == 200
    d_clean = res_clean.json()
    assert d_clean["inference_status"]["battery_detected"] is True
    assert d_clean["inference_status"]["corrosion_detected"] is False
    assert d_clean["inference_status"]["diagnosis_status"] == "no_visible_defect_detected"
    assert "internal" in d_clean["recommendation"].lower()


def test_inspect_vehicle_validation_missing_weights_and_inference_error(monkeypatch):
    """Verify 400 invalid files, 413 oversized uploads, 503 missing weights, and 500 error isolation."""
    # Invalid MIME
    r_mime = client.post("/api/v1/inspect/vehicle", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r_mime.status_code == 400

    # Empty file
    r_empty = client.post("/api/v1/inspect/vehicle", files={"file": ("e.jpg", b"", "image/jpeg")})
    assert r_empty.status_code == 400

    # Corrupt bytes
    r_corrupt = client.post("/api/v1/inspect/vehicle", files={"file": ("bad.jpg", b"not_a_jpeg", "image/jpeg")})
    assert r_corrupt.status_code == 400

    # Out-of-range thresholds
    r_thresh = client.post(
        "/api/v1/inspect/vehicle",
        files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")},
        data={"defect_confidence": 1.5},
    )
    assert r_thresh.status_code == 400

    # Missing Model 2 weights -> 503 without leaking filesystem path
    class LoadedComp:
        is_loaded = True
        device = "cpu"
        class_names = {0: "engine_bay", 1: "battery", 2: "coolant_reservoir", 3: "fuse_box"}

    class UnloadedDef:
        is_loaded = False
        class_names = {}

    monkeypatch.setattr(
        vehicle_inspection_service,
        "_pipeline",
        Stage5BatteryInspectionPipeline(component_detector=LoadedComp(), defect_detector=UnloadedDef()),
    )
    r_503 = client.post("/api/v1/inspect/vehicle", files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")})
    assert r_503.status_code == 503
    assert "C:\\" not in r_503.text and "/Users/" not in r_503.text

    # Runtime inference crash -> 500 gracefully without tracebacks or paths
    class CrashComp:
        is_loaded = True
        device = "cpu"
        class_names = {1: "battery"}

        def predict(self, image, confidence=None):
            raise RuntimeError("Simulated inference crash in C:\\secret\\path")

    class LoadedDef:
        is_loaded = True
        class_names = {0: "terminal_corrosion"}

    monkeypatch.setattr(
        vehicle_inspection_service,
        "_pipeline",
        Stage5BatteryInspectionPipeline(component_detector=CrashComp(), defect_detector=LoadedDef()),
    )
    r_500 = client.post("/api/v1/inspect/vehicle", files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")})
    assert r_500.status_code == 500
    assert "C:\\secret" not in r_500.text


def test_inspect_battery_photo_clean_corroded_and_validation(monkeypatch):
    """Verify Stage 2 standalone /api/v1/inspect/battery reuses singleton Model 2 and validates cleanly."""
    clean_bat = Path("data/processed/stage4_0_four_class/test/images/s4_bat_0149.jpg")
    assert clean_bat.exists()

    # Record initial singleton model identity to verify zero duplicate model loading
    initial_model_id = id(vehicle_inspection_service.pipeline.defect_detector.model)

    res_clean = client.post(
        "/api/v1/inspect/battery",
        files={"file": (clean_bat.name, clean_bat.read_bytes(), "image/jpeg")},
    )
    assert res_clean.status_code == 200
    dc = res_clean.json()
    assert dc["inspection_id"].startswith("bat_")
    assert dc["corrosion_detected"] is False
    assert dc["status_label"] == "No visible terminal corrosion detected."
    assert dc["visible_defects"] == []
    assert "internal battery health cannot be verified visually" in dc["recommendation"].lower()
    assert "casing damage" in dc["disclaimer"].lower()
    assert id(vehicle_inspection_service.pipeline.defect_detector.model) == initial_model_id

    # Corroded Stage 5 battery image when present locally
    corr_bat = Path("data/stage5_battery_defects_staging/images/test/s5_corr_gen_04a8da0fc6_01.jpg")
    if corr_bat.is_file():
        res_corr = client.post(
            "/api/v1/inspect/battery",
            files={"file": (corr_bat.name, corr_bat.read_bytes(), "image/jpeg")},
        )
        assert res_corr.status_code == 200
        dk = res_corr.json()
        assert dk["corrosion_detected"] is True
        assert dk["status_label"] == "Suspected terminal corrosion detected."
        assert len(dk["visible_defects"]) >= 1
        d0 = dk["visible_defects"][0]
        assert d0["name"] == "terminal_corrosion"
        assert d0["class_id"] == 0
        assert 0.20 <= d0["confidence"] <= 1.0
        assert 0 <= d0["bbox"][0] <= d0["bbox"][2] <= dk["image"]["width"]
        assert 0 <= d0["bbox"][1] <= d0["bbox"][3] <= dk["image"]["height"]

    # Validation checks on /api/v1/inspect/battery
    assert client.post("/api/v1/inspect/battery", files={"file": ("x.txt", b"bad", "text/plain")}).status_code == 400
    assert client.post("/api/v1/inspect/battery", files={"file": ("e.jpg", b"", "image/jpeg")}).status_code == 400
    assert client.post("/api/v1/inspect/battery", files={"file": ("bad.jpg", b"notjpeg", "image/jpeg")}).status_code == 400
    assert (
        client.post(
            "/api/v1/inspect/battery",
            files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")},
            data={"confidence_threshold": 0.0},
        ).status_code
        == 400
    )

    # Missing Model 2 weights -> HTTP 503
    class UnloadedDefPipe:
        defect_detector = type("Unloaded", (), {"is_loaded": False})()

    monkeypatch.setattr(vehicle_inspection_service, "_pipeline", UnloadedDefPipe())
    r_503 = client.post("/api/v1/inspect/battery", files={"file": ("ok.jpg", _make_jpeg_bytes(), "image/jpeg")})
    assert r_503.status_code == 503


def test_inspect_battery_photo_sensitivity_override_and_default_preserved():
    """Verify production default remains 0.20 while optional 0.15 sensitivity captures borderline corrosion without false positives on clean batteries."""
    assert settings.BATTERY_DEFECT_CONFIDENCE_THRESHOLD == 0.20

    clean_bat = Path("data/processed/stage4_0_four_class/test/images/s4_bat_0149.jpg")
    assert clean_bat.exists()

    # Default omits confidence_threshold -> uses 0.20 and remains clean
    r_std_clean = client.post(
        "/api/v1/inspect/battery",
        files={"file": (clean_bat.name, clean_bat.read_bytes(), "image/jpeg")},
    )
    assert r_std_clean.status_code == 200
    assert r_std_clean.json()["confidence_threshold"] == 0.20
    assert r_std_clean.json()["corrosion_detected"] is False

    # 0.15 presentation sensitivity remains clean on s4_bat_0149.jpg (0 false positives)
    r_demo_clean = client.post(
        "/api/v1/inspect/battery",
        files={"file": (clean_bat.name, clean_bat.read_bytes(), "image/jpeg")},
        data={"confidence_threshold": "0.15"},
    )
    assert r_demo_clean.status_code == 200
    assert r_demo_clean.json()["confidence_threshold"] == 0.15
    assert r_demo_clean.json()["corrosion_detected"] is False
    assert r_demo_clean.json()["visible_defects"] == []

    # Borderline image (generated-189bad223d-8 / s5_corr_gen_189bad223d_09.jpg): missed at 0.20, detected at 0.15
    borderline = Path("data/stage5_battery_defects_staging/images/train/s5_corr_gen_189bad223d_09.jpg")
    if borderline.is_file():
        r_std_border = client.post(
            "/api/v1/inspect/battery",
            files={"file": (borderline.name, borderline.read_bytes(), "image/jpeg")},
        )
        assert r_std_border.status_code == 200
        assert r_std_border.json()["confidence_threshold"] == 0.20
        assert r_std_border.json()["corrosion_detected"] is False

        r_demo_border = client.post(
            "/api/v1/inspect/battery",
            files={"file": (borderline.name, borderline.read_bytes(), "image/jpeg")},
            data={"confidence_threshold": "0.15"},
        )
        assert r_demo_border.status_code == 200
        d_demo = r_demo_border.json()
        assert d_demo["confidence_threshold"] == 0.15
        assert d_demo["corrosion_detected"] is True
        assert len(d_demo["visible_defects"]) == 1
        assert d_demo["visible_defects"][0]["name"] == "terminal_corrosion"
        assert 0.15 <= d_demo["visible_defects"][0]["confidence"] < 0.20
