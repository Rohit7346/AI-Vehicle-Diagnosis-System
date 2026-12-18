"""
Automated tests for Stage 5 Two-Stage Battery Inspection Pipeline.

Covers:
- Battery crop clamping, padding, tiny-crop resolution preservation, and coordinate inverse mapping
- Empty component detection handling
- Empty defect detection handling (healthy battery)
- Missing defect model weights safeguard (never fabricates predictions)
- Invalid / corrupted image handling
- Confidence filtering
- Exact JSON output structure
- Live Stage 4.1 Model 1 check on a real Stage 4 battery test image when weights exist
"""

from pathlib import Path
import sys
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.predict_stage5_battery_defects import (
    BATTERY_DEFECT_CLASSES,
    BatteryDefectDetector,
)
from ml.inference.stage5_battery_pipeline import (
    DEFAULT_STAGE4_WEIGHTS,
    Stage5BatteryInspectionPipeline,
    clamp_and_pad_bbox,
    crop_battery_region,
    map_crop_box_to_original,
)
from ml.models.base_model import ModelWeightsNotFoundError


class _StubComponentDetector:
    def __init__(self, detections, loaded=True):
        self._detections = detections
        self.is_loaded = loaded
        self.weights_path = Path("stub_component.pt")

    def predict(self, image, confidence=None):
        thresh = 0.0 if confidence is None else float(confidence)
        return [d for d in self._detections if float(d["confidence"]) >= thresh]


class _StubDefectDetector:
    def __init__(self, detections, loaded=True):
        self._detections = detections
        self.is_loaded = loaded
        self.weights_path = Path("stub_defect.pt")

    def predict(self, image, confidence=None):
        thresh = 0.0 if confidence is None else float(confidence)
        return [d for d in self._detections if float(d["confidence"]) >= thresh]


def test_battery_crop_coordinates_and_resolution_preservation():
    # Box near top-left boundary clamps safely without negative coords
    cx1, cy1, cx2, cy2 = clamp_and_pad_bbox([2.0, 4.0, 102.0, 84.0], 640, 480, padding_ratio=0.10)
    assert (cx1, cy1, cx2, cy2) == (0, 0, 112, 92)

    img = Image.new("RGB", (640, 480), (100, 100, 100))
    crop, meta = crop_battery_region(img, [200.0, 150.0, 250.0, 190.0], padding_ratio=0.0, min_crop_short_side=128)
    assert meta["crop_bbox_in_original"] == [200, 150, 250, 190]
    assert crop.size[1] == 128
    assert meta["upscale_factor"] == 3.2

    # Mapping crop box back restores full-image coordinates
    mapped = map_crop_box_to_original([0.0, 0.0, 160.0, 128.0], meta)
    assert mapped == [200.0, 150.0, 250.0, 190.0]

    with pytest.raises(ValueError):
        clamp_and_pad_bbox([100.0, 100.0, 50.0, 200.0], 640, 480)


def test_pipeline_empty_component_and_missing_defect_weights():
    img = Image.new("RGB", (640, 480), (60, 60, 60))

    # Empty component detections -> battery_not_detected
    pipe_no_bat = Stage5BatteryInspectionPipeline(
        component_detector=_StubComponentDetector([{"label": "engine_bay", "confidence": 0.9, "bbox": [10, 10, 500, 400]}]),
        defect_detector=_StubDefectDetector([], loaded=False),
    )
    out_no_bat = pipe_no_bat.inspect(img)
    assert out_no_bat["component"] == "battery"
    assert out_no_bat["component_detected"] is False
    assert out_no_bat["visible_defects"] == []
    assert out_no_bat["diagnosis_status"] == "battery_not_detected"

    # Battery found, Model 2 untrained -> never returns fake defect boxes
    pipe_awaiting = Stage5BatteryInspectionPipeline(
        component_detector=_StubComponentDetector([{"label": "battery", "confidence": 0.88, "bbox": [120, 100, 360, 280]}]),
        defect_detector=_StubDefectDetector([{"class": "terminal_corrosion", "confidence": 0.99, "bounding_box": [1, 1, 10, 10]}], loaded=False),
    )
    out_wait = pipe_awaiting.inspect(img)
    assert out_wait["component_detected"] is True
    assert out_wait["defect_model_ready"] is False
    assert out_wait["visible_defects"] == []
    assert out_wait["diagnosis_status"] == "awaiting_defect_model_weights"


def test_pipeline_empty_defects_confidence_filtering_and_json_contract():
    img = Image.new("RGB", (800, 600), (90, 90, 90))
    comp = _StubComponentDetector([{"label": "battery", "confidence": 0.91, "bbox": [100, 100, 400, 350]}])

    # Empty defect detection on trained Model 2
    pipe_clean = Stage5BatteryInspectionPipeline(
        component_detector=comp,
        defect_detector=_StubDefectDetector([], loaded=True),
        defect_conf=0.30,
    )
    out_clean = pipe_clean.inspect(img)
    assert out_clean["component_detected"] is True
    assert out_clean["defect_model_ready"] is True
    assert out_clean["visible_defects"] == []
    assert out_clean["diagnosis_status"] == "no_visible_defect_detected"

    # Confidence filtering keeps high-conf defect and drops low-conf one
    pipe_defects = Stage5BatteryInspectionPipeline(
        component_detector=comp,
        defect_detector=_StubDefectDetector(
            [
                {"class": "terminal_corrosion", "confidence": 0.82, "bounding_box": [20.0, 30.0, 90.0, 95.0]},
                {"class": "casing_damage", "confidence": 0.18, "bounding_box": [100.0, 100.0, 150.0, 150.0]},
            ],
            loaded=True,
        ),
        defect_conf=0.40,
    )
    out_def = pipe_defects.inspect(img)
    assert out_def["component"] == "battery"
    assert out_def["component_detected"] is True
    assert out_def["diagnosis_status"] == "visual_inspection_required"
    assert len(out_def["visible_defects"]) == 1
    assert out_def["visible_defects"][0]["class"] == "terminal_corrosion"
    assert out_def["visible_defects"][0]["confidence"] == 0.82
    assert len(out_def["visible_defects"][0]["bounding_box"]) == 4


def test_pipeline_rejects_invalid_and_corrupted_images(tmp_path: Path):
    pipe = Stage5BatteryInspectionPipeline(
        component_detector=_StubComponentDetector([]),
        defect_detector=_StubDefectDetector([], loaded=False),
    )
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"corrupted_header_bytes")
    with pytest.raises(ValueError):
        pipe.inspect(bad_file)

    with pytest.raises(ValueError):
        pipe.inspect(tmp_path / "does_not_exist.jpg")


def test_real_stage4_model1_integration_smoke():
    weights_path = PROJECT_ROOT / DEFAULT_STAGE4_WEIGHTS
    test_imgs = sorted((PROJECT_ROOT / "data" / "processed" / "stage4_0_four_class" / "test" / "images").glob("s4_bat_*.jpg"))
    if not weights_path.is_file() or not test_imgs:
        pytest.skip("Stage 4.1 weights or test image not present locally")

    pipe = Stage5BatteryInspectionPipeline(
        component_weights_path=weights_path,
        defect_weights_path=PROJECT_ROOT / "ml" / "weights" / "nonexistent_stage5.pt",
        component_conf=0.25,
        device="cpu",
    )
    out = pipe.inspect(test_imgs[0])
    assert out["component"] == "battery"
    assert out["defect_model_ready"] is False
    assert out["visible_defects"] == []
    assert out["diagnosis_status"] in {"awaiting_defect_model_weights", "battery_not_detected"}


def test_defect_wrapper_missing_weights_safeguard(tmp_path: Path):
    """Missing weights must leave detector unloaded with empty class map and raise on predict."""
    missing = tmp_path / "does_not_exist.pt"
    detector = BatteryDefectDetector(weights_path=missing, device="cpu")
    assert detector.is_loaded is False
    assert detector.class_names == {}
    blank = Image.new("RGB", (256, 256), (0, 0, 0))
    with pytest.raises(ModelWeightsNotFoundError):
        detector.predict(blank)


def test_defect_wrapper_one_class_mapping_without_casing_damage():
    """Wrapper default class dict and loaded best.pt class mapping must exclude casing_damage."""
    assert BATTERY_DEFECT_CLASSES == {0: "terminal_corrosion"}
    assert "casing_damage" not in BATTERY_DEFECT_CLASSES.values()

    weights_path = PROJECT_ROOT / "runs" / "detect" / "stage5_battery_defects_yolov8n" / "weights" / "best.pt"
    if not weights_path.is_file():
        pytest.skip("Trained Stage 5 best.pt weights not present locally")

    detector = BatteryDefectDetector(weights_path=weights_path, confidence_threshold=0.20, device="cpu")
    assert detector.is_loaded is True
    assert detector.class_names == {0: "terminal_corrosion"}
    assert "casing_damage" not in detector.class_names.values()


def test_defect_wrapper_predicted_class_name_confidence_and_empty_predictions():
    """Verify real best.pt prediction fields, confidence bounds/filtering, and empty-output behavior."""
    weights_path = PROJECT_ROOT / "runs" / "detect" / "stage5_battery_defects_yolov8n" / "weights" / "best.pt"
    sample_val_img = (
        PROJECT_ROOT
        / "data"
        / "stage5_battery_defects_staging"
        / "images"
        / "val"
        / "s5_corr_gen_d6879c0b42_07.jpg"
    )
    if not weights_path.is_file() or not sample_val_img.is_file():
        pytest.skip("Trained Stage 5 best.pt or validation sample not present locally")

    detector = BatteryDefectDetector(weights_path=weights_path, confidence_threshold=0.20, device="cpu")

    # Positive crop returns valid terminal_corrosion prediction and confidence score
    preds = detector.predict(sample_val_img, confidence=0.20)
    assert len(preds) >= 1
    for pred in preds:
        assert pred["class"] == "terminal_corrosion"
        assert pred["class_id"] == 0
        assert isinstance(pred["confidence"], float)
        assert 0.20 <= pred["confidence"] <= 1.0
        assert len(pred["bounding_box"]) == 4

    # Empty predictions on blank image and strict unattainable threshold
    blank = Image.new("RGB", (320, 320), (0, 0, 0))
    assert detector.predict(blank, confidence=0.20) == []
    assert detector.predict(sample_val_img, confidence=0.99) == []
