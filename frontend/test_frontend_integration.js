/**
 * Phase 7 Frontend & Live API Integration Verification Script.
 * Verifies FastAPI health, 4-class Stage 4 Model 1, 1-class Stage 5 Model 2,
 * coordinate mapping on real Stage 4 test images, and strict error handling.
 */

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import axios from 'axios';
import FormData from 'form-data';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const BASE_URL = process.env.API_BASE_URL || 'http://127.0.0.1:8000/api/v1';
const TEST_ALL_4_IMAGE = path.join(REPO_ROOT, 'data/processed/stage4_0_four_class/test/images/s4_cool_0079.jpg');
const TEST_BAT_CLEAN = path.join(REPO_ROOT, 'data/processed/stage4_0_four_class/test/images/s4_bat_0149.jpg');
const TEST_BAT_CORRODED = path.join(REPO_ROOT, 'data/processed/stage4_0_four_class/test/images/s4_bat_0155.jpg');
const TEST_NO_BATTERY = path.join(REPO_ROOT, 'data/processed/stage4_0_four_class/test/images/s4_cool_0080.jpg');

function buildImageForm(buffer, filename, contentType, extraFields = {}) {
  const form = new FormData();
  form.append('file', buffer, { filename, contentType });
  for (const [key, val] of Object.entries(extraFields)) {
    form.append(key, String(val));
  }
  return form;
}

async function runTests() {
  console.log('================================================================');
  console.log('Phase 7: Frontend & Two-Stage Live API Integration Verification');
  console.log('================================================================\n');

  let passed = 0;
  let failed = 0;

  function assert(condition, message) {
    if (condition) {
      console.log(`[PASS] ${message}`);
      passed++;
    } else {
      console.error(`[FAIL] ${message}`);
      failed++;
    }
  }

  // 1. Health Endpoint Test
  console.log('--- 1. Testing GET /api/v1/health ---');
  try {
    const healthRes = await axios.get(`${BASE_URL}/health`);
    assert(healthRes.status === 200, 'Health endpoint returns HTTP 200 OK');
    assert(healthRes.data.status === 'healthy', 'Health status is "healthy"');
    assert(healthRes.data.models.component_detector.loaded === true, 'Model 1 component detector loaded: true');
    assert(
      healthRes.data.models.battery_defect_detector?.loaded === true,
      'Model 2 battery defect detector loaded: true',
    );
    assert(healthRes.data.models.two_stage_battery_ready === true, 'Two-stage battery pipeline ready: true');
    assert(!('weights_path' in healthRes.data.models.component_detector), 'Model 1 health omits internal weights_path');
    assert(
      !('weights_path' in healthRes.data.models.battery_defect_detector),
      'Model 2 health omits internal weights_path',
    );
  } catch (err) {
    assert(false, `Health endpoint failed: ${err.message}`);
  }

  // 2. Model 1 Component Status Endpoint Test
  console.log('\n--- 2. Testing GET /api/v1/detect/status (Stage 4 4-Class) ---');
  try {
    const statusRes = await axios.get(`${BASE_URL}/detect/status`);
    assert(statusRes.status === 200, 'Component status endpoint returns HTTP 200 OK');
    assert(
      statusRes.data.model_name === 'YOLOv8n-VehicleComponents-4Class',
      `Model 1 name matches YOLOv8n-VehicleComponents-4Class (got ${statusRes.data.model_name})`,
    );
    assert(statusRes.data.loaded === true, 'Model 1 is loaded');
    assert(statusRes.data.classes['0'] === 'engine_bay', 'Class 0 is engine_bay');
    assert(statusRes.data.classes['1'] === 'battery', 'Class 1 is battery');
    assert(statusRes.data.classes['2'] === 'coolant_reservoir', 'Class 2 is coolant_reservoir');
    assert(statusRes.data.classes['3'] === 'fuse_box', 'Class 3 is fuse_box');
    assert(Object.keys(statusRes.data.classes).length === 4, 'Strictly 4 Stage 4 component classes');
  } catch (err) {
    assert(false, `Component status endpoint failed: ${err.message}`);
  }

  // 3. Two-Stage Inspection Status Endpoint Test
  console.log('\n--- 3. Testing GET /api/v1/inspect/status (Model 1 + Model 2) ---');
  try {
    const inspStatus = await axios.get(`${BASE_URL}/inspect/status`);
    assert(inspStatus.status === 200, 'Inspection status endpoint returns HTTP 200 OK');
    assert(inspStatus.data.ready === true, 'Two-stage inspection readiness reports ready: true');
    assert(
      inspStatus.data.battery_defect_detector.classes['0'] === 'terminal_corrosion',
      'Model 2 class 0 is terminal_corrosion',
    );
    assert(
      Object.keys(inspStatus.data.battery_defect_detector.classes).length === 1,
      'Model 2 strictly exposes single class (no casing_damage)',
    );
    assert(
      inspStatus.data.battery_defect_detector.operating_config.confidence_threshold === 0.2,
      'Model 2 default confidence threshold is 0.20',
    );
    assert(
      inspStatus.data.battery_defect_detector.operating_config.iou_threshold === 0.45,
      'Model 2 default NMS IoU threshold is 0.45',
    );
    assert(inspStatus.data.battery_defect_detector.operating_config.imgsz === 640, 'Model 2 imgsz is 640');
  } catch (err) {
    assert(false, `Inspection status endpoint failed: ${err.message}`);
  }

  // 4. Live Stage 4 4-Class Component Detection + Coordinate Checks
  console.log('\n--- 4. Testing POST /api/v1/detect/components on Real Stage 4 Image ---');
  try {
    const imageBytes = fs.readFileSync(TEST_ALL_4_IMAGE);
    const form = buildImageForm(imageBytes, path.basename(TEST_ALL_4_IMAGE), 'image/jpeg', {
      confidence_threshold: 0.25,
    });
    const detectRes = await axios.post(`${BASE_URL}/detect/components`, form, { headers: form.getHeaders() });
    assert(detectRes.status === 200, 'Component detection returns HTTP 200 OK');

    const data = detectRes.data;
    assert(data.success === true, 'Response contains success: true');
    assert(data.image.width > 0 && data.image.height > 0, `Image dimensions preserved: ${data.image.width}x${data.image.height}`);
    assert(Array.isArray(data.detections) && data.detections.length >= 1, `Detections returned (${data.detections.length})`);
    assert(data.summary.total_detections === data.detections.length, 'Summary count matches detections length');

    for (const det of data.detections) {
      const bp = det.box_pixels;
      const bn = det.box_normalized;
      assert(det.class_id >= 0 && det.class_id <= 3, `Component class_id in [0..3]: ${det.class_id}`);
      assert(
        bp.x_min >= 0 && bp.x_min <= bp.x_max && bp.x_max <= data.image.width,
        `Pixel X bounds valid: [${bp.x_min}, ${bp.x_max}] <= ${data.image.width}`,
      );
      assert(
        bp.y_min >= 0 && bp.y_min <= bp.y_max && bp.y_max <= data.image.height,
        `Pixel Y bounds valid: [${bp.y_min}, ${bp.y_max}] <= ${data.image.height}`,
      );
      assert(bn.x_min >= 0.0 && bn.x_max <= 1.0 && bn.y_min >= 0.0 && bn.y_max <= 1.0, 'Normalized bounds in [0, 1]');
      const expectedNormXmin = Math.round((bp.x_min / data.image.width) * 100) / 100;
      const actualNormXmin = Math.round(bn.x_min * 100) / 100;
      assert(Math.abs(expectedNormXmin - actualNormXmin) <= 0.02, `Pixel/normalized alignment matches (${expectedNormXmin} vs ${actualNormXmin})`);
    }
  } catch (err) {
    assert(false, `Component detection test failed: ${err.message}`);
  }

  // 5. End-to-End Two-Stage Inspection Cases
  console.log('\n--- 5. Testing POST /api/v1/inspect/vehicle (Corroded / Clean / No Battery) ---');
  for (const [label, imgPath, expectedStatus, expectBattery, expectDefect] of [
    ['Corroded battery image', TEST_BAT_CORRODED, 'visual_inspection_required', true, true],
    ['Clean battery image', TEST_BAT_CLEAN, 'no_visible_defect_detected', true, false],
    ['No-battery engine image', TEST_NO_BATTERY, 'battery_not_detected', false, false],
  ]) {
    try {
      const form = buildImageForm(fs.readFileSync(imgPath), path.basename(imgPath), 'image/jpeg', {
        component_confidence: 0.25,
        defect_confidence: 0.2,
      });
      const res = await axios.post(`${BASE_URL}/inspect/vehicle`, form, { headers: form.getHeaders() });
      const d = res.data;
      assert(res.status === 200, `${label}: HTTP 200 OK`);
      assert(Boolean(d.inspection_id?.startsWith('insp_')), `${label}: inspection_id present (${d.inspection_id})`);
      assert(d.inference_status.battery_detected === expectBattery, `${label}: battery_detected=${d.inference_status.battery_detected}`);
      assert(d.inference_status.corrosion_detected === expectDefect, `${label}: corrosion_detected=${d.inference_status.corrosion_detected}`);
      assert(d.inference_status.diagnosis_status === expectedStatus, `${label}: diagnosis_status=${d.inference_status.diagnosis_status}`);
      if (expectDefect) {
        assert(d.visible_defects.length >= 1, `${label}: at least 1 mapped corrosion box returned`);
        const box = d.visible_defects[0].bbox;
        assert(
          d.visible_defects[0].name === 'terminal_corrosion' &&
            box[0] >= 0 &&
            box[2] <= d.image.width &&
            box[1] >= 0 &&
            box[3] <= d.image.height,
          `${label}: mapped defect box valid [${box.join(', ')}] in ${d.image.width}x${d.image.height}`,
        );
      }
    } catch (err) {
      assert(false, `${label} inspection failed: ${err.message}`);
    }
  }

  // 6. Error Handling Tests (400, 503)
  console.log('\n--- 6. Testing Error Handling (400 & 503) ---');
  try {
    const form = buildImageForm(Buffer.from('not an image'), 'notes.txt', 'text/plain');
    await axios.post(`${BASE_URL}/inspect/vehicle`, form, { headers: form.getHeaders() });
    assert(false, 'Should reject unsupported MIME type with HTTP 400');
  } catch (err) {
    assert(err.response?.status === 400, `Unsupported MIME returned HTTP 400`);
  }

  try {
    const form = buildImageForm(Buffer.alloc(0), 'empty.jpg', 'image/jpeg');
    await axios.post(`${BASE_URL}/inspect/vehicle`, form, { headers: form.getHeaders() });
    assert(false, 'Should reject 0-byte upload with HTTP 400');
  } catch (err) {
    assert(err.response?.status === 400, `Empty upload returned HTTP 400`);
  }

  try {
    const form = buildImageForm(Buffer.from('\xFF\xD8\xFF\xE0CORRUPT_BYTES'), 'bad.jpg', 'image/jpeg');
    await axios.post(`${BASE_URL}/inspect/vehicle`, form, { headers: form.getHeaders() });
    assert(false, 'Should reject corrupt bytes with HTTP 400');
  } catch (err) {
    assert(err.response?.status === 400, `Corrupt image bytes returned HTTP 400`);
  }

  try {
    const form = buildImageForm(fs.readFileSync(TEST_BAT_CLEAN), path.basename(TEST_BAT_CLEAN), 'image/jpeg');
    await axios.post(`${BASE_URL}/diagnose/image`, form, { headers: form.getHeaders() });
    assert(false, 'Legacy /diagnose/image should return HTTP 503 without legacy fault weights');
  } catch (err) {
    assert(err.response?.status === 503, `Legacy /diagnose/image returned HTTP 503`);
  }

  console.log('\n================================================================');
  console.log(`TEST REPORT: ${passed} PASSED, ${failed} FAILED`);
  console.log('================================================================\n');

  if (failed > 0) {
    process.exit(1);
  }
}

runTests().catch((err) => {
  console.error('Fatal test error:', err);
  process.exit(1);
});
