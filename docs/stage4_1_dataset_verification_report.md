# Stage 4.1 Dataset Verification Report

**Dataset Configuration Inspected:** `data/processed/stage4_0_four_class/data.yaml`  
**Verification Method:** Read-only inspection (`train_stage4_components.py --dry-run` + Stage 4 pytest suite)  
**Dataset Modification:** **None** (100% untouched)

---

## 1. `data.yaml` Contract Verification

```yaml
path: .
train: train/images
val: val/images
test: test/images
nc: 4
names:
  0: engine_bay
  1: battery
  2: coolant_reservoir
  3: fuse_box
```

- **Number of classes (`nc`):** `4` — **PASS**
- **Class names and IDs:** `0: engine_bay`, `1: battery`, `2: coolant_reservoir`, `3: fuse_box` — **PASS** (Raditor & Windshield Washer excluded)
- **Path resolution:** `train/images`, `val/images`, `test/images` and paired `labels/` folders all resolve cleanly — **PASS**

---

## 2. Split, Pairing & Annotation Integrity Summary

Verified directly by `ml/training/train_stage4_components.py --dry-run`:

| Split | Images | Labels | Total Boxes | `0: engine_bay` | `1: battery` | `2: coolant_reservoir` | `3: fuse_box` | Empty Labels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | `507` | `507` | `700` | `129` | `299` | `136` | `136` | `0` |
| `val` | `145` | `145` | `195` | `34` | `89` | `37` | `35` | `0` |
| `test` | `71` | `71` | `91` | `16` | `39` | `20` | `16` | `1` (`test/s4_eb_0167.txt`) |
| **Total** | **`723`** | **`723`** | **`986`** | **`179`** | **`427`** | **`193`** | **`187`** | **`1` documented hard negative** |

---

## 3. Automated Integrity Verification

Executed `tests/test_stage4_integration.py` without modifications:
- **Command:** `.\.venv\Scripts\python.exe -m pytest tests\test_stage4_integration.py -v`
- **Result:** **`5 passed in 19.56s`** (`0` failed, `0` skipped)
  - `test_cleaned_source_datasets_unmodified` — PASSED
  - `test_data_yaml_and_required_artifacts` — PASSED
  - `test_pairing_bounds_classes_and_csv_consistency` — PASSED
  - `test_multiclass_merging_and_duplicate_group_manifest` — PASSED
  - `test_zero_corruption_duplicates_and_cross_split_leakage` — PASSED

**Dataset Verdict:** **READY FOR STAGE 4.1 TRAINING.**
