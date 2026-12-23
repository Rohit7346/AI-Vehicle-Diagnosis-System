# Stage 4 — 20-Image Live Demonstration Test Pack & Evaluation Report

> **Safety & Integrity Compliance:** Prepared strictly from unmodified held-out images (`test/` and `val/` splits of `data/processed/stage4_0_four_class/`). No models were retrained, no checkpoints (`best.pt`/`last.pt`) or datasets were altered, and the production confidence cutoff (`0.25`) was left unchanged.

---

## 1. Deliverables Generated

- **Selected Unmodified Test Images (20 files):** `demo/stage4_test_images/` (byte-for-byte SHA-256 identical to originals; minimum pairwise `dHash` Hamming distance = `19` bits, confirming zero duplicates or near-identical crops).
- **Contact Sheet (5x4 grid with filenames & predicted boxes):** `demo/stage4_contact_sheet.jpg`
- **Machine-Readable Summary:** `demo/stage4_test_report.csv`
- **Evaluation Report:** `demo/stage4_test_report.md`

---

## 2. Phase 1–2 Audit: Full Held-Out Pool (`216` Images) & `s4_eb_0175`

Evaluated the live production Stage 4 checkpoint (`runs/detect/stage4_1_yolov8n_cpu/weights/best.pt`, `YOLOv8n-VehicleComponents-4Class v4.1.0`, `conf=0.25`, `iou=0.45`, CPU) across **all 216 held-out images** (`71` test + `145` val):

| Metric | `test` Split (`n=71`) | `val` Split (`n=145`) | Combined (`n=216`) |
|---|---:|---:|---:|
| Zero Detections (`count == 0`) | `8` (`11.3%`) | `24` (`16.6%`) | `32` (`14.8%`) |
| `>= 1` Detection | `63` (`88.7%`) | `121` (`83.4%`) | `184` (`85.2%`) |
| `>= 2` Distinct Classes Detected | `22` (`31.0%`) | `51` (`35.2%`) | `73` (`33.8%`) |
| `>= 3` Distinct Classes Detected | `2` (`2.8%`) | `6` (`4.1%`) | `8` (`3.7%`) |
| All 4 Classes Detected | `1` (`1.4%`) | `0` (`0.0%`) | `1` (`0.5%`) |

### Diagnostic Audit of `s4_eb_0175` (`.jpg` and `.webp`)
- **Location:** `data/processed/stage4_0_four_class/test/images/s4_eb_0175.jpg` (`512x512`, `SHA-256 prefix: 1ce2f935441228f3`, matching `Desktop/s4_eb_0175.jpg`).
- **Dataset Ground Truth:** Annotated **only** as single-class `engine_bay` (imported from the single-class Engine Bay source dataset, so its visible battery, coolant reservoir, and fuse box were never cross-annotated during Stage 4.0).
- **Predictions at Production `conf=0.25`:**
  - `.jpg`: `engine_bay` (`28.79%` @ `[2, 178, 512, 441]`, `26.91 ms`).
  - Simulated `.webp`: `engine_bay` (`29.45%`); live browser run displayed `Engine Bay 29.4%` (`39.5 ms`) and cleanly triggered the `12V Battery Not Detected` notice.
- **Diagnostic Lower Threshold (`conf=0.10`):** Surfaces `engine_bay` (`28.79%`) and `coolant_reservoir` (`13.27%`), while `battery` and `fuse_box` still fall below `0.10`.
- **Conclusion:** Because `best.pt` misses 3 of 4 visible components on `s4_eb_0175` at `0.25`, it was **excluded** from the 20-image positive demo folder and documented here as a verified limitation showcase.

---

## 3. Selected 20-Image Live Demonstration Pack (`conf=0.25`)

All 20 images originate from unseen `test` (`7` images) and `val` (`13` images) splits and span diverse manufacturers and layouts (Honda, Acura, Dacia, Renault, Nissan, Fiat, Jeep V6, Ford Mustang V8, Ford Europe, Chevrolet, Honda Hybrid), camera angles (overhead, diagonal, close-up, full-bay), and lighting conditions (studio white, outdoor sunlight, dark garage bays).

| # | Filename | Split | Dims | Latency (ms) | Layout / Angle | Correct Detections (`>=0.25`) | Missed Visible Components | False Positives | Components Not Visible |
|---:|---|---|---|---:|---|---|---|---|---|
| 1 | `s4_cool_0079.jpg` | `test` | `512x512` | `25.2` | Compact European front-top bay | `fuse_box` (`53.8%`), `coolant_reservoir` (`52.2%`), `engine_bay` (`33.6%`), `battery` (`27.3%`) | None (`4/4` detected) | `fuse_box` box slightly overlaps airbox/battery tray surround | None |
| 2 | `s4_bat_0141.jpg` | `val` | `600x312` | `19.9` | Honda transverse overhead | `battery` (`92.8%`), `fuse_box` (`87.7%`), `coolant_reservoir` (`28.0%`) | `engine_bay` | None | None |
| 3 | `s4_mc_bf_0057.jpg` | `val` | `800x437` | `20.5` | Diagonal side-angle, foreground pink tank | `battery` (`70.8%`), `coolant_reservoir` (`52.8%`), `fuse_box` (`46.5%`) | `engine_bay` | None | None |
| 4 | `s4_eb_0138.jpg` | `val` | `512x512` | `26.4` | Renault silver front-overhead | `engine_bay` (`81.7%`), `battery` (`45.4%`), `coolant_reservoir` (`28.8%`) | `fuse_box` | None | None |
| 5 | `s4_bat_0147.jpg` | `val` | `480x360` | `20.7` | Outdoor daylight wide hood view | `battery` (`75.0%`), `engine_bay` (`36.5%`), `coolant_reservoir` (`28.1%`) | `fuse_box` | None | None |
| 6 | `s4_bat_0112.jpg` | `val` | `1000x400` | `30.2` | Jeep 3.6L longitudinal V6 wide crop | `battery` (`64.2%`), `coolant_reservoir` (`37.0%`), `fuse_box` (`25.8%`) | `engine_bay` (partial crop) | None | None |
| 7 | `s4_mc_bf_0088.jpg` | `val` | `1557x1168` | `31.0` | Dark blue bay, left battery + relay box | `battery` (`90.3%`), `fuse_box` (`57.9%`) | `engine_bay` | `coolant_reservoir` (`27.2%` on small upper-left fluid bottle) | None |
| 8 | `s4_mc_bc_0073.jpg` | `val` | `2400x1800` | `41.8` | High-res sunlit 3/4 diagonal bay | `coolant_reservoir` (`90.7%`), `battery` (`90.1%`) | `engine_bay`, `fuse_box` | None | None |
| 9 | `s4_mc_bc_0095.jpg` | `val` | `1280x720` | `20.8` | Dacia silver low-angle front-right | `coolant_reservoir` (`82.1%`), `battery` (`59.2%`) | `engine_bay` | None | `fuse_box` (unclear/outside view) |
| 10 | `s4_mc_bc_0030.jpg` | `val` | `1280x720` | `25.6` | Nissan white studio top-down overhead | `coolant_reservoir` (`71.9%`), `battery` (`47.5%`) | `engine_bay`, `fuse_box` | None | None |
| 11 | `s4_mc_bc_0009.jpg` | `val` | `1536x1024` | `28.1` | Dark grey wide bay, left battery + pink tank | `coolant_reservoir` (`61.6%`), `battery` (`43.8%`) | `engine_bay` | None | `fuse_box` (not clearly exposed) |
| 12 | `s4_mc_bc_0077.jpg` | `test` | `740x480` | `37.4` | Ford Mustang 5.0L V8 longitudinal bay | `battery` (`64.0%`), `coolant_reservoir` (`39.1%`) | `engine_bay` | None | `fuse_box` (outside close crop) |
| 13 | `s4_eb_0155.jpg` | `val` | `512x512` | `30.2` | Fiat white front-overhead compartment | `engine_bay` (`84.0%`), `coolant_reservoir` (`62.3%`) | `battery`, `fuse_box` | None | None |
| 14 | `s4_eb_0156.jpg` | `val` | `512x512` | `26.8` | Ford indoor dimly lit bay | `engine_bay` (`66.6%`), `coolant_reservoir` (`53.4%`) | `battery`, `fuse_box` | None | None |
| 15 | `s4_eb_0172.jpg` | `test` | `512x512` | `27.2` | Chevrolet front-top orange coolant bay | `engine_bay` (`62.8%`), `coolant_reservoir` (`36.5%`) | `battery`, `fuse_box` | None | None |
| 16 | `s4_bat_0159.jpg` | `test` | `1779x1185` | `34.5` | Acura outdoor front-angled modern bay | `fuse_box` (`92.5%`), `battery` (`85.2%`) | `engine_bay` | None | `coolant_reservoir` (occluded) |
| 17 | `s4_bat_0152.jpg` | `test` | `640x480` | `41.3` | Honda white studio showcase | `battery` (`91.8%`), `fuse_box` (`88.8%`) | `engine_bay`, `coolant_reservoir` | None | None |
| 18 | `s4_mc_bf_0151.jpg` | `val` | `1959x1102` | `26.4` | Bright blue outdoor hatchback bay | `fuse_box` (`98.5%`), `battery` (`79.8%`) | `engine_bay` | None | `coolant_reservoir` (edge-cropped) |
| 19 | `s4_mc_bf_0045.jpg` | `test` | `550x367` | `22.9` | Honda Hybrid orange high-voltage bay | `fuse_box` (`63.8%`), `battery` (`45.4%`) | `engine_bay`, `coolant_reservoir` | None | None |
| 20 | `s4_mc_bf_0153.jpg` | `val` | `1024x768` | `26.3` | Weathered dark bay, left battery + relay box | `fuse_box` (`78.7%`), `battery` (`75.6%`) | `engine_bay` | None | `coolant_reservoir` (out of frame) |

*Note on GT vs Visual Audit:* In Stage 4.0, single-source images (e.g., `s4_cool_0079`, `s4_bat_0141`, `s4_eb_0138`, `s4_bat_0159`) retained only their original single-class GT label even when multiple components were visibly present. Visual inspection confirmed that the unannotated detections above (`battery`, `fuse_box`, `coolant_reservoir`, `engine_bay`) accurately localize real components rather than false positives (except the two explicitly flagged overlap/small-bottle cases in #1 and #7).

---

## 4. Live API & Browser Verification Results

### FastAPI Direct Endpoint Check (`POST http://127.0.0.1:8000/api/v1/detect/components`)
- **All 20 images** in `demo/stage4_test_images/` returned **HTTP `200 OK`** (`20.5 ms – 62.7 ms` per image), matching expected classes, confidences, and bounding boxes identically.
- Edge cases verified via HTTP: `s4_eb_0175.webp` -> `1` detection (`engine_bay 29.45%`); `test/s4_cool_0081.jpg` -> `0` detections (`[]`).

### React Browser UI Check (`http://127.0.0.1:5173/` at Default `25%` Cutoff)
1. **`s4_bat_0141.jpg` (`600x312`):** `3` detections rendered with color-coded bounding boxes and labels — `12V Battery 92.8%`, `Fuse Box 87.7%`, `Coolant Reservoir 28.0%` (`24.3 ms`); unlocked `12V Battery Localized (1 found)`.
2. **`s4_mc_bc_0073.jpg` (`2400x1800`):** `2` detections rendered cleanly — `Coolant Reservoir 90.7%`, `12V Battery 90.1%` (`46.3 ms`); unlocked Stage 2 battery workflow.
3. **`s4_eb_0175.webp` (`512x512`):** Detected `Engine Bay 29.4%` (`39.5 ms`), rendered cyan bounding box, accurately reported `0` for Battery/Coolant/Fuse Box, and showed the `12V Battery Not Detected` notice cleanly.
4. **`s4_cool_0081.jpg` (`512x512`, zero-detection stress test):** Displayed `Total Detections: 0`, `0 components`, `12V Battery Not Detected`, and `No Target Components Identified` with **0 console errors** and **0 failed HTTP requests** (`36.3 ms`).

---

## 5. Remaining Limitations & How to Expand Further

1. **Multi-Class Co-Occurrence Gap:** Only **1 of 216** held-out images (`s4_cool_0079.jpg`) triggers all four classes simultaneously at `conf=0.25`. Most training/evaluation images come from 1- or 2-class subsets (`s4_mc_bf`, `s4_mc_bc`, `s4_eb`, `s4_bat`), so the model suppresses unannotated classes (especially `engine_bay` on tight crops and small `coolant_reservoir` / `fuse_box` targets on wide bays).
2. **Unfamiliar External Layouts:** As seen on `s4_eb_0175`, unfamiliar bright-hood/layout pairings yield low recall on secondary subsystems (`coolant_reservoir` fell to `13.27%`, below the `0.25` cutoff).
3. **Recommended Way to Obtain & Label Additional Real Multi-Class Photos:** Collect `150–250` open-licensed (CC BY / CC0 / Wikimedia / originally captured) full engine-bay photographs covering varied manufacturers/regions, draw **exhaustive 4-class bounding boxes on every image** so co-occurring components are never left unannotated as implicit background negatives, and reserve a fresh real multi-class test split for post-Stage 4.1 retraining.
