# Stage 5 Battery Defect Annotation Guidelines

**Scope:** Cropped automotive 12V battery images produced for Model 2 (`data/stage5_battery_defects/`).  
**Format:** Standard Ultralytics YOLOv8 detection (`<class_id> <x_center> <y_center> <width> <height>`, normalized `[0, 1]`).

---

## 1. Class Ontology (`nc: 2`)

| Class ID | Class Name | Visual Inclusion Criteria | Visual Exclusion Criteria (Do NOT Label) |
|---:|---|---|---|
| `0` | `terminal_corrosion` | Tight bounding box around the corroded battery terminal post, cable clamp/lug, and directly attached white/blue/green crystalline sulfate buildup, powdery acid crust, or heavy scaly rust on the terminal hardware. | Clean lead/brass posts, normal black/red plastic terminal caps, factory anti-corrosion felt washers (red/green rings without crystalline buildup), or unrelated radiator/chassis rust outside the battery region. |
| `1` | `casing_damage` | Tight bounding box encompassing visible physical cracks, split plastic seams, fractured/chipped casing corners, melted/charred polymer areas, or明显 visibly bulged/swollen casing sidewalls & wet acid leak fractures on the battery housing. | Normal surface dust, grease, water condensation, barcode stickers, minor superficial scuffing without fracture/bulge, or removable battery hold-down brackets. |

---

## 2. Bounding-Box Drawing Rules
1. **Tight Fit:** Draw the smallest axis-aligned box containing the full visible defect region without excessive empty background margin.
2. **Separate Instances:** If **both** positive and negative terminals show distinct corrosion patches, draw **two separate `class 0` boxes**—never one giant box bridging across the top cover.
3. **Co-Occurring Classes:** An image with both a cracked cover and corroded terminal receives both `0` and `1` labels in the same `.txt` file.
4. **Hard Negatives (Healthy Batteries):** Images of healthy cropped batteries with zero visible defects MUST still have an empty `.txt` label file (`0` lines) matching the image filename so the model learns precision against normal clean posts/casings.
5. **Minimum Box Size:** Reject/skip unresolvable specks smaller than `~12x12` pixels in crop coordinates (or `< 0.015` normalized width & height).
6. **Uncertain / Blurry Samples:** Quarantine ambiguous glare/blur images instead of guessing labels.

---

## 3. Split & Anti-Leakage Rules
- Assign split (`train` ~70%, `val` ~20%, `test` ~10%) by **source vehicle / physical battery identity**, NEVER randomly per augmented frame.
- Run `python -m ml.datasets.stage5_battery_defect_audit` after any batch of annotations to verify zero exact duplicates, zero `dHash <= 6` cross-split leaks, and valid `[0, 1]` YOLO coordinates before training.
