# OpenSketch study and concept-sketch stroke proposal

## Question

How do industrial designers actually draw concept sketches in OpenSketch? Which measured behaviours can make Fusion2Sketch's concept-sketch output more convincing without changing the CAD geometry, the intersection graph or the MILP/heuristic line selection? And is a lightweight learned model better than measured rules?

Scope: concept-sketch mode only. Presentation and technical-drawing modes were not considered.

## Sources verified (2026-12-07)

| Resource | Status |
| --- | --- |
| Project page `https://repo-sam.inria.fr/d3/OpenSketch/` | Reachable. It links to the paper, all downloads and the code group. |
| `https://gitlab.inria.fr/openskecth` | **Correct.** The misspelling is the official group path, linked as "Repository" from the project page (GitLab group 9214, "OpenSketch"). It contains `sketching_interface`, `labeling_tool`, `svm_lines_classifier`, `designsketch2normal`, `pix2pix_wassersten` and `camparam_point_correspondancies`. `gitlab.inria.fr/D3/opensketch` does not exist. |
| Stroke I/O library | `https://gitlab.inria.fr/D3/pylowstroke` (linked from the project page), HEAD `08e72e3d`. |
| Paper and supplement | `Gryaditskaya_OpenSketch_AuthorsVersion.pdf` (ACM TOG 38(6), Art. 232, 2019) and `Data/supplemental.pdf`; both were read. |
| Data inspected | `sketches_json_first_viewpoint.zip`, `sketches_json_second_viewpoint.zip`, `sketches_svgs.zip`, `sketches_labeling_first_viewpoint.zip`, `objects.zip`, `correspondanciesJSON.zip`, `camera_parameters.zip`. They were downloaded and extracted outside the repository and are not committed. |
| Code inspected | `labeling_tool` (`globals.h`, label enum, HEAD `fd71bb4c`), `svm_lines_classifier` (`lineTypesData.m`, features, HEAD `fee6e074`), `designsketch2normal/svg_overstroker.py` (HEAD `2b3304ed`), `pylowstroke/sketch_io.py`. |

### Licensing and attribution

- **Dataset: CC0 1.0.** Paper abstract: "We distribute our dataset under the Creative Commons CC0 license". Attribution is not legally required. We still cite the paper in the data file, the module docstring and this note.
- **pyLowStroke: Inria EULA for internal, non-commercial research only.** Redistribution and commercial use are forbidden (`LICENSE.pdf`, Art. 4). **No pyLowStroke code is used or vendored.** The JSON stroke reader in `tools/opensketch/` was written from the published file layout.
- **`openskecth/*` repositories: no licence file** (GitLab reports `license: null`), so the default is all rights reserved. We only *read* them to confirm label ids and the paper's methods. No code was copied.
- **What is committed:** `cad2sketch/core/data/opensketch_concept_style.json` (≈100 KB) holds aggregate quantiles and fitted model parameters only, with no stroke geometry. It is derived from CC0 data and carries a source/attribution block.

## What the OpenSketch algorithms actually do

- **Recording and rendering** (supplement §2): pen trajectory and pressure are recorded per stroke. Strokes are rendered as semi-transparent polylines whose **opacity and width are both linear in pressure**, with a maximum width of 1.5 px. Darkness comes from layering light strokes.
- **Taxonomy** (paper §3, `lineTypesData.m`): 28 label ids. They cover descriptive lines (silhouette 0, visible/hidden ridges and valleys 1–4, descriptive cross-section 5) and construction lines. Construction includes axis/grids 6, scaffolds 7, lines to vanishing points 8, square-for-ellipse 9, ellipse tangents 10, surfacing 11–15, proportions 16–20, ticks, hatching, text, outline and shadow.
- **Temporal strategy** (§7.1): construction (axes, scaffolds, planar sections) comes first, descriptive lines later. Construction makes up about 55% of strokes and descriptive about 45%.
- **Line classification** (§8.3, supplement §7.2): an RBF-SVM on length, speed, time, pressure and mean curvature reaches 76% median accuracy on unseen designers and objects. **Speed is the single most discriminative feature.**
- **Synthetic oversketching for training** (`svg_overstroker.py`): it applies a random affine per stroke, random overstroke and understroke at the ends, and per-point noise. This is plain random perturbation, so it is the thing the brief asks us *not* to reproduce. It is only useful as a negative reference.
- **Pose estimation** (§6.2): `camera_parameters` provides 9-parameter (restricted) and 11-parameter (general) cameras. We verified the projection convention against `correspondanciesJSON`: `pixel = W/2·(f·x/−z + u) + W/2`, with y flipped, using `mvMatrix` row-vector form. RMS residuals are 0.9–2.0% of the canvas (p10–p90), and that is the sketch inaccuracy.

## Measurements

Tools: `tools/opensketch/extract_features.py` and `registered_edges.py`. Data: 106 labelled first-view concept sketches, 25,355 strokes, 15 designers.

### Per-stroke behaviour by line role (all designers)

| Role | Share | Length (median, canvas) | Mean pressure (median) | Speed (rel.) | Drawn at (median time rank) |
| --- | --- | --- | --- | --- | --- |
| silhouette | 6.7% | 0.115 | 0.39 | 0.89 | 0.70 |
| crease (visible ridge/valley) | 33% | 0.098 | 0.38 | 0.85 | 0.65 |
| hidden | 3.6% | 0.123 | 0.34 | 0.77 | 0.64 |
| cross-section | 9.3% | 0.115 | 0.31 | 0.85 | 0.59 |
| axis/grid | 8.6% | 0.229 | 0.23 | 1.58 | 0.30 |
| scaffold | 23% | 0.245 | 0.24 | 1.70 | 0.27 |
| line to VP / projection | 4.9% | 0.207 | 0.23 | 1.80 | 0.37 |

Construction strokes are about 2× longer, about 0.6× the pressure, about 2× faster, and drawn earlier. The pressure profile is almost the same for every role: it ramps from about 0.25 of peak to its plateau over the first 10% of the stroke and releases over the last 10%. Speed follows the same ramp. Per-stroke pressure and speed are uncorrelated (r = −0.08). Designers differ a lot. For example, Professional 4 is 65% descriptive and Professional 5 is 23%, and the pressure gap between descriptive and construction lines varies across designers.

### How strokes relate to the true CAD edge (registered)

The sharp straight edges of the reference meshes were projected with the lower-error camera, and descriptive strokes were matched to them (≥80% of points within 2.5% of the canvas, ≤10° angle). Results over 320 drawn edges and 677 unique strokes:

- **Strokes per edge:** 37% one, 20% two, 17% three, 26% four or more (mean 2.9). Coverage depth has a median of 2.
- **Segmentation:** the median stroke covers the full edge (1.02×), but 25% of strokes cover less than 59%. A long edge is often built from partial strokes.
- **Endpoint extension:** median +1.0% of canvas past the true endpoint. The p25 is about 0 (stopping short), p75 is +2.6% and p90 is +5.4%. The tails include registration error.
- **Spread between overlapping strokes:** median 0.36% of canvas (p90 0.9%), measured around the strokes' own mean, so independent of the camera.
- **Angle to the true edge:** median 2.3°, p90 6.8°.
- **Bow of a stroke tracing a straight edge:** the trimmed central 75% has a median of about 1% of length, with almost no length dependence (log-log slope −0.1). Untrimmed bow is about 1.6× higher because of end hooks.
- **Re-traces:** later strokes are slightly firmer (pressure 0.42 vs 0.39).
- **Ellipses:** usually one loop with a small closing gap (median about 6% of the perimeter). Scaffold ellipses are often spun several times.

## Technical proposal

1. **Keep the pipeline split.** `fusion/extract.py` produces candidates, `core/engine.select_lines` / `gurobi_selector` select them (unchanged), and the new `core/concept_style.py` stylizes concept-sketch strokes. The stylizer only consumes projected, selected lines plus their `kind` and `visibility`. It uses only the standard library, so it needs no numpy, no Gurobi and no deep-learning runtime inside Fusion.
2. **Line hierarchy.** Map Fusion kinds to OpenSketch roles: silhouette→silhouette, feature→crease, a hidden run→hidden, scaffold→scaffold, projection→line-to-VP, profile/section→cross-section. Each role gets its own measured pressure level, overshoot, bow and pass count.
3. **Pen passes instead of noise.** Every CAD line becomes 1–N passes sampled from the registered-edge histogram. The first pass covers the whole edge, and later passes are full or partial according to the measured segment-coverage distribution. Each pass gets measured endpoint extension, a whole-pass offset and angle from the measured spread, a smooth bow and low-frequency tremor, and a tapered pressure profile. Width and opacity are linear in pressure, as in the OpenSketch interface. Overlaps darken naturally, and passes are drawn in the measured temporal order (context → scaffolds → cross-sections → descriptive).
4. **Ellipses.** Coarse closed profiles are interpolated with a closed spline through the CAD samples, then drawn as 0.9–1.6 laps. Offset and lap drift are applied as a scale about the centre, so a flat perspective ellipse never folds.
5. **Learned model (feasible, lightweight).** Per role, a PCA (8 components) + 3-component full-covariance Gaussian mixture over [pressure shape(16), lateral trajectory(16), log length, mean pressure]. Descriptive roles are trained on strokes registered to straight CAD edges, and construction roles on strictly straight strokes. At inference the mixture is conditioned on log length (clamped to ±2σ of training), sampled with latent truncation at ±1.8σ, and rejection-sampled within the training set's 97th-percentile deviation. Training needs numpy for a few seconds. Inference is pure Python.
6. **Later (not in this PoC).** Generate OpenSketch-style construction *candidates* in extraction rather than in stylization: square-for-ellipse scaffolds around circular edges, lines to vanishing points from box edges, and centre axes for cylinders. Train a sequence model (e.g. a small LSTM/Transformer over pen samples) only if the PCA+GMM ceiling proves visible. Per-designer style conditioning would also fit here.

## Proof of concept and comparison

- `cad2sketch/core/concept_style.py`: procedural and learned stylizers. They are exposed through `engine.to_palette_payload(..., concept_style=...)` and a new **Drawing Style → Concept stroke model** dropdown, whose default stays *Current*. `ui/preview.html` already draws per-point pressure and opacity for `stroke_points`.
- `tools/opensketch/`: feature extraction, registered-edge analysis, fitting, held-out evaluation.
- `tools/concept_compare.py`: renders the same model, camera and selected lines three ways, using the exact `drawLine` code shipped in `ui/preview.html`.

**Comparison setup:** the repository's reference model *CAD2Sketch Extrusion Hole* (20×16×6 cm, r = 2 cm through hole, from `tests/fusion/build_reference_models.py`). The camera is theta 60°, phi 125°, distance 1.4 diagonals. Selection is the heuristic with add-in defaults, plus a construction-rich variant (final-only off, construction balance 1.0). **The line candidates are emulated from `extract.py`'s rules, with exact ray visibility against the analytic solid, not captured from Fusion.** Fusion could not be run in this session. To repeat the comparison on a real capture, run `python tools/concept_compare.py --lines <captured 3D lines JSON>`.

![comparison](assets/2026-12-07-concept-sketch-comparison.png)

### Held-out realism

Data: [`assets/2026-12-07-concept-stroke-realism.json`](assets/2026-12-07-concept-stroke-realism.json). The test compares strokes from five designers excluded from fitting (Professional 3 and 5, Students 2, 5 and 9, the paper's test split) with strokes generated for the same lengths. A 5-fold logistic-regression classifier tries to tell real from generated, so **50% means indistinguishable**.

| Role group (n real) | Current | Procedural | Learned |
| --- | --- | --- | --- |
| descriptive, on straight CAD edges (190) | 99.7% | 88.2% | **76.6%** |
| scaffold (633) | 99.9% | 86.8% | **74.2%** |
| axis (231) | 100% | 86.2% | **73.4%** |
| line to VP (134) | 100% | 83.6% | **72.8%** |

The procedural mode matches each marginal statistic closely, including bow, pressure level and taper. The classifier still separates it because the rules do not reproduce how the features vary *together*. The learned model reproduces that joint structure. Neither model is indistinguishable from real strokes.

**Geometry preservation:** on a 1024 px canvas, over 40 seeds, each descriptive pass's median distance to its CAD line is 4.8 px (procedural) or 5.5 px (learned) at the median and 15–18 px at p95. The largest single-point distances are endpoint overshoots. Each pass's mean stays on the CAD line, so proportions are preserved.

## Findings outside stylization (not changed here)

- With the add-in defaults (construction balance 0.05), the heuristic selector kept **no** construction candidates for the reference model. Visible scaffolding therefore needs a higher balance. The UI tooltip says "Higher values penalize construction candidates", but in the heuristic a higher value *rewards* them (`value = weight_construction * ...`).
- `fusion/extract.py::_ray_is_occluded` casts every sample's ray from the same origin along the same direction (camera through the model centre). It never passes through the sample point, so per-sample visibility is effectively a depth test along the central ray. Hidden-line classification in Fusion is likely wrong for most samples. Correct per-sample rays should originate at the eye and pass through the sample.

## Uncertainty

- The registration error (median 1.5% of canvas) inflates endpoint-extension and angle tails. Spread and bow are measured relative to the strokes themselves, so they are not affected.
- Bow and tremor come from tablet strokes on a ~700 px canvas, and they transfer to Fusion canvases as relative quantities. Pen width is rescaled from 1.5 px at 691 px.
- The construction pass counts (68% / 26% / 6% for 1 / 2 / 3 passes) are an assumption informed by repeat statistics. Construction lines have no CAD counterpart to register against.
- The construction overshoot measure (distance from a stroke end to its last crossing in the end 35%) underestimates the very long scaffold lines visible in real sketches.
- Not exercised in Fusion. The comparison uses emulated candidates.
