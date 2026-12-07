# Training directly on OpenSketch: dataset audit, gaps and first experiment

## Question

What can the locally downloaded OpenSketch dataset (plus the released CAD2Sketch dataset) teach a model about *how* industrial designers draw: sequence, construction strategy, line weight, trajectory and exploration? What does the current PCA+GMM concept stylizer ([previous note](2026-12-07-opensketch-concept-sketch.md)) use and what does it ignore? What is the most direct training experiment, evaluated without designer or object leakage? The existing stylizer stays the baseline and is not replaced.

## Data location (local only, gitignored)

- OpenSketch, extracted: `local_data/opensketch/` (copied from an earlier session's Temp scratchpad, which can be wiped; original zips and paper are in `local_data/opensketch/_archives/`). Nothing was re-downloaded.
- CAD2Sketch release: `C:\Users\ASUS\Downloads\cad2sketch_dataset\cad2sketch_dataset` (11.6 GB uncompressed tar). Indexed without extraction to `local_data/cad2sketch/tar_index.tsv` (name, size, data offset), so individual files can be read by seeking.
- Generated artefacts: `local_data/experiments/` (`opensketch_audit.json`, `os_sequences.npz`, `context_pilot.json`).

## Tools added (reproducible)

| Tool | Purpose |
| --- | --- |
| `tools/opensketch/audit_dataset.py <os_root> <out.json>` | Inventory, coverage matrix, label alignment, sampling stats, camera reprojection check, mesh stats. |
| `tools/opensketch/splits.py` | Crossed 3×3 designer×object folds (no test designer *or* test object in training). |
| `tools/opensketch/build_sequences.py <os_root> <out.npz>` | Lossless ordered cache: every stroke of every sketch (removed, unlabelled, presentation), raw x/y/pressure/t samples, labels where they exist. |
| `tools/opensketch/context_pilot.py <seq.npz> <out.json>` | First experiment (below). |

Full rerun: `audit_dataset` ~1 min, `build_sequences` ~35 s, `context_pilot` ~20 s, all with the project Python and numpy.

## 1. What the OpenSketch dataset contains (measured)

15 designers (6 professionals drew all 12 objects; 9 students drew 3–4 each) × 12 objects × 2 viewpoints × 2 modes (concept, presentation).

| Subset | Sketches | Strokes (all) | of which removed | Raw pen samples | Labels | Camera + 2D/3D corresp. | Mesh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| view 1 concept | 107 | 53,771 | 27,039 | 1.83 M (live) | **yes** (107) | 107 | 100 |
| view 1 presentation | 107 | 35,536 | 17,260 | 1.39 M | **yes** (107) | 107 | 100 |
| view 2 concept | 105 | 45,025 | 23,076 | 1.59 M | no | 105 | 98 |
| view 2 presentation | 103 | 31,504 | 15,381 | 1.22 M | no | 103 | 97 |
| **total** | **422** | **165,836** | 82,756 | 17.2 M (incl. removed) | 214 | 422 | 395 |

- **Per sample:** x, y (691×691 canvas, pen width 1.5 px), pressure, timestamp. Sampling interval median 7 ms; timestamps are monotonic everywhere (0 violations). 538 labelled strokes are single taps.
- **Sessions:** median concept sketch 9 min and 358 strokes (p95 77 min, 1,595 strokes).
- **Labels:** 28 ids (`lineTypesData.m`), one per *non-removed* stroke in drawing order. This alignment rule holds in all 214 labelled files. View 2 is unlabelled. The labelled concept set has 26.7 k strokes covering 25 of the 28 ids.
- **Removed strokes are half the data.** 50% of strokes carry `is_removed`. They are not noise: 22% are followed within 5 strokes by a live stroke over the same place (erase-and-redraw corrections). They are 2× longer than kept strokes (median 0.37 vs 0.17 canvas), and many come in runs of ≥10 (bulk clean-up of construction). They are the only direct record of exploration and correction in the dataset.
- **Meshes:** 11 triangulated OBJs in object space. **`mixer` has no mesh** in `objects.zip`, although it has sketches, cameras and correspondences. No CAD history, B-rep or feature tree exists for any OpenSketch object.
- **SVGs:** 357 SVG renders exist for the 422 JSON sketches; the JSON is the complete source.
- Two stray `view1_presentatio_strokesStatistics.json` files (aggregates, not strokes) are skipped.

## 2. How 3D objects, cameras, sketches and annotations correspond

```
objects/<obj>.obj  (object space, meshes only)
      │  camera_parameters/<Designer>_<obj>_view<k>_camparam.json
      │    restricted (9 params) and general (11 params): mvMatrix (row-vector), f|fx,fy, skew, u, v, width
      ▼
canvas pixel = W/2·(f·x/−z + u) + W/2, y flipped   (convention verified)
      │  correspondanciesJSON/<designer>_<obj>_v<k>_points.json  (≈20 hand-picked 2D↔3D points per sketch; the cameras were fitted to these)
      ▼
sketches_json_*/<Designer>/<obj>/view<k>_<mode>.json   (ordered strokes, raw samples)
      │  sketches_labeling_first_viewpoint/.../strokes_lines_types_view1_<mode>.json  (label per live stroke, same order)
```

- **Camera accuracy is the registration floor.** RMS reprojection of the correspondences is median 1.7% of the canvas (p5 0.8%, p95 3.5%), about 12 px. The general model is only marginally better than the restricted one. Any stroke-to-geometry target must tolerate this.
- **There is no stroke-to-mesh-edge correspondence in the release.** It has to be computed by registration. The previous note did this for straight sharp edges only: 677 strokes on 320 edges.
- Labels exist for view 1 only. View 2 shares designer, object and camera format, so it can get pseudo-labels from a classifier trained on view 1. That classifier must be validated on the held-out folds.

## 3. CAD2Sketch release: what it adds

6,650 views over 2,210 Onshape models; features are Sketch, extrude and fillet only. Per object: `parsed_features.json` (feature sequence and sketch profiles), `bodydetails*.json` (B-rep per step), `feature_lines_*.json`, `shape_*.obj/stl`. Per view (folder name `theta_phi_dist`): `all_edges` → `unique_edges` (candidates: grid, feature, extrude, fillet, silhouette, sketch; median 114 per view) → `final_edges` (optimizer-selected, median 71, with `original_labels`, `visibility_score` and 3D geometry), `strokes_dict`, `constraints`, `intersection_dag.pkl`, `per_stroke_descendants`, `visibility_scores`, `occlusions`, `synthetic_sketch.svg`, and `npr_sketch.svg` plus training PNGs.

- **It supplies what OpenSketch lacks:** real CAD feature history paired with construction-line candidates and a selection, across 2,210 shapes.
- **It is not human behaviour.** Selection comes from the authors' optimizer. The stylized `npr_*` renders are matched from the OpenSketch stroke bank and use **only `professional3`** (6,648 PNGs). It can teach *what to draw from a CAD model* (amortizing the MILP, or pre-training the CAD encoder), but not *how* a designer draws it. Using its styled outputs as targets would only re-learn Professional 3 through their matcher.
- **Leakage warning:** CAD2Sketch stylization drew on OpenSketch strokes. Any model that uses CAD2Sketch renders must exclude them from the OpenSketch test folds, or ignore the renders entirely and use only the geometry and selection files.

## 4. What the current PCA+GMM model uses and ignores

**Uses** (`extract_features.py`, `fit_concept_style.py`):
- View 1 concept, live, labelled strokes only: 25,355 strokes from 106 sketches.
- Per stroke: a 16-sample pressure shape, a 16-sample lateral offset from the chord, log length and mean pressure.
- Construction model: only near-perfectly straight strokes (chord/length > 0.995).
- Descriptive model: only the 677 strokes registered to straight mesh edges.
- Timestamps only for speed statistics; drawing order only for a time-rank statistic.

**Ignores:**
- Removed strokes (50% of all strokes), view 2 (208 sketches), presentation sketches (214).
- Drawing order as a sequence: phases, what follows what, where the next stroke starts relative to the last, re-traces.
- Inter-stroke relations: anchoring to earlier strokes, intersections, overshoot past construction lines.
- Absolute placement and orientation relative to the projected CAD.
- Curved strokes and ellipses (statistics only), and raw trajectory detail (16 samples lose hooks and the start/end dynamics).
- Pauses and timing.
- Designer or session style.
- The whole CAD2Sketch release.

**Its evaluation leaks objects.** Designers were held out (`HELD_OUT`), but every object appears in both training and test. The realism test is per stroke, so it cannot see sequence or placement errors at all.

## 5. First experiment: does drawing context carry information? (`context_pilot.py`)

- **Setup:** view 1 concept, 3 crossed folds. Train ≈ 11–12 k strokes, test 2.6–3.4 k strokes from 11–14 sketches per fold; 38 test sketches in total.
- **Inputs:** context features are strictly causal (earlier strokes only, including removed ones).
- **Models:** class-balanced multinomial logistic regression and ridge regression. These are deliberately weak, so the results are lower bounds.

| Task (mean of 3 folds) | Without context | With context |
| --- | --- | --- |
| Role of the current stroke, 9 classes: own geometry + dynamics | acc 0.20, macro-F1 0.15 | own + context: **acc 0.77, F1 0.71** |
| Descriptive vs construction, own features | acc 0.64 | **0.93** |
| Role of the *next* stroke from history only | class prior: acc 0.29, F1 0.05 | bigram 0.82 / 0.79; history model 0.79 / 0.75 |
| Mean pressure (line weight), R² | role only 0.05; + geometry 0.26 | + context **0.53** |
| ↳ ablation of context | + per-sketch running pressure **0.53** | + local sequence features 0.29 |

**Findings:**
1. **Designers draw in phases.** 75% of labelled strokes lie in runs of ≥5 consecutive strokes of the same role (median run 3, mean 5.3, p90 11). "Same role as the previous stroke" alone scores 0.81. A model that treats strokes independently discards the strongest structure in the data.
2. **A single stroke's shape and dynamics identify its role poorly** on unseen designers and objects (9-way F1 0.15; binary 0.64 vs the paper's 76% SVM on unseen designers only). Role is mostly a property of *where in the drawing process* the stroke sits. The current model conditions everything on role but has no process to generate role from.
3. **Line weight is mostly a session/designer latent, not a role property.** Role explains 5% of pressure variance. A running estimate of the sketch's own pressure explains half of it. Local sequence context adds almost nothing on top of that (0.53 → 0.53). So line weight should be modelled as geometry + a style latent inferred per sketch, not as a per-role distribution.
4. Next-role prediction from a short history matches a bigram (0.79 vs 0.82). Role transitions are low-order. The richer gains should come from *where* and *what geometry* the next stroke covers, which needs CAD conditioning (below).

**Uncertainty:**
- Linear models on hand-made features only show that the signal exists; they do not measure its full size.
- 38 test sketches over 3 folds is small; per-fold spread is shown in `context_pilot.json` (e.g. pressure R² 0.51–0.57).
- Context features use the true labels of earlier strokes (teacher forcing). That is the right setting for a generator conditioned on its own past, but not for labelling unseen sketches.

## 6. Can we train separate models? (evidence so far)

| Factor | Signal | Proposed form |
| --- | --- | --- |
| Line weight | Per-sketch latent dominates; geometry second; role weak | Pressure profile model conditioned on a style latent (inferred from the first strokes or sampled per designer) plus local geometry |
| Trajectory | Raw samples at 7 ms; the current model keeps 16 points | Point-sequence decoder (offsets + pressure) conditioned on a target segment and role |
| Construction vs descriptive | Separable mainly through process context (0.64 → 0.93) | Not a separate model: one role head in the sequence model |
| Contour exploration / correction | 50% removed strokes; 22% erase-and-redraw; re-traces | Explicit "erase / retrace / new" event head trained on removed strokes, which the current pipeline never sees |

## 7. Most direct training experiment (proposed)

**CAD-conditioned next-stroke model, trained on full drawing sequences.** For each sketch:

1. **Registration targets.** Project the mesh's sharp edges, silhouettes and planar sections with the sketch's camera. Register *every* stroke (live and removed, straight and curved) to the projected element it traces, or mark it unregistered (construction with no CAD counterpart). The tolerance is set by the 1.7% camera floor.
2. **Sequence model.** A small causal Transformer over stroke tokens. Each token holds the role, start point relative to the previous end, a pointer to the CAD element (or "none"), a trajectory embedding, a pressure summary and the time gap. The CAD element set is encoded as a second input sequence (cross-attention). The heads are:
   - next role;
   - next CAD element pointer, or construction;
   - event (new / retrace / erase);
   - trajectory decoder: point offsets + pressure along the target.
   A per-sketch style latent feeds line weight. Train on view 1, which has labels; view 2 enters only with pseudo-labels that have been validated on the folds.
3. **Evaluation on the crossed folds:**
   - per-head negative log-likelihood;
   - role F1 and "next element" top-k;
   - sketch-level realism (a classifier on whole rendered sequences, not single strokes);
   - geometric fidelity to the CAD.

   Baselines: the current PCA+GMM stylizer, the bigram role model, and the persistence baseline.
4. **Size:** 107 labelled sequences (~45 k labelled strokes, ~90 k with removed). That fits a model of about 1–5 M parameters on the local RTX 4060 (8 GB). Overfitting is the main risk, so the 3 folds are mandatory and the per-fold spread is reported.
5. **CAD2Sketch role:** optional pre-training of the CAD-element encoder and an "is this candidate drawn" head on 6,650 views of `unique_edges` → `final_edges`. The NPR renders stay out because they are Professional 3 via the matcher.

**Needed:** PyTorch with CUDA. It is not installed in the project or scratch Python; this is a package download, not a dataset download. Step 1 (registration of all strokes) needs only numpy and can start now.
