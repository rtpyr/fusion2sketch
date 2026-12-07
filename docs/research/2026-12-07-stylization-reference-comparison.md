# Original CAD2Sketch stylization vs. Fusion2Sketch

## Question

How does the original CAD2Sketch code actually stylize selected lines with OpenSketch data, how does that differ from the paper's description and from our `core/stylization.py`, and can pyLowStroke provide OpenSketch-compatible export?

## Sources inspected

- Official source checkout `C:\Users\ASUS\Downloads\cad2sketch-main\cad2sketch-main`: `line_rendering.py` (complete), `opacity_optimization.py` (complete), the stylization branches of `single_url_processing.py` (lines 383–457, 799–870, 924–1060), `README.md`, `environment.yml`, `LICENSE.pdf`.
- Reference data in that checkout: `data/stylesheets/*.json`, `data/opacity_profiles/Professional6.json`, and `data/stroke_datasets/*.pkl`. The pickles were first disassembled with `pickletools` (no code execution); they reference only `pystrokeproc.sketch_core.Stroke/StrokePoint`, `pystrokeproc.sketch_shapely.ShapelyStroke`, `shapely...LineString` and numpy reconstructors. They were then read with a restricted unpickler that maps those classes to inert stubs and blocks everything else. Scripts were kept in the session scratchpad, not the repo.
- Released output: `193/44.12_-126.08_1.4/npr_sketch.svg` and `final_edges.json`, streamed read-only from the extracted `cad2sketch_dataset` tar.
- Our code: `cad2sketch/core/stylization.py`, `cad2sketch/core/engine.py` (`to_palette_payload`, `_overshoot_points`), `ui/preview.html`.
- pyLowStroke: `https://gitlab.inria.fr/D3/pylowstroke` is behind a bot block (Anubis "Access Denied"), so its source, license file and serializer code were **not** read. The OpenSketch format description came from the OpenSketch downloads page.

## Key finding: the released code is not "ICP + top-10 over 107 sketches"

The paper summary (ICP against first-view OpenSketch sketches, random pick among the 10 best, designer overshoot/opacity statistics) describes the intent. The released code differs in several ways that change the output:

| Aspect | Paper description | Released code (what actually runs) |
| --- | --- | --- |
| Stroke library | 107 first-view concept sketches (as stated in the paper; count not re-checked here) | One designer per run (`--designer`, default `Professional6`), restricted by `use_sketches` to 6 objects: bumps, flange, wobble_surface, mixer, tubes, waffle_iron. Cached as `data/stroke_datasets/<designer>.pkl`. Professional6 = 2,861 strokes; Professional1 = 972; Professional3 = 761; student4 = 521; student8 = 395. |
| Registration | ICP | No iterative ICP. The `utils.icp_registration` call is commented out. Three class-specific closed-form fits are used (below). |
| Ranking | best fit | Shapely `hausdorff_distance` in pixels between the transformed real stroke and the synthetic stroke. |
| Selection | random among 10 best | Uniform random among ranks `[0:10]` for straight lines and curves, and `[0:5]` for ellipses. The top 10 come from a **30-draw random subsample** of a prefiltered pool, not from the whole library. |
| Opacity profile | per-stroke profiles | The profile is chosen and its parameter values are inserted as extra points, then every point's pressure is **overwritten with one constant** (`line_rendering.py:431–432`). The released SVG confirms this: every polyline carries a single repeated pressure value. |
| Opacity statistics | per-line-type distributions | `optimize_opacities` returns at line 85. Opacity is sampled per stroke from `N(mu, sigma/5)`, clipped to [0,1]. The least-squares overlap solve below that return is dead code. |

### Exact released pipeline (`--npr_rendering`, `single_url_processing.py:924–1060`)

1. **Style labels** (`opacity_optimization.py:22–38`, repeated in `geometry_match`). Each selected edge is labeled from `original_labels` and `visibility_score`, using the maximum feature id over all edges:
   - `silhouette_line` if the edge belongs to the last feature, has a silhouette label, and visibility > 0.9;
   - otherwise `feature_line` if it belongs to the last feature and has a feature-line label/type;
   - otherwise `grid_lines` (every construction line).
2. **Opacity per stroke.** The value comes from the stylesheet `opacities_per_type`. `scaffold` applies to grid lines; `vis_edges` to feature lines with visibility > 0.5, and `occ_edges` to the rest; `silhouette` to silhouettes. The sample is `clip(N(mu, sigma/5), 0, 1)`. The `cross_sections` statistics are present but unused.
3. **Projection.** `project_lines_opengl` renders at `display = 1000×1000`.
4. **Overshoot** (`overshoot_stroke`, applied before matching and only to non-curved strokes). The label maps to an OpenSketch category: silhouette→0 `silhouette smooth`, feature→1 `ridges visible`, grid→7 `scaffolds`. The ratio `r` is `stylesheet["overshooting_per_type"][id]`, default 0.1 (Professional6_v2: 0.071 / 0.082 / 0.138). Each end is extended independently by `U(0, r·L)`, giving a 2-point stroke. `overshooting_over_time` is unused.
5. **Perturbation** (`perturbate_sketch`). For each straight stroke, both endpoints get independent `U(−0.02L, 0.02L)` jitter on x and y.
6. **Library preprocessing** (`get_stroke_dataset`, baked into the pickle):
   - non-ellipse curves get a `smoothness` term: mean residual against a single fitted Bézier, divided by Bézier length;
   - straight strokes and ellipses keep a `smoothness` sentinel of 10000;
   - each ellipse gets an `opacity_multiplier`, computed as median pressure over the apparent opacity measured from a rasterized mask (Professional6: 83 ellipses, multiplier 0.41–1.16).
7. **Candidate pool** (`match_strokes` with `straight_line_nearest_neighbor_range=[0,10]`, `target_smoothness=0.3`, `optimize_stroke_length=True`, `scale_factor=min(972, display)/972`):
   - strokes are classed as straight (`not is_curved()`), curved non-ellipse, or ellipse, using pyLowStroke predicates;
   - smoothness is recomputed for straight strokes as mean point distance to the fitted segment divided by its length;
   - smoothness is min-max normalized, the transform `|0.3 − s|` is applied, and the result is normalized again;
   - similarity is 0.5·smoothness + 0.5·normalized |L_target/scale − L_bank|;
   - for straight and curved targets, 30 ids are drawn **with replacement** from the 100 most similar strokes of the same class;
   - ellipse targets use all ellipses.
   - **Quirk (verified on the Professional6 pickle):** 1,704 strokes keep the 10000 sentinel, including all ellipses, so the first normalization squeezes every non-ellipse smoothness to about 1e-5. In practice the 0.3 target is inert, and the pool is the **100 strokes closest in length**.
8. **Registration per class:**
   - *Straight* (`match_two_strokes`):
     - sample the bank stroke at 10 parameter values;
     - scale it uniformly by L_target divided by the length of its RDP simplification (ε = L/10);
     - align the centroids;
     - **reject** the candidate if the scaled 10-sample length / L_target falls outside [0.9, 1.1], which acts as a wiggle filter;
     - estimate a rigid fit with no scale using `trimesh.registration.procrustes` on the 10 ordered arc-parameter correspondences;
     - apply the fit to all original points.
   - *Curved* (`match_two_strokes_homography`): a full **projective homography** from 10 ordered parameter-sample correspondences (`cv2.findHomography`, least squares). The candidate is rejected if any status flag is 0.
   - *Ellipse* (`match_two_ellipses`): covariance whitening of the bank ellipse, then recoloring with the target's `get_ellipse_fitting()` axes and scales. This is an affine map.
9. **Choice.** Sort by Hausdorff distance and pick uniformly from the top 10 (ellipses: top 5), using unseeded `np.random`. The fit is then recomputed for the chosen stroke.
10. **Opacity application.** `mean_opacity` is the synthetic stroke's sampled opacity, multiplied by `opacity_multiplier` for ellipses. The profile is chosen by `argmin |max(profile opacity) − mean_opacity|`. The profile's normalized arc parameters are interpolated into the geometry as extra points, then every point is set to `mean_opacity`. The real stroke's own pressure is **discarded**.
11. **Timing and export.** `time` is assigned at 0.05 per point plus 0.05 per stroke gap. The sketch is saved with `skio.save` as `npr_sketch.json`, `.png`, `.svg` and `.pdf`.
12. **Raster.** Each segment is drawn with width `1.5·scale_factor·p_{i+1}` and alpha `min(1, p_{i+1})`. The released SVG writes `stroke-width = stroke-opacity = p` and adds `pressure` and `curvature_circle` attributes per polyline.

Other quirks to note:
- `student4.pkl` and `student8.pkl` have no `smoothness` attribute, so `match_strokes` would raise `AttributeError` for those designers. Only Professional1, 3 and 6 work with the shipped pickles.
- The stylesheet generator (`../wires_python`) is not in the release, so the stylesheet statistics cannot be regenerated from this source alone.

## Comparison with our implementation

| Stage | Released reference | `core/stylization.py` / `engine.py` | Status |
| --- | --- | --- | --- |
| Library | One designer, 6 objects, preprocessed with smoothness and ellipse `opacity_multiplier` | Arbitrary user JSON bank; no smoothness, no multiplier | **Missing data processing** |
| Stroke classes | pyLowStroke `is_curved` / `is_ellipse` | Own chord-deviation (2.5%) and closure (8%) heuristic, or a hint | **Different classifier** |
| Candidate pool | 100 nearest by length (smoothness in effect inert), 30 draws with replacement | All compatible entries | **Missing** |
| Registration | Straight: length-scale + 10-point Procrustes + [0.9, 1.1] wiggle reject. Curve: homography. Ellipse: covariance affine. | Iterative nearest-neighbor similarity ICP on 32 samples for all classes; per-axis (not covariance) ellipse pre-scale | **Not equivalent** |
| Ranking | Pixel Hausdorff only | ICP RMS/L + 0.35·Hausdorff/L + 0.08·turn error | **Different** |
| Choice | Uniform in top 10 (ellipse 5), unseeded | Seeded uniform in top-k (default 10) over all candidates | Close; ellipse k and pool differ |
| Style labels | 3 classes from last-feature, silhouette and visibility thresholds (0.9 / 0.5) | `kind` (`feature`/`silhouette`/construction) | **Missing label rule** |
| Opacity | `clip(N(mu, sigma/5))` per stroke from designer stylesheet, constant along the stroke | Fixed 0.28/0.9 × visibility, multiplied by the bank stroke's per-point profile | **Different**; we use the per-point profile the reference discards |
| Overshoot | Before matching; straight only; `U(0, r·L)` per end; `r` from stylesheet by OpenSketch label | After matching; values from the bank entry; tangent extension, curves included | **Different** |
| Perturbation | ±2% L endpoint jitter before matching | Sinusoidal noise only on unmatched strokes | **Missing** |
| Canvas | 1000×1000 px; scale relative to 972 | 1024×1024 normalized-to-pixel | Scale mismatch affects pixel Hausdorff and length pool |
| Width | `1.5·scale·p` | `line.width × pressure profile` | Different |
| Export | pyLowStroke `SketchSerializer` JSON/SVG with `p`, `t` | Project-specific `CAD2Sketch.VectorSketch` JSON | **Missing** |

Our ICP is therefore **not** equivalent to the reference. The reference does no iterative ICP and uses different transform families for each class. Its key filters (length pool, wiggle reject, homography status) and its opacity model are also absent from ours.

## pyLowStroke for OpenSketch-compatible export

- The OpenSketch downloads page documents the JSON as `{"canvas": {"height", "width", "pen_width"}, "strokes": [{"is_removed", "points": [{"p", "t", "x", "y"}]}]}`. Segment width is `pen_width × p` of the segment's last point, and opacity is `p`. This matches the reference raster rule.
- The release's `npr_sketch.json` is **not** in the published dataset (only `npr_sketch.svg`/`.pdf`), so the exact `skio.save` JSON output could not be checked against a real file. Key spelling, `pen_width` value and any extra keys remain unverified until pyLowStroke source or a real output is available.
- Licensing:
  - The CAD2Sketch EULA (`LICENSE.pdf`, Art. 4) grants internal-research, non-commercial use only, forbids third-party use and redistribution, and has confidentiality terms.
  - pyLowStroke's license could not be read because of the GitLab block. The untracked `tools/opensketch/extract_features.py` docstring states it is "licensed for internal non-commercial research"; this should be confirmed from its LICENSE.
  - The shipped pickles/profiles/stylesheets are derived from OpenSketch and distributed with the EULA-covered code; whether they may be used outside internal research is unresolved.
- Recommendation:
  - Do **not** make pyLowStroke a runtime dependency of the Fusion add-in. It is a research-licensed package with shapely/numpy/scikit dependencies that Fusion's embedded Python does not provide.
  - Write a small, independent OpenSketch JSON serializer from the published format (a plain dict → JSON).
  - Use pyLowStroke only offline, where the user has it installed, as a **round-trip oracle**: `skio.load(our_file)` followed by `skio.save(..., .svg)`.
  - The pickles store pyLowStroke's cached fitting results (`is_fitted_linear`, `is_fitted_ellipse`, `linear_fitting`, `ellipse_fitting`, `is_curved_threshold`). A converter can therefore carry the reference's class decisions without re-implementing pyLowStroke predicates.

## Faithful-reproduction plan (before any ML work)

1. **Local-only bank converter** (offline tool, no assets committed). Use the restricted unpickler to convert `data/stroke_datasets/<designer>.pkl` and `data/opacity_profiles/<designer>.json` into our JSON bank. Carry the following per stroke: points with pressure and time, class (from the cached fits), smoothness, `opacity_multiplier`, and length.
2. **Designer stylesheet loader.** Read `opacities_per_type` and `overshooting_per_type` from the same JSON schema as the reference.
3. **Reference style labels.** Mark the last feature id, apply silhouette visibility > 0.9 and the vis/occ split at 0.5. Fusion lines need `feature_id`, the silhouette flag and the visibility score.
4. **"Reference" matching mode** in `stylization.py`:
   - overshoot, then perturb;
   - build the length/smoothness pool of 100 and take 30 draws with replacement;
   - register per class: Procrustes with the wiggle reject, homography, or covariance ellipse;
   - rank by pixel Hausdorff and pick from the top 10/10/5 with a seeded RNG;
   - set constant opacity, apply the ellipse multiplier, and insert the profile points.
   - Keep the current ICP path as a separate, labeled mode.
   - Work at 1000×1000 px with `scale_factor = min(972, W)/972`.
5. **Renderer parity.** Per-segment width `1.5·scale·p_{i+1}` and alpha `p_{i+1}`.
6. **OpenSketch JSON export** (independent serializer) plus SVG with `pressure` attributes, and optionally a pyLowStroke round-trip check.
7. **Decide on the quirks explicitly.** Faithful mode reproduces the smoothness-normalization effect and the discarded per-point profile. A documented "paper-intent" variant could fix them. Do not silently mix the two.
8. **Validation.** Feed `final_edges.json` from released dataset views (e.g. `193/44.12_-126.08_1.4`) through our reference mode with the Professional6 bank. Compare stroke count, per-stroke constant pressure distribution by label, and overshoot length distribution against the released `npr_sketch.svg`. Pixel equality is impossible because the original RNG is unseeded.

## Uncertainty

- pyLowStroke `is_curved`/`is_ellipse`/`get_ellipse_fitting`/`resample_rdp` internals were not read; behavior is inferred from call sites and cached pickle attributes.
- The paper's "107 sketches" figure was taken from the request and not re-checked against the PDF here; the release clearly uses 6 objects × 1 designer.
- The dataset outputs were produced by an earlier code state (they contain SVG/PDF but no `npr_sketch.json`), so they may not reflect every detail of the released `match_strokes`. The constant per-stroke pressure is consistent with it.
- Data-use permissions for the reference stroke datasets/stylesheets outside internal research are unresolved.
