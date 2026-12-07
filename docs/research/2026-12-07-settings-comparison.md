# CAD2Sketch settings inventory and Fusion UI proposal

## Scope and source

The original source was re-cloned from the official [D3 Inria GitLab repository](https://gitlab.inria.fr/D3/cad2sketch) at commit `b90703eb0bca2353b4dd06db6d355540e23dea95` on 2026-12-07. The inventory covers `single_url_processing.py`, the README workflow, `declutter_gurobi.py`, `line_rendering.py`, `utils.py`, the bundled `cam_smooth.properties` SynDraw configuration, and bundled style sheets. The official GitLab page is protected from browser access, but its Git endpoint is available and the checked-out commit matches the project reference note. `cam_smooth.properties` is an actual input to SynDraw silhouette generation; its mesh, output path, and camera fields are filled in for each run.

This separates user-facing creative choices from pipeline switches, research/ablation modes, deployment paths, and solver internals. A CLI flag being available does not make it a useful Fusion command control.

The original `environment.yml`, editable `SYN_DRAW_PATH`, Onshape URL/data folder, and Onshape API credentials are environment/integration setup. They do not control the generated sketch style and have no equivalent add-in UI role. Credential values are intentionally not reproduced here or in Git.

## Original settings inventory and current mapping

| Original setting or setting family | Original meaning | Fusion implementation status | Fusion UI recommendation |
| --- | --- | --- | --- |
| `theta`, `phi` | Spherical camera position around the model bounding-box center | **Implemented** as view theta/phi; integer steps currently constrain input to 5 degrees | Expose under Camera; use floating angle spinners and optional viewport-alignment action later |
| `radius` | Camera distance as a multiplier of model bounding-box diagonal; README suggests 1.4 | **Implemented** as camera distance multiplier | Expose under Camera with a clear “Bounding-box diagonals” unit |
| `display` | Width and height of rendered drawing/normal map (default 512 × 512) | **Implemented for sketch preview/export**: Fusion offers 512, 1024, or 2048 square and passes dimensions through payload and canvas; normal-map output is not implemented | Expose common square output sizes; do not imply normal-map output |
| `generate_silhouette_lines` | Run SynDraw contour extraction on curved surfaces | **Adapted / partially implemented**: Fusion kernel silhouette curves are extracted automatically; user cannot choose the original SynDraw modes | Keep automatic; explain implementation source in advanced help rather than expose the old switch |
| `recompute_all_construction_lines` | Recompute sequence construction lines | **Partially implemented**: Fusion generates a bounding envelope and some profile, section, and extrusion projection candidates; full grids, midpoint scaffolds, and operation handling are absent. The UI toggle includes/excludes the currently generated scaffold/profile/section/projection candidates. | Expose a truthful “Include construction candidates” toggle; do not imply full reference scaffold coverage |
| `only_feature_lines` | Generate only intermediate feature lines | **Missing** as a mode; current extraction includes final and accessible intermediate candidates | Defer until generation modes are implemented and compared |
| `only_final_npr_lines` | Restrict to final-shape feature and contour lines; ablation for no construction | **Implemented as an adapted toggle**: keeps `final-brep` feature edges and final B-rep silhouettes; it does not reproduce the full upstream line-generation pipeline | Expose as “Final-shape feature and silhouette lines only” |
| `include_fillet_lines` | Include/exclude fillet lines in operation line generation | **Partially implemented**: new fillet/chamfer result edges can be tagged as operation profiles; no independent filter | Do not expose yet; operation-specific handling is incomplete |
| `cut_non_visible_points` | Remove hidden portions of generated lines before rendering | **Implemented as an adapted toggle**: drops runs classified hidden by sampled Fusion ray queries; unknown ray results remain visible and transition boundaries are sample-bounded | Expose as “Remove hidden line segments”; document sampled visibility |
| `declutter_construction_lines` | Run optimized line selection | **Implemented in adapted form**: heuristic is available; optional Gurobi backend models only part of the reference objective | Expose an Optimize lines switch/mode, clearly state that Gurobi is optional |
| `keep_all_lines` | Bypass line selection and retain every candidate | **Implemented** | Expose as an Optimization toggle and make it bypass optimizer controls |
| `lambda_0` | Visibility reward coefficient; CLI default is 1.0 | **Partially implemented**: Gurobi function accepts it, but Fusion engine does not pass it; heuristic uses fixed scoring | Keep automatic until the optimizer paths share complete, validated semantics |
| `lambda_1` | Construction penalty, default 0.5 in the CLI/README workflow | **Implemented** at 0.5 default; exposed as “Construction balance” in the Fusion Optimization section | Expose as “Construction balance” under Optimization (advanced control) |
| `lambda_2` | Clutter/occlusion penalty; CLI default 0.1 | **Implemented internally**; current Fusion UI maps a 0–100 “Clutter reduction” spinner to 0–1 | Expose as an understandable clutter slider; document that it is a weight, not a guarantee of a particular line count |
| `lambda_3` | Additional optimizer term weight passed into reference `declutter` (the script uses an internal value; CLI does not define a flag) | **Missing** in Fusion's partial objective | Internal only until term and evidence are ported |
| `--find_best_lambdas` and lambda search helpers | Batch parameter search for weights | **Missing** | Keep internal/research workflow; later provide a simple quality preset rather than a raw search flag |
| `--optimize_viewpoint`, `--jitter_cam_pos` | Batch best-view search and camera perturbation | **Missing** | Defer; a future “Suggest view” action can expose the outcome without raw search parameters |
| `--cad_sequence_rendering` | Render an animated/sequence-oriented sketch result | **Missing** | Defer until staged timeline rendering exists |
| `--npr_rendering` | Enable the full OpenSketch/SynDraw stylization pipeline | **Partially implemented**: Fusion always renders a procedural sketch preview; optional JSON-bank ICP shape matching and pressure/opacity profiles are supported when a bank exists | Expose a Drawing Style choice only when both options have clear, available assets; current roughness control is safe to expose |
| `--designer` | Select designer-specific OpenSketch stroke set and opacity profiles (for example Professional6) | **Missing as a user choice**: no OpenSketch library is bundled; the adapter can load one fixed optional JSON bank | Do not present designer names until corresponding licensed assets and profile pipeline are supplied |
| `--stylesheet_file` | Select designer/style statistics JSON: overshoot by sequence, opacity by line type, and related style data | **Missing** as a file picker/schema; current optional stroke bank accepts points and pressure/opacity profiles only | Defer; later use a validated style preset/file picker, not a raw path field |
| `--match_stroke_length` | Include target stroke length in style matching (default true) | **Missing**: current ICP does similarity registration and residual ranking, not the reference's stroke length/smoothness scoring | Internal until reference matching behavior is implemented |
| Style matching and rendering values in code | `opacity_threshold`, straight-line candidate range, `target_smoothness`, `scale_factor`, optional length matching, per-type opacity profiles, stroke overshoot ratio, and random candidate sampling | **Missing or partial**: ICP top-k is deterministic; no designer statistics, line-type mapping, reference overshoot, or complete opacity optimization | Keep internal. Add only direct controls such as stroke weight/opacity after their render behavior is implemented |
| `--display` and export | Raster output dimensions and image files | **Implemented for preview/export**: configurable 512/1024/2048 square canvas and PNG/JPEG download; original normal-map rendering is absent | Expose common square sizes; do not imply normal-map output |
| `npr_sketch.json` / pyLowStroke export | Serialize the rendered sketch with `pylowstroke.sketch_io.SketchSerializer` | **Partial substitute implemented**: downloadable CAD2Sketch vector JSON contains stroke geometry and attributes, but its schema is not verified as loadable by pyLowStroke | Keep labeled as CAD2Sketch vector JSON until serializer compatibility is verified |
| `export_3d_data.py` | Export per-step feature curves/faces and selected lines as OBJ with camera information | **Partially implemented**: exports accessible feature/silhouette curves and selected 3D lines with camera metadata; face meshes and Blender scene integration are absent | Keep labeled as line OBJ; do not imply face export |
| `export_stroke_attributes.py` | Export SVG colored by `feature_id` or `line_type` | **Implemented in the preview**: colored SVG with selectable feature/line-type grouping and data attributes | Expose both grouping choices directly |
| `--collect_data`, `--url`, `--data_folder`, `--per_view_folder_prefix` | Onshape download, document URL, local data/cache folder, output naming | **Not applicable / missing** in Fusion: Fusion's active design and selected B-rep bodies replace Onshape inputs; the current Fusion UI selects bodies | Do not expose Onshape or storage plumbing in the add-in |
| `--verbose` | Console diagnostics | **Not exposed**; Fusion currently reports generation exceptions in a message box | Keep as diagnostics/logging preference, not a drawing control |
| `--clean_rendering`, `--baseline_0`, `--baseline_1`, `--prep_full_sketch`, `--use_full_sketch`, `--only_sketch_rendering` | Experimental paper ablations, intermediate-data preparation, or alternate render paths | **Missing / research-only** | Keep out of the production UI |

### SynDraw contour configuration

The bundled `cam_smooth.properties` is a separate renderer configuration used by the original silhouette-extraction step. Its meaningful groups are:

- **Camera/projection:** `p_type`, camera target/position/up, frustum bounds (`p_left`, `p_right`, `p_bottom`, `p_top`, `p_near`, `p_far`), viewport.
- **Computation:** hidden-contour extraction, frustum culling, ring size, curvature scale, gradient radius, intersection tolerance, raycast tolerance.
- **Contour families:** occlusive, smooth, boundary, sharp, suggestive, ridge, valley, demarcating toggles.
- **Chaining:** chain enable, chain angle, voting factor.
- **Filtering:** sharp angle, per-family filtering/hysteresis switches, thresholds, tolerances, and min/max visibility for suggestive, demarcating, ridges, and valleys.
- **Appearance:** per-family RGB colors, line widths, and opacities; hidden-line color; SVG background, axes, chains, and singularity display.

The original JSON style sheets expose three top-level statistic families: `overshooting_over_time`, `overshooting_per_type`, and `opacities_per_type`. The style-matching function also has internal controls for opacity threshold, straight-line neighbor range, target smoothness, scale factor, and optional stroke-length matching. They tune a specific dataset/matching pipeline and are not direct sketch controls in the Fusion implementation.

Fusion uses its own B-rep edge/silhouette APIs and sampled ray visibility. It does **not** expose SynDraw's contour classifier or consume this properties file. These settings are therefore **missing by design of the current adapter**, not Fusion controls that can be honestly surfaced today. Do not add SynDraw toggles or color/width controls to the add-in until equivalent extraction/rendering features exist.

### Optimization internals that are not settings

The original MILP has internal binary variables and evidence graphs for line selection, full/half/positional anchoring, tangency and alignment support, projections, midpoint patterns, descendants, and occlusion/clutter. These are model structure and generated geometric evidence, not designer-facing knobs. The host-independent solver now models those objective terms, but Fusion still has incomplete upstream annotations and the model has not been compared against original example results. Keep those variables, weights for unsupported evidence, geometric tolerances, sampling counts, and Gurobi runtime controls automatic. The project records the remaining geometry and evidence gaps in [REFERENCE.md](../REFERENCE.md).

## Recommended practical Fusion UI

Use collapsible sections in the generation command, followed by a preview palette:

1. **Geometry** — body selection. Keep feature-history capture automatic; Fusion rows with no accessible feature entity cannot be offered as a reliable source option.
2. **Camera** — theta, phi, and camera distance in bounding-box diagonals. A viewport-alignment button is a future feature, not a current setting.
3. **Construction Lines** — include the construction candidates currently available: envelope, sketch construction geometry, and partial feature-derived profile/section/projection lines. The complete paper grids and midpoint patterns are not generated.
4. **Visibility** — ray-based visibility remains automatic and feeds line scores and opacity. The current checkbox controls whether visibility affects line selection scores; line visibility still controls rendered opacity. A hidden-line checkbox remains deferred until filtering is explicit and verified.
5. **Optimization** — optimize lines, keep all lines, solver choice (`Auto`, `Heuristic`, `Gurobi`), construction balance (`lambda_1`), and clutter reduction (`lambda_2`). Do not expose `lambda_0`, `lambda_3`, timeout, or geometric tolerances until they are wired to validated reference-equivalent behavior.
6. **Drawing Style** — procedural roughness, with matched-stroke styling available only if a stroke bank exists. Do not offer designer/style names or claim OpenSketch parity while style assets and their statistics pipeline are absent.
7. **Preview/export** — PNG/JPEG and configured output dimensions.

The first UI pass should expose only controls that have working behavior. Show the Gurobi selector only as an explicit optional solver choice and surface its import/license failures. Treat sampling density, ray transition tolerance, line priorities, optimizer internals, style-bank location, and Fusion timeline/API details as automatic/advanced implementation data rather than normal industrial-design choices.

## Current implementation summary

Now exposed: body selection; floating-point spherical camera angles and camera distance; inclusion of generated construction candidates; visibility-aware selection scoring; keep-all, solver choice, construction balance and clutter weight; procedural roughness; and 512/1024/2048 square PNG/JPEG output. Partially implemented: feature-history and construction generation, hidden/visible segmentation, Fusion evidence feeding the solver, and stroke-bank stylization. The host-independent solver contains reference objective terms but still requires comparison against original outputs. Missing: original SynDraw settings, complete operation scaffolding and Fusion evidence graphs, OpenSketch designer/style selection, original style filters and overshoot behavior, camera search/presets, line-source ablations, full-sequence rendering, and normal-map output.
