# Faithful Fusion port of the original CAD2Sketch: migration plan

**Status:** Proposed. Not implemented. Licensing confirmed by the owner (2026-12-07): the owner holds licenses for the original code, datasets, pyLowStroke and Gurobi.
**Date:** 2026-12-07
**Original checkout (read-only):** `C:\Users\ASUS\Downloads\cad2sketch-main\cad2sketch-main` (32 Python modules plus `onshape/`, about 14.7k lines; data is 84 MB)

## 1. Summary

The original pipeline (`single_url_processing.py`) has four stages: **download → generate → select → stylize**. Only the download stage talks to Onshape. Every later stage reads plain files from a *data folder*: JSON, OBJ, and one STL converted to OBJ. That data folder is the natural seam. If a Fusion adapter writes the same files with the same schema, units and ID semantics, then `draw_extrude`, `prepare_decluttering_v2`, `declutter`, `geometry_match` and the rest can run **unmodified**.

The original code cannot run inside Fusion's embedded Python. Fusion ships CPython **3.14.7** with no pip and no numpy (checked in this install's `webdeploy\production\...\Python`). The original needs CPython 3.8 with `pythonocc-core` 7.5.1, `igl`, `trimesh`, `shapely` 1.7, `gurobipy`, `pygame`/PyOpenGL and `pylowstroke`. `pythonocc-core` is conda-only and has no 3.14 build.

The faithful port is therefore a **two-process design**:

- **Fusion add-in (in-process, stdlib only):** UI, Fusion → data-folder adapter, preview.
- **Reference engine (sidecar subprocess):** a separate pinned Python environment that imports the original modules *from the user's own local checkout* and runs them unchanged, behind a thin runner and a few documented runtime shims.

The existing built-in engine stays as the fallback when the sidecar is not configured.

## 2. Source handling

Licensing is confirmed by the owner. For technical reasons, the original checkout still stays in place and unmodified:

- The sidecar imports it from a configured local path.
- Compatibility fixes are runtime shims in our own code, not edited copies.
- This keeps the original pristine, makes every deviation explicit in one place, and lets an updated original be dropped in without merging.

## 3. The data-folder contract (what the Fusion adapter must produce)

These are derived from `get_intermediate_shapes.py`, `parser.py`, `onshape/client.py` and their consumers (`draw_extrude.py`, `sketch_utils.py`, `track_bodydetails.py`, `utils.get_curved_surfaces`, `get_best_viewpoint.py`). Units are **meters**, matching Onshape. Fusion's internal unit is cm, so the adapter scales by 0.01. All original tolerances, such as `atol=1e-4`, assume meters.

| File | Producer in original | Content consumed downstream |
| --- | --- | --- |
| `parsed_features.json` | `FeatureListParser` | `sequence[] {index, type: "Sketch"/"extrude"/"fillet"/other, entity}`; `entities{id: …}`. Sketch: `profiles{faces[{id, edges[]}], edges{id: {vertices[], param{type: Line/Circle, coordSystem{origin,xAxis,zAxis}, radius}}}, vertices{id: {param{Vector}}}}`, `transform{origin,x_axis,y_axis,z_axis}`, `constraints[]` (parser format). Extrude: `entities` (profile ids), `extent_one/two`, `use_depth`, `opposite_direction`, `extrude_type`. Fillet: `entities`, `radius`. `properties.bounding_box`. |
| `sketch_info.json` | Onshape `sketches` endpoint (3D) | `sketches[] {featureId, sketch, geomEntities[{id, entityType: point/lineSegment/arc/circle/interpolatedSplineSegment, point/startPoint/endPoint, endPointIds, isConstruction}]}` |
| `sketch_<featureId>.json` | tessellated sketch | `{"curves": [[xyz…]…]}` in model space |
| `bodydetails<i>.json` | Onshape bodydetails at rollback `i+1` | `bodies[] {id, edges[{id, curve{type line/circle/ellipse…, origin, radius, majorRadius, minorRadius, majorAxis}, geometry{startPoint,endPoint,arcSweep}}], faces[{id, surface{type plane/…}, loops[{coedges[{edgeId}]}]}]}` |
| `feature_lines_<i>.json` | tessellated edges | `{edgeId: [xyz…]}` |
| `feature_faces_<i>.json` | tessellated faces | `{faceId: [[v0,v1,v2]…]}` |
| `shape_<i>.obj` | STL export → OBJ | triangle mesh of the state after step `i` |
| `silhouette_line_per_feature_id.json` (per view) | `utils.generate_silhouette_lines` (SynDraw) | `{str(feat_id): {faceId: [[xyz…]…]}}` |
| `camparam.json` (optional) | user | `{"restricted": {"C": [...], "up": [...]}}`. The orchestrator already honors this, so we can pass the Fusion viewport camera without changing the original. |

**ID semantics matter.** `get_new_feature_lines` compares edge ids across steps. `get_curved_surfaces` drops a face if its id appeared at an earlier step. Silhouette lookup is keyed by face id. Onshape transient-query ids stay stable for unchanged geometry. Fusion `entityToken`s are not guaranteed comparable as strings, and entities from rolled-back states may not exist later. The adapter therefore assigns **deterministic geometric-signature ids**: edge = curve type + rounded endpoints/center/radius; face = surface type + rounded tessellation centroid and area. This extends the existing `_edge_signature`. It is deviation **D3**.

## 4. Module-by-module classification

### A. Reuse directly (imported unmodified from the user's checkout, inside the sidecar)

| Original module | Role | Fusion2Sketch counterpart today | Notes |
| --- | --- | --- | --- |
| `draw_extrude.py` | construction-line generation per CAD step | `fusion/extract.py` scaffolds (approximation) | Core of "faithful". Needs the full data contract. Imports `igl` (non-verbose use at l.331), `polyscope`, `seaborn`. |
| `perspective_grid.py` | sketch-plane perspective grids | `_sketch_plane_scaffold` (approx.) | Unchanged. |
| `sketch_utils.py` | loops, grid intersections, midpoint scaffolds | `core/constraint_evidence.py` (partial) | Unchanged. |
| `extrude_utils.py` | extrusion faces, section lines | `_feature_construction_lines` (partial) | Reads `shape_<i>.obj`. |
| `circle_3d.py`, `track_bodydetails.py` | circle squares, new/modified edge tracking | none / `_edge_signature` | Depends on the ID scheme (D3). |
| `prepare_decluttering.py` | **intersection graph**, plane clustering, constraints | `gurobi_selector._intersection_groups` (2D approx.) | Runs on 3D OCC curves; the faithful graph replaces our projected one. |
| `declutter_gurobi.py` | **MILP** | `core/gurobi_selector.py` (re-implementation) | Unchanged; needs `gurobipy`. |
| `utils.py`, `utils_occ.py`, `camera.py`, `fitCurves.py`, `bezier.py` | geometry kernel, visibility, projection, OCC curve fit/extrema | `core/engine.py`, `visibility.py` | `utils.py:1375` uses `np.bool`, which is fine with the pinned numpy 1.21. |
| `line_rendering.py`, `opacity_optimization.py` | **stroke matching and stylization** | `core/stylization.py`, `reference_style.py`, `concept_style.py` | Needs `pylowstroke`, `cv2`, `rdp`, `skimage`, plus `render_training_data` for `project_lines_opengl`. |
| `render_shapes.py` | debug SVGs | — | Imported at top level by `prepare_decluttering` and `declutter_gurobi`, so it must import cleanly (needs `pylowstroke`). |
| `get_best_viewpoint.py` | viewpoint optimization | camera from viewport | Optional "suggest view" button. |
| `optimize_lambda_parameters.py`, `measure_proximity_labels.py` | λ search | — | Optional. Imports `get_intermediate_shapes` and `onshape.call` at top level; import-only, no client is constructed at import. |
| `export_3d_data.py`, `export_stroke_attributes.py` | OBJ, Blender camera, attribute SVG exports | preview exports (own formats) | Run in the sidecar unchanged; the preview can offer them. |

### B. Need Fusion adapters (replace Onshape I/O; keep the output schema)

| Original | Replacement (new, ours) | What changes |
| --- | --- | --- |
| `get_intermediate_shapes.py` | `cad2sketch/fusion/reference_export.py` | Same per-step loop and files. Onshape "copy workspace + rollback + REST" becomes Fusion "timeline `rollTo` + B-rep/mesh/sketch API + restore marker". The rolling and restoring already exists in `extract_timeline_history`. |
| `onshape/client.py`, `onshape/call.py`, `onshape/onshape.py` | Fusion API calls inside `reference_export.py` | FeatureScript sketch-topology queries become `Sketch.profiles → profileLoops → profileCurves` (sketch → model via `Sketch.transform` and the occurrence transform). Bodydetails become `BRepBody.edges/faces/loops/coEdges` plus `.geometry`. Tessellation uses `meshManager` / `CurveEvaluator3D`. Bounding box is a union of body boxes. |
| `parser.py` → `FeatureListParser` | `reference_export.py` emits `parsed_features.json` directly | Extrude: `ExtrudeFeature.extentOne/Two`, `DistanceExtentDefinition` → `use_depth`, symmetric, two-sided and direction flags (cm → m). Fillet: edges and radius. Other features pass through as `{"type": …}`, as the original already does. |
| `parser.py` → `SketchParser.parse_constraints` | **reused** via `bridge/sketch_parser_shim.py` | The adapter emits Onshape-shaped constraint messages (`localFirst`, `localSecond`, `localEntity1/2`, `localMidpoint`, `externalFirst`) and `geomEntities` with Onshape-style ids (`<id>.start`, `<id>.end`). The sidecar calls the original method on a client-less instance. This keeps the affected-element resolution exactly as written. `fusion/constraints.py` already extracts the Fusion constraints. |
| `single_url_processing.py` (orchestration only) | `bridge/runner.py` | It cannot be imported: all logic sits under `__main__`, it imports `distutils` (removed in 3.12), it spins on POSIX `mkdir ./x.lock >> /dev/null` loops (these never succeed on Windows), and it uses cwd-relative `data/…` paths. The runner calls the same functions in the same order with the same defaults, using absolute paths. |
| `utils.generate_silhouette_lines` (SynDraw) | `cad2sketch/fusion/reference_silhouettes.py` | SynDraw is an external C++ binary (`../contour-detect`). It is not present and has no known Windows build. Fusion computes view-dependent silhouettes for the same faces that `get_curved_surfaces` would pick (non-planar, first appearance) and writes the SynDraw-schema JSON. Deviation **D1**. |

### C. Genuine rewrites (no original equivalent, or the original cannot be used)

- **Add-in integration** (`fusion/addin.py`, `fusion/sidecar.py`): engine selector, settings, launching the subprocess off the UI thread, progress and cancel through a `CustomEvent`, and loading results into the palette.
- **Stable ID scheme** (`fusion/reference_ids.py`): D3.
- **Preview of reference outputs** (`ui/preview.html`): render `final_edges.json` by `line_type`, and `npr_sketch.json` strokes with per-point `p` using the reference rule (width `1.5·scale·p`, alpha `p`).
- **Not ported (out of scope):**
  - `synthetic_cad_utils.py`: Onshape dataset synthesis; imports `onshape_data`, which is missing from the release.
  - `render_training_data.py`'s normal-map dataset code.
  - `blender_result.py`: a Blender script that can still be used externally on `export_3d_data` output.

### D. Existing Fusion2Sketch work: kept, nothing deleted

- `core/*` (heuristic and our Gurobi selector, ICP, `concept_style`, `reference_style`) becomes the **built-in engine**. It is still stdlib-only, runs in-process, and is the default when the sidecar is unavailable.
- `fusion/extract.py` and `fusion/constraints.py` are reused as building blocks for the adapter: timeline rolling, sampling, ray visibility, silhouettes, constraint extraction.
- `ui/preview.html` and the grouped dialog are kept. One "Engine" group is added; reference-only controls (λ1, λ2, designer, stylesheet) show only when they apply.
- `tools/opensketch/*` and the stylization research notes are kept. `reference_style.py` becomes the comparison baseline for the faithful stylizer.

## 5. Dependencies and compatibility

| Issue | Impact | Plan |
| --- | --- | --- |
| Fusion Python 3.14.7, no pip, no numpy | The original cannot run in-process | Sidecar subprocess; the add-in stays stdlib-only. |
| `environment.yml` is an **osx-64 explicit export** (build strings such as `h0d85af4_4`, `openblas osx64`) | Cannot be solved on Windows | New `env/cad2sketch-win64.yml` with the same versions and no build strings, restricted to packages the pipeline actually imports. |
| `pythonocc-core` 7.5.1 (OCC B-spline fit, curve extrema) | Core to the intersection graph | conda-forge win-64 py3.8. Availability must be verified; fallback is the nearest 7.5.x. |
| `igl` 2.2.1 | Used in `draw_extrude` l.331 (not debug only) | conda-forge win-64; verify. Fallback: shim `read_triangle_mesh` with trimesh (D5). |
| `polyscope` | Imported everywhere; `ps.init/show` reachable in some exception paths (e.g. `draw_extrude` l.484) | No-op stub module (D4). It must not open windows from a Fusion-launched process. |
| `pylowstroke` (and the `pystrokeproc` name inside the pickles) | Needed for stylization; `render_shapes` needs it at import | Not installed in this environment yet; the owner will supply it. Until then, stages generate and select run with an import stub (D6). Stylization needs the real package, plus `sys.modules['pystrokeproc']` aliased to it for the pickles. |
| `render_training_data` → `pygame` and PyOpenGL at import; `project_lines_opengl` needs a GL context (xvfb is Linux-only) | Stylization projection | Use pygame on Windows (opens a hidden or brief window). Fallback shim: the same `gluPerspective(45)`/`gluLookAt`/`gluProject` math in numpy (D7). |
| `gurobipy` 9.1.2 | MILP | Pip wheel for py3.8 win. If 9.1.2 cannot be installed or activated, use the newest gurobipy that supports py3.8 (D8). |
| SynDraw binary | Silhouettes | Replaced by Fusion silhouettes (D1). An optional Windows build can come later as a fidelity mode. |
| POSIX `os.system` (`rsvg-convert`, `mkdir` locks, `rm`) | The runner avoids the lock loops; `rsvg-convert` calls sit only in SVG→PDF debug paths and fail harmlessly | Runner sets `verbose=False` and a run-folder cwd. |
| cwd-relative `data/stroke_datasets`, `data/opacity_profiles`; regeneration writes into `data/` if a cache is missing | Could **write into the original repo** | The runner passes absolute read-only paths. It allows only designers whose `.pkl` and profile already exist (Professional1/3/6; student8 has a profile but its pickle lacks `smoothness`, see the stylization note). It refuses anything that would trigger regeneration. It hashes the original tree before and after each run and fails loudly on any change. |
| Pickle loading of the shipped stroke datasets | Code execution on load | Same trust level as running the original code itself. Loaded only in the sidecar, only from the owner's local copy. |
| Python 3.8 is end-of-life | Long-term maintenance | Accepted for fidelity. Migrating to a newer Python later is a separate, documented change. |
| Onshape Z-up vs. Fusion's Y-up default | Camera and up vector | Export coordinates unchanged (scaled to meters). Pass the viewport eye and up vector via `camparam.json`. Note that the original uses its **own** projection (45° GL / pyrr bounds), so the sketch perspective will not match Fusion's viewport FOV exactly. That is faithful by design. |

## 6. Deviation register (to be kept current as work lands)

| ID | Deviation | Why it is necessary | Fidelity impact |
| --- | --- | --- | --- |
| D1 | Fusion silhouettes replace SynDraw mesh contours | SynDraw unavailable on Windows | Silhouette polylines differ in sampling and chaining; downstream selection logic is unchanged |
| D2 | Fusion B-rep/mesh/sketch API replaces Onshape REST/FeatureScript | Different host | Tessellation density differs; topology identical in intent |
| D3 | Geometric-signature ids replace Onshape transient ids | Fusion tokens not stable across rollbacks | Equivalent for unchanged geometry; can merge truly coincident entities |
| D4 | `polyscope` no-op stub | Headless subprocess | None (visualization only) |
| D5 | (only if needed) trimesh OBJ reader for `igl.read_triangle_mesh` | igl availability | None expected |
| D6 | `pylowstroke` import stub for generate/select only | Package not available yet | None for generate/select; stylization blocked until the real package is present |
| D7 | (only if needed) numpy GL projection math | No GL context | Should be numerically identical; verify on fixtures |
| D8 | (only if needed) newer gurobipy | Version availability | Solver differences possible within `TimeLimit=20` |
| D9 | Runner replaces the `__main__` orchestration | Not importable; POSIX locks; distutils | None intended; same call order and defaults |
| D10 | Unsupported Fusion features pass through as feature lines only | Same as original non-extrude/fillet handling | None (faithful) |

## 7. Proposed file structure

```text
CAD2Sketch/                                  (public repo: our code only)
├─ CAD2Sketch.py, CAD2Sketch.manifest        unchanged
├─ cad2sketch/
│  ├─ core/                                  unchanged: built-in engine (stdlib)
│  ├─ fusion/
│  │  ├─ addin.py                            modified: Engine group, async sidecar run, results load
│  │  ├─ extract.py, constraints.py          reused as building blocks
│  │  ├─ reference_export.py                 NEW: Fusion → Onshape-compatible data folder (§3)
│  │  ├─ reference_ids.py                    NEW: stable edge/face ids (D3)
│  │  ├─ reference_silhouettes.py            NEW: silhouettes in SynDraw schema (D1)
│  │  └─ sidecar.py                          NEW: settings, env discovery, subprocess, progress
│  └─ bridge/                                NEW: runs ONLY in the sidecar env, never in Fusion
│     ├─ runner.py                           stage driver: generate | select | stylize | export (D9)
│     ├─ shims.py                            polyscope/pylowstroke/pystrokeproc/GL shims (D4–D7)
│     ├─ sketch_parser_shim.py               client-less SketchParser to reuse parse_constraints
│     ├─ reference_guard.py                  checkout validation, read-only hash check
│     └─ contract.py                         data-folder schema validation
├─ env/
│  ├─ cad2sketch-win64.yml                   NEW: Windows env pinned to original versions
│  └─ README.md                              setup, Gurobi, pylowstroke acquisition (by owner)
├─ ui/preview.html                           modified: reference results view
├─ tests/
│  ├─ test_reference_export_contract.py      mocked Fusion → schema checks
│  ├─ test_bridge_runner.py                  runner with shims on a synthetic data folder
│  └─ fixtures/reference_contract/           tiny hand-authored data folder (our own data)
└─ docs/decisions/2026-12-07-faithful-port-migration-plan.md   (this file)

Outside the repo (never committed):
  %APPDATA%\CAD2Sketch\settings.json         reference_repo_path, python_exe, designer, stylesheet
  %LOCALAPPDATA%\CAD2Sketch\runs\<design>\   data folders and per-view outputs
  C:\Users\ASUS\Downloads\cad2sketch-main\…  original code and datasets, read-only, in place
```

## 8. Minimum changes to run the original pipeline from Fusion (phased)

**Phase 0: prove the sidecar without Fusion.** This de-risks every dependency first.

1. Build `env/cad2sketch-win64.yml` and create the env. Record exact solved versions.
2. Write `bridge/runner.py` and `bridge/shims.py`.
3. Run generate → select on an **Onshape-produced data folder from the released dataset** (local, read-only). This needs those folders to contain `parsed_features.json`, `bodydetails*.json`, etc.; confirm first. Otherwise use the README's public example document. Compare against the released `unique_edges.json` / `final_edges.json`.
4. Exit criterion: the same stroke count and the same selected ids, within solver tolerance.

**Phase 1: Fusion → data folder.**

1. Implement `reference_export.py`, `reference_ids.py` and `reference_silhouettes.py`.
2. Validate with `bridge/contract.py`.
3. Rebuild the README quick-example part (or a close equivalent) in Fusion, plus `tests/fusion/build_reference_models.py`.
4. Exit criterion: the sidecar completes generate → select on Fusion output.

**Phase 2: add-in wiring.**

1. Engine selector and settings.
2. Asynchronous sidecar run with a progress dialog.
3. Load `final_edges.json` into the existing preview.
4. The built-in engine stays the default fallback.

**Phase 3: stylization.**

1. Install the owner's `pylowstroke`.
2. Enable the `npr_rendering` stage with designer and stylesheet selection from the original `data/`.
3. Render `npr_sketch.json` in the palette.
4. Validate against `data/example.png` and the released `npr_sketch.svg` statistics (see the stylization note §8).

**Phase 4: designer polish.**

- "Suggest viewpoint" (`get_best_viewpoint`), λ presets, the ablations (`only_final_npr_lines`, `cut_non_visible_points`, `keep_all_lines`), exports (`export_3d_data`, `export_stroke_attributes`), and caching per design and view.

The smallest change set that runs the original algorithms from Fusion is Phase 0 + 1 + a minimal Phase 2:

- three new adapter modules;
- one runner and its shims;
- one environment file;
- about 60 changed lines in `addin.py`.

No original file is changed.

## 9. Inputs needed

1. The location of the owner's `pylowstroke` package or wheel, to install into the sidecar environment for stylization.

## 10. Uncertainty

- Windows availability of `pythonocc-core` 7.5.1, `igl` 2.2.1 and `gurobipy` 9.1.2 for py3.8 has not been verified. No conda is installed on this machine yet.
- Onshape constraint-message parameter names for HORIZONTAL/VERTICAL between two points versus one line were inferred from `parse_constraints`, not from a real `features.json`. A released data folder should confirm them.
- Whether the released dataset includes the raw per-step files (not only per-view outputs) is unconfirmed.
- Fusion silhouette fidelity relative to SynDraw (D1) is untested.
- During this review a new untracked file, `cad2sketch/core/reference_style.py`, appeared in the checkout, so someone else may be editing in parallel. It was not modified.
