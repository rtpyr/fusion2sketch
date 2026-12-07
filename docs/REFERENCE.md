# Reference architecture and adaptation

Reference: [CAD2Sketch: Generating Concept Sketches from CAD Sequences](https://ns.inria.fr/d3/cad2sketch/) and the official [D3 Inria repository](https://gitlab.inria.fr/D3/cad2sketch).

The complete original-settings inventory, current Fusion status, and practical UI recommendation are in [the settings comparison](research/2026-12-07-settings-comparison.md).

The repository was inspected from a temporary, shallow clone at GitLab HEAD `b90703eb0bca2353b4dd06db6d355540e23dea95` (2026-12-07). The original checkout was not modified. The repository README and main modules inspected included `single_url_processing.py`, `get_intermediate_shapes.py`, `prepare_decluttering.py`, `declutter_gurobi.py`, `perspective_grid.py`, `line_rendering.py`, `get_best_viewpoint.py`, and `utils.py`.

## Original pipeline

The original workflow downloads each intermediate CAD state from Onshape, extracts B-rep-derived geometry and feature history, generates view-dependent feature and construction lines, prepares line-intersection and constraint relationships, selects a readable subset with a Gurobi discrete optimization, and stylizes the selected strokes using OpenSketch stroke geometry and opacity profiles. The README gives spherical camera angles and radius, and example decluttering weights. The paper describes visibility scoring and a directed acyclic intersection graph as parts of the line-selection objective.

## Fusion mapping

| Original responsibility | Fusion project component | Current status |
| --- | --- | --- |
| Onshape workspace and intermediate-state downloads | Fusion design timeline and selected body B-reps | API-visible features are rolled one by one and `Feature.bodies` edges are sampled; opaque, direct/imported, and unsupported rows remain unavailable |
| B-rep feature curves and view silhouettes | `fusion/extract.py` | Intermediate output edge signatures plus final sampled edges and Fusion kernel view-dependent silhouette curves |
| Perspective projection | `core/engine.py` | Spherical camera direction and perspective projection implemented |
| CAD operation scaffold generation | `fusion/extract.py`, `fusion/constraints.py`, `core/constraint_evidence.py` | Exposed profile/section edges, extrusion vertex candidates, sketch geometry/constraints, and classification of existing midpoint support candidates; generated perspective grids and Fusion constraint lineage remain pending |
| Visibility and line clutter optimization | `core/gurobi_selector.py`, `core/engine.py`, `fusion/extract.py` | Projected line intersections, sampled Fusion rays, optional Gurobi objective/anchoring/midpoint/projection/path/descendant/occlusion terms, and heuristic fallback; Fusion does not yet populate every required evidence graph |
| Stroke-level hand-drawn style | `core/stylization.py`, `ui/preview.html` | Optional typed bank filtering, ICP registration, ellipse affine initialization, Hausdorff/curvature reranking, top-k choice, and pressure/opacity/overshoot rendering; OpenSketch assets/statistics and calibrated reference filtering are not bundled |
| Image and sketch exports | palette canvas | PNG/JPEG, CAD2Sketch vector JSON, colored stroke-attribute SVG, feature/selected edge-line OBJ, and camera metadata downloads. The JSON is not verified against `pylowstroke`; OBJ face meshes and exact Blender scene setup are not exported. |

The new source is a fresh, modular implementation informed by the published pipeline, not copied source files. Neither the original source nor its OpenSketch-derived stroke assets are included. Gurobi is an optional external dependency that requires a valid license; the default `auto` backend falls back to the heuristic only when `gurobipy` cannot be imported. The Fusion preview now has final-shape-only and hidden-run-removal ablations; visibility remains sample-based. The vector JSON is CAD2Sketch-specific and is not claimed to load with `pylowstroke`. OBJ export includes line geometry and camera metadata, not feature-face meshes. See [the research note](research/2026-12-07-algorithm-adaptation.md) for exact implementation limits.

Windows 11 package and license setup is documented in [GUROBI_WINDOWS.md](GUROBI_WINDOWS.md). Fusion's Python ABI must be checked independently; a package installed into another interpreter is not visible to the add-in.

## Technical notes

Fusion B-rep edge curves are sampled into plain coordinates. The adapter rolls to each public feature, copies output edges from `Feature.bodies`, and restores the user's timeline marker. Sketch entities are transformed into model-space candidates and known geometric constraint types are retained as plain evidence. The Gurobi backend now contains the reference objective terms for visibility, full/half/positional construction, tangency, midpoint patterns, projection support, extrusion path flow, descendants, occlusion and trivial-line suppression. Those terms are only active when matching annotations exist: Fusion does not yet generate the full grid or populate all same-plane/lineage relationships. Stroke matching requires an externally supplied JSON bank. `tests/fusion/build_reference_models.py` is only executable in Fusion; generated test geometry has not been validated in the live host.
