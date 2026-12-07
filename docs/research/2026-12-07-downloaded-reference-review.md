# Downloaded CAD2Sketch reference review

## Question

Which details in the downloaded reference materials can improve the Fusion adaptation's intersection graph, optimization evidence, construction geometry, and stroke stylization?

## Sources inspected

- `C:\Users\ASUS\Downloads\cad2sketch-main\cad2sketch-main\README.md` and the original `prepare_decluttering.py`, `declutter_gurobi.py`, `draw_extrude.py`, `perspective_grid.py`, `sketch_utils.py`, and `line_rendering.py` modules.
- The extracted `supplementary_material` directory, including its normal-prediction README and teacher-evaluation PDFs. The PDFs were inventoried but could not be text-extracted in this environment.
- `cad2sketch_supp_video.mp4` (2:27, 1920x1080). The local viewer found no captions. Sampled frames at 00:10, 00:24, 00:58, 01:26, 01:36, and 01:51 show generated sketches gaining construction guides as the CAD sequences add features. This is qualitative evidence, not a detailed algorithm explanation.
- The extracted `cad2sketch_dataset` entries. They are a large single 11.6 GB file and a 2.5 GB gzip archive; their payload was not unpacked or copied.

The source checkout also has an `onshape/creds` directory. Credential contents were not opened or copied. No downloaded research material was modified.

## Findings

### Intersection graph and MILP

The reference's `prepare_decluttering.py` compares each new stroke with earlier strokes, clusters coincident intersection points, separates anchor intersections from tangent events, marks overlapping strokes, and tracks plane membership. `declutter_gurobi.py` uses those ordered relationships for anchoring, positional support, overlap handling, and same-plane paths. The Fusion MILP already consumes projected crossings and explicit evidence, but its crossing clusters used coordinate rounding. Hits on opposite sides of a rounding-cell boundary could become separate graph nodes. It also relied on upstream overlap annotations that Fusion does not currently emit.

`gurobi_selector.py` now unions projected hit points whose Euclidean distance is within the configured tolerance, independent of cell boundaries, and deduplicates segment-joint crossings into one graph event. It also infers only near-complete symmetric duplicate polylines as overlap relationships, preserving partial shared geometry as potential construction evidence. This is a projected 2D adaptation; it does not claim to reproduce the reference's 3D curve intersection kernel or its topology/plane annotations.

### Construction geometry

The original `PerspectiveGrid.parse_sketch` builds sketch-plane bounds, then creates and merges two axis-parallel guide lines through each authored sketch point. `draw_extrude.py` adds these guides and intersects grids from earlier sketch planes with later feature surfaces. Midpoint constraints add a seven-role construction scaffold before affected strokes. The Fusion implementation had a bounding frame and center axes, with no vertex-driven grid.

`fusion/extract.py` now adds deduplicated horizontal and vertical guides through sampled sketch-curve endpoints, clipped to the authored geometry bounds and projected from the actual sketch plane. This captures the reference's local plane-grid mechanism. Cross-sketch surface intersections, grid/feature path lineage, and generated midpoint diagonals remain gaps.

### Stroke stylization

The original `line_rendering.py` registers hand-drawn geometry using homography or specialized ellipse matching, filters candidates by stroke/line classes, chooses opacity profiles based on target mean opacity, applies overshoot by line category, and resamples opacity along normalized stroke arc length. The current Fusion bank matcher already provides typed filtering, ICP/ellipse registration, geometric reranking, and per-stroke pressure, opacity, and overshoot profiles. The downloaded source has pickle stroke datasets and JSON opacity/style records, but the geometry datasets were not loaded or copied; Python pickle can execute code during loading, and no asset redistribution decision is recorded. The external JSON-bank boundary is therefore retained. A future compatibility step can add a documented conversion path once the source format and data-use permissions are settled.

### Supplementary material

The normal-prediction README describes 108 ABC test examples, 100 synthetic examples, and paired D1/D3 OpenSketch examples for 12 models each. These are normal-map results and do not provide selection-graph or Fusion feature evidence. The supplementary video has no transcript; its sampled frames support only the qualitative observation that construction guides accumulate with the CAD sequence.

## Change made

- Added vertex-driven, clipped grid candidates to Fusion sketch-plane scaffolds.
- Replaced rounded-cell crossing grouping in the Gurobi selector with tolerance-based Euclidean clustering and added conservative inferred overlap links.

## Uncertainty and verification limits

The reference's exact intersection tolerance and curve kernel cannot be transferred directly to normalized Fusion preview coordinates. The current graph remains projected and uses a preview-space tolerance. The supplementary evaluation PDFs were not text-readable with installed PDF libraries. No tests were run for this change; Fusion-host geometry and optimization behavior also remain unverified.
