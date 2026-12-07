# CAD2Sketch for Fusion 360

CAD2Sketch is a Fusion 360 add-in that creates concept-sketch previews from selected B-rep bodies. Projection and line selection live in a host-independent Python package; Autodesk API access is isolated in `cad2sketch/fusion/`.

## Install in Fusion 360

1. Download this repository from GitHub with **Code > Download ZIP**, then extract it. Keep the folder name `CAD2Sketch` and its contents together. The folder must contain `CAD2Sketch.manifest` and `CAD2Sketch.py` at its root.
2. Copy the complete `CAD2Sketch` folder to Fusion's Add-Ins directory:
   - Windows: `%appdata%\Autodesk\Autodesk Fusion 360\API\AddIns\CAD2Sketch`
   - macOS: `~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns/CAD2Sketch`
3. In Fusion, open **Utilities > Scripts and Add-Ins**, select **CAD2Sketch** under **My Add-Ins**, and click **Run**. Enabling the add-in opens its body-selection command.
4. Select one or more bodies and adjust the settings. If you close the command, reopen it with the promoted **CAD2Sketch** button in the Utilities toolbar. Startup launch is disabled by default.

Fusion can also register an add-in from another folder: in **Scripts and Add-Ins**, use the **+** control to browse to the folder containing `CAD2Sketch.py` and `CAD2Sketch.manifest`. Autodesk's current [installation guide](https://help.autodesk.com/view/fusion360/ENU/?caas=caas%2Fsfdcarticles%2Fsfdcarticles%2FHow-to-install-an-ADD-IN-and-Script-in-Fusion-360.html) has screenshots and platform details.

## Development setup

The host-independent core and unit tests use only the Python standard library. Python 3.11 or newer is recommended for development. From the repository root:

```powershell
python -m unittest discover -s tests -v
```

The test suite includes optional Gurobi integration cases. They skip when `gurobipy` or a usable license is unavailable. For setup guidance, see [Gurobi on Windows](docs/GUROBI_WINDOWS.md). Installing Gurobi in a development virtual environment does not install it into Fusion's embedded Python.

## Current scope and limitations

The add-in samples API-visible timeline feature output, final body edges and view-dependent silhouette curves. It estimates visibility with Fusion ray queries, extracts sketch curves and typed geometric-constraint evidence, and adds partial operation candidates. The optional Gurobi MILP includes reference-style objective and evidence terms; the dependency-free heuristic remains available. Stroke matching uses seeded ICP when a JSON stroke bank is supplied.

It does not reconstruct opaque or imported history rows, maintain persistent topological correspondence, synthesize all construction grids and midpoint candidates, populate all extrusion/descendant/projection lineage evidence, or reproduce the full OpenSketch style pipeline. OpenSketch data is not bundled. Fusion runtime behavior and generated test geometry have not yet been verified in a live Fusion session. See [architecture and adaptation](docs/REFERENCE.md) and the [research notes](docs/knowledge/README.md) for implementation details and known gaps.

## Tests and reproducible models

Run the host-independent tests with the command above. Selector result fixtures are in `tests/fixtures/`. The Fusion API model builder is `tests/fusion/build_reference_models.py`; run it from Fusion's Scripts and Add-Ins tooling in an open design. Expected operation sequences and bounding boxes are in `tests/fixtures/expected_geometry.json`.

An optional stroke bank can be supplied at `cad2sketch/data/stroke_bank.json`. It must be a JSON list of objects with `points: [[x, y], ...]`; optional `pressure` and `opacity_profile` arrays are sampled along the matched stroke. This user-provided asset path is ignored by Git. Only add stroke data when you have redistribution rights.

## Project layout

- `cad2sketch/core/`: camera projection, visibility runs, heuristic and optional Gurobi line selection, ICP stroke matching, and palette serialization.
- `cad2sketch/fusion/`: Fusion command, B-rep sampling, feature classification, and sketch constraint extraction.
- `ui/preview.html`: palette preview with PNG/JPEG export.
- `tests/`: host-independent tests, selector and geometry fixtures, and a Fusion model builder.
- `docs/`: setup, architecture, research notes, and project knowledge index.

The add-in's internal name, manifest name, and Fusion display name are all **CAD2Sketch**.

## Credits and attribution

This project is inspired by the research work **“CAD2Sketch: Generating Concept Sketches from CAD Sequences”** by Felix Hähnlein, Changjian Li, Niloy J. Mitra, and Adrien Bousseau, published in *ACM Transactions on Graphics* 41(6), 2022. See the [research project page](https://ns.inria.fr/d3/cad2sketch/), the [original research repository](https://gitlab.inria.fr/D3/cad2sketch), and the [paper DOI](https://doi.org/10.1145/3550454.3555488).

This Fusion 360 add-in is an independent implementation informed by that publication. It does not include the original repository's source code or OpenSketch stroke assets. The original research repository is credited here and has not been modified.
