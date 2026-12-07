"""Create isolated Fusion benchmark models and capture fixed-view line sets.

Run from Fusion's Scripts and Add-Ins dialog. The script opens a new unsaved
scratch design and does not edit the currently active user document. Capture
JSON is written under the ignored ``local_data/benchmark`` folder.
"""

import json
import os
import sys
import traceback

import adsk.core
import adsk.fusion

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'tests', 'fusion'))

from build_reference_models import _create_prism, _create_prism_with_hole  # noqa: E402
from cad2sketch.core.engine import project_lines, select_lines  # noqa: E402
from cad2sketch.fusion.extract import extract_bodies  # noqa: E402

CAMERAS = ((60.0, 125.0, 1.4), (45.0, 45.0, 1.4), (65.0, 230.0, 1.4))


def _create_stepped_boss(root):
    component = root.occurrences.addNewComponent(adsk.core.Matrix3D.create()).component
    component.name = 'Benchmark Stepped Boss'
    base_sketch = component.sketches.add(component.xYConstructionPlane)
    base_sketch.name = 'Base profile'
    base_sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        adsk.core.Point3D.create(0, 0, 0), adsk.core.Point3D.create(16, 12, 0))
    feature_input = component.features.extrudeFeatures.createInput(
        base_sketch.profiles.item(0), adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    feature_input.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(
        adsk.core.ValueInput.createByReal(3.0)), adsk.fusion.ExtentDirections.PositiveExtentDirection)
    base = component.features.extrudeFeatures.add(feature_input).bodies.item(0)

    top = max((face for face in base.faces
               if face.geometry.objectType == adsk.core.Plane.classType()
               and face.geometry.normal.z > 0.9), key=lambda face: face.boundingBox.maxPoint.z)
    boss_sketch = component.sketches.add(top)
    boss_sketch.name = 'Raised boss profile'
    boss_sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        adsk.core.Point3D.create(-4, -3, 0), adsk.core.Point3D.create(4, 3, 0))
    boss_input = component.features.extrudeFeatures.createInput(
        boss_sketch.profiles.item(0), adsk.fusion.FeatureOperations.JoinFeatureOperation)
    boss_input.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(
        adsk.core.ValueInput.createByReal(4.0)), adsk.fusion.ExtentDirections.PositiveExtentDirection)
    component.features.extrudeFeatures.add(boss_input)
    body = component.bRepBodies.item(0)

    top = max((face for face in body.faces
               if face.geometry.objectType == adsk.core.Plane.classType()
               and face.geometry.normal.z > 0.9), key=lambda face: face.boundingBox.maxPoint.z)
    hole_sketch = component.sketches.add(top)
    hole_sketch.name = 'Boss hole profile'
    center = hole_sketch.modelToSketchSpace(adsk.core.Point3D.create(8, 6, 7))
    hole_sketch.sketchCurves.sketchCircles.addByCenterRadius(
        adsk.core.Point3D.create(center.x, center.y, 0), 1.4)
    cut_input = component.features.extrudeFeatures.createInput(
        hole_sketch.profiles.item(0), adsk.fusion.FeatureOperations.CutFeatureOperation)
    cut_input.setOneSideExtent(adsk.core.ThroughAllExtentDefinition.create(),
                               adsk.fusion.ExtentDirections.NegativeExtentDirection)
    component.features.extrudeFeatures.add(cut_input)
    return component, body


def _final_only(lines):
    return [line for line in lines
            if (line.get('operation') in ('final-brep', 'final-brep-silhouette')
                and line.get('kind') in ('feature', 'silhouette'))
            or (line.get('kind') == 'scaffold' and line.get('operation') == 'envelope')]


def _json_line(line, index):
    row = dict(line)
    row['feature_id'] = int(line.get('feature_id', line.get('sequence', index)))
    row['reference_class'] = line.get('reference_class', '')
    row['points'] = [[float(v) for v in point] for point in line['points']]
    for key in ('model_points', 'depths'):
        if key in row:
            row[key] = [[float(v) for v in p] for p in row[key]] if key == 'model_points' else row[key]
    return {key: value for key, value in row.items()
            if isinstance(value, (str, int, float, bool, list, tuple, type(None)))}


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    scratch = None
    try:
        # New document is deliberate: the active user's model is never edited.
        scratch = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
        design = adsk.fusion.Design.cast(scratch.products.itemByProductType('DesignProductType'))
        if not design:
            design = adsk.fusion.Design.cast(app.activeProduct)
        root = design.rootComponent
        prism_component, prism_body = _create_prism(root, 'Benchmark Prism', 10.0, 8.0, 4.0)
        hole_component = _create_prism_with_hole(root)
        hole_body = next(iter(hole_component.bRepBodies))
        boss_component, boss_body = _create_stepped_boss(root)
        models = (('prism', prism_component, prism_body),
                  ('extrusion_hole', hole_component, hole_body),
                  ('stepped_boss_hole', boss_component, boss_body))
        capture = {'schema': 1, 'source': 'Fusion 360 live capture', 'units': 'Fusion internal cm',
                   'selection': {'solver': 'heuristic', 'clutter_weight': 0.1,
                                 'construction_weight': 0.5, 'final_shape_only': True},
                   'models': []}
        for name, component, body in models:
            model_row = {'name': name, 'views': []}
            for theta, phi, radius in CAMERAS:
                candidates, center = extract_bodies([body], theta, phi, True,
                                                    component, radius, design)
                for candidate in candidates:
                    candidate['feature_id'] = (1 if candidate.get('operation') in
                                               ('final-brep', 'final-brep-silhouette') else 0)
                lines = _final_only(candidates)
                projected = project_lines(lines, center, theta, phi, radius)
                selected = select_lines(projected, clutter_weight=0.1, keep_all=False,
                                        construction_weight=0.5, solver='heuristic')
                for i, line in enumerate(selected):
                    if not line.get('reference_class'):
                        pts = line.get('points', ())
                        closed = (len(pts) > 3 and
                                  sum((pts[0][axis] - pts[-1][axis]) ** 2 for axis in range(2)) ** 0.5 <
                                  max(sum(sum((b[axis] - a[axis]) ** 2 for axis in range(2)) ** 0.5
                                          for a, b in zip(pts, pts[1:])) * 0.08, 1e-6))
                        line['reference_class'] = 'ellipse' if closed else ''
                model_row['views'].append({
                    'camera': {'theta': theta, 'phi': phi, 'radius': radius,
                               'center': [float(v) for v in center]},
                    'candidate_count': len(candidates), 'final_candidate_count': len(lines),
                    'selected_count': len(selected),
                    'lines': [_json_line(line, i) for i, line in enumerate(selected)],
                    'construction_candidates': [_json_line(line, i) for i, line in enumerate(candidates)
                                                if line.get('kind') in ('scaffold', 'profile', 'section', 'projection')],
                })
            capture['models'].append(model_row)
        out_dir = os.path.join(PROJECT_ROOT, 'local_data', 'benchmark')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, 'fusion_line_sets.json')
        with open(out_path, 'w', encoding='utf-8') as stream:
            json.dump(capture, stream, indent=2)
        ui.messageBox('Quality benchmark line capture complete.\n'
                      '3 scratch models, 3 fixed camera angles each.\n'
                      'The active user document was not modified.\n\n' + out_path)
    except Exception:
        ui.messageBox('Quality benchmark capture failed:\n' + traceback.format_exc())
    # Keep the scratch document open so captured geometry remains inspectable.


def stop(context):
    pass
