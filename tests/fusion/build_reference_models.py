"""Build reproducible CAD2Sketch smoke models when run inside Fusion 360."""

import json
import os
import traceback
import sys

import adsk.core
import adsk.fusion

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from cad2sketch.fusion.extract import extract_timeline


def _rect_sketch(component, name, width, height, plane=None, z=0.0):
    sketch = component.sketches.add(plane or component.xYConstructionPlane)
    sketch.name = name
    lines = sketch.sketchCurves.sketchLines
    lines.addTwoPointRectangle(adsk.core.Point3D.create(0, 0, z),
                               adsk.core.Point3D.create(width, height, z))
    return sketch


def _extrude(component, sketch, distance, operation):
    profile = sketch.profiles.item(0)
    feature_input = component.features.extrudeFeatures.createInput(profile, operation)
    extent = adsk.fusion.DistanceExtentDefinition.create(adsk.core.ValueInput.createByReal(distance))
    feature_input.setOneSideExtent(extent, adsk.fusion.ExtentDirections.PositiveExtentDirection)
    return component.features.extrudeFeatures.add(feature_input)


def _create_prism(root, name, width, height, depth):
    component = root.occurrences.addNewComponent(adsk.core.Matrix3D.create()).component
    component.name = name
    sketch = _rect_sketch(component, 'Base profile', width, height)
    extrusion = _extrude(component, sketch, depth, adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    return component, extrusion.bodies.item(0)


def _create_prism_with_hole(root):
    component, body = _create_prism(root, 'CAD2Sketch Extrusion Hole', 20.0, 16.0, 6.0)
    top = max((face for face in body.faces
               if face.geometry.objectType == adsk.core.Plane.classType()
               and face.geometry.normal.z > 0.9),
              key=lambda face: face.boundingBox.maxPoint.z)
    sketch = component.sketches.add(top)
    sketch.name = 'Through hole profile'
    center = sketch.modelToSketchSpace(adsk.core.Point3D.create(10, 8, 6))
    sketch.sketchCurves.sketchCircles.addByCenterRadius(adsk.core.Point3D.create(center.x, center.y, 0), 2.0)
    feature_input = component.features.extrudeFeatures.createInput(
        sketch.profiles.item(0), adsk.fusion.FeatureOperations.CutFeatureOperation)
    extent = adsk.fusion.DistanceExtentDefinition.create(adsk.core.ValueInput.createByReal(6.0))
    feature_input.setOneSideExtent(extent, adsk.fusion.ExtentDirections.NegativeExtentDirection)
    component.features.extrudeFeatures.add(feature_input)
    return component


def _bbox(body):
    box = body.boundingBox
    return {'min': [box.minPoint.x, box.minPoint.y, box.minPoint.z],
            'max': [box.maxPoint.x, box.maxPoint.y, box.maxPoint.z]}


def _component_operations(design, component):
    operations = []
    for record in extract_timeline(design):
        feature = record.get('_entity')
        try:
            if feature and feature.parentComponent == component:
                operations.append(record['operation'])
        except Exception:
            continue
    return operations


def _matches_bbox(actual, expected, tolerance=1e-3):
    return all(abs(actual[key][axis] - expected[key][axis]) <= tolerance
               for key in ('min', 'max') for axis in range(3))


def run(context):
    app = adsk.core.Application.get()
    ui = app.userInterface
    try:
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            raise RuntimeError('Open a Fusion design before running the model builder')
        root = design.rootComponent
        prism_component, prism_body = _create_prism(root, 'CAD2Sketch Prism', 10.0, 8.0, 4.0)
        hole_component = _create_prism_with_hole(root)
        with open(os.path.join(PROJECT_ROOT, 'tests', 'fixtures', 'expected_geometry.json'),
                  'r', encoding='utf-8') as stream:
            expected_models = {entry['name']: entry for entry in json.load(stream)['models']}
        generated = [
            ('CAD2Sketch Prism', prism_component, prism_body),
            ('CAD2Sketch Extrusion Hole', hole_component, next(iter(hole_component.bRepBodies)))
        ]
        report = {
            'schema': 1,
            'models': []
        }
        for name, component, body in generated:
            actual_bbox = _bbox(body)
            expected = expected_models[name]
            expected_bbox = {'min': expected['bounding_box_min'], 'max': expected['bounding_box_max']}
            operations = _component_operations(design, component)
            report['models'].append({'name': name, 'operations': operations,
                'bbox': actual_bbox, 'expected_bbox': expected_bbox,
                'expected_operations': expected['operation_sequence'],
                'bbox_matches': _matches_bbox(actual_bbox, expected_bbox),
                'operations_match': operations == expected['operation_sequence']})
        output_path = os.path.join(os.path.dirname(__file__), 'generated_models.json')
        with open(output_path, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
        status = all(model['bbox_matches'] and model['operations_match'] for model in report['models'])
        ui.messageBox(('CAD2Sketch reference models created and matched expectations.' if status
                       else 'CAD2Sketch models were created, but one or more expected outputs did not match.')
                       + '\nGeometry report: ' + output_path)
    except Exception:
        ui.messageBox('CAD2Sketch model builder failed:\n' + traceback.format_exc())


def stop(context):
    pass
