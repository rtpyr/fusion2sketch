import unittest

from cad2sketch.core.constraint_evidence import (
    MIDPOINT_CATEGORIES,
    attach_constraint_evidence,
    classify_midpoint_candidates,
)
from cad2sketch.fusion.constraints import extract_sketch_geometry_and_constraints


class MidpointEvidenceTests(unittest.TestCase):
    def test_reference_midpoint_roles_are_classified_from_3d_segments(self):
        points = [
            [(0, 0, 0), (2, 0, 0)],       # midpoint parallel
            [(1, -1, 0), (1, 1, 0)],      # midpoint perpendicular
            [(0, -1, 0), (0, 1, 0)],      # p0 perpendicular
            [(0, 0, 0), (1, 1, 0)],       # p0 diagonal
            [(2, -1, 0), (2, 1, 0)],      # p1 perpendicular
            [(2, 0, 0), (1, 1, 0)],       # p1 diagonal
            [(0, 1, 0), (2, 1, 0)],       # last parallel
        ]
        lines = [{'id': 'role-%d' % index, 'points': segment}
                 for index, segment in enumerate(points)]
        constraint = {'segment': [(0, 0, 0), (2, 0, 0)],
                      'midpoint': (1, 0, 0), 'plane_normal': (0, 0, 1)}
        roles = classify_midpoint_candidates(lines, constraint)
        self.assertEqual(tuple(roles), MIDPOINT_CATEGORIES)
        self.assertEqual([roles[role] for role in MIDPOINT_CATEGORIES],
                         [['role-0'], ['role-1'], ['role-2'], ['role-3'],
                          ['role-4'], ['role-5'], ['role-6']])

    def test_constraint_evidence_attaches_midpoint_and_tangent_support(self):
        lines = [{'id': 'target', 'points': [(0, 0, 0), (2, 0, 0)]},
                 {'id': 'attached', 'points': [(1, 0, 0), (1, 1, 0)]},
                 {'id': 'perp', 'points': [(1, -1, 0), (1, 1, 0)]}]
        midpoint = {'id': 'mid-1', 'type': 'midpoint', 'segment': [(0, 0, 0), (2, 0, 0)],
                    'midpoint': (1, 0, 0), 'plane_normal': (0, 0, 1),
                    'line_ids': ['target'], 'affected_line_ids': ['attached']}
        tangent = {'id': 'tan-1', 'type': 'tangent', 'line_ids': ['attached', 'perp']}
        attach_constraint_evidence(lines, [midpoint, tangent])
        self.assertEqual(lines[1]['midpoint_groups'][0]['midpoint_line_ids'], ['target'])
        self.assertIn(['perp'], lines[1]['tangent_intersections'])
        self.assertIn(['attached'], lines[2]['tangent_intersections'])


class _Point:
    def __init__(self, x, y, z=0):
        self.x, self.y, self.z = x, y, z


class _SketchPoint:
    def __init__(self, point):
        self.geometry = point


class _EntityCollection:
    def __init__(self, entities):
        self.entities = entities
        self.count = len(entities)

    def item(self, index):
        return self.entities[index]


class _Curve:
    objectType = 'adsk::fusion::SketchLine'

    def __init__(self, token, start, end):
        self.entityToken = token
        self.startSketchPoint = _SketchPoint(start)
        self.endSketchPoint = _SketchPoint(end)
        self.isConstruction = False


class _Constraint:
    objectType = 'adsk::fusion::MidPointConstraint'
    entityToken = 'constraint-token'

    def __init__(self, curve, point, connected):
        self.midPointCurve = curve
        self.point = point


class _Sketch:
    name = 'fixture sketch'
    xDirection = _Point(1, 0, 0)
    yDirection = _Point(0, 1, 0)

    def __init__(self, curves, constraints):
        self.sketchCurves = _EntityCollection(curves)
        self.geometricConstraints = _EntityCollection(constraints)

    def sketchToModelSpace(self, point):
        return _Point(point.x + 10, point.y + 20, point.z + 30)


class FusionConstraintExtractionTests(unittest.TestCase):
    def test_midpoint_constraint_exports_world_geometry_and_source_ids(self):
        target = _Curve('target-token', _Point(0, 0), _Point(2, 0))
        attached = _Curve('attached-token', _Point(1, 0), _Point(1, 1))
        midpoint_point = _SketchPoint(_Point(1, 0))
        midpoint_point.connectedEntities = _EntityCollection([attached])
        constraint = _Constraint(target, midpoint_point, [attached])
        sketch = _Sketch([target, attached], [constraint])

        lines, evidence = extract_sketch_geometry_and_constraints(sketch, 500)

        self.assertEqual([line['id'] for line in lines],
                         ['sketch:target-token', 'sketch:attached-token'])
        self.assertEqual(lines[0]['points'], [(10, 20, 30), (12, 20, 30)])
        self.assertEqual(evidence[0]['type'], 'midpoint')
        self.assertEqual(evidence[0]['segment'], [(10, 20, 30), (12, 20, 30)])
        self.assertEqual(evidence[0]['midpoint'], (11, 20, 30))
        self.assertEqual(evidence[0]['affected_line_ids'], ['sketch:attached-token'])


if __name__ == '__main__':
    unittest.main()
