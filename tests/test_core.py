import json
import importlib.util
import os
import unittest
from unittest.mock import patch

from cad2sketch.core.engine import camera_basis, project_lines, project_point, select_lines, to_palette_payload
from cad2sketch.core.visibility import split_visibility_runs
from cad2sketch.core.stylization import match_stroke, resample_polyline


ROOT = os.path.dirname(__file__)


class ProjectionTests(unittest.TestCase):
    def test_camera_basis_is_orthonormal_at_top_view(self):
        direction, right, up = camera_basis(0, 0)
        self.assertAlmostEqual(sum(v*v for v in direction), 1.0)
        self.assertAlmostEqual(sum(v*v for v in right), 1.0)
        self.assertAlmostEqual(sum(v*v for v in up), 1.0)
        self.assertAlmostEqual(sum(direction[i]*right[i] for i in range(3)), 0.0)

    def test_projection_normalizes_bounds_and_retains_depth(self):
        line = {'points': [(-1, 0, 0), (1, 0, 0)], 'kind': 'feature'}
        projected = project_lines([line], (0, 0, 0), 90, 0)
        self.assertEqual(len(projected), 1)
        self.assertEqual(len(projected[0]['depths']), 2)
        self.assertAlmostEqual(projected[0]['points'][0][1], 0.5)
        self.assertAlmostEqual(projected[0]['points'][1][1], 0.5)

    def test_projection_frames_model_not_oversized_scaffold(self):
        part = {'points': [(0, -1, 0), (0, 1, 0)], 'kind': 'feature'}
        guide = {'points': [(0, -50, 0), (0, 50, 0)], 'kind': 'scaffold'}
        alone = project_lines([part], (0, 0, 0), 90, 0)
        with_guide = project_lines([part, guide], (0, 0, 0), 90, 0)
        self.assertEqual(alone[0]['points'], with_guide[0]['points'])

    def test_project_point_reports_camera_depth(self):
        basis = camera_basis(0, 0)
        _, _, depth = project_point((0, 0, 1), (0, 0, 0), basis, 10)
        self.assertAlmostEqual(depth, 9.0)


class VisibilityTests(unittest.TestCase):
    def test_sample_flags_split_polyline_and_share_boundaries(self):
        points = [(i, 0) for i in range(5)]
        runs = split_visibility_runs(points, [False, False, True, True, False])
        self.assertEqual([round(opacity, 2) for _, opacity in runs], [1.0, 0.18, 1.0])
        self.assertEqual(runs[0][0][-1], runs[1][0][0])
        self.assertEqual(runs[1][0][-1], runs[2][0][0])

    def test_unavailable_ray_classification_falls_back_explicitly(self):
        points = [(0, 0, 0), (1, 0, 0)]
        self.assertEqual(split_visibility_runs(points, [None, None]), [(points, 1.0)])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, 'fixtures', 'selector_case.json'), encoding='utf-8') as stream:
            self.fixture = json.load(stream)

    def test_heuristic_fixture_expected_ids(self):
        selected = select_lines(self.fixture['lines'], self.fixture['clutter_weight'],
                                construction_weight=self.fixture['construction_weight'])
        self.assertEqual([line['id'] for line in selected], self.fixture['expected_selected_ids'])

    def test_auto_uses_heuristic_when_gurobi_import_is_missing(self):
        with patch('cad2sketch.core.gurobi_selector.select_lines_gurobi', side_effect=ImportError):
            selected = select_lines(self.fixture['lines'], 0.9, solver='auto')
        self.assertEqual([line['id'] for line in selected], self.fixture['expected_selected_ids'])

    def test_explicit_gurobi_does_not_silently_fallback(self):
        with patch('cad2sketch.core.gurobi_selector.select_lines_gurobi', side_effect=ImportError('missing')):
            with self.assertRaises(ImportError):
                select_lines(self.fixture['lines'], 0.1, solver='gurobi')

    def test_expected_fixture_heuristic_returns_valid_expected_selection(self):
        with open(os.path.join(ROOT, 'fixtures', 'selector_expected.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        selected = select_lines(fixture['lines'], fixture['lambda_2'],
            construction_weight=fixture['lambda_1'], solver='heuristic')
        selected_ids = [line['id'] for line in selected]
        self.assertEqual(selected_ids, fixture['expected_selected_ids'])
        self.assertTrue(set(selected_ids).issubset({line['id'] for line in fixture['lines']}))

    def test_auto_fallback_returns_valid_expected_selection(self):
        with open(os.path.join(ROOT, 'fixtures', 'selector_expected.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        with patch('cad2sketch.core.gurobi_selector.select_lines_gurobi', side_effect=ImportError):
            selected = select_lines(fixture['lines'], fixture['lambda_2'],
                construction_weight=fixture['lambda_1'], solver='auto')
        selected_ids = [line['id'] for line in selected]
        self.assertEqual(selected_ids, fixture['expected_selected_ids'])
        self.assertTrue(set(selected_ids).issubset({line['id'] for line in fixture['lines']}))

    @unittest.skipUnless(importlib.util.find_spec('gurobipy'), 'gurobipy is not installed')
    def test_gurobi_solver_selects_visible_feature(self):
        import gurobipy
        line = {'id': 'visible', 'kind': 'feature', 'sequence': 0,
                'visibility': 1.0, 'points': [(0.1, 0.5), (0.9, 0.5)]}
        try:
            selected = select_lines([line], solver='gurobi')
        except gurobipy.GurobiError as error:
            self.skipTest('Gurobi license unavailable: %s' % error)
        self.assertEqual([item['id'] for item in selected], ['visible'])

    @unittest.skipUnless(importlib.util.find_spec('gurobipy'), 'gurobipy is not installed')
    def test_gurobi_expected_fixture_selection(self):
        import gurobipy
        with open(os.path.join(ROOT, 'fixtures', 'selector_expected.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        try:
            selected = select_lines(fixture['lines'], fixture['lambda_2'],
                construction_weight=fixture['lambda_1'], solver='gurobi')
        except gurobipy.GurobiError as error:
            self.skipTest('Gurobi license unavailable: %s' % error)
        selected_ids = [line['id'] for line in selected]
        self.assertEqual(selected_ids, fixture['expected_selected_ids'])
        self.assertTrue(set(selected_ids).issubset({line['id'] for line in fixture['lines']}))

    def test_midpoint_fixture_heuristic_returns_valid_selection(self):
        with open(os.path.join(ROOT, 'fixtures', 'selector_midpoint.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        selected = select_lines(fixture['lines'], fixture['lambda_2'],
            construction_weight=fixture['lambda_1'], solver='heuristic')
        ids = [line['id'] for line in selected]
        self.assertTrue(ids)
        self.assertTrue(set(ids).issubset({line['id'] for line in fixture['lines']}))

    @unittest.skipUnless(importlib.util.find_spec('gurobipy'), 'gurobipy is not installed')
    def test_gurobi_midpoint_fixture_matches_expected_selection(self):
        import gurobipy
        with open(os.path.join(ROOT, 'fixtures', 'selector_midpoint.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        try:
            selected = select_lines(fixture['lines'], fixture['lambda_2'],
                construction_weight=fixture['lambda_1'], solver='gurobi')
        except gurobipy.GurobiError as error:
            self.skipTest('Gurobi license unavailable: %s' % error)
        ids = [line['id'] for line in selected]
        self.assertEqual(ids, fixture['expected_selected_ids'])
        self.assertTrue(set(ids).issubset({line['id'] for line in fixture['lines']}))

    @unittest.skipUnless(importlib.util.find_spec('gurobipy'), 'gurobipy is not installed')
    def test_gurobi_extrusion_path_fixture_matches_expected_selection(self):
        import gurobipy
        with open(os.path.join(ROOT, 'fixtures', 'selector_extrusion_path.json'), encoding='utf-8') as stream:
            fixture = json.load(stream)
        try:
            selected = select_lines(fixture['lines'], fixture['lambda_2'],
                construction_weight=fixture['lambda_1'], solver='gurobi')
        except gurobipy.GurobiError as error:
            self.skipTest('Gurobi license unavailable: %s' % error)
        ids = [line['id'] for line in selected]
        self.assertEqual(ids, fixture['expected_selected_ids'])
        self.assertTrue(set(ids).issubset({line['id'] for line in fixture['lines']}))


class StrokeTests(unittest.TestCase):
    def test_resampling_has_requested_count_and_endpoints(self):
        points = resample_polyline([(0, 0), (3, 0), (3, 4)], 9)
        self.assertEqual(len(points), 9)
        self.assertEqual(points[0], (0, 0))
        self.assertEqual(points[-1], (3, 4))

    def test_icp_selects_and_registers_nearest_stroke(self):
        target = [(10, 10), (20, 10), (30, 10)]
        bank = [
            {'points': [(0, 0), (1, 0)], 'pressure': [0.2, 1.0]},
            {'points': [(0, 0), (0.5, 1), (1, 0)], 'pressure': [0.1, 1.0, 0.1]},
        ]
        result = match_stroke(target, bank, top_k=1)
        self.assertIsNotNone(result)
        self.assertEqual(result['source_index'], 0)
        self.assertLess(result['error'], 1e-4)
        self.assertEqual(result['pressure'], [0.2, 1.0])

    def test_palette_payload_carries_matched_geometry_and_pressure(self):
        lines = [{'points': [(0.1, 0.5), (0.9, 0.5)], 'kind': 'feature', 'visibility': 1.0}]
        bank = [{'points': [(0, 0), (1, 0)], 'pressure': [0.5, 1.0],
                 'opacity_profile': [0.3, 0.8]}]
        payload = to_palette_payload(lines, stroke_bank=bank)
        self.assertEqual(len(payload['lines'][0]['stroke_points']), 32)
        self.assertEqual(len(payload['lines'][0]['pressure']), 32)
        self.assertEqual(payload['lines'][0]['pressure'][0], 0.5)
        self.assertEqual(payload['lines'][0]['pressure'][-1], 1.0)
        self.assertEqual(payload['lines'][0]['opacity_profile'][0], 0.3)
        self.assertEqual(payload['lines'][0]['opacity_profile'][-1], 0.8)


if __name__ == '__main__':
    unittest.main()
