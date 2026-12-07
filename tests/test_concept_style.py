import os
import sys
import unittest
from math import cos, hypot, pi, sin

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cad2sketch.core.concept_style import (  # noqa: E402
    ConceptStylizer, load_style, role_for, sample_quantiles, stylize_concept)
from cad2sketch.core.engine import to_palette_payload  # noqa: E402


def _distance_to_polyline(point, polyline):
    best = float('inf')
    for a, b in zip(polyline, polyline[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy or 1e-12
        t = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2))
        best = min(best, hypot(point[0] - a[0] - t * dx, point[1] - a[1] - t * dy))
    return best


LINES = [
    {'points': [(0.2, 0.7), (0.8, 0.7)], 'kind': 'feature', 'visibility': 1.0, 'sequence': 5},
    {'points': [(0.2, 0.3), (0.2, 0.7)], 'kind': 'silhouette', 'visibility': 1.0, 'sequence': 6},
    {'points': [(0.1, 0.5), (0.9, 0.5)], 'kind': 'scaffold', 'visibility': 0.7, 'sequence': -1},
    {'points': [(0.5 + 0.1 * cos(2 * pi * i / 48), 0.4 + 0.05 * sin(2 * pi * i / 48))
                for i in range(49)], 'kind': 'feature', 'visibility': 1.0, 'sequence': 7},
    {'points': [(0.8, 0.3), (0.8, 0.7)], 'kind': 'feature', 'visibility': 0.18, 'sequence': 8},
]


class ConceptStyleTests(unittest.TestCase):
    def test_style_data_has_attribution_and_no_geometry(self):
        style = load_style()
        self.assertIn('CC0', style['source']['dataset'])
        self.assertIn('no stroke geometry', style['source']['note'])
        for role in ('silhouette', 'crease', 'hidden', 'scaffold', 'axis', 'vp_line'):
            self.assertIn(role, style['roles'])
            self.assertIsNotNone(style['roles'][role]['model'])

    def test_role_mapping_follows_line_hierarchy(self):
        self.assertEqual(role_for(LINES[0]), 'crease')
        self.assertEqual(role_for(LINES[1]), 'silhouette')
        self.assertEqual(role_for(LINES[2]), 'scaffold')
        self.assertEqual(role_for(LINES[4]), 'hidden')
        self.assertEqual(role_for({'kind': 'projection'}), 'vp_line')

    def test_quantile_sampling_stays_in_range(self):
        import random
        rng = random.Random(3)
        values = [sample_quantiles(rng, [1, 2, 3, 4, 5, 6, 7]) for _ in range(500)]
        self.assertGreaterEqual(min(values), 1)
        self.assertLessEqual(max(values), 7)

    def test_deterministic_for_seed(self):
        for mode in ('procedural', 'learned'):
            first = stylize_concept(LINES, 512, 512, mode, seed=4)
            second = stylize_concept(LINES, 512, 512, mode, seed=4)
            other = stylize_concept(LINES, 512, 512, mode, seed=5)
            self.assertEqual(first, second)
            self.assertNotEqual(first, other)

    def test_construction_is_drawn_before_descriptive_lines(self):
        strokes = stylize_concept(LINES, 512, 512, 'procedural', seed=1)
        roles = [s['role'] for s in strokes]
        last_construction = max(i for i, r in enumerate(roles) if r == 'scaffold')
        first_descriptive = min(i for i, r in enumerate(roles) if r in ('crease', 'silhouette', 'hidden'))
        self.assertLess(last_construction, first_descriptive)

    def test_pressure_drives_width_and_opacity_within_bounds(self):
        for mode in ('procedural', 'learned'):
            for stroke in stylize_concept(LINES, 1024, 1024, mode, seed=2):
                self.assertEqual(len(stroke['pressure']), len(stroke['stroke_points']))
                self.assertEqual(stroke['pressure'], stroke['opacity_profile'])
                self.assertTrue(all(0.0 <= v <= 1.0 for v in stroke['pressure']))
                # Tapered: ends lighter than the stroke's peak.
                self.assertLess(stroke['pressure'][0], max(stroke['pressure']))

    def test_strokes_stay_close_to_cad_geometry(self):
        size = 1024
        for mode in ('procedural', 'learned'):
            for seed in range(5):
                for stroke in stylize_concept(LINES, size, size, mode, seed=seed):
                    if stroke['role'] == 'scaffold':
                        continue  # construction lines intentionally extend past their ends
                    source = stroke['points']
                    d = [_distance_to_polyline(p, source) for p in stroke['stroke_points']]
                    d.sort()
                    # Median deviation within 2 % of the canvas, worst case within 8 %.
                    self.assertLess(d[len(d) // 2], 0.02 * size, (mode, seed, stroke['role']))
                    self.assertLess(d[-1], 0.08 * size, (mode, seed, stroke['role']))

    def test_ellipse_passes_wrap_the_loop(self):
        stylizer = ConceptStylizer(1024, 1024, 'procedural', seed=0)
        passes = stylizer.stroke_passes(LINES[3], 3)
        self.assertTrue(passes)
        cx, cy = 0.5 * 1024, 0.4 * 1024
        for p in passes:
            # Loops keep their centre: points stay outside a central core.
            radii = [hypot(x - cx, y - cy) for x, y in p['points']]
            self.assertGreater(min(radii), 0.03 * 1024)

    def test_payload_integration_keeps_selection(self):
        payload = to_palette_payload(LINES, 512, 512, concept_style='learned', stroke_seed=1)
        self.assertEqual(payload['style_pipeline'], 'opensketch-learned')
        self.assertEqual(payload['source_lines'], len(LINES))
        self.assertEqual({s['source_line'] for s in payload['lines']}, set(range(len(LINES))))
        legacy = to_palette_payload(LINES, 512, 512)
        self.assertEqual(legacy['style_pipeline'], 'procedural')
        self.assertEqual(len(legacy['lines']), len(LINES))

    def test_core_runtime_uses_only_standard_library(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'cad2sketch', 'core', 'concept_style.py')
        with open(path, encoding='utf-8') as handle:
            source = handle.read()
        for module in ('numpy', 'gurobipy', 'torch', 'scipy'):
            self.assertNotIn('import ' + module, source)


if __name__ == '__main__':
    unittest.main()
